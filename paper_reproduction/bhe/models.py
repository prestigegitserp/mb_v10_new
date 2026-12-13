from __future__ import annotations
import copy,math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .config import ModelConfig
from .history import make_history,HistoryEncoder,rating_curvature,scatter_sum
from .numerics import unit,bounded_residual
from .laws import mean_tilt,ordinal_interval_mixture,ordinal_nll,mixture_variance
from .readout import context_mean
def direction_table(size, k):
    layer = nn.Embedding(size, k)
    with torch.no_grad():
        layer.weight.copy_(unit(torch.randn(size, k)))
    return layer

class BiasBlock(nn.Module):

    def __init__(self, nu, ni, lo, hi, mean, tau):
        super().__init__()
        self.lo, self.hi, self.tau = (lo, hi, tau)
        p = min(max((mean - lo) / (hi - lo), 0.0001), 1 - 0.0001)
        self.center = nn.Parameter(torch.tensor(math.log(p / (1 - p))))
        self.user = nn.Embedding(nu, 1)
        self.item = nn.Embedding(ni, 1)
        nn.init.zeros_(self.user.weight)
        nn.init.zeros_(self.item.weight)

    def forward(self, u, i, un, vn):
        return self.with_counts(u, i, un[u], vn[i])

    def with_counts(self, u, i, user_count, item_count):
        a = user_count / (user_count + self.tau)
        b = item_count / (item_count + self.tau)
        logit = self.center + a * self.user(u).squeeze(-1) + b * self.item(i).squeeze(-1)
        return self.lo + (self.hi - self.lo) * torch.sigmoid(logit)

class BaseModel(nn.Module):

    def __init__(self, data, cfg, seed, own_bias=True):
        super().__init__()
        cfg.validate()
        self.cfg, self.model_seed = (copy.deepcopy(cfg), int(seed))
        self.study_method = cfg.method
        self.lo, self.hi = (float(data.rating_min), float(data.rating_max))
        self.width = self.hi - self.lo
        self.mid, self.half = (0.5 * (self.lo + self.hi), 0.5 * self.width)
        self.nu, self.ni, self.k = (data.num_users, data.num_items, cfg.latent_dim)
        self.rating_step = getattr(data, 'rating_step', None)
        if self.rating_step is not None:
            raw_levels = (data.train_ratings_raw - self.lo) / self.rating_step
            if not torch.allclose(raw_levels, raw_levels.round(), atol=2e-05, rtol=0):
                self.rating_step = None
        self._data = data
        self._eval_cache = None
        self._step = 0
        if cfg.history_signal == 'gated':
            self.history_mix_user = nn.Parameter(torch.tensor([0.0, 0.0, 0.0]))
            self.history_mix_item = nn.Parameter(torch.tensor([0.0, 0.0, 0.0]))
        self.register_buffer('response_scale', torch.tensor(1.0))
        self.register_buffer('response_fitted', torch.tensor(False))
        self.register_buffer('geometry_scale', torch.tensor(1.0))
        if cfg.conditional_response:
            from .conditional_response import feature_count
            self.register_buffer('conditional_weights', torch.zeros(feature_count(cfg)))
            self.register_buffer('conditional_fitted', torch.tensor(False))
        if cfg.spectral_response:
            from .spectral_response import SpectralResponse
            self.spectral = SpectralResponse(self.nu, self.ni, cfg)
        if cfg.support_readout_strength:
            self.support_readout = nn.Parameter(torch.zeros(8))
        if cfg.adaptive_view_readout and cfg.readout_mode != 'geometric':
            self.view_readout = nn.Parameter(torch.zeros(7))
        mean = float(data.train_ratings_raw.mean())
        self.bias = BiasBlock(self.nu, self.ni, self.lo, self.hi, mean, cfg.count_tau) if own_bias else None
        if cfg.loss_weighting == 'uncertainty':
            self.loss_log_variance = nn.Parameter(torch.zeros(2))

    def add_encoders(self):
        options = dict(degree_gate=self.cfg.history_degree_gate, residual_skip=self.cfg.history_residual_skip, count_tau=self.cfg.count_tau, activation=self.cfg.history_activation, normalization=self.cfg.history_normalization, pooling_power=self.cfg.history_pooling_power, depth=self.cfg.history_depth, quadratic=self.cfg.quadratic_history)
        self.user_encoder = HistoryEncoder(self.ni, self.cfg.hidden_dim, self.k, **options)
        self.item_encoder = HistoryEncoder(self.nu, self.cfg.hidden_dim, self.k, **options)

    def clear_cache(self):
        self._eval_cache = None

    def train(self, mode=True):
        self.clear_cache()
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
        self.clear_cache()
        if hasattr(self, 'spectral'):
            self.spectral.clear_cache()
        return result

    def history(self, include=None):
        data = self._data
        u, i = (data.train_users, data.train_items)
        chosen_u = u if include is None else u[include]
        chosen_i = i if include is None else i[include]
        un = torch.bincount(chosen_u, minlength=self.nu).float()
        vn = torch.bincount(chosen_i, minlength=self.ni).float()
        with torch.no_grad():
            base = self.bias(u, i, un, vn) if self.bias is not None else self.mid
            residual = (data.train_ratings_raw - base) / self.width
        return make_history(data, include, residual, counts=(un, vn))

    def base(self, h, u, i):
        return self.bias(u, i, h.user_counts, h.item_counts) if self.bias is not None else self.mid

    def encode(self, h):
        residual = ((h.y - self.base(h, h.u, h.i)) / self.width).detach()
        if self.cfg.history_signal == 'raw':
            residual = (h.y / self.width).detach()
        elif self.cfg.history_signal == 'centered':
            residual = ((h.y - self.mid) / self.width).detach()
        user_signal = item_signal = residual
        if self.cfg.history_signal in ('gated', 'mixed'):
            raw = (h.y / self.width).detach()
            if self.cfg.history_signal == 'gated':

                def weight(features, counts, parameters):
                    x = torch.stack((torch.ones_like(features[:, 0]), features[:, 0], features[:, 2]), -1)
                    learned = torch.sigmoid(x @ parameters)
                    if self.cfg.history_gate_support_shrinkage:
                        trust = counts / (counts + self.cfg.count_tau)
                        learned = 0.5 + trust * (learned - 0.5)
                    return learned
                gu = weight(h.user_features, h.user_counts, self.history_mix_user)[h.u]
                gi = weight(h.item_features, h.item_counts, self.history_mix_item)[h.i]
            else:
                gu = gi = 0.5
            user_signal = (1 - gu) * residual + gu * raw
            item_signal = (1 - gi) * residual + gi * raw
        curvature = rating_curvature(h.y, self.mid, self.half) if self.cfg.quadratic_history else None
        zu, wu = self.user_encoder(h.u, h.i, user_signal, h.user_counts, self.nu, return_hidden=True, curvature=curvature)
        zi, wi = self.item_encoder(h.i, h.u, item_signal, h.item_counts, self.ni, return_hidden=True, curvature=curvature)
        if self.cfg.wide_context_readout:
            h.wide_user_code, h.wide_item_code = (wu, wi)
        return (zu, zi)

    def eval_state(self):
        if self._eval_cache is None or self.training:
            h = self.history()
            state = self.prepare(h)
            if not self.training:
                self._eval_cache = (h, state)
            return (h, state)
        return self._eval_cache

    @torch.no_grad()
    def score_catalog(self, data, users, chunk_size=65536):
        """study-correct full-catalog scores; no old angular-factor cache is used."""
        self.eval()
        out = []
        for user in users:
            values = []
            for start in range(0, self.ni, chunk_size):
                item = torch.arange(start, min(start + chunk_size, self.ni), device=user.device)
                values.append(self.predict_raw_pairs(data, user.expand_as(item), item))
            out.append(torch.cat(values))
        return torch.stack(out)

    def common_prior(self, state):
        zero = next(self.parameters()).new_zeros(())
        penalty = zero
        n = max(1, self._data.train_users.numel())
        if self.bias is not None and self.cfg.bias_prior:
            penalty = penalty + self.cfg.bias_prior * (self.bias.user.weight.square().sum() + self.bias.item.weight.square().sum()) / n
        recorded = {'L_prior_bias': penalty - zero}
        before = penalty
        for name, value in state.items():
            if self.cfg.code_prior and name in ('zu', 'zi'):
                penalty = penalty + self.cfg.code_prior * value.square().sum() / n
        recorded['L_prior_code'] = penalty - before
        before = penalty
        for name, module in self.named_modules():
            if self.cfg.direction_prior and isinstance(module, nn.Embedding) and ('direction' in name):
                initial = getattr(self, 'initial_' + name.replace('.', '_'), None)
                if initial is not None:
                    penalty = penalty + self.cfg.direction_prior * (1 - (unit(module.weight) * initial).sum(-1)).sum() / n
        recorded['L_prior_direction'] = penalty - before
        before = penalty
        if self.cfg.collaborative_l2:
            weights = [p.square().sum() for name, p in self.named_parameters() if p.ndim > 1 and ('encoder' in name or 'decoder' in name)]
            penalty = penalty + 0.5 * self.cfg.collaborative_l2 * sum(weights) / (n * self.width ** 2)
        recorded['L_prior_collaborative_l2'] = penalty - before
        before = penalty
        if self.cfg.adaptive_readout and hasattr(self, 'readout_reliability'):
            penalty = penalty + self.cfg.readout_gate_prior * self.readout_reliability.square().mean()
        recorded['L_prior_readout_gate'] = penalty - before
        if self.cfg.support_readout_strength:
            correction_prior = self.cfg.readout_gate_prior * self.support_readout.square().mean()
            penalty = penalty + correction_prior
            recorded['L_prior_support_readout'] = correction_prior
        if hasattr(self, 'view_readout'):
            view_prior = self.cfg.readout_gate_prior * self.view_readout.square().mean()
            penalty = penalty + view_prior
            recorded['L_prior_view_readout'] = view_prior
        values = torch.stack(list(recorded.values())).detach().cpu().tolist()
        self._last_prior_terms = dict(zip(recorded, values))
        return penalty

    @torch.no_grad()
    def diagnostics(self, data, u, i):
        h, state = self.eval_state()
        prediction, extra = self.response_values(h, state, u, i) if self.cfg.context_anchor else self.predict(h, state, u, i)
        out = {'study_range_violation': float((F.relu(self.lo - prediction) + F.relu(prediction - self.hi)).max()), 'study_prediction_std': float(prediction.std(unbiased=False)), 'study_parameter_count_total': sum((p.numel() for p in self.parameters()))}
        for name in ('last_cg_residual', 'last_graph_cg_residual', 'posterior_cg_residual'):
            if hasattr(self, name):
                out[f'study_{name}'] = float(getattr(self, name))
        for name, value in extra.items():
            if torch.is_tensor(value) and value.numel():
                out[f'study_{name}_mean'] = float(value.float().mean())
        return out

class MeanMember(nn.Module):

    def __init__(self, data, cfg):
        super().__init__()
        self.cfg = cfg
        self.lo, self.hi = (float(data.rating_min), float(data.rating_max))
        self.half = 0.5 * (self.hi - self.lo)
        self.bias = BiasBlock(data.num_users, data.num_items, self.lo, self.hi, float(data.train_ratings_raw.mean()), cfg.count_tau)
        self.user_direction = direction_table(data.num_users, cfg.latent_dim)
        self.item_direction = direction_table(data.num_items, cfg.latent_dim)

        def encoder():
            return nn.Sequential(nn.Linear(13 + (cfg.latent_dim if cfg.identity_history else 0), cfg.hidden_dim), nn.GELU(), nn.Linear(cfg.hidden_dim, cfg.latent_dim + 1))
        self.user_encoder, self.item_encoder = (encoder(), encoder())
        self.trust = nn.Parameter(torch.tensor(0.0))
        rotation = torch.linalg.qr(torch.randn(cfg.latent_dim, cfg.latent_dim)).Q
        self.register_buffer('identity_rotation', rotation)

    def entity(self, features, directions, encoder):
        if self.training and self.cfg.feature_dropout:
            mask = F.dropout(torch.ones(features.shape, dtype=features.dtype, device='cpu'), self.cfg.feature_dropout, True).to(features.device)
            features = features * mask
        code = encoder(features)
        q = unit(directions + self.cfg.context_strength * code[:, :-1])
        radius = math.sqrt(self.half) * torch.sigmoid(code[:, -1])
        if not self.cfg.radius_enabled:
            radius = torch.full_like(radius, math.sqrt(self.half) * 0.5)
        return (q, radius)

    def prepare(self, h, identity=None):
        uf, vf = (h.user_features, h.item_features)
        if self.cfg.identity_history:
            if identity is None:
                raise ValueError('Identity history codes required')
            uf = torch.cat([uf, identity[0] @ self.identity_rotation], -1)
            vf = torch.cat([vf, identity[1] @ self.identity_rotation], -1)
        qu, ru = self.entity(uf, self.user_direction.weight, self.user_encoder)
        qi, ri = self.entity(vf, self.item_direction.weight, self.item_encoder)
        return dict(qu=qu, qi=qi, ru=ru, ri=ri)

    def predict(self, h, state, u, i):
        base = self.bias(u, i, h.user_counts, h.item_counts)
        cosine = (state['qu'][u] * state['qi'][i]).sum(-1)
        support = (h.user_counts[u] / (h.user_counts[u] + self.cfg.count_tau) * h.item_counts[i] / (h.item_counts[i] + self.cfg.count_tau)).sqrt()
        amplitude = torch.sigmoid(self.trust) * state['ru'][u] * state['ri'][i] / self.half * support
        prediction = bounded_residual(base, cosine, amplitude, self.lo, self.hi)
        eps = self.cfg.mean_interior_epsilon
        return self.lo + (self.hi - self.lo) * (eps + (1 - 2 * eps) * (prediction - self.lo) / (self.hi - self.lo))

class CompleteBHE(BaseModel):

    def __init__(self, data, cfg, seed):
        super().__init__(data, cfg, seed, own_bias=False)
        if cfg.identity_history:
            self.add_encoders()
        self.members = nn.ModuleList([MeanMember(data, cfg) for _ in range(cfg.ensemble_members)])
        if cfg.joint_spectral_weight:
            self.spectral_gate = nn.Parameter(torch.zeros(4))
        step = self.rating_step
        if step is not None:
            t = (data.train_ratings_raw - self.lo) / step
            if not torch.allclose(t, t.round(), atol=2e-05, rtol=0):
                step = None
        self.ordinal = step is not None
        levels = torch.arange(self.lo, self.hi + step * 0.5, step, device=data.train_users.device) if self.ordinal else torch.linspace(self.lo, self.hi, 129, device=data.train_users.device)
        self.register_buffer('levels', levels)
        shape_dim = len(levels) if self.ordinal and cfg.shape_full else 1 if self.ordinal or not cfg.shape_full else 3
        self.interval_law = self.ordinal and cfg.ordinal_law == 'interval' and (len(levels) <= 32)
        if self.interval_law:
            left, right = torch.triu_indices(len(levels), len(levels), 1, device=levels.device)
            self.register_buffer('interval_left', left)
            self.register_buffer('interval_right', right)
            if cfg.shape_full:
                shape_dim = len(left)
        self.shape_heads = nn.ModuleList([nn.Sequential(nn.Linear(28, 32), nn.GELU(), nn.Linear(32, shape_dim)) for _ in self.members])
        for head in self.shape_heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.shape_heads.requires_grad_(bool(cfg.joint_probability_weight))
        self.register_buffer('shape_fitted', torch.tensor(False))
        if cfg.spectral_innovation_weight:
            from .innovation import SpectralInnovation
            self.innovation = SpectralInnovation(learned=cfg.learned_innovation_gate, co_rating=cfg.co_rating_innovation, kernel=cfg.kernel_history, anchor_ridge=cfg.innovation_anchor_ridge, factor=bool(cfg.factor_history_rank), support_interactions=cfg.innovation_support_interactions, offset_strength=cfg.innovation_offset_strength)

    def prepare(self, h):
        identity = None
        if self.cfg.identity_history:
            zu, zi = self.encode(h)
            identity = (zu, zi)
        state = {'members': [member.prepare(h, identity) for member in self.members]}
        if self.cfg.readout_mode != 'geometric':
            state.update(zu=zu, zi=zi)
        return state

    def response_values(self, h, state, u, i, *, spectral_prior=None):
        means = torch.stack([member.predict(h, s, u, i) for member, s in zip(self.members, state['members'])])
        means, details = context_mean(self, h, state, u, i, means)
        if self.cfg.joint_spectral_weight:
            if spectral_prior is None and bool(self.spectral.fitted):
                spectral_prior = torch.stack(self.spectral(u, i, self.width), -1)
            if spectral_prior is not None:
                user, item = spectral_prior.unbind(-1)
                cu, ci = (h.user_counts[u], h.item_counts[i])
                su, si = (cu / (cu + 50.0), ci / (ci + 100.0))
                g = self.spectral_gate
                item_weight = torch.sigmoid(g[0] + g[1] * (si - su) + 0.6)
                anchor = torch.lerp(user, item, item_weight).clamp(self.lo, self.hi)
                strength = self.cfg.joint_spectral_weight * torch.sigmoid(g[2] + g[3] * si)
                means = torch.lerp(means, anchor, strength)
                details['joint_spectral_gate'] = strength
        if self.cfg.spectral_innovation_weight:
            if self.training and self.cfg.innovation_proposal_weight:
                details['innovation_proposal_means'] = means.clamp(self.lo, self.hi)
            if spectral_prior is None:
                from .spectral_training import innovation_views
                if not bool(self.spectral.fitted):
                    raise RuntimeError('Innovation needs the fitted TRAIN spectral reference')
                spectral_prior = innovation_views(self.spectral, self._data, u, i, self.width, co_rating=self.cfg.co_rating_innovation)
            means, strength = self.innovation(means, spectral_prior, h, u, i, width=self.width, midpoint=self.mid, strength=self.cfg.spectral_innovation_weight)
            details['innovation_gate'] = strength
            details['spectral_innovation_evidence'] = spectral_prior[:, :4]
        if bool(self.response_fitted):
            from .response import baseline
            base = baseline(self, h, u, i)
            means = base + self.response_scale * (means - base)
        epsilon = self.cfg.mean_interior_epsilon * (self.hi - self.lo)
        means = means.clamp(self.lo + epsilon, self.hi - epsilon)
        return (means, details)

    def member_predictions(self, h, state, u, i, *, diagnostics=False, spectral_prior=None):
        means, details = self.response_values(h, state, u, i, spectral_prior=spectral_prior)
        if self.cfg.conditional_response and bool(self.conditional_fitted):
            from .conditional_response import apply
            means = apply(self, h, means, details, u, i)
        return (means, details) if diagnostics else means

    def predict_raw_pairs(self, data, u, i):
        h, state = self.eval_state()
        return self.predict(h, state, u, i)[0]

    def predict(self, h, s, u, i, *, spectral_prior=None):
        means, details = self.member_predictions(h, s, u, i, diagnostics=True, spectral_prior=spectral_prior)
        return (means.mean(0), {'member_mean_disagreement': means.var(0, unbiased=False), **details})

    def loss_for_targets(self, h, s, u, i, y, *, spectral_prior=None):
        means, details = self.member_predictions(h, s, u, i, diagnostics=True, spectral_prior=spectral_prior)
        pair = u * self.ni + i
        weights = []
        for member in range(len(means)):
            key = pair + (member + 1) * 1000003 + self.model_seed * 65537 & 2147483647
            key = (key ^ key >> 16) * 73244475 & 2147483647
            key = (key ^ key >> 16) * 73244475 & 2147483647
            hashed = (key ^ key >> 16).double()
            uniform = (hashed + 0.5) / 2147483647
            weights.append((-uniform.log()).float().pow(self.cfg.ensemble_bootstrap_temperature))
        weight = torch.stack(weights)
        weight = weight / weight.mean(-1, keepdim=True).clamp_min(1e-05)

        def mean_loss(estimates):
            individual = (weight * ((estimates - y[None]) / self.width).square()).mean()
            ensemble = ((estimates.mean(0) - y) / self.width).square().mean()
            return (1 - self.cfg.ensemble_mean_weight) * individual + self.cfg.ensemble_mean_weight * ensemble
        lp = mean_loss(means)
        objective_parts = {}
        if 'innovation_proposal_means' in details:
            proposal = mean_loss(details['innovation_proposal_means'])
            lp = torch.lerp(lp, proposal, self.cfg.innovation_proposal_weight)
            objective_parts['L_innovation_proposal'] = float(proposal.detach())
        if self.cfg.joint_probability_weight:
            score, count = self._joint_probability_loss(h, s, means, u, i, y)
            lp = torch.lerp(lp, score, self.cfg.joint_probability_weight)
            objective_parts.update(L_joint_probability=float(score.detach()), probability_query_pairs=count)
        aux = y.new_zeros(())
        n = max(1, self._data.train_users.numel())
        for member in self.members:
            aux = aux + self.cfg.bias_prior * (member.bias.user.weight.square().sum() + member.bias.item.weight.square().sum()) / n / len(means)
        ensemble_bias = float(aux.detach())
        aux = aux + self.common_prior(s)
        return (lp, aux, {**self._last_prior_terms, **objective_parts, 'L_ensemble_bias': ensemble_bias, 'L_pred': float(lp.detach()), 'L_auxiliary': float(aux.detach()), 'masked_target_RMSE': float((means.mean(0) - y).square().mean().detach().sqrt())})

    def _shape_features(self, h, state, mean, u, i, *, joint=False):
        cosine = (state['qu'][u] * state['qi'][i]).sum(-1)
        features = torch.cat([h.user_features[u], h.item_features[i], ((mean - self.mid) / self.width)[:, None], cosine[:, None]], -1)
        return features if joint else features.detach()

    def _shape_outputs(self, h, state, means, u, i, *, joint=False):
        return [head(self._shape_features(h, member_state, means[j], u, i, joint=joint)) for j, (head, member_state) in enumerate(zip(self.shape_heads, state['members']))]

    def _shape_states(self, h, state, u, i):
        means = self.member_predictions(h, state, u, i)
        return (means, self._shape_outputs(h, state, means, u, i))

    def _ordinal_probs(self, shape, mean):
        if self.interval_law:
            if not self.cfg.shape_full:
                span = (self.levels[self.interval_right] - self.levels[self.interval_left]) / self.width
                shape = shape * span.square()[None]
            return ordinal_interval_mixture(shape, mean, self.levels, self.interval_left, self.interval_right)
        if not self.cfg.shape_full:
            r = (self.levels - self.mid) / self.half
            shape = shape * r.square()[None]
        return mean_tilt(shape, mean, self.levels)

    def _beta_parameters(self, shape, mean, *, joint=False):
        eps = torch.finfo(mean.dtype).eps
        if not joint:
            mean = mean.detach()
        p = ((mean - self.lo) / self.width).clamp(eps, 1 - eps)
        concentration = F.softplus(shape[:, :2]) + 0.1
        if not self.cfg.shape_full:
            concentration = concentration.expand(-1, 2)
        logit = shape[:, 2] if self.cfg.shape_full else torch.zeros_like(p)
        log_weights = torch.stack([F.logsigmoid(logit), F.logsigmoid(-logit)], -1)
        return (p[:, None] * concentration, (1 - p)[:, None] * concentration, torch.sigmoid(logit), log_weights)

    def probability_members(self, h, state, u, i):
        means, shapes = self._shape_states(h, state, u, i)
        probabilities, beta_parameters = ([], [])
        for j, shape in enumerate(shapes):
            if self.ordinal:
                probabilities.append(self._ordinal_probs(shape, means[j].detach()))
            else:
                alpha, beta, mix, _ = self._beta_parameters(shape, means[j])
                beta_parameters.append((alpha, beta, mix))
        return (means, probabilities, beta_parameters)

    def distribution(self, data, u, i):
        h, state = self.eval_state()
        means, prob, beta = self.probability_members(h, state, u, i)
        if self.ordinal:
            stack = torch.stack(prob)
            total, within, between = mixture_variance(stack, means.detach(), self.levels)
            return dict(mean=means.mean(0), probabilities=stack.mean(0), member_means=means.T, member_probabilities=stack.permute(1, 0, 2), variance=total, within_variance=within, between_variance=between, levels=self.levels)
        member_var = []
        for a, b, weight in beta:
            variance = self.width ** 2 * a * b / ((a + b).square() * (a + b + 1))
            member_var.append(weight * variance[:, 0] + (1 - weight) * variance[:, 1])
        within = torch.stack(member_var).mean(0)
        between = means.var(0, unbiased=False)
        return dict(mean=means.mean(0), member_means=means.T, variance=within + between, within_variance=within, between_variance=between, beta_parameters=beta)

    def _ordinal_scores(self, mixture, y):
        loss = ordinal_nll(mixture, y, self.levels).mean()
        observed = (self.levels[None, :-1] >= y[:, None]).to(mixture.dtype)
        rps = (mixture.cumsum(-1)[:, :-1] - observed).square().sum(-1).mean()
        return (loss, rps)

    def _continuous_score(self, means, shapes, y, *, joint=False):
        t = ((y - self.lo) / self.width).clamp(1e-05, 1 - 1e-05)
        logs = []
        for mean, shape in zip(means, shapes):
            a, b, _, log_weights = self._beta_parameters(shape, mean, joint=joint)
            logpdf = (a - 1) * t[:, None].log() + (b - 1) * torch.log1p(-t[:, None]) - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(a + b) - math.log(self.width)
            logs.append(torch.logsumexp(logpdf + log_weights, -1))
        return -(torch.logsumexp(torch.stack(logs), 0) - math.log(len(logs))).mean()

    def probability_loss(self, h, state, u, i, y):
        if self.ordinal:
            _, prob, _ = self.probability_members(h, state, u, i)
            nll, rps = self._ordinal_scores(torch.stack(prob).mean(0), y)
            return nll + self.cfg.probability_rps_weight * rps
        means, shapes = self._shape_states(h, state, u, i)
        return self._continuous_score(means, shapes, y)

    def _joint_probability_loss(self, h, state, means, u, i, y):
        cap = self.cfg.joint_probability_cap
        if len(y) > cap:
            rng = torch.Generator().manual_seed(self.model_seed + 52243 + self._step)
            selected = torch.randperm(len(y), generator=rng)[:cap].to(u.device)
            u, i, y, means = (u[selected], i[selected], y[selected], means[:, selected])
        shapes = self._shape_outputs(h, state, means, u, i, joint=True)
        if self.ordinal:
            laws = torch.stack([self._ordinal_probs(shape, mean) for shape, mean in zip(shapes, means)])
            nll, rps = self._ordinal_scores(laws.mean(0), y)
            return (rps / (len(self.levels) - 1) + 0.05 * nll, len(y))
        return (0.1 * self._continuous_score(means, shapes, y, joint=True), len(y))

def instantiate(data,config,seed=1,device=None):
    cfg=copy.deepcopy(config);cfg.validate()
    device=data.train_users.device if device is None else device
    target_device=torch.device(device)
    devices=[target_device.index if target_device.index is not None else torch.cuda.current_device()] if target_device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(int(seed))
        if devices:
            with torch.cuda.device(devices[0]):torch.cuda.manual_seed(int(seed))
        model=CompleteBHE(data,cfg,seed)
        if cfg.adaptive_readout:model.readout_reliability=nn.Parameter(torch.zeros(6))
        for module in model.modules():
            if module.__class__.__name__=='HistoryEncoder':
                module._study_sparse_history=cfg.fused_history
                module._study_edge_chunk=cfg.pair_dot_chunk
        if cfg.readout_mode!='geometric' and not cfg.wide_context_readout:
            model.context_user_decoder=nn.Embedding(data.num_items,cfg.latent_dim)
            model.context_item_decoder=nn.Embedding(data.num_users,cfg.latent_dim)
            nn.init.normal_(model.context_user_decoder.weight,std=.05)
            nn.init.normal_(model.context_item_decoder.weight,std=.05)
        if cfg.wide_context_readout and cfg.readout_mode!='geometric':
            model.wide_user_decoder=nn.Embedding(data.num_items,cfg.hidden_dim)
            model.wide_item_decoder=nn.Embedding(data.num_users,cfg.hidden_dim)
            nn.init.normal_(model.wide_user_decoder.weight,std=.03)
            nn.init.normal_(model.wide_item_decoder.weight,std=.03)
        model=model.to(device)
    for name,module in model.named_modules():
        if isinstance(module,nn.Embedding) and 'direction' in name:
            model.register_buffer('initial_'+name.replace('.','_'),unit(module.weight.detach().clone()))
    return model
