"""A bounded innovation update around two directional collaborative estimates."""
import torch
from torch import nn

class SpectralInnovation(nn.Module):

    def __init__(self, *, learned, co_rating=False, kernel=False, anchor_ridge=0.0, factor=False, support_interactions=False, offset_strength=0.0):
        super().__init__()
        self.anchor_ridge = anchor_ridge
        self.support_interactions = support_interactions
        self.offset_strength = offset_strength
        self.extra = extra = 4 * co_rating + 2 * kernel + factor
        width = 32 if support_interactions else 16
        self.gate = nn.Sequential(nn.Linear(8 + extra, width), nn.Tanh(), nn.Linear(width, 4 + extra + bool(offset_strength))) if learned else None
        if self.gate is not None:
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        channels = ['direction_difference', 'user_local', 'item_local']
        if co_rating:
            channels += ['user_corating_signed', 'user_corating_exposure', 'item_corating_signed', 'item_corating_exposure']
        if kernel:
            channels += ['user_kernel_delta', 'item_kernel_delta']
        if factor:
            channels += ['factor_delta']
        self.anchor_names = ['intercept', 'position', 'position_squared', *channels, *[name + '_by_position' for name in channels]]
        if support_interactions:
            self.anchor_names += [name + '_by_' + axis + '_support' for axis in ('user', 'item') for name in channels]
        if anchor_ridge:
            self.register_buffer('anchor_weights', torch.zeros(len(self.anchor_names)))

    def _anchor_features(self, evidence, width, midpoint):
        user, item = evidence[:, :2].unbind(-1)
        point = 0.5 * (user + item)
        position = (point - midpoint) / width
        delta = torch.cat(((item - user)[:, None], evidence[:, 2:4 + self.extra]), -1)
        features = [torch.stack((torch.ones_like(point), position, position.square()), -1), delta, delta * position[:, None]]
        if self.support_interactions:
            for degree in evidence[:, -2:].unbind(-1):
                features.append(delta * (degree[:, None] - 0.4))
        return (point, torch.cat(features, -1))

    def anchor_point(self, evidence, width, midpoint):
        point, design = self._anchor_features(evidence, width, midpoint)
        return point + (design @ self.anchor_weights).clamp(-0.25 * width, 0.25 * width)

    @torch.no_grad()
    def fit_anchor(self, evidence, target, *, width, midpoint):
        """Fit on pair-held-out TRAIN features. No validation targets enter here."""
        if not self.anchor_ridge:
            return
        n = len(self.anchor_weights)
        gram, rhs = (torch.zeros((n, n), dtype=torch.float64), torch.zeros(n, dtype=torch.float64))
        for ev, truth in zip(evidence.split(32768), target.split(32768), strict=True):
            point, features = self._anchor_features(ev.double().cpu(), width, midpoint)
            gram += features.T @ features
            rhs += features.T @ (truth.double().cpu() - point)
        gram.diagonal().add_(len(target) * self.anchor_ridge)
        weights = torch.linalg.solve(gram, rhs)
        if not torch.isfinite(weights).all():
            raise FloatingPointError('Nonfinite TRAIN anchor coefficients')
        self.anchor_weights.copy_(weights)

    @torch.no_grad()
    def anchor_diagnostics(self, evidence, target, *, width, midpoint, membership):
        y = target.detach().double().cpu()
        weights = self.anchor_weights.detach().double().cpu()
        raw, fitted = ([], [])
        for ev in evidence.split(32768):
            point, design = self._anchor_features(ev.detach().double().cpu(), width, midpoint)
            raw.append(point)
            fitted.append(point + (design @ weights).clamp(-0.25 * width, 0.25 * width))
        base_error, fit_error = (y - torch.cat(raw), y - torch.cat(fitted))
        rows = []
        for fold in torch.unique(membership).tolist():
            query = membership == fold
            rows.append(dict(fold=fold, feature_fit_pairs=int((~query).sum()), anchor_fit_pairs=len(y), hold_pairs=int(query.sum()), raw_RMSE=float(base_error[query].square().mean().sqrt()), adjusted_RMSE=float(fit_error[query].square().mean().sqrt())))
        return dict(role='TRAIN', feature_names=self.anchor_names, coefficients=weights.tolist(), penalty=self.anchor_ridge, sample_count=len(y), raw_fit_RMSE=float(base_error.square().mean().sqrt()), adjusted_fit_RMSE=float(fit_error.square().mean().sqrt()), feature_fold_diagnostics=rows, diagnostic_scope='in-sample ridge fit on pair-held-out TRAIN features', validation_used=False)

    def components(self, evidence, history, users, items, *, width, midpoint, strength):
        """Return the anchor and evidence correction before the neural update."""
        user, item, user_local, item_local = evidence[:, :4].unbind(-1)
        residual_views = evidence[:, 4:4 + self.extra] / width
        n_user, n_item = (history.user_counts[users], history.item_counts[items])
        features = torch.stack((n_user / (n_user + 50.0), n_item / (n_item + 100.0), (user - midpoint) / width, (item - midpoint) / width, (user - item).abs() / width, user_local / width, item_local / width, (user_local - item_local).abs() / width), -1)
        features = torch.cat((features, residual_views), -1)
        logits = features.new_zeros((len(features), 4 + self.extra + bool(self.offset_strength))) if self.gate is None else self.gate(features)
        direction, local_user, local_item, innovation = logits[:, :4].unbind(-1)
        anchor = torch.lerp(user, item, torch.sigmoid(direction + 0.6))
        correction = 1.2 * (torch.sigmoid(local_user) * user_local + torch.sigmoid(local_item) * item_local)
        if self.anchor_ridge:
            anchor = self.anchor_point(evidence, width, midpoint)
            correction = 0.25 * direction.tanh() * (item - user) + 0.35 * (local_user.tanh() * user_local + local_item.tanh() * item_local)
        correction = correction + 0.5 * width * (logits[:, 4:4 + self.extra].tanh() * residual_views).sum(-1)
        if self.offset_strength:
            support = (features[:, 0] * features[:, 1]).clamp_min(0).sqrt()
            correction = correction + width * self.offset_strength * support * logits[:, -1].tanh()
        scale = width * 0.25
        eta = strength * torch.sigmoid(innovation - 0.4)
        return anchor, correction, scale, eta

    def forward(self, means, evidence, history, users, items, *, width, midpoint, strength):
        anchor, correction, scale, eta = self.components(
            evidence, history, users, items, width=width, midpoint=midpoint, strength=strength
        )
        return (anchor + correction + eta * scale * torch.tanh((means - anchor) / scale), eta)
