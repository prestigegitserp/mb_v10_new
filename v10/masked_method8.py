"""Spherical autoencoders trained to predict a removed rating from both histories."""
from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn

from vendor_method10.method10 import Method10, Method10Config, bounded_spherical


@dataclass(frozen=True)
class MaskedMethod8Config(Method10Config):
    masked_pairs: int = 16384
    masked_steps: int = 2
    history_power: float = .3
    directional_loss: float = .2
    exposure_channel: bool = True

    def __post_init__(self):
        super().__post_init__()
        for name in ('masked_pairs', 'masked_steps'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.loss_reduction != 'mse':
            raise ValueError('Masked Method8 optimizes mean squared error')
        if not all(isfinite(value) and 0 <= value <= 1 for value in (self.history_power, self.directional_loss)):
            raise ValueError('History power and directional supervision must be in [0, 1]')
        if not isinstance(self.exposure_channel, bool):
            raise ValueError('exposure_channel must be a boolean')


class MaskedSphericalMethod8(Method10):
    def __init__(self, data, cfg, device):
        from .models import BiasBlock
        from .spectral_response import _biases

        super().__init__(data, cfg, device)
        self._pooled = None
        for axis, values in [('user', self.user_history), ('item', self.item_history)]:
            mask = torch.sparse_coo_tensor(values.indices(), torch.ones_like(values.values()),
                                           values.shape, device=values.device).coalesce()
            self.register_buffer(axis+'_degree', torch.bincount(mask.indices()[0], minlength=mask.shape[0]).float(),
                                 persistent=False)
            if cfg.exposure_channel:
                self.register_buffer(axis+'_mask', mask, persistent=False)
                layer = nn.Embedding(mask.shape[1], cfg.hidden_dim, device=values.device)
                nn.init.normal_(layer.weight, std=.015)
                setattr(self, axis+'_exposure', layer)
        nu, ni = self.num_users, self.num_items
        u, i, y = (getattr(data, 'train_'+part).detach().cpu().numpy() for part in ('users', 'items', 'ratings_raw'))
        mean, bu, bi = _biases(u, i, y, nu, ni)
        self.bias = BiasBlock(nu, ni, self.rating_min, self.rating_max, float(mean), 10.).to(device)
        # Use a bounded first-order approximation to the TRAIN-only ridge bias.
        p = (float(mean)-self.rating_min)/(self.rating_max-self.rating_min)
        slope = max((self.rating_max-self.rating_min)*p*(1.-p), .1)
        with torch.no_grad():
            self.bias.user.weight[:, 0].copy_(torch.from_numpy(bu/slope))
            self.bias.item.weight[:, 0].copy_(torch.from_numpy(bi/slope))
        self.mixer = nn.Linear(4, 1, device=device)
        nn.init.zeros_(self.mixer.weight)
        nn.init.zeros_(self.mixer.bias)

    def train(self, mode=True):
        self._pooled = None
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        self._pooled = None
        return super().load_state_dict(*args, **kwargs)

    def _pool(self, axis):
        ae = getattr(self, axis+'_ae')
        pooled = torch.sparse.mm(getattr(self, axis+'_history'), ae.input_layer.weight.T)
        if self.cfg.exposure_channel:
            pooled = pooled+torch.sparse.mm(getattr(self, axis+'_mask'), getattr(self, axis+'_exposure').weight)
        return pooled

    def _direction(self, axis, pooled, owner, counterpart, degree, removed):
        ae = getattr(self, axis+'_ae')
        pooled = pooled[owner]
        if removed is not None:
            contribution = removed[:, None]*ae.input_layer.weight.T[counterpart]
            if self.cfg.exposure_channel:
                contribution = contribution+getattr(self, axis+'_exposure')(counterpart)
            pooled = (pooled-contribution).masked_fill((degree==0)[:, None], 0.)
        x = pooled/degree.clamp_min(1).pow(self.cfg.history_power)[:, None]+ae.input_layer.bias
        latent = ae.decoder_hidden(ae.encoder(x))
        z = bounded_spherical(latent, 1., self.cfg.radius_temperature)
        w = bounded_spherical(ae.output_weight[counterpart], 1., self.cfg.radius_temperature)
        return (z*w).sum(-1).clamp(-1, 1)

    def pair_predictions(self, users, items, *, remove=None):
        cacheable = not self.training and not torch.is_grad_enabled()
        if not cacheable or self._pooled is None:
            pooled = self._pool('user'), self._pool('item')
            if cacheable:
                self._pooled = pooled
        else:
            pooled = self._pooled
        cu, ci = self.user_degree[users], self.item_degree[items]
        if remove is not None:
            cu, ci = cu-1, ci-1
            remove = (remove-self.midpoint)/self.half_range
        du = self._direction('user', pooled[0], users, items, cu, remove)
        di = self._direction('item', pooled[1], items, users, ci, remove)
        base = self.bias.with_counts(users, items, cu, ci)
        def prediction(delta):
            slack = torch.where(delta >= 0, self.rating_max-base, base-self.rating_min)
            return base+slack*delta
        a, b = prediction(du), prediction(di)
        x = torch.stack((cu.log1p()/8., ci.log1p()/8., du-di, (du-di).abs()), -1)
        weight = .10+.8*self.mixer(x).squeeze(-1).sigmoid()
        return torch.lerp(b, a, weight), a, b

    def predict_views_pairs(self, users, items, factors=None):
        _, a, b = self.pair_predictions(users, items)
        return a, b

    def predict_raw_pairs(self, data, users, items):
        return self.pair_predictions(users, items)[0]

    def reconstruct_views(self):
        device = self.user_history.device
        users = torch.arange(self.num_users, device=device).repeat_interleave(self.num_items)
        items = torch.arange(self.num_items, device=device).repeat(self.num_users)
        _, a, b = self.pair_predictions(users, items)
        return a.reshape(self.num_users,self.num_items), b.reshape(self.num_users,self.num_items).T

    def forward(self):
        device = self.user_history.device
        users = torch.arange(self.num_users, device=device).repeat_interleave(self.num_items)
        items = torch.arange(self.num_items, device=device).repeat(self.num_users)
        return self.pair_predictions(users, items)[0].reshape(self.num_users,self.num_items)


def train_masked_method8(model, data):
    from .recovery import EpochRecovery

    cfg = model.cfg
    recovery = EpochRecovery(model, phase='masked_method8')
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = torch.Generator().manual_seed(getattr(model, '_v8_model_seed', 1)+15679)
    fixed = getattr(model, '_v104_fixed_epochs', False)
    state = dict(epoch=0, steps=0, seen=0, history=[], best_epoch=0, best=float('inf'), best_state=None, stale=0)
    restored = recovery.restore(optimizer, rng)
    if restored is not None:
        state = restored
    nu = len(data.train_users)
    width = model.rating_max-model.rating_min
    for epoch in range(state['epoch']+1,cfg.max_epochs+1):
        if not fixed and state['stale'] >= cfg.val_patience:
            break
        model.train()
        losses, directional = [], []
        for _ in range(cfg.masked_steps):
            query = torch.randperm(nu,generator=rng)[:cfg.masked_pairs].to(data.train_users.device)
            target = data.train_ratings_raw[query]
            optimizer.zero_grad(set_to_none=True)
            mean,a,b = model.pair_predictions(data.train_users[query],data.train_items[query],remove=target)
            fused = ((mean-target)/width).square().mean()
            view = .5*(((a-target)/width).square().mean()+((b-target)/width).square().mean())
            objective = torch.lerp(fused,view,cfg.directional_loss)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(objective.detach()))
            directional.append(float(view.detach()))
            state['steps'] += 1
            state['seen'] += len(query)
        row = dict(epoch=epoch,loss=sum(losses)/len(losses),directional_MSE=sum(directional)/len(directional),
                   optimizer_steps=state['steps'],targets_seen=state['seen'])
        if epoch==1 or epoch%cfg.eval_every==0 or epoch==cfg.max_epochs:
            model.eval()
            with torch.no_grad():
                pred = torch.cat([model.predict_raw_pairs(data,u,i) for u,i in zip(
                    data.val_users.split(cfg.chunk_size),data.val_items.split(cfg.chunk_size),strict=True)])
                rmse = float((pred-data.val_ratings_raw).square().mean().sqrt())
            row['val_RMSE'] = rmse
            if not isfinite(rmse):
                raise FloatingPointError('Nonfinite Method8 Validation RMSE')
            if rmse < state['best'] or (fixed and epoch==cfg.max_epochs):
                state.update(best=rmse, best_epoch=epoch, stale=0,
                             best_state={name:value.detach().cpu().clone() for name,value in model.state_dict().items()})
            else:
                state['stale'] += 1
        state['history'].append(row)
        state['epoch'] = epoch
        recovery.save(model,optimizer,rng,state,force=epoch==cfg.max_epochs or state['stale']>=cfg.val_patience)
    model.load_state_dict(state['best_state'])
    model.eval()
    return dict(best_epoch=state['best_epoch'],best_val_RMSE=state['best'],last_epoch=state['epoch'],history=state['history'],
                optimizer_steps=state['steps'],prediction_targets_seen=state['seen'],
                checkpoint_selection='fixed_epoch' if fixed else 'validation_rmse',
                objective='leave-pair-out spherical fusion and directional squared loss',
                fit_role='TRAIN', target_excluded_from_both_views=True, recovery_capability='epoch')
