"""A bounded innovation update around two directional collaborative estimates."""

import torch
from torch import nn


class SpectralInnovation(nn.Module):
    def __init__(self, *, learned, co_rating=False, anchor_ridge=0.):
        super().__init__()
        self.anchor_ridge = anchor_ridge
        self.gate = nn.Sequential(nn.Linear(8+4*co_rating, 16), nn.Tanh(),
                                  nn.Linear(16, 4+4*co_rating)) if learned else None
        if self.gate is not None:
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        if anchor_ridge:
            self.register_buffer('anchor_weights', torch.zeros(9+8*co_rating))

    @staticmethod
    def _anchor_features(evidence, width, midpoint):
        user, item = evidence[:, :2].unbind(-1)
        point = .5*(user+item)
        position = (point-midpoint)/width
        delta = torch.cat(((item-user)[:, None], evidence[:, 2:]), -1)
        return point, torch.cat((torch.stack((torch.ones_like(point), position, position.square()), -1),
                                 delta, delta*position[:, None]), -1)

    @torch.no_grad()
    def fit_anchor(self, evidence, target, *, width, midpoint):
        """Fit on pair-held-out TRAIN features. No validation targets enter here."""
        if not self.anchor_ridge:
            return
        n = len(self.anchor_weights)
        gram, rhs = torch.zeros((n,n), dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
        for ev, truth in zip(evidence.split(32768), target.split(32768), strict=True):
            point, features = self._anchor_features(ev.double().cpu(), width, midpoint)
            gram += features.T @ features
            rhs += features.T @ (truth.double().cpu()-point)
        gram.diagonal().add_(len(target)*self.anchor_ridge)
        weights = torch.linalg.solve(gram, rhs)
        if not torch.isfinite(weights).all():
            raise FloatingPointError('Nonfinite TRAIN anchor coefficients')
        self.anchor_weights.copy_(weights)

    def forward(self, means, evidence, history, users, items, *, width, midpoint, strength):
        user, item, user_local, item_local = evidence[:, :4].unbind(-1)
        co_rating = evidence[:, 4:]/width
        n_user, n_item = history.user_counts[users], history.item_counts[items]
        features = torch.stack((n_user/(n_user+50.), n_item/(n_item+100.),
                                (user-midpoint)/width, (item-midpoint)/width,
                                (user-item).abs()/width, user_local/width, item_local/width,
                                (user_local-item_local).abs()/width), -1)
        features = torch.cat((features, co_rating), -1)
        logits = (features.new_zeros((len(features), 4+co_rating.shape[-1]))
                  if self.gate is None else self.gate(features))
        direction, local_user, local_item, innovation = logits[:, :4].unbind(-1)
        anchor = torch.lerp(user, item, torch.sigmoid(direction+.6))
        correction = 1.2*(torch.sigmoid(local_user)*user_local+torch.sigmoid(local_item)*item_local)
        if self.anchor_ridge:
            point, design = self._anchor_features(evidence, width, midpoint)
            anchor = point + (design @ self.anchor_weights).clamp(-.25*width, .25*width)
            # Start at the TRAIN-only ridge prediction, then learn a residual
            # update using the very same fold-aligned TRAIN contexts.
            correction = .25*direction.tanh()*(item-user) + .35*(local_user.tanh()*user_local
                                                                 +local_item.tanh()*item_local)
        correction = correction + .5*width*(logits[:, 4:].tanh()*co_rating).sum(-1)
        # An innovation can move outside the convex hull of the original
        # predictors. Its magnitude and the strength of its gate are bounded.
        scale = width*.25
        eta = strength*torch.sigmoid(innovation-.4)
        return anchor+correction+eta*scale*torch.tanh((means-anchor)/scale), eta
