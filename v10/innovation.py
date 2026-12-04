"""A bounded innovation update around two directional collaborative estimates."""

import torch
from torch import nn


class SpectralInnovation(nn.Module):
    def __init__(self, *, learned):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4)) if learned else None
        if self.gate is not None:
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, means, evidence, history, users, items, *, width, midpoint, strength):
        user, item, user_local, item_local = evidence.unbind(-1)
        n_user, n_item = history.user_counts[users], history.item_counts[items]
        features = torch.stack((n_user/(n_user+50.), n_item/(n_item+100.),
                                (user-midpoint)/width, (item-midpoint)/width,
                                (user-item).abs()/width, user_local/width, item_local/width,
                                (user_local-item_local).abs()/width), -1)
        logits = features.new_zeros((len(features), 4)) if self.gate is None else self.gate(features)
        direction, local_user, local_item, innovation = logits.unbind(-1)
        anchor = torch.lerp(user, item, torch.sigmoid(direction+.6))
        correction = 1.2*(torch.sigmoid(local_user)*user_local+torch.sigmoid(local_item)*item_local)
        # An innovation can move outside the convex hull of the original
        # predictors. Its magnitude and the strength of its gate are bounded.
        scale = width*.25
        eta = strength*torch.sigmoid(innovation-.4)
        return anchor+correction+eta*scale*torch.tanh((means-anchor)/scale), eta
