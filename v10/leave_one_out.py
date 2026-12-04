"""Exact target removal for the linear pooling before Method7's wide decoder."""

import torch

from .history import rating_curvature
from .readout import combine_views


class LeaveOneOutHistory:
    def __init__(self, data, pair_index, *, quadratic=False):
        self.users, self.items = data.train_users, data.train_items
        self.ratings = data.train_ratings_raw
        self.pair_index = pair_index
        shape = (data.num_users, data.num_items)
        self.user_count = torch.bincount(self.users, minlength=shape[0])
        self.item_count = torch.bincount(self.items, minlength=shape[1])
        self.pair_count = torch.bincount(pair_index)
        mid, width = (data.rating_min+data.rating_max)/2, data.rating_max-data.rating_min
        centered = (self.ratings-mid)/width
        channels = [centered, torch.ones_like(centered)]
        if quadratic:
            channels.append(rating_curvature(self.ratings, mid, width/2))
        self.pair_sums = [signal.new_zeros(len(self.pair_count)).index_add_(0, pair_index, signal)
                          for signal in channels]
        indices = torch.stack((self.users, self.items))
        self.by_user = [torch.sparse_coo_tensor(indices, signal, shape).coalesce() for signal in channels]
        self.by_item = [matrix.transpose(0, 1).coalesce() for matrix in self.by_user]

    def _hidden(self, encoder, source, owner, counterpart, degree, removed):
        weights = [encoder.value.weight, encoder.mask.weight]
        if hasattr(encoder, 'curvature'):
            weights.append(encoder.curvature.weight)
        pooled = sum(torch.sparse.mm(matrix, weight) for matrix, weight in zip(source, weights, strict=True))
        contribution = sum(value[:, None]*weight[counterpart] for value, weight in zip(removed, weights, strict=True))
        remaining = pooled[owner] - contribution
        # A cold history is mathematically zero. Avoid cancellation roundoff
        # when removing the only pair in an otherwise empty row.
        remaining = remaining.masked_fill(degree[:, None] == 0, 0.)
        normalized = remaining / degree.clamp_min(1).pow(encoder.pooling_power)[:, None]
        return encoder.refine(encoder.network[1](encoder.network[0](normalized)))

    def predict(self, model, selected):
        u, i = self.users[selected], self.items[selected]
        pair = self.pair_index[selected]
        count = self.pair_count[pair]
        removed = [sums[pair] for sums in self.pair_sums]
        cu, ci = self.user_count[u]-count, self.item_count[i]-count
        zu = self._hidden(model.user_encoder, self.by_user, u, i, cu, removed)
        zi = self._hidden(model.item_encoder, self.by_item, i, u, ci, removed)
        user_signal = (zu*model.wide_user_decoder.weight[i]).sum(-1)
        item_signal = (zi*model.wide_item_decoder.weight[u]).sum(-1)
        signal, _ = combine_views(model, user_signal, item_signal, cu, ci)
        base = torch.stack([member.bias.with_counts(u, i, cu, ci) for member in model.members]).mean(0)
        return base + model.width*signal

    def loss(self, model, query, generator):
        selected = query.nonzero(as_tuple=True)[0]
        cap = model.cfg.loo_query_cap
        if len(selected) > cap:
            subset = torch.randperm(len(selected), generator=generator)[:cap].to(selected.device)
            selected = selected[subset]
        prediction = self.predict(model, selected)
        return ((prediction-self.ratings[selected])/model.width).square().mean(), len(selected)
