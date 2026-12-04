"""TRAIN-only directional regression on rating and observation subspaces."""

import numpy as np
import torch
from scipy.linalg import solve
from scipy.sparse import csr_matrix, hstack
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
from torch import nn

from .aggregation import pair_dot


def _biases(users, items, ratings, num_users, num_items):
    mean = ratings.mean()
    user_bias = np.zeros(num_users, np.float32)
    item_bias = np.zeros(num_items, np.float32)
    user_count = np.bincount(users, minlength=num_users)+10
    item_count = np.bincount(items, minlength=num_items)+12
    for _ in range(10):
        user_bias[:] = np.bincount(users, weights=ratings-mean-item_bias[items], minlength=num_users)/user_count
        item_bias[:] = np.bincount(items, weights=ratings-mean-user_bias[users], minlength=num_items)/item_count
    return mean, user_bias, item_bias


def _fit_view(rows, columns, residual, shape, rank, penalty, seed):
    counts = np.bincount(rows, minlength=shape[0])
    norm = np.sqrt(np.maximum(counts, 1)).astype(np.float32)
    values = csr_matrix((residual/norm[rows], (rows, columns)), shape=shape)
    present = csr_matrix((np.float32(.5)/norm[rows], (rows, columns)), shape=shape)
    design = hstack((values, present), format='csr')
    _, _, components = randomized_svd(design, n_components=rank, n_iter=3, random_state=seed)
    projection = np.ascontiguousarray(components.T)
    codes = np.ascontiguousarray(design @ projection)
    decoder = np.zeros((shape[1], rank), np.float32)
    order = np.argsort(columns, kind='stable')
    offsets = np.searchsorted(columns[order], np.arange(shape[1]+1))
    diagonal = np.diag_indices(rank)
    for column, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        index = order[begin:end]
        if not len(index):
            continue
        owner = rows[index]
        # Fit each target's readout using row codes with its own edge removed.
        remaining = np.sqrt(np.maximum(counts[owner]-1, 1)).astype(np.float32)
        x = codes[owner] * (norm[owner]/remaining)[:, None]
        contribution = residual[index, None]*projection[column] + .5*projection[shape[1]+column]
        x -= contribution/remaining[:, None]
        x[counts[owner] < 2] = 0.
        gram = x.T @ x
        gram[diagonal] += penalty
        decoder[column] = solve(gram, x.T @ residual[index], assume_a='pos', check_finite=False)
    return codes, decoder


class SpectralResponse(nn.Module):
    def __init__(self, num_users, num_items, rank):
        super().__init__()
        self.rank = min(num_users, num_items, rank)
        self.register_buffer('user_codes', torch.zeros(num_users, self.rank))
        self.register_buffer('item_codes', torch.zeros(num_items, self.rank))
        self.register_buffer('user_decoder', torch.zeros(num_users, self.rank))
        self.register_buffer('item_decoder', torch.zeros(num_items, self.rank))
        self.register_buffer('user_bias', torch.zeros(num_users))
        self.register_buffer('item_bias', torch.zeros(num_items))
        self.register_buffer('center', torch.tensor(0.))

    @torch.no_grad()
    def fit(self, data):
        users, items, ratings = (getattr(data, 'train_'+name).detach().cpu().numpy()
                                 for name in ('users', 'items', 'ratings_raw'))
        nu, ni = data.num_users, data.num_items
        pairs, inverse, copies = np.unique(users*ni+items, return_inverse=True, return_counts=True)
        if len(pairs) != len(ratings):
            users, items = pairs//ni, pairs % ni
            ratings = (np.bincount(inverse, weights=ratings)/copies).astype(np.float32)
        mean, bu, bi = _biases(users, items, ratings, nu, ni)
        residual = (ratings-mean-bu[users]-bi[items]) * (4/(data.rating_max-data.rating_min))
        with threadpool_limits(limits=min(4, torch.get_num_threads()), user_api='blas'):
            uc, idc = _fit_view(users, items, residual, (nu, ni), self.rank, 1., 41)
            ic, udc = _fit_view(items, users, residual, (ni, nu), self.rank, 1.5, 42)
        self.center.fill_(float(mean))
        for target, value in ((self.user_bias, bu), (self.item_bias, bi), (self.user_codes, uc),
                              (self.item_codes, ic), (self.user_decoder, udc), (self.item_decoder, idc)):
            target.copy_(torch.from_numpy(value))

    def forward(self, users, items, width):
        center = self.center+self.user_bias[users]+self.item_bias[items]
        user = pair_dot(self.user_codes, self.item_decoder, users, items)
        item = pair_dot(self.item_codes, self.user_decoder, items, users)
        return center + (width/4)*user, center + (width/4)*item
