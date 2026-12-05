"""TRAIN-only directional regression on rating and observation subspaces."""

import numpy as np
import torch
from scipy.linalg import solve
from scipy.sparse import csr_matrix, hstack
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
from torch import nn

from .aggregation import pair_dot
from .local_spectral import ResidualNeighbors, without_target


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


def _fit_view(rows, columns, signals, shape, rank, penalty, seed, degree_penalty):
    counts = np.bincount(rows, minlength=shape[0])
    norm = np.sqrt(np.maximum(counts, 1)).astype(np.float32)
    channels = [csr_matrix((signal/norm[rows], (rows, columns)), shape=shape) for signal in signals]
    design = hstack(channels, format='csr')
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
        basis = projection[column::shape[1]]
        x = without_target(codes, counts, norm, basis, signals, owner, index)
        gram = x.T @ x
        gram[diagonal] += penalty*(len(index)/125.)**degree_penalty
        decoder[column] = solve(gram, x.T @ signals[0][index], assume_a='pos', check_finite=False)
    return codes, decoder, projection


def _train_arrays(data):
    users, items, ratings = (getattr(data, 'train_'+name).detach().cpu().numpy()
                             for name in ('users', 'items', 'ratings_raw'))
    pairs, inverse, copies = np.unique(users*data.num_items+items, return_inverse=True, return_counts=True)
    if len(pairs) != len(ratings):
        users, items = pairs//data.num_items, pairs % data.num_items
        ratings = (np.bincount(inverse, weights=ratings)/copies).astype(np.float32)
    return users, items, ratings


class SpectralResponse(nn.Module):
    def __init__(self, num_users, num_items, config):
        super().__init__()
        self.rank = min(num_users, num_items, config.spectral_rank)
        self.exposure = config.spectral_exposure
        self.curvature = config.spectral_curvature
        self.degree_penalty = config.spectral_degree_penalty
        self.ridge = config.spectral_ridge
        self.neighbors = config.spectral_neighbors
        self.kernel_settings = dict(ridge=config.kernel_history_ridge, exposure=config.kernel_history_exposure,
                                    landmarks=config.kernel_history_landmarks) if config.kernel_history else None
        self._local = None
        self._co_rating = None
        self._kernel_history = None
        self.register_buffer('user_codes', torch.zeros(num_users, self.rank))
        self.register_buffer('item_codes', torch.zeros(num_items, self.rank))
        self.register_buffer('user_decoder', torch.zeros(num_users, self.rank))
        self.register_buffer('item_decoder', torch.zeros(num_items, self.rank))
        self.register_buffer('user_bias', torch.zeros(num_users))
        self.register_buffer('item_bias', torch.zeros(num_items))
        self.register_buffer('center', torch.tensor(0.))
        self.register_buffer('fitted', torch.tensor(False))
        if self.neighbors:
            channels = 2+bool(self.curvature)
            self.register_buffer('user_projection', torch.zeros(channels*num_items, self.rank))
            self.register_buffer('item_projection', torch.zeros(channels*num_users, self.rank))

    def _signals(self, data, ratings, residual):
        width = data.rating_max-data.rating_min
        signals = [residual*(4/width), np.full_like(residual, self.exposure)]
        if self.curvature:
            position = 2*(ratings-data.rating_min)/width-1
            signals.append(self.curvature*(np.square(position)-.5))
        return signals

    @torch.no_grad()
    def fit(self, data):
        self.clear_cache()
        users, items, ratings = _train_arrays(data)
        nu, ni = data.num_users, data.num_items
        mean, bu, bi = _biases(users, items, ratings, nu, ni)
        signals = self._signals(data, ratings, ratings-mean-bu[users]-bi[items])
        with threadpool_limits(limits=min(4, torch.get_num_threads()), user_api='blas'):
            uc, idc, up = _fit_view(users, items, signals, (nu, ni), self.rank, self.ridge, 41, self.degree_penalty)
            ic, udc, ip = _fit_view(items, users, signals, (ni, nu), self.rank, 1.5*self.ridge, 42, self.degree_penalty)
        self.center.fill_(float(mean))
        for target, value in ((self.user_bias, bu), (self.item_bias, bi), (self.user_codes, uc),
                              (self.item_codes, ic), (self.user_decoder, udc), (self.item_decoder, idc)):
            target.copy_(torch.from_numpy(value))
        if self.neighbors:
            self.user_projection.copy_(torch.from_numpy(up))
            self.item_projection.copy_(torch.from_numpy(ip))
        self.fitted.fill_(True)

    def clear_cache(self):
        self._local = None
        self._co_rating = None
        self._kernel_history = None

    @torch.no_grad()
    def kernel_history(self, data, users, items):
        from .kernel_history import build_kernel_directions
        if self._kernel_history is None or self._kernel_history[0] is not data:
            u, i, y = _train_arrays(data)
            bu, bi = self.user_bias.cpu().numpy(), self.item_bias.cpu().numpy()
            r = y-float(self.center.cpu())-bu[u]-bi[i]
            self._kernel_history = (data, *build_kernel_directions(u, i, r, (data.num_users, data.num_items),
                                                                  **self.kernel_settings))
        _, user, item = self._kernel_history
        u, i = users.cpu().numpy(), items.cpu().numpy()
        residuals = np.column_stack((user.predict(u, i), item.predict(i, u)))
        bias = self.center+self.user_bias[users]+self.item_bias[items]
        return bias[:, None]+torch.as_tensor(residuals, device=users.device)

    @torch.no_grad()
    def co_rating(self, data, users, items):
        from .co_rating import build_directions
        if self._co_rating is None or self._co_rating[0] is not data:
            u, i, y = _train_arrays(data)
            bu, bi = self.user_bias.cpu().numpy(), self.item_bias.cpu().numpy()
            residual = y-float(self.center.cpu())-bu[u]-bi[i]
            banks = build_directions(u, i, residual, (data.num_users, data.num_items))
            self._co_rating = (data, *banks)
        _, user, item = self._co_rating
        u, i = users.cpu().numpy(), items.cpu().numpy()
        with threadpool_limits(limits=min(4, torch.get_num_threads()), user_api='blas'):
            views = np.column_stack((user.predict(u, i), item.predict(i, u)))
        return torch.as_tensor(views, device=users.device)

    @torch.no_grad()
    def local(self, data, users, items, width):
        if self._local is None or self._local[0] is not data:
            u, i, y = _train_arrays(data)
            bu, bi = self.user_bias.cpu().numpy(), self.item_bias.cpu().numpy()
            signals = self._signals(data, y, y-float(self.center.cpu())-bu[u]-bi[i])
            user = ResidualNeighbors(u, i, signals, self.user_codes.cpu().numpy(),
                                     self.user_projection.cpu().numpy(), self.item_decoder.cpu().numpy())
            item = ResidualNeighbors(i, u, signals, self.item_codes.cpu().numpy(),
                                     self.item_projection.cpu().numpy(), self.user_decoder.cpu().numpy())
            self._local = (data, user, item)
        _, user, item = self._local
        u, i = users.cpu().numpy(), items.cpu().numpy()
        with threadpool_limits(limits=min(4, torch.get_num_threads()), user_api='blas'):
            residuals = user.predict(u, i), item.predict(i, u)
        return tuple(torch.as_tensor(value, device=users.device)*(width/4) for value in residuals)

    def forward(self, users, items, width):
        center = self.center+self.user_bias[users]+self.item_bias[items]
        user = pair_dot(self.user_codes, self.item_decoder, users, items)
        item = pair_dot(self.item_codes, self.user_decoder, items, users)
        return center + (width/4)*user, center + (width/4)*item
