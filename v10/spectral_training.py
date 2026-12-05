"""Pair-grouped spectral inputs for training the masked point predictor."""

from dataclasses import replace
from types import SimpleNamespace

import torch

from .spectral_response import SpectralResponse


def fold_membership(inverse, num_folds=5):
    groups = int(inverse.max())+1
    folds = min(num_folds, groups)
    if folds < 2:
        raise ValueError('Spectral training needs at least two distinct TRAIN pairs')
    keys = torch.randperm(groups, generator=torch.Generator().manual_seed(50821)) % folds
    return keys[inverse.cpu()]


class FoldAlignedSampler:
    """Mask exactly the same TRAIN fold as the fixed side information."""

    def __init__(self, inverse, num_folds):
        self.membership = fold_membership(inverse, num_folds)
        self.n_folds = int(self.membership.max())+1
        self.device_membership = self.membership.to(inverse.device)
        self.fractions = torch.bincount(self.membership).float().div(len(self.membership)).tolist()

    def sample(self, step):
        fold = step % self.n_folds
        query = self.device_membership == fold
        return ~query, query, self.fractions[fold]


def innovation_views(model, data, users, items, width, *, co_rating=False):
    means = model(users, items, width)
    residuals = (model.local(data, users, items, width) if model.neighbors
                 else (torch.zeros_like(means[0]), torch.zeros_like(means[1])))
    evidence = torch.stack((*means, *residuals), -1)
    if co_rating:
        evidence = torch.cat((evidence, model.co_rating(data, users, items)), -1)
    if model.kernel_settings:
        kernel = model.kernel_history(data, users, items)-.5*(means[0]+means[1])[:, None]
        evidence = torch.cat((evidence, kernel), -1)
    if model.factor_rank:
        factor = model.factor_forecast(users, items)-.5*(means[0]+means[1])
        evidence = torch.cat((evidence, factor[:, None]), -1)
    if model.support_interactions:
        support = torch.stack((model.user_support[users], model.item_support[items]), -1)
        evidence = torch.cat((evidence, support), -1)
    return evidence


@torch.no_grad()
def out_of_fold_views(data, config, inverse, *, membership=None, audit=None):
    device = data.train_users.device
    membership = fold_membership(inverse) if membership is None else membership
    folds = int(membership.max())+1
    innovation = bool(config.spectral_innovation_weight or config.context_anchor)
    n_views = (4+4*config.co_rating_innovation+2*config.kernel_history+bool(config.factor_history_rank)
               +2*config.innovation_support_interactions) if innovation else 2
    views = torch.empty((len(membership), n_views), dtype=data.train_ratings_raw.dtype)
    users, items, ratings = (getattr(data, 'train_'+name).detach().cpu()
                             for name in ('users', 'items', 'ratings_raw'))
    width = data.rating_max-data.rating_min
    local = config if innovation else replace(config, spectral_neighbors=False)
    for fold in range(folds):
        if innovation:
            print(f'[Spectral innovation] fitting TRAIN complement {fold+1}/{folds}', flush=True)
        held = membership == fold
        fit = SimpleNamespace(num_users=data.num_users, num_items=data.num_items,
                              rating_min=data.rating_min, rating_max=data.rating_max,
                              train_users=users[~held], train_items=items[~held], train_ratings_raw=ratings[~held])
        model = SpectralResponse(data.num_users, data.num_items, local)
        model.fit(fit)
        if innovation:
            views[held] = innovation_views(model, fit, users[held], items[held], width,
                                           co_rating=config.co_rating_innovation)
        else:
            views[held] = torch.stack(model(users[held], items[held], width), -1)
        if audit is not None:
            from .protocol import digest_tensors
            record = dict(fold=fold, feature_fit_pairs=int((~held).sum()), hold_pairs=int(held.sum()),
                          feature_fit_sha256=digest_tensors(fit.train_users, fit.train_items, fit.train_ratings_raw),
                          held_pairs_sha256=digest_tensors(users[held], items[held]), spectral_rank=model.rank)
            if config.kernel_history and innovation:
                _, user_kernel, item_kernel = model._kernel_history
                record['kernel_directions'] = [dict(direction='user_profile', **user_kernel.summary()),
                                               dict(direction='item_profile', **item_kernel.summary())]
            if config.factor_history_rank:
                record['factor_history'] = model.factor_audit()
            audit.append(record)
    return views.to(device)
