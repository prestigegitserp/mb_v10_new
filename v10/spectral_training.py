"""Pair-grouped spectral inputs for training the masked point predictor."""

from dataclasses import replace
from types import SimpleNamespace

import torch

from .spectral_response import SpectralResponse


@torch.no_grad()
def out_of_fold_views(data, config, inverse):
    device = data.train_users.device
    groups = int(inverse.max())+1
    folds = min(5, groups)
    if folds < 2:
        raise ValueError('Spectral training needs at least two distinct TRAIN pairs')
    keys = torch.randperm(groups, generator=torch.Generator().manual_seed(50821)) % folds
    membership = keys[inverse.cpu()]
    views = torch.empty((len(membership), 2), dtype=data.train_ratings_raw.dtype)
    users, items, ratings = (getattr(data, 'train_'+name).detach().cpu()
                             for name in ('users', 'items', 'ratings_raw'))
    width = data.rating_max-data.rating_min
    local = replace(config, spectral_neighbors=False)
    for fold in range(folds):
        held = membership == fold
        fit = SimpleNamespace(num_users=data.num_users, num_items=data.num_items,
                              rating_min=data.rating_min, rating_max=data.rating_max,
                              train_users=users[~held], train_items=items[~held], train_ratings_raw=ratings[~held])
        model = SpectralResponse(data.num_users, data.num_items, local)
        model.fit(fit)
        views[held] = torch.stack(model(users[held], items[held], width), -1)
    return views.to(device)
