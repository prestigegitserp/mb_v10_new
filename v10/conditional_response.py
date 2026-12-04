"""Small validation-fitted corrections using full TRAIN context at inference."""

import torch


FEATURES = 18
PENALTIES = (.002, .02, .2)
FOLDS = 3


def feature_count(config):
    return FEATURES + 4*config.spectral_response + 4*config.spectral_neighbors


def _inputs(model, history, values, details, users, items):
    if values.ndim == 2:
        margin = model.cfg.mean_interior_epsilon*model.width
        low = model.lo+margin-values.amin(0)
        high = model.hi-margin-values.amax(0)
        point = values.mean(0)
    else:
        low, high = model.lo-values, model.hi-values
        point = values
    position = ((point-model.mid)/model.half).clamp(-1., 1.)
    cu, ci = history.user_counts[users], history.item_counts[items]
    su, si = cu/(cu+50.), ci/(ci+100.)
    uf, it = history.user_features[users], history.item_features[items]
    user_mean, item_mean = uf[:, 1]-.5, it[:, 1]-.5
    difference = details.get('decoder_view_difference', torch.zeros_like(point))
    design = torch.stack((torch.ones_like(point), position, position.square(), position.pow(3),
                          su, si, su*si, user_mean, item_mean, uf[:, 2], it[:, 2],
                          position*su, position*si, position*user_mean, position*item_mean,
                          difference, difference*su, difference*si), -1)
    if model.cfg.spectral_response:
        user, item = model.spectral(users, items, model.width)
        user, item = user-point, item-point
        directional = torch.stack((user, item, user*si, item*su), -1)
        design = torch.cat((design, directional), -1)
    if model.cfg.spectral_neighbors:
        user, item = model.spectral.local(model._data, users, items, model.width)
        local = torch.stack((user, item, user*si, item*su), -1)
        design = torch.cat((design, local), -1)
    return design, point, low, high


def _shift(design, weights, low, high, limit):
    change = (design @ weights).clamp(-limit, limit)
    return torch.minimum(torch.maximum(change, low), high)


def apply(model, history, values, details, users, items):
    design, _, low, high = _inputs(model, history, values, details, users, items)
    shift = _shift(design, model.conditional_weights, low, high, .125*model.width)
    return values+shift


def _ridge(design, truth, penalty):
    eye = torch.eye(design.shape[1], dtype=design.dtype, device=design.device)
    return torch.linalg.solve(design.T @ design + len(design)*penalty*eye, design.T @ truth)


def _folds(pairs):
    unique, inverse = pairs.cpu().unique(return_inverse=True)
    order = torch.randperm(len(unique), generator=torch.Generator().manual_seed(31759))
    membership = torch.empty_like(order)
    membership[order] = torch.arange(len(order)) % FOLDS
    return membership[inverse]


@torch.no_grad()
def fit(model, data):
    """Cross-fit only the correction. The checkpoint is already frozen."""
    if not model.cfg.conditional_response:
        return dict(status='DISABLED')
    model.conditional_weights.zero_()
    model.conditional_fitted.fill_(False)
    y = data.val_ratings_raw.double().cpu()
    width = feature_count(model.cfg)
    if len(y) < 8*width:
        return dict(status='SMALL_VALIDATION', validation_pairs=len(y))
    fold = _folds(data.val_users*model.ni + data.val_items)
    sizes = torch.bincount(fold, minlength=FOLDS)
    if int(sizes.min()) < width:
        return dict(status='SMALL_VALIDATION_FOLD', validation_pairs=len(y), fold_sizes=sizes.tolist())
    if model.cfg.spectral_response and (not model.cfg.joint_spectral_weight or not bool(model.spectral.fitted)):
        model.spectral.fit(data)
    model.eval()
    history, state = model.eval_state()
    rows = []
    for offset in range(0, len(y), model.cfg.batch_size):
        sl = slice(offset, offset+model.cfg.batch_size)
        u, i = data.val_users[sl], data.val_items[sl]
        values, details = model.response_values(history, state, u, i)
        rows.append(tuple(t.double().cpu() for t in _inputs(model, history, values, details, u, i)))
    x, point, low, high = (torch.cat(parts) for parts in zip(*rows, strict=True))
    error = y-point
    if not all(torch.isfinite(t).all() for t in (x, error, low, high)):
        raise FloatingPointError('Nonfinite conditional response data')
    raw = float(error.square().mean())
    scores = {}
    for penalty in ((.0002, *PENALTIES) if model.cfg.spectral_neighbors else PENALTIES):
        adjusted = torch.zeros_like(point)
        for fold_id in range(FOLDS):
            test = fold == fold_id
            weights = _ridge(x[~test], error[~test], penalty)
            adjusted[test] = _shift(x[test], weights, low[test], high[test], .125*model.width)
        scores[penalty] = float((error-adjusted).square().mean())
    chosen = min(scores, key=lambda p: (scores[p], -p))
    used = scores[chosen] < raw-1e-7
    if used:
        model.conditional_weights.copy_(_ridge(x, error, chosen))
        model.conditional_fitted.fill_(True)
    return dict(status='VALIDATION_SELECTED' if used else 'IDENTITY', validation_pairs=len(y),
                raw_val_RMSE=raw**.5, crossfit_val_RMSE=(scores[chosen] if used else raw)**.5,
                penalty=chosen if used else None, candidate_crossfit_RMSE={str(p):v**.5 for p,v in scores.items()},
                fold_sizes=sizes.tolist(), spectral_rank=model.spectral.rank if model.cfg.spectral_response else None,
                spectral_neighbors=model.cfg.spectral_neighbors,
                test_used=False)
