"""Small validation-fitted corrections using full TRAIN context at inference."""

import torch


FEATURES = 18
PENALTIES = (.002, .02, .2)
FOLDS = 3
HOLD_MIN_MSE_GAIN = 1.e-7


def feature_names(config):
    names = ['intercept', 'position', 'position_squared', 'position_cubed', 'user_support',
             'item_support', 'joint_support', 'user_mean', 'item_mean', 'user_spread', 'item_spread',
             'position_by_user_support', 'position_by_item_support', 'position_by_user_mean',
             'position_by_item_mean', 'decoder_difference', 'difference_by_user_support',
             'difference_by_item_support']
    if config.spectral_response:
        names += ['user_spectral_delta', 'item_spectral_delta', 'user_spectral_by_item_support',
                  'item_spectral_by_user_support']
    if config.spectral_neighbors:
        names += ['user_local', 'item_local', 'user_local_by_item_support', 'item_local_by_user_support']
    return names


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
    evidence = details.get('spectral_innovation_evidence')
    if model.cfg.spectral_response:
        user, item = (model.spectral(users, items, model.width) if evidence is None
                      else evidence[:, :2].unbind(-1))
        user, item = user-point, item-point
        directional = torch.stack((user, item, user*si, item*su), -1)
        design = torch.cat((design, directional), -1)
    if model.cfg.spectral_neighbors:
        user, item = (model.spectral.local(model._data, users, items, model.width) if evidence is None
                      else evidence[:, 2:].unbind(-1))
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


def _score_penalties(x, error, low, high, fold, limit, penalties, trace=None):
    scores = {}
    for penalty in penalties:
        adjusted = torch.zeros_like(error)
        for fold_id in range(FOLDS):
            test = fold == fold_id
            weights = _ridge(x[~test], error[~test], penalty)
            adjusted[test] = _shift(x[test], weights, low[test], high[test], limit)
            if trace is not None:
                trace.append(dict(penalty=penalty, fold=fold_id, fit_pairs=int((~test).sum()),
                                  hold_pairs=int(test.sum()), raw_RMSE=float(error[test].square().mean().sqrt()),
                                  adjusted_RMSE=float((error[test]-adjusted[test]).square().mean().sqrt())))
        scores[penalty] = float((error-adjusted).square().mean())
    return scores


def fit_design(x, point, low, high, truth, pairs, width, *, local=False, nested=False, hold=None):
    """Fit an optional bounded shift on VALIDATION only. Return weights and diagnostics."""
    y = truth.double().cpu()
    x, point, low, high = (value.double().cpu() for value in (x, point, low, high))
    sample = dict(validation_pairs=len(y), design_columns=x.shape[1], min_validation_pairs=8*x.shape[1])
    if len(y) < sample['min_validation_pairs']:
        return None, dict(status='SMALL_VALIDATION', **sample, test_used=False)
    fold = _folds(pairs)
    sizes = torch.bincount(fold, minlength=FOLDS)
    if int(sizes.min()) < x.shape[1]:
        return None, dict(status='SMALL_VALIDATION_FOLD', **sample, fold_sizes=sizes.tolist(), test_used=False)
    error = y-point
    if not all(torch.isfinite(t).all() for t in (x, error, low, high)):
        raise FloatingPointError('Nonfinite conditional response data')
    limit = .125*width
    penalties = (.0002, *PENALTIES) if local else PENALTIES
    raw = float(error.square().mean())
    fold_trace, nested_trace = [], []
    scores = _score_penalties(x, error, low, high, fold, limit, penalties, fold_trace)
    chosen = min(scores, key=lambda p: (scores[p], -p))
    audited_score = scores[chosen]
    if nested:
        # Evaluate the whole choose-or-skip policy. A held fold contributes
        # neither to that fold's ridge coefficients nor to penalty selection.
        adjusted = torch.zeros_like(error)
        for fold_id in range(FOLDS):
            held = fold == fold_id
            fit = ~held
            inner_fold = _folds(pairs.cpu()[fit])
            if int(torch.bincount(inner_fold, minlength=FOLDS).min()) < x.shape[1]:
                nested_trace.append(dict(fold=fold_id, status='SMALL_INNER_FOLD', hold_pairs=int(held.sum())))
                continue
            inner_scores = _score_penalties(x[fit], error[fit], low[fit], high[fit], inner_fold, limit, penalties)
            best = min(inner_scores, key=lambda p: (inner_scores[p], -p))
            use = inner_scores[best] < float(error[fit].square().mean())-HOLD_MIN_MSE_GAIN
            if use:
                weights = _ridge(x[fit], error[fit], best)
                adjusted[held] = _shift(x[held], weights, low[held], high[held], limit)
            nested_trace.append(dict(fold=fold_id, penalty=best, applied=use, fit_pairs=int(fit.sum()),
                                     hold_pairs=int(held.sum()), raw_RMSE=float(error[held].square().mean().sqrt()),
                                     adjusted_RMSE=float((error[held]-adjusted[held]).square().mean().sqrt()),
                                     inner_candidate_RMSE={str(p): v**.5 for p,v in inner_scores.items()}))
        audited_score = float((error-adjusted).square().mean())
    used = max(audited_score, scores[chosen]) < raw-HOLD_MIN_MSE_GAIN
    weights = _ridge(x, error, chosen) if used else None
    attempted = weights.tolist() if weights is not None else None
    held_report = {}
    if hold is not None:
        hx, hp, hlo, hhi, hy = (value.double().cpu() for value in hold)
        he = hy-hp
        ha = he if weights is None else he-_shift(hx, weights, hlo, hhi, limit)
        held_report = dict(response_hold_pairs=len(he), hold_raw_RMSE=float(he.square().mean().sqrt()),
                           hold_candidate_RMSE=float(ha.square().mean().sqrt()),
                           hold_raw_MAE=float(he.abs().mean()), hold_candidate_MAE=float(ha.abs().mean()),
                           hold_min_mse_gain=HOLD_MIN_MSE_GAIN)
        if weights is not None and float(he.square().mean()-ha.square().mean()) <= HOLD_MIN_MSE_GAIN:
            weights = None
    status = ('HOLD_ACCEPTED' if hold is not None else 'VALIDATION_SELECTED') if weights is not None else (
        'HOLD_IDENTITY' if used and hold is not None else 'IDENTITY')
    return weights, dict(status=status, **sample,
                         raw_val_RMSE=raw**.5, crossfit_val_RMSE=(audited_score if used else raw)**.5,
                         penalty=chosen if weights is not None else None, candidate_penalty=chosen if used else None,
                         coefficients=attempted, candidate_crossfit_RMSE={str(p):v**.5 for p,v in scores.items()},
                         fold_sizes=sizes.tolist(), nested_penalty_selection=bool(nested),
                         nested_policy_RMSE=audited_score**.5 if nested else None, penalty_fold_metrics=fold_trace,
                         nested_fold_metrics=nested_trace, test_used=False, **held_report)


@torch.no_grad()
def fit(model, data):
    """Cross-fit only the correction. The checkpoint is already frozen."""
    if not model.cfg.conditional_response:
        return dict(status='DISABLED')
    model.conditional_weights.zero_()
    model.conditional_fitted.fill_(False)
    y = data.val_ratings_raw
    width = feature_count(model.cfg)
    if len(y) < 8*width:
        return dict(status='SMALL_VALIDATION', validation_pairs=len(y), test_used=False)
    joint = model.cfg.joint_spectral_weight or model.cfg.spectral_innovation_weight or model.cfg.context_anchor
    if model.cfg.spectral_response and (not joint or not bool(model.spectral.fitted)):
        model.spectral.fit(data)
    model.eval()
    history, state = model.eval_state()
    rows = []
    for offset in range(0, len(y), model.cfg.batch_size):
        sl = slice(offset, offset+model.cfg.batch_size)
        u, i = data.val_users[sl], data.val_items[sl]
        values, details = model.response_values(history, state, u, i)
        rows.append(tuple(t.double().cpu() for t in _inputs(model, history, values, details, u, i)))
    inputs = tuple(torch.cat(parts) for parts in zip(*rows, strict=True))
    weights, report = fit_design(*inputs, y, data.val_users*model.ni + data.val_items, model.width,
                                 local=model.cfg.spectral_neighbors, nested=model.cfg.nested_response_validation)
    if weights is not None:
        model.conditional_weights.copy_(weights)
        model.conditional_fitted.fill_(True)
    return dict(report, spectral_rank=model.spectral.rank if model.cfg.spectral_response else None,
                spectral_neighbors=model.cfg.spectral_neighbors, feature_names=feature_names(model.cfg))
