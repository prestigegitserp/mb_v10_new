"""Joint geometry/response validation calibration; no TEST improvement claim.

The old response grid and the unmodified predictor are included. On the convex
interval 0<=a<=1 the exact least-squares optimum is also evaluated. Extrapolation
uses the original discrete grid and is disabled for probabilistic Method7.
"""
import math
import numpy as np
import torch

SCALES = (0., .25, .5, .75, 1., 1.25, 1.5, 2.)
GEOMETRY_SCALES = (0., .25, .5, .75, 1.)
BASE_BUFFERS = {'conditional_fitted': False, 'response_fitted': False,
                'response_scale': 1., 'geometry_scale': 1.}


def baseline(model, history, users, items):
    if getattr(model,'inner',None) is not None:
        return model.inner.base(history,users,items)
    from .readout import point_baseline
    return point_baseline(model,history,users,items)


def transform(prediction, base, scale, lo, hi):
    return (base+scale*(prediction-base)).clamp(lo,hi)


@torch.no_grad()
def base_forecast(pub, model, data, split, chunk_size, *, force=False):
    """Score the frozen mean with validation-fitted mean adjustments disabled."""
    changes = [(buffer, buffer.clone(), base) for name, base in BASE_BUFFERS.items()
               if (buffer := getattr(model, name, None)) is not None and buffer.item() != base]
    if not changes and not force:
        return None
    training = model.training
    model.eval()
    try:
        for buffer, _, base in changes:
            buffer.fill_(base)
        u, i, truth = pub._split_tensors(data, split)
        point = pub._predict_raw_chunked(model, data, u, i, chunk_size).cpu().numpy().astype(np.float64)
        error = point-truth.cpu().numpy().astype(np.float64)
        return point, float(np.sqrt(np.square(error).mean())), float(np.abs(error).mean())
    finally:
        for buffer, before, _ in changes:
            buffer.copy_(before)
        model.train(training)


@torch.no_grad()
def hold_check(model, data, hold):
    from .conditional_response import HOLD_MIN_MSE_GAIN
    if not any(bool(getattr(model, name, False)) for name in ('conditional_fitted', 'response_fitted')):
        return dict(status='IDENTITY', hold_pairs=len(hold.val_users), test_used=False)
    model.eval()

    def loss():
        preds = [model.predict_raw_pairs(data, u, i) for u, i in zip(
            hold.val_users.split(model.cfg.batch_size), hold.val_items.split(model.cfg.batch_size), strict=True)]
        error = torch.cat(preds).double()-hold.val_ratings_raw.double()
        return float(error.square().mean()), float(error.abs().mean())

    candidate, candidate_mae = loss()
    controls = [(buffer, buffer.clone(), base) for name, base in BASE_BUFFERS.items()
                if (buffer := getattr(model, name, None)) is not None]
    for buffer, _, base in controls:
        buffer.fill_(base)
    model.clear_cache()
    raw, raw_mae = loss()
    accepted = raw-candidate > HOLD_MIN_MSE_GAIN
    if accepted:
        for buffer, value, _ in controls:
            buffer.copy_(value)
        model.clear_cache()
    return dict(status='HOLD_ACCEPTED' if accepted else 'HOLD_IDENTITY', hold_pairs=len(hold.val_users),
                hold_raw_RMSE=math.sqrt(raw), hold_candidate_RMSE=math.sqrt(candidate),
                hold_raw_MAE=raw_mae, hold_candidate_MAE=candidate_mae, test_used=False)


@torch.no_grad()
def fit_response(model,data):
    if not model.cfg.response_shrinkage:
        return dict(status='DISABLED',selected_scale=1.,selected_geometry_scale=1.,test_used=False)
    from .models import Method7
    convex_only=isinstance(model,Method7)
    geometry_active=(not hasattr(model,'inner') and model.cfg.readout_mode!='decoder'
                     and model.cfg.calibrate_geometry)
    scales=tuple(a for a in SCALES if not convex_only or a<=1.)
    geometry=GEOMETRY_SCALES if geometry_active else (1.,)
    model.eval()
    model.response_fitted.fill_(False)
    model.response_scale.fill_(1.)
    model.geometry_scale.fill_(1.)
    model.clear_cache()
    h,state=model.eval_state()
    u,i,target=data.val_users,data.val_items,data.val_ratings_raw
    if not len(u):raise ValueError('Empty response-selection population')
    batches = [(u[s:s+model.cfg.batch_size], i[s:s+model.cfg.batch_size])
               for s in range(0, len(u), model.cfg.batch_size)]
    if convex_only and model.cfg.spectral_innovation_weight:
        from .spectral_training import innovation_views
        inputs = [dict(spectral_prior=innovation_views(model.spectral, data, bu, bi, model.width,
                                                       co_rating=model.cfg.co_rating_innovation)) for bu, bi in batches]
    else:
        inputs = [{} for _ in batches]
    b = torch.cat([baseline(model, h, bu, bi).double().cpu() for bu, bi in batches])
    y = target.double().cpu()
    if not torch.isfinite(b).all() or not torch.isfinite(y).all():
        raise FloatingPointError('Nonfinite response-selection population')
    candidates=[]
    raw_mse=None
    for q in geometry:
        model.geometry_scale.fill_(q)
        predict = model.response_values if model.cfg.context_anchor else model.predict
        raw = torch.cat([predict(h, state, bu, bi, **extra)[0].double().cpu()
                         for (bu, bi), extra in zip(batches, inputs, strict=True)])
        if not torch.isfinite(raw).all():
            raise FloatingPointError('Nonfinite response-selection population')
        if q==1.:raw_mse=float((raw-y).square().mean())
        values=list(scales)
        if model.cfg.continuous_response:
            d=raw-b
            denominator=float(d.square().sum())
            if denominator>1e-20:
                values.append(min(1.,max(0.,float((d*(y-b)).sum())/denominator)))
        for a in sorted(set(values)):
            mse=float((transform(raw,b,a,model.lo,model.hi)-y).square().mean())
            candidates.append(dict(response_scale=a,geometry_scale=q,val_RMSE=math.sqrt(mse)))
    chosen=min(candidates,key=lambda r:(r['val_RMSE'],abs(r['response_scale']-1.),abs(r['geometry_scale']-1.)))
    model.response_scale.fill_(chosen['response_scale'])
    model.geometry_scale.fill_(chosen['geometry_scale'])
    model.response_fitted.fill_(True)
    model.clear_cache()
    return dict(status='VALIDATION_SELECTED',selected_scale=chosen['response_scale'],
        selected_geometry_scale=chosen['geometry_scale'],raw_val_RMSE=math.sqrt(raw_mse),
        corrected_val_RMSE=chosen['val_RMSE'],selection_pairs=len(u),
        degenerates_to_bias_only=chosen['response_scale']==0.,geometry_attenuated=chosen['geometry_scale']<1.,
        convex_response_only=convex_only,continuous_convex_candidate=model.cfg.continuous_response,
        criterion='joint geometry/response validation SSE',grid=list(scales),candidates=candidates,
        test_used=False,test_improvement_guaranteed=False)
