from __future__ import annotations
import copy
import hashlib
import math
import time
import json
from pathlib import Path
from .telemetry import TrainingTrace
from dataclasses import replace
from types import SimpleNamespace
import torch
from torch import nn
from .history import masked_targets, MaskSampler
from .models import instantiate, CompleteBHE

def _clip_gradients(parameters, max_norm):
    """Keep the same clipping math; classify numerical failure for CPU replay."""
    try:
        return nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)
    except RuntimeError as exc:
        if 'non-finite' in str(exc).lower() or 'nonfinite' in str(exc).lower():
            raise FloatingPointError('Nonfinite gradient norm; optimizer update was not applied') from exc
        raise

def optimizer_groups(model, total_steps):
    cfg = model.cfg
    if cfg.encoder_decay_reference_epochs:
        total_steps = cfg.encoder_decay_reference_epochs * cfg.steps_per_epoch
    total_steps = min(total_steps, cfg.encoder_decay_horizon_epochs * cfg.steps_per_epoch)
    decay = -math.expm1(math.log1p(-cfg.encoder_decay_budget) / max(total_steps, 1)) / cfg.lr
    groups = {'encoder': [], 'direction': [], 'bias': [], 'other': [], 'shape': []}
    for name, p in model.named_parameters():
        if not p.requires_grad or name == 'delta' or name.startswith('router.'):
            continue
        if name.startswith('shape_heads.'):
            groups['shape'].append(p)
        elif 'direction' in name:
            groups['direction'].append(p)
        elif 'bias' in name:
            groups['bias'].append(p)
        elif 'encoder' in name and p.ndim > 1:
            groups['encoder'].append(p)
        else:
            groups['other'].append(p)
    out = []
    rates = {'direction': cfg.direction_lr, 'bias': cfg.bias_lr, 'shape': cfg.shape_lr}
    for name, params in groups.items():
        if params:
            out.append(dict(params=params, lr=rates.get(name, cfg.lr), weight_decay=decay if name == 'encoder' else 0.0, name=name))
    return (out, decay)

def _warm_bias(model):
    blocks = [member.bias for member in model.members]
    data = model._data
    u, i, y = (data.train_users, data.train_items, data.train_ratings_raw)
    un = torch.bincount(u, minlength=model.nu).float()
    vn = torch.bincount(i, minlength=model.ni).float()
    params = [p for block in blocks for p in block.parameters() if p.requires_grad]
    if model.cfg.warmup_steps and params:
        opt = torch.optim.Adam(params, lr=0.02)
        for _ in range(model.cfg.warmup_steps):
            opt.zero_grad(set_to_none=True)
            loss = sum((((block(u, i, un, vn) - y) / model.width).square().mean() for block in blocks)) / len(blocks)
            loss.backward()
            opt.step()
    model.clear_cache()

def train_mean(pub, model, data):
    with TrainingTrace(model) as trace:
        return _train_mean(pub, model, data, trace)

def _train_mean(pub, model, data, trace):
    cfg = model.cfg
    start = time.perf_counter()
    from .recovery import EpochRecovery
    recovery = EpochRecovery(model)
    if recovery.payload is None:
        _warm_bias(model)
    groups, decay = optimizer_groups(model, cfg.max_epochs * cfg.steps_per_epoch)
    opt = torch.optim.AdamW(groups)
    active = [p for group in groups for p in group['params']]
    mc = pub.MetricConfig(compute_testset_ndcg=False, compute_binary_ranking=False, save_test_predictions=False, compute_pearson_spearman=False)
    rng = torch.Generator().manual_seed(model.model_seed + 48611)
    sampler = MaskSampler(data, cfg.mask_fraction, rng, cfg.mask_fraction_jitter)
    spectral_prior = None
    aligned_sampler = None
    oof_folds = 0
    feature_folds = []
    train_anchor = model.context_ridge if cfg.context_anchor else model.innovation if cfg.innovation_anchor_ridge else None
    if cfg.joint_spectral_weight or cfg.spectral_innovation_weight or cfg.context_anchor:
        from .spectral_training import FoldAlignedSampler, out_of_fold_views
        if cfg.spectral_innovation_weight or cfg.context_anchor:
            aligned_sampler = FoldAlignedSampler(sampler.inverse, cfg.spectral_innovation_folds)
        membership = aligned_sampler.membership if aligned_sampler is not None else None
        oof_folds = aligned_sampler.n_folds if aligned_sampler is not None else min(5, sampler.size)
        spectral_prior = out_of_fold_views(data, cfg, sampler.inverse, membership=membership, audit=feature_folds)
        if recovery.payload is None:
            model.spectral.fit(data)
            if train_anchor is not None:
                train_anchor.fit_anchor(spectral_prior, data.train_ratings_raw, width=model.width, midpoint=model.mid)
    fixed_epochs = getattr(model, '_study_fixed_epochs', False)
    calibrated_selection = cfg.checkpoint_response_fit and (not fixed_epochs) and (not getattr(model, '_study_base_mean_selection', False))
    loo_history = None
    best, best_epoch, best_state, wait = (float('inf'), 0, None, 0)
    history = []
    target_count = 0
    full_target_count = 0
    loo_target_count = 0
    probability_target_count = 0
    step_count = 0
    radius_updates = 0
    recovered = recovery.restore(opt, rng)
    epoch = 0
    if recovered:
        epoch = int(recovered['epoch'])
        best = recovered['best']
        best_epoch = recovered['best_epoch']
        best_state = recovered['best_state']
        wait = recovered['wait']
        history = recovered['history']
        target_count = recovered['target_count']
        step_count = recovered['step_count']
        radius_updates = recovered['radius_updates']
        full_target_count = recovered['full_target_count']
        loo_target_count = recovered.get('loo_target_count', 0)
        probability_target_count = recovered.get('probability_target_count', 0)
        model._step = step_count
    start_epoch = epoch + 1 if fixed_epochs or wait < cfg.val_patience else cfg.max_epochs + 1
    for epoch in range(start_epoch, cfg.max_epochs + 1):
        records = []
        for _ in range(cfg.steps_per_epoch):
            model.train()
            if aligned_sampler is None:
                include, query = sampler.sample()
                masked_fraction = sampler.last_fraction
            else:
                include, query, masked_fraction = aligned_sampler.sample(step_count)
            h = model.history(include)
            state = model.prepare(h)
            u, i, y = (data.train_users[query], data.train_items[query], data.train_ratings_raw[query])
            model.zero_grad(set_to_none=True)
            if spectral_prior is None:
                lp, la, parts = model.loss_for_targets(h, state, u, i, y)
            else:
                lp, la, parts = model.loss_for_targets(h, state, u, i, y, spectral_prior=spectral_prior[query])
            probability_target_count += parts.get('probability_query_pairs', 0)
            parts['L_masked_prediction'] = float(lp.detach())
            lp = cfg.prediction_weight * (1 - cfg.full_history_weight - cfg.loo_reconstruction_weight) * lp
            loss, aux_scale, conflict = _backward(model, lp, la)
            if cfg.gradient_diagnostics:
                parts.update(model._study_gradient_diagnostics)
            reconstruction_loss = 0.0
            if loo_history is not None:
                loo_generator.manual_seed(model.model_seed + 70897 + step_count)
                loo_loss, count = loo_history.loss(model, query, loo_generator)
                if not torch.isfinite(loo_loss):
                    raise FloatingPointError('Nonfinite leave-one-out reconstruction objective')
                weighted = cfg.prediction_weight * cfg.loo_reconstruction_weight * loo_loss
                weighted.backward()
                parts['L_leave_one_out_reconstruction'] = float(loo_loss.detach())
                reconstruction_loss += float(weighted.detach())
                loo_target_count += count
            if cfg.full_history_weight or loo_history is not None:
                parts['L_pred'] = float(lp.detach()) + reconstruction_loss
                loss += reconstruction_loss
            grad_norm = float(_clip_gradients(active, cfg.grad_clip or float('inf')))
            opt.step()
            model.clear_cache()
            step_count += 1
            model._step = step_count
            target_count += len(y)
            records.append(dict(loss=loss, auxiliary_gradient_scale=aux_scale, gradient_conflict=conflict, **parts))
            trace.append(epoch=epoch, optimizer_step=step_count, prediction_targets_seen=target_count, context_pairs=len(h.y), query_pairs=len(y), mask_probability=masked_fraction, full_observed_targets_seen=full_target_count, full_history_weight=cfg.full_history_weight, leave_one_out_targets_seen=loo_target_count, probability_targets_seen=probability_target_count, spectral_oof_folds=oof_folds, gradient_norm_before_clip=grad_norm, **records[-1])
        if epoch == 1 or epoch % cfg.eval_every == 0 or epoch == cfg.max_epochs:
            model.eval()
            model._study_eval_epoch = epoch
            model._study_mean_selection = True
            calibration = {}
            try:
                if calibrated_selection:
                    from .response import fit_response
                    calibration = fit_response(model, data)
                metrics = pub.evaluate_publication_model(model, data, 'val', metric_cfg=mc)
            finally:
                model._study_mean_selection = False
                if calibrated_selection:
                    model.response_fitted.fill_(False)
                    model.response_scale.fill_(1.0)
                    model.geometry_scale.fill_(1.0)
                    model.clear_cache()
            value = float(metrics['RMSE'])
            if not math.isfinite(value):
                raise FloatingPointError('Nonfinite study validation RMSE')
            record = {'epoch': epoch, 'optimizer_steps': step_count, 'prediction_targets_seen': target_count, 'val_RMSE': value, 'radius_block_updates': radius_updates, 'elapsed_seconds': time.perf_counter() - start}
            if calibration:
                record.update(uncalibrated_val_RMSE=calibration['raw_val_RMSE'], val_geometry_scale=calibration['selected_geometry_scale'], val_response_scale=calibration['selected_scale'])
            logged = getattr(model, '_study_last_train_rmse', None)
            if logged is not None and logged[0] == epoch:
                record['train_RMSE'] = logged[1]
            for key in records[0]:
                record[key] = sum((r[key] for r in records)) / len(records)
            history.append(record)
            if value < best - 1e-08 or (fixed_epochs and epoch == cfg.max_epochs):
                best, best_epoch, wait = (value, epoch, 0)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                pass
        early_stop = not fixed_epochs and wait >= cfg.val_patience
        recovery.save(model, opt, rng, dict(epoch=epoch, best=best, best_epoch=best_epoch, best_state=best_state, wait=wait, history=history, target_count=target_count, step_count=step_count, radius_updates=radius_updates, full_target_count=full_target_count, loo_target_count=loo_target_count, probability_target_count=probability_target_count), force=early_stop or epoch == cfg.max_epochs)
        if early_stop:
            break
    if best_state is None:
        raise RuntimeError('No valid study checkpoint')
    model.load_state_dict(best_state)
    model.eval()
    objective = 'masked query MSE'
    if cfg.innovation_proposal_weight:
        objective += ' with auxiliary neural proposal MSE'
    if train_anchor is not None:
        objective += ' around a ridge anchor fitted on pair-held-out TRAIN features'
    if cfg.joint_probability_weight and cfg.prediction_weight:
        objective += ' and probabilistic score'
    if loo_history is not None:
        objective += ' plus exact leave-one-out decoder reconstruction'
    elif cfg.full_history_weight:
        objective += ' plus labelled full-TRAIN reconstruction'
    ridge_audit = {}
    if train_anchor is not None:
        ridge_audit = train_anchor.anchor_diagnostics(spectral_prior, data.train_ratings_raw, width=model.width, midpoint=model.mid, membership=aligned_sampler.membership)
    return dict(best_epoch=best_epoch, best_val_RMSE=best, history=history, checkpoint_selection='fixed_epoch' if fixed_epochs else 'calibrated_validation_rmse' if calibrated_selection else 'raw_validation_rmse', last_epoch=epoch, stopping_reason='validation_patience' if epoch < cfg.max_epochs else 'epoch_budget', best_checkpoint_at_budget=best_epoch == cfg.max_epochs, mean_optimizer_steps=step_count, prediction_targets_seen=target_count, full_observed_targets_seen=full_target_count, leave_one_out_targets_seen=loo_target_count, probability_targets_seen=probability_target_count, spectral_oof_folds=oof_folds, spectral_mask_aligned=aligned_sampler is not None, objective=objective, bias_warmup_steps=cfg.warmup_steps, radius_block_updates=radius_updates, radius_block_targets_seen=radius_updates * len(data.train_users), encoder_weight_decay=decay, realized_encoder_direct_shrinkage=1 - (1 - cfg.lr * decay) ** step_count, study_train_fits=dict(role='TRAIN', anchor=ridge_audit, fold_features=feature_folds, factor_full_fit=model.spectral.factor_audit() if cfg.factor_history_rank else []), elapsed_sec=time.perf_counter() - start)
def _backward(model,prediction,auxiliary):
    loss=prediction+auxiliary
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite point objective')
    loss.backward();return float(loss.detach()),1.,0.
def train_point(pub, model, data, config, experiment):
    devices=[data.train_users.device.index or 0] if data.train_users.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(model.model_seed+88169)
        if devices:
            with torch.cuda.device(devices[0]):torch.cuda.manual_seed(model.model_seed+88169)
        return train_mean(pub,model,data)
