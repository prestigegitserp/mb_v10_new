"""Masked mean training, honest OOF routing and disjoint probability fitting.

No function in this module reads test tensors. Model selection uses val_* only;
probability fitting uses separately registered calibration/holdout tensors.
"""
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
from . import __version__

from .history import masked_targets, MaskSampler
from .models import instantiate, Method1, Method2, Method3, Method4, Method6, Method7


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
    decay = -math.expm1(math.log1p(-cfg.encoder_decay_budget)/max(total_steps, 1))/cfg.lr
    groups = {"encoder": [], "direction": [], "bias": [], "other": [], "shape": []}
    for name, p in model.named_parameters():
        if not p.requires_grad or name == "delta" or name.startswith("router."):
            continue
        if name.startswith('shape_heads.'):
            groups['shape'].append(p)
        elif "direction" in name:
            groups["direction"].append(p)
        elif "bias" in name:
            groups["bias"].append(p)
        elif "encoder" in name and p.ndim > 1:
            groups["encoder"].append(p)
        else:
            groups["other"].append(p)
    out = []
    rates = {'direction': cfg.direction_lr, 'bias': cfg.bias_lr, 'shape': cfg.shape_lr}
    for name, params in groups.items():
        if params:
            out.append(dict(params=params, lr=rates.get(name, cfg.lr),
                            weight_decay=decay if name == "encoder" else 0., name=name))
    return out, decay


def adaptive_weights(model, cfg, lp, la, epoch, parts):
    """Re-weight L_pred and the auxiliary/AE term; fixed priors stay unweighted.

    la = priors + aux, where aux = beta*L_aux (+ Method2 consistency). Returns the
    re-weighted (prediction, auxiliary) pair and logs the effective weights.
    """
    prior = getattr(model, "_last_prior_tensor", None)
    if prior is None:
        return lp, la
    aux = la - prior
    if not aux.requires_grad:
        return lp, la
    if cfg.loss_weighting == "uncertainty":
        s = model.loss_log_variance
        wp, wa = torch.exp(-s[0]), torch.exp(-s[1])
        new_lp = .5*wp*lp + .5*s[0]
        new_la = prior + .5*wa*aux + .5*s[1]
        parts.update(weight_pred=float(.5*wp.detach()), weight_aux=float(.5*wa.detach()))
        return new_lp, new_la
    if cfg.loss_weighting == "gradnorm":
        shared = _shared_encoder_parameters(model)
        w = 1.
        if shared:
            gp = torch.autograd.grad(lp, shared, retain_graph=True, allow_unused=True)
            ga = torch.autograd.grad(aux, shared, retain_graph=True, allow_unused=True)
            pn = math.sqrt(sum(float(g.square().sum()) for g in gp if g is not None))
            an = math.sqrt(sum(float(g.square().sum()) for g in ga if g is not None))
            if an > 0 and pn > 0:
                w = cfg.gradnorm_ratio*pn/an
        previous = getattr(model, "_v10_gradnorm_weight", None)
        w = w if previous is None else .9*previous + .1*w   # EMA for stability
        w = float(min(max(w, 1e-3), 1e3))
        model._v10_gradnorm_weight = w
        parts.update(weight_pred=1., weight_aux=w)
        return lp, prior + w*aux
    if cfg.loss_weighting == "dwa":
        state = getattr(model, "_v10_dwa", None)
        if state is None or state["epoch"] != epoch:
            if state is not None:   # close the previous epoch
                state["history"].append((state["sp"]/max(state["n"], 1), state["sa"]/max(state["n"], 1)))
            history = state["history"] if state is not None else []
            if len(history) >= 2:
                rp = history[-1][0]/max(history[-2][0], 1e-12)
                ra = history[-1][1]/max(history[-2][1], 1e-12)
                ep, ea = math.exp(rp/cfg.dwa_temperature), math.exp(ra/cfg.dwa_temperature)
                weights = (2*ep/(ep+ea), 2*ea/(ep+ea))
            else:
                weights = (1., 1.)
            state = dict(epoch=epoch, history=history, sp=0., sa=0., n=0, weights=weights)
            model._v10_dwa = state
        state["sp"] += float(lp.detach()); state["sa"] += float(aux.detach()); state["n"] += 1
        wp, wa = state["weights"]
        parts.update(weight_pred=wp, weight_aux=wa)
        return wp*lp, prior + wa*aux
    raise ValueError(cfg.loss_weighting)


def _warm_bias(model):
    blocks = [member.bias for member in model.members] if isinstance(model, Method7) else [model.bias]
    data = model._data
    u, i, y = data.train_users, data.train_items, data.train_ratings_raw
    un = torch.bincount(u, minlength=model.nu).float()
    vn = torch.bincount(i, minlength=model.ni).float()
    params = [p for block in blocks for p in block.parameters() if p.requires_grad]
    if model.cfg.warmup_steps and params:
        opt = torch.optim.Adam(params, lr=0.02)
        for _ in range(model.cfg.warmup_steps):
            opt.zero_grad(set_to_none=True)
            loss = sum(((block(u, i, un, vn)-y)/model.width).square().mean() for block in blocks)/len(blocks)
            loss.backward()
            opt.step()
    # The partial-moment population identity assumes a fixed baseline. It stays
    # fixed after warmup in M4; its labels are never reintroduced as input features.
    if isinstance(model, Method4):
        model.bias.requires_grad_(False)
    model.clear_cache()


def _shared_encoder_parameters(model):
    return [p for name, p in model.named_parameters()
            if p.requires_grad and (name.startswith("user_encoder.") or name.startswith("item_encoder.")
                                    or name in ('history_mix_user','history_mix_item'))]


def _backward(model, prediction, auxiliary):
    cfg = model.cfg
    monitored=cfg.gradient_diagnostics and model._step % cfg.gradient_diagnostics_every==0
    shared = _shared_encoder_parameters(model) if isinstance(model, Method1) or monitored else []
    surgery = isinstance(model,Method1) and cfg.gradient_surgery and bool(shared) and auxiliary.requires_grad
    gp = gr = None
    scale = 1.0
    conflict = False
    if (surgery or monitored) and shared and auxiliary.requires_grad:
        gp = torch.autograd.grad(prediction, shared, retain_graph=True, allow_unused=True)
        gr = torch.autograd.grad(auxiliary, shared, retain_graph=True, allow_unused=True)
        pnorm = sum(g.square().sum() for g in gp if g is not None)
        rnorm = sum(g.square().sum() for g in gr if g is not None)
        if float(rnorm) > 0:
            scale = min(1., cfg.auxiliary_gradient_ratio*math.sqrt(float(pnorm)/(float(rnorm)+1e-30)))
        dot = sum((a*b).sum() for a, b in zip(gp, gr) if a is not None and b is not None)
        conflict = float(dot) < 0 and float(pnorm) > 1e-20
    if cfg.gradient_diagnostics:
        sampled=gp is not None
        model._v8_gradient_diagnostics=dict(
            gradient_diagnostics_sampled=float(sampled),
            prediction_gradient_norm=math.sqrt(float(pnorm)) if sampled else float('nan'),
            auxiliary_gradient_norm=math.sqrt(float(rnorm)) if sampled else float('nan'),
            prediction_auxiliary_gradient_cosine=float(dot)/(math.sqrt(float(pnorm)*float(rnorm))+1e-30) if sampled else float('nan'))
    # The gradient budget concerns only the shared encoder coordinates.
    # Decoder reconstruction and other priors keep their declared loss weights.
    loss = prediction+auxiliary
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite V8 training objective")
    loss.backward()
    if surgery:
        coefficient = scale*dot/pnorm if conflict else 0.
        for p, a, b in zip(shared, gp, gr):
            if a is None and b is None:
                continue
            gradient = torch.zeros_like(p)
            if a is not None:
                gradient.add_(a)
            if b is not None:
                gradient.add_(b, alpha=scale)
            if conflict and a is not None:
                gradient.sub_(coefficient*a)
            p.grad = gradient
    # This is an Euclidean gradient-interference filter. Adam momentum and weight
    # decay prevent a claimed guarantee of descent for the actual finite update.
    return float(loss.detach()), scale, float(conflict)


def train_mean(pub, model, data):
    with TrainingTrace(model) as trace:
        return _train_mean(pub,model,data,trace)


def _train_mean(pub, model, data, trace):
    cfg = model.cfg
    start = time.perf_counter()
    from .recovery import EpochRecovery
    recovery=EpochRecovery(model)
    if recovery.payload is None: _warm_bias(model)
    groups, decay = optimizer_groups(model, cfg.max_epochs*cfg.steps_per_epoch)
    opt = torch.optim.AdamW(groups)
    active = [p for group in groups for p in group["params"]]
    mc = pub.MetricConfig(compute_testset_ndcg=False, compute_binary_ranking=False,
                          save_test_predictions=False, compute_pearson_spearman=False)
    rng = torch.Generator().manual_seed(model.model_seed+48611)
    sampler=MaskSampler(data,cfg.mask_fraction,rng,cfg.mask_fraction_jitter)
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
    fixed_epochs = getattr(model, '_v104_fixed_epochs', False)
    calibrated_selection = (cfg.checkpoint_response_fit and not fixed_epochs
                            and not getattr(model, '_v108_base_mean_selection', False))
    loo_history = None
    if cfg.loo_reconstruction_weight and cfg.prediction_weight:
        from .leave_one_out import LeaveOneOutHistory
        loo_history = LeaveOneOutHistory(data, sampler.inverse, quadratic=cfg.quadratic_history)
        loo_generator = torch.Generator()
    best, best_epoch, best_state, wait = float("inf"), 0, None, 0
    history = []
    target_count = 0
    full_target_count = 0
    loo_target_count = 0
    probability_target_count = 0
    step_count = 0
    radius_updates = 0
    recovered=recovery.restore(opt,rng)
    epoch=0
    if recovered:
        epoch=int(recovered["epoch"])
        best=recovered["best"]
        best_epoch=recovered["best_epoch"]
        best_state=recovered["best_state"]
        wait=recovered["wait"]
        history=recovered["history"]
        target_count=recovered["target_count"]
        step_count=recovered["step_count"]
        radius_updates=recovered["radius_updates"]
        full_target_count=recovered["full_target_count"]
        loo_target_count=recovered.get('loo_target_count', 0)
        probability_target_count=recovered.get('probability_target_count', 0)
        model._step = step_count
    start_epoch=epoch+1 if fixed_epochs or wait<cfg.val_patience else cfg.max_epochs+1
    for epoch in range(start_epoch, cfg.max_epochs+1):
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
            u, i, y = data.train_users[query], data.train_items[query], data.train_ratings_raw[query]
            model.zero_grad(set_to_none=True)
            if spectral_prior is None:
                lp, la, parts = model.loss_for_targets(h, state, u, i, y)
            else:
                lp, la, parts = model.loss_for_targets(h, state, u, i, y, spectral_prior=spectral_prior[query])
            probability_target_count += parts.get('probability_query_pairs', 0)
            parts["L_masked_prediction"]=float(lp.detach())
            # v10 loss-weight study: alpha scales the rating-prediction term only
            # (alpha=1 is identical to V8). The auxiliary/AE term keeps its own beta.
            lp=cfg.prediction_weight*(1-cfg.full_history_weight-cfg.loo_reconstruction_weight)*lp
            if isinstance(model, Method2) and cfg.consistency_weight:
                thinner = include & (torch.rand(len(include), generator=rng).to(include.device) >= .15)
                if not thinner.any():
                    thinner[include.nonzero()[0, 0]] = True
                h2 = model.history(thinner)
                s2 = model.prepare(h2)
                a, b = model.experts(h, state, u, i)
                c, d = model.experts(h2, s2, u, i)
                # The more informative context is the stopped teacher; the
                # thinned context learns robustness within its own view.
                consistency=cfg.consistency_weight*.5*(((c-a.detach())/model.width).square().mean()
                                                      +((d-b.detach())/model.width).square().mean())
                la = la+consistency
                parts["L_consistency"]=float(consistency.detach())
                parts["L_auxiliary"]=float(la.detach())
            if cfg.loss_weighting != "fixed":
                lp, la = adaptive_weights(model, cfg, lp, la, epoch, parts)
            loss, aux_scale, conflict = _backward(model, lp, la)
            if cfg.gradient_diagnostics:
                parts.update(model._v8_gradient_diagnostics)
            reconstruction_loss = 0.
            if cfg.full_history_weight and cfg.prediction_weight:
                # Separate backward releases the masked graph before context-
                # dependent transport/reference buffers are rebuilt. One
                # optimizer update accumulates both TRAIN objectives.
                model.clear_cache()
                full_h=model.history()
                full_state=model.prepare(full_h)
                if spectral_prior is None or cfg.context_anchor:
                    full_pred = model.predict(full_h, full_state, data.train_users, data.train_items)[0]
                else:
                    full_pred = model.member_predictions(full_h, full_state, data.train_users,
                                                         data.train_items, spectral_prior=spectral_prior).mean(0)
                full_loss=((full_pred-data.train_ratings_raw)/model.width).square().mean()
                if isinstance(model, Method3) and cfg.prediction_loss_units == "gaussian":
                    full_loss = .5 * full_loss / cfg.radius_noise**2
                if not torch.isfinite(full_loss):raise FloatingPointError("Nonfinite full-history reconstruction")
                weighted = cfg.prediction_weight * cfg.full_history_weight * full_loss
                weighted.backward()
                parts["L_full_observed_reconstruction"]=float(full_loss.detach())
                reconstruction_loss += float(weighted.detach())
                full_target_count+=len(data.train_users)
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
            grad_norm=float(_clip_gradients(active,cfg.grad_clip or float("inf")))
            opt.step()
            model.clear_cache()
            step_count += 1
            model._step = step_count
            target_count += len(y)
            if isinstance(model, Method3) and not cfg.context_radius and step_count % cfg.radius_refresh == 0:
                model.refresh_radius(probes=True)
                radius_updates += 1
            records.append(dict(loss=loss, auxiliary_gradient_scale=aux_scale,
                                gradient_conflict=conflict, **parts))
            trace.append(epoch=epoch,optimizer_step=step_count,prediction_targets_seen=target_count,
                context_pairs=len(h.y),query_pairs=len(y),mask_probability=masked_fraction,
                full_observed_targets_seen=full_target_count,full_history_weight=cfg.full_history_weight,
                leave_one_out_targets_seen=loo_target_count,
                probability_targets_seen=probability_target_count,
                spectral_oof_folds=oof_folds,
                gradient_norm_before_clip=grad_norm,**records[-1])
        if epoch == 1 or epoch % cfg.eval_every == 0 or epoch == cfg.max_epochs:
            model.eval()
            if isinstance(model, Method3) and not cfg.context_radius:
                model.refresh_radius(probes=True)
                radius_updates += 1
            if isinstance(model, Method6):
                model.refresh_reference()
            model._v8_eval_epoch = epoch
            model._v8_mean_selection = True
            calibration = {}
            try:
                if calibrated_selection:
                    from .response import fit_response
                    calibration = fit_response(model, data)
                metrics = pub.evaluate_publication_model(model, data, "val", metric_cfg=mc)
            finally:
                model._v8_mean_selection = False
                if calibrated_selection:
                    # Preserve the training objective for the next update.
                    model.response_fitted.fill_(False)
                    model.response_scale.fill_(1.)
                    model.geometry_scale.fill_(1.)
                    model.clear_cache()
            value = float(metrics["RMSE"])
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite V8 validation RMSE")
            record = {"epoch": epoch, "optimizer_steps": step_count,
                      "prediction_targets_seen": target_count, "val_RMSE": value,
                      "radius_block_updates": radius_updates,"elapsed_seconds":time.perf_counter()-start}
            if calibration:
                record.update(uncalibrated_val_RMSE=calibration['raw_val_RMSE'],
                              val_geometry_scale=calibration['selected_geometry_scale'],
                              val_response_scale=calibration['selected_scale'])
            logged=getattr(model,"_v8_last_train_rmse",None)
            if logged is not None and logged[0]==epoch:record["train_RMSE"]=logged[1]
            for key in records[0]:
                record[key] = sum(r[key] for r in records)/len(records)
            history.append(record)
            if value < best-1e-8 or (fixed_epochs and epoch == cfg.max_epochs):
                best, best_epoch, wait = value, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                # Persist before acting on the patience boundary.
                pass
        early_stop = not fixed_epochs and wait>=cfg.val_patience
        recovery.save(model,opt,rng,dict(epoch=epoch,best=best,best_epoch=best_epoch,best_state=best_state,wait=wait,history=history,target_count=target_count,step_count=step_count,radius_updates=radius_updates,full_target_count=full_target_count,loo_target_count=loo_target_count,probability_target_count=probability_target_count),
                      force=(early_stop or epoch==cfg.max_epochs))
        if early_stop: break
    if best_state is None:
        raise RuntimeError("No valid V8 checkpoint")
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
        ridge_audit = train_anchor.anchor_diagnostics(spectral_prior, data.train_ratings_raw, width=model.width,
                                                      midpoint=model.mid, membership=aligned_sampler.membership)
    return dict(best_epoch=best_epoch, best_val_RMSE=best, history=history,
                checkpoint_selection=('fixed_epoch' if fixed_epochs else
                                      'calibrated_validation_rmse' if calibrated_selection else 'raw_validation_rmse'),
                last_epoch=epoch, stopping_reason="validation_patience" if epoch < cfg.max_epochs else "epoch_budget",
                best_checkpoint_at_budget=(best_epoch == cfg.max_epochs),
                mean_optimizer_steps=step_count, prediction_targets_seen=target_count,
                full_observed_targets_seen=full_target_count,
                leave_one_out_targets_seen=loo_target_count,
                probability_targets_seen=probability_target_count,
                spectral_oof_folds=oof_folds, spectral_mask_aligned=aligned_sampler is not None,
                objective=objective,
                bias_warmup_steps=cfg.warmup_steps,
                radius_block_updates=radius_updates,
                radius_block_targets_seen=radius_updates*len(data.train_users),
                encoder_weight_decay=decay,
                realized_encoder_direct_shrinkage=1-(1-cfg.lr*decay)**step_count,
                v109_train_fits=dict(role='TRAIN', anchor=ridge_audit, fold_features=feature_folds,
                                     factor_full_fit=model.spectral.factor_audit() if cfg.factor_history_rank else []),
                elapsed_sec=time.perf_counter()-start)


def _training_subset(data, keep):
    out = copy.copy(data)
    for name in ("train_users", "train_items", "train_ratings_raw", "train_timestamps"):
        value = getattr(data, name, None)
        if value is not None:
            setattr(out, name, value[keep])
    return out


def fit_router(pub, model, data):
    cfg = model.cfg
    base_selection = getattr(model, '_v108_base_mean_selection', False)
    n = len(data.train_users)
    pairs = data.train_users*model.ni+data.train_items
    unique, inverse = torch.unique(pairs, return_inverse=True)
    folds = min(cfg.router_folds, len(unique))
    if folds < 2:
        raise ValueError("Cannot construct genuine OOF routing")
    rng = torch.Generator().manual_seed(model.model_seed+13007)
    assignment = torch.randperm(len(unique), generator=rng).to(pairs.device) % folds
    fold_index = assignment[inverse]
    oof = data.train_ratings_raw.new_empty(n, 2)
    features = data.train_ratings_raw.new_empty(n, model.router.center.numel())
    total_steps = 0
    for fold in range(folds):
        held = fold_index == fold
        keep = ~held
        if cfg.router_covariance:
            # Experts used for cross-fitting choose an epoch within their own
            # TRAIN complement. Their monitor never uses the study Validation.
            pool = torch.unique(inverse[keep])
            if len(pool) < 2:
                raise ValueError('Covariance routing needs at least two complement pairs')
            order = torch.randperm(len(pool), generator=rng).to(pool.device)
            monitor_ids = pool[order[:max(1, len(pool)//14)]]
            monitor = torch.isin(inverse, monitor_ids)
            subset = _training_subset(data, keep & ~monitor)
            for part in ('users', 'items', 'ratings_raw'):
                setattr(subset, 'val_'+part, getattr(data, 'train_'+part)[monitor])
        else:
            subset = _training_subset(data, keep)
        fcfg = replace(cfg, router_enabled=False,
                       max_epochs=min(cfg.max_epochs, cfg.router_expert_epochs))
        expert = instantiate(subset, fcfg, model.model_seed+1009*(fold+1), pairs.device)
        print(f"[V8 OOF] Method2 fold {fold+1}/{folds}; held out {int(held.sum())} pairs", flush=True)
        if hasattr(model,"_v8_artifact_dir"):
            expert._v8_artifact_dir=Path(model._v8_artifact_dir)/f"oof_fold_{fold}"
        expert._v8_resume=getattr(model,"_v8_resume",False)
        expert._v8_recovery_interval=getattr(model,"_v8_recovery_interval",5)
        expert._v108_base_mean_selection = base_selection
        expert._v104_fixed_epochs = getattr(model, '_v104_fixed_epochs', False)
        info = train_mean(pub, expert, subset)
        if hasattr(expert,"_v8_artifact_dir"):
            (expert._v8_artifact_dir/"history.json").write_text(json.dumps(info,indent=2))
        total_steps += info["mean_optimizer_steps"]+info["bias_warmup_steps"]
        expert.eval()
        with torch.no_grad():
            h, s = expert.eval_state()
            u, i = data.train_users[held], data.train_items[held]
            if cfg.context_anchor:
                p1, p2, _ = expert.anchored_experts(h, s, u, i)
            else:
                p1, p2 = expert.experts(h, s, u, i)
            oof[held] = torch.stack([p1, p2], -1)
            features[held] = expert.routing_features(h, u, i, p1, p2)
        del expert
    if cfg.router_covariance:
        from .covariance_router import fit_risk_covariance
        return fit_risk_covariance(model, features, oof, data.train_ratings_raw, data.train_users,
                                   folds, total_steps, rng)
    model.eval()
    with torch.no_grad():
        # Hold out users for router fitting diagnostics; no IDs enter its inputs.
        users = torch.randperm(model.nu, generator=rng).to(pairs.device)
        hold_users = users[:max(1, model.nu//5)]
        hold = torch.isin(data.train_users, hold_users)
        if hold.all() or not hold.any():
            hold = torch.arange(n, device=pairs.device) % 5 == 0
        fit = ~hold
        difference = oof[:, 0]-oof[:, 1]
        use = fit if base_selection else slice(None)
        d = difference[use]
        denom = float(d.square().sum())
        optimal = .5 if denom < 1e-12 else float(((data.train_ratings_raw[use]-oof[use, 1])*d).sum())/denom
        optimal = min(max(optimal, 0.), 1.)
        if base_selection:
            lambda0 = optimal
        else:
            candidates = [float(torch.sigmoid(model.mix)), optimal, .5]
            h, s = model.eval_state()
            vp1, vp2 = model.experts(h, s, data.val_users, data.val_items)
            def final_mse(prediction):
                point = model.finish_readout(h, s, data.val_users, data.val_items, prediction, {})[0]
                return float((point-data.val_ratings_raw).double().square().mean())
            lambda0 = min(candidates, key=lambda g: final_mse(g*vp1+(1-g)*vp2))
        model.router.lambda0.fill_(lambda0)
        p0 = lambda0*oof[:, 0]+(1-lambda0)*oof[:, 1]
        target = (data.train_ratings_raw-p0)*difference
        router = model.router
        router.center.copy_(features[fit].mean(0))
        router.scale.copy_(features[fit].std(0, unbiased=False).clamp_min(.05))
        router.target_scale.copy_(target[fit].std(unbiased=False).clamp_min(.01))
        router.curvature_scale.copy_(difference[fit].square().mean().clamp_min(.01))
        # This is a model-based sensitivity threshold, NOT a certified
        # conditional confidence interval. No distribution-free safety claim.
        router.noise_floor.copy_(target[fit].std(unbiased=False)/math.sqrt(max(1, int(fit.sum())/50)))
        if cfg.router_counts_only:
            router.target_scale.fill_(1.)
            router.noise_floor.zero_()
    router.requires_grad_(True)
    router_params=list(router.heads.parameters())+(list(router.curvature_heads.parameters()) if cfg.router_curvature and not cfg.router_counts_only else [])
    opt = torch.optim.AdamW(router_params, lr=cfg.lr, weight_decay=.001)
    best, best_state, wait = float("inf"), None, 0
    weights = torch.stack([torch.empty(int(fit.sum()), device=pairs.device).exponential_()
                           for _ in router.heads])
    weights /= weights.mean(-1, keepdim=True)
    xfit, xhold = features[fit], features[hold]
    optimizer_steps = 0
    router_history = []
    if cfg.router_counts_only:
        # Fit eta(counts) directly by OOF point risk. Unlike the full moment
        # router, its inference denominator must NOT use pair predictions.
        residual = data.train_ratings_raw-p0
        fit_target, hold_target = residual[fit], residual[hold]
        fit_difference, hold_difference = difference[fit], difference[hold]
        regression_scale = model.width
    else:
        fit_target, hold_target = target[fit], target[hold]
        fit_difference, hold_difference = torch.ones_like(fit_target), torch.ones_like(hold_target)
        regression_scale = router.target_scale
    for epoch in range(cfg.router_epochs):
        order = torch.randperm(len(xfit), device='cpu').to(pairs.device)
        for start in range(0, len(order), cfg.batch_size):
            index = order[start:start+cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            prediction = router.moments(xfit[index])
            loss = (weights[:, index]*((prediction*fit_difference[index]-fit_target[index])/regression_scale).square()).mean()
            if cfg.router_curvature and not cfg.router_counts_only:
                curvature=router.curvatures(xfit[index]); target2=difference[fit][index].square()
                loss=loss+(weights[:,index]*((curvature-target2)/router.curvature_scale).square()).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite routing moment regression")
            loss.backward()
            _clip_gradients(router_params, cfg.grad_clip or float("inf"))
            opt.step()
            optimizer_steps += 1
        with torch.no_grad():
            total = 0.
            for start in range(0, len(xhold), cfg.batch_size):
                sl = slice(start, start+cfg.batch_size)
                total += float(((router.moments(xhold[sl]).mean(0)*hold_difference[sl]-hold_target[sl])/regression_scale).square().sum())
                if cfg.router_curvature and not cfg.router_counts_only:
                    total+=float(((router.curvatures(xhold[sl]).mean(0)-difference[hold][sl].square())/router.curvature_scale).square().sum())
            value = total/len(xhold)
        router_history.append(dict(epoch=epoch+1,objective=value,optimizer_steps=optimizer_steps))
        if value < best-1e-7:
            best, wait = value, 0
            best_state = copy.deepcopy(router.state_dict())
        else:
            wait += 1
            if wait >= 25:
                break
    if best_state is None:
        raise RuntimeError("No valid router checkpoint")
    router.load_state_dict(best_state)
    router.fitted.fill_(True)
    router.requires_grad_(False)
    with torch.no_grad():
        if base_selection:
            p1, p2 = oof[hold].unbind(-1)
            gate_features = xhold
            counts = torch.expm1(10*xhold[:, :2]).round()
            def evaluate_gate(point):
                return float((point-data.train_ratings_raw[hold]).double().square().mean())
        else:
            p1, p2 = vp1, vp2
            gate_features = model.routing_features(h, data.val_users, data.val_items, p1, p2)
            counts = torch.stack((h.user_counts[data.val_users], h.item_counts[data.val_items]), -1)
            evaluate_gate = final_mse
        support = (counts/(counts+cfg.count_tau)).prod(-1).sqrt()
        scores = []
        for strength in (0., .25, .5, 1.):
            router.strength.fill_(strength)
            gate, _ = router(gate_features, p1-p2)
            if cfg.router_support_shrinkage:
                gate=router.lambda0+support*(gate-router.lambda0)
            scores.append((evaluate_gate(gate*p1+(1-gate)*p2), strength))
        selected = min(scores)
        router.strength.fill_(selected[1])
    model.clear_cache()
    if hasattr(model,"_v8_artifact_dir"):
        import pandas as pd
        root=Path(model._v8_artifact_dir);root.mkdir(parents=True,exist_ok=True)
        frame=pd.DataFrame(dict(pair_id=pairs.cpu().numpy(),fold=fold_index.cpu().numpy(),truth=data.train_ratings_raw.cpu().numpy(),
            user_view=oof[:,0].cpu().numpy(),item_view=oof[:,1].cpu().numpy(),benefit_target=target.cpu().numpy(),curvature_target=difference.square().cpu().numpy()))
        for j in range(features.shape[1]):frame[("pair" if cfg.router_context_only and j>=8 else "context")+f"_feature_{j}"]=features[:,j].cpu().numpy()
        frame.to_csv(root/"out_of_fold_risk_targets.csv.gz",index=False)
    return dict(folds=folds, oof_pairs=n, oof_expert_optimizer_steps=total_steps,
                router_optimizer_steps=optimizer_steps, router_history=router_history,
                selected_lambda0=lambda0, selected_router_strength=selected[1],
                selection_head='oof_expert_combination' if base_selection else 'final_readout',
                selected_final_val_MSE=None if base_selection else selected[0],
                selected_oof_hold_MSE=selected[0] if base_selection else None,
                benefit_conditioning="context+pair" if cfg.router_context_only and cfg.router_fine_benefit else "coarse/legacy",
                context_curvature_penalty=cfg.router_context_penalty,
                threshold_status=("count-only OOF point-risk control" if cfg.router_counts_only
                                  else "model-based, not a certified conditional interval"),
                final_refit_distribution_shift='OOF experts use smaller training contexts')


def _mean_signature(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith("shape_heads.") and name != "shape_fitted":
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fit_probability(model, data):
    required = [f"v8_calibration_{role}_{part}" for role in ("fit", "hold") for part in ("users", "items", "ratings")]
    if any(not hasattr(data, name) for name in required):
        raise ValueError("M7 needs disjoint calibration fit/hold roles; cannot reuse early-stopping validation")
    model.eval()
    before = _mean_signature(model)
    with torch.no_grad():h, state = model.eval_state()
    # Freeze all mean paths, including shared statistical features and encoders.
    def detached(value):
        if torch.is_tensor(value):return value.detach()
        if isinstance(value,dict):return {key:detached(part) for key,part in value.items()}
        if isinstance(value,list):return [detached(part) for part in value]
        raise TypeError('Unsupported frozen probability state')
    state=detached(state)
    heads = model.shape_heads
    heads.requires_grad_(True)
    opt = torch.optim.AdamW(heads.parameters(), lr=model.cfg.shape_lr, weight_decay=.001)
    fit = [getattr(data, f"v8_calibration_fit_{part}") for part in ("users", "items", "ratings")]
    hold = [getattr(data, f"v8_calibration_hold_{part}") for part in ("users", "items", "ratings")]
    best, best_state, wait = float("inf"), None, 0
    optimizer_steps = 0
    shape_history = []
    for epoch in range(model.cfg.shape_epochs):
        order = torch.randperm(len(fit[0]), device='cpu').to(fit[0].device)
        for start in range(0, len(order), model.cfg.batch_size):
            index = order[start:start+model.cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = model.probability_loss(h, state, *(part[index] for part in fit))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite probability objective")
            loss.backward()
            _clip_gradients(heads.parameters(), model.cfg.grad_clip or float("inf"))
            opt.step()
            optimizer_steps += 1
        with torch.no_grad():
            total = 0.
            for start in range(0, len(hold[0]), model.cfg.batch_size):
                sl = slice(start, start+model.cfg.batch_size)
                total += len(hold[0][sl])*float(model.probability_loss(h, state, *(part[sl] for part in hold)))
            value = total/len(hold[0])
        shape_history.append(dict(epoch=epoch+1,objective=value,optimizer_steps=optimizer_steps))
        if value < best-1e-7:
            best, wait = value, 0
            best_state = copy.deepcopy(heads.state_dict())
        else:
            wait += 1
            if wait >= model.cfg.shape_patience:
                break
    if best_state is None:
        raise RuntimeError("No finite probability checkpoint")
    heads.load_state_dict(best_state)
    heads.requires_grad_(False)
    model.shape_fitted.fill_(True)
    if _mean_signature(model) != before:
        raise AssertionError("Probability fitting changed a protected mean parameter")
    model.clear_cache()
    return dict(best_calibration_hold_objective=best, epochs=epoch+1, mean_parameters_unchanged=True,
                shape_history=shape_history,
                objective="ordinal NLL + weighted RPS" if model.ordinal else "continuous beta-mixture NLL",
                shape_optimizer_steps=optimizer_steps,
                law="ordinal_mean_fibre" if model.ordinal else "same-mean_beta_mixture_endpoint_clipped",
                calibration_fit_size=len(fit[0]), calibration_hold_size=len(hold[0]))


def train_v8(pub, model, data, config, study):
    devices = [data.train_users.device.index or 0] if data.train_users.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(model.model_seed+88169)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(model.model_seed+88169)
        from .models import LegacyAdapter
        if isinstance(model, LegacyAdapter):
            from .lineage import train_legacy
            result = train_legacy(pub, model, data)
        else:
            result = train_mean(pub, model, data)
        if isinstance(model, Method2) and model.cfg.router_enabled:
            result["v8_routing"] = fit_router(pub, model, data)
        # Freeze the point mean BEFORE probability fitting. Method7 applies its
        # convex response to every member, preserving mixture/point consistency.
        from .response import fit_response, hold_check
        independent = getattr(getattr(study, 'v8', None), 'independent_mean_response', False)
        response_data = data
        if independent:
            from .protocol import calibration_view
            response_data = calibration_view(data, 'fit')
        result['v8_response'] = fit_response(model, response_data)
        if model.cfg.conditional_response:
            from .conditional_response import fit
            result['v8_response']['conditional'] = fit(model, response_data)
        result['v8_response']['validation_role'] = 'response_fit' if independent else 'checkpoint_validation'
        if independent:
            result['v8_response']['hold'] = hold_check(model, data, calibration_view(data, 'hold'))
            result['v8_response']['response_fit_pairs'] = len(response_data.val_users)
        if isinstance(model, Method7):
            if model.cfg.joint_probability_weight and model.cfg.prediction_weight:
                model.shape_heads.requires_grad_(False)
                model.shape_fitted.fill_(True)
                law = 'ordinal_interval_mixture' if model.interval_law else ('ordinal_mean_fibre' if model.ordinal else 'same-mean_beta_mixture_endpoint_clipped')
                result['v8_probability'] = dict(status='JOINT_MASKED_TRAIN', law=law,
                    masked_train_queries=result['probability_targets_seen'], loss_weight=model.cfg.joint_probability_weight,
                    calibration_fit_size=0, calibration_hold_size=0, probability_metrics_available=True,
                    mean_parameters_unchanged=False)
            elif model.cfg.probability_fit:
                result["v8_probability"] = fit_probability(model, data)
            else:
                result["v8_probability"] = dict(status="SKIPPED_POINT_PREDICTION_PROTOCOL",mean_parameters_unchanged=True,
                    calibration_fit_size=0,calibration_hold_size=0,probability_metrics_available=False)
    result["architecture_version"] = __version__
    return result
