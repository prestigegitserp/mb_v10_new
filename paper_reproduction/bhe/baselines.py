from __future__ import annotations
from dataclasses import field, fields, make_dataclass
import math
import time
import torch
from .aggregation import pair_dot

def _snapshot(model, cpu=True):
    return {k: v.detach().cpu().clone() if cpu else v.detach().clone() for k, v in model.state_dict().items()}

def _finite_gradients(model):
    checks = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
    if checks and (not bool(torch.stack(checks).all())):
        raise FloatingPointError('Nonfinite baseline gradient; optimizer update was not applied')

def train_autorec(pub, model, data, cfg, chunk_size=250000):
    """Observed-only AutoRec objective, honoring cfg.lr for BOTH optimizers."""
    if cfg.optimizer not in ('rprop', 'adam') or not math.isfinite(cfg.lr) or cfg.lr <= 0:
        raise ValueError('Invalid AutoRec optimizer or learning rate')
    if chunk_size < 1 or cfg.max_epochs < 1:
        raise ValueError('Invalid AutoRec training budget')
    from .recovery import EpochRecovery
    recovery = EpochRecovery(model, phase='baseline', config=cfg)
    optimizer = (torch.optim.Rprop if cfg.optimizer == 'rprop' else torch.optim.Adam)(model.parameters(), lr=cfg.lr)
    n = len(data.train_users)
    if not n:
        raise ValueError('Empty AutoRec training population')
    start = time.perf_counter()
    best, best_epoch, state, wait = (math.inf, 0, None, 0)
    history = []
    metric = pub.MetricConfig(compute_testset_ndcg=False, compute_binary_ranking=False, save_test_predictions=False, compute_pearson_spearman=False)
    recovered = recovery.restore(optimizer, None)
    epoch = 0
    if recovered:
        epoch = int(recovered['epoch'])
        best = recovered['best']
        best_epoch = recovered['best_epoch']
        state = recovered['state']
        wait = recovered['wait']
        history = recovered['history']
    start_epoch = epoch + 1 if wait < cfg.val_patience else cfg.max_epochs + 1
    for epoch in range(start_epoch, cfg.max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        hidden = model.item_hidden(data)
        pred = pair_dot(hidden, model.decoder.weight, data.train_items, data.train_users, min(chunk_size, 32768)) + model.decoder.bias[data.train_users]
        mse = (pred - data.train_ratings_raw).square().mean()
        loss = mse + 0.5 * cfg.lambda_l2 / n * (model.encoder.weight.square().sum() + model.decoder.weight.square().sum())
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite AutoRec training objective')
        loss.backward()
        _finite_gradients(model)
        optimizer.step()
        if epoch == 1 or epoch % cfg.eval_every == 0 or epoch == cfg.max_epochs:
            model.eval()
            value = float(pub.evaluate_publication_model(model, data, 'val', metric_cfg=metric)['RMSE'])
            if not math.isfinite(value):
                raise FloatingPointError('Nonfinite AutoRec selection RMSE')
            history.append(dict(epoch=epoch, loss=float(mse.detach()), val_RMSE=value))
            if value < best - 1e-08 or (getattr(model, '_study_fixed_epochs', False) and epoch == cfg.max_epochs):
                best, best_epoch, state, wait = (value, epoch, _snapshot(model), 0)
            else:
                wait += 1
                pass
        recovery.save(model, optimizer, None, dict(epoch=epoch, best=best, best_epoch=best_epoch, state=state, wait=wait, history=history), force=wait >= cfg.val_patience or epoch == cfg.max_epochs)
        if wait >= cfg.val_patience:
            break
    if state is None:
        raise RuntimeError('No finite AutoRec validation checkpoint')
    model.load_state_dict(state)
    model.eval()
    return dict(best_epoch=best_epoch, best_val_RMSE=best, history=history, last_epoch=epoch, optimizer=cfg.optimizer, effective_initial_lr=cfg.lr, best_checkpoint_at_budget=best_epoch == cfg.max_epochs, stopping_reason='validation_patience' if epoch < cfg.max_epochs else 'epoch_budget', elapsed_sec=time.perf_counter() - start)

def train_biasmf(pub, model, data, cfg):
    """Observed-rating MSE with optional penalties on the factors in each batch."""
    if cfg.max_epochs < 1 or cfg.batch_size < 1 or cfg.eval_every < 1:
        raise ValueError('Invalid MF budget')
    factor_l2 = getattr(cfg, 'factor_l2', 0.0)
    bias_l2 = getattr(cfg, 'bias_l2', 0.0)
    if any((not math.isfinite(value) or value < 0 for value in (factor_l2, bias_l2))):
        raise ValueError('MF penalties must be finite and nonnegative')
    from .recovery import EpochRecovery
    recovery = EpochRecovery(model, phase='baseline', config=cfg)
    if recovery.payload is None:
        with torch.no_grad():
            model.mu.fill_(float(data.train_ratings_raw.mean()))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = data.train_users.numel()
    best = math.inf
    state = None
    wait = 0
    be = 0
    history = []
    steps = 0
    start = time.perf_counter()
    metric = pub.MetricConfig(compute_testset_ndcg=False, compute_binary_ranking=False, save_test_predictions=False, compute_pearson_spearman=False)
    recovered = recovery.restore(opt, None)
    epoch = 0
    if recovered:
        epoch = int(recovered['epoch'])
        best = recovered['best']
        be = recovered['be']
        state = recovered['state']
        wait = recovered['wait']
        history = recovered['history']
        steps = recovered['steps']
    start_epoch = epoch + 1 if wait < cfg.val_patience else cfg.max_epochs + 1
    for epoch in range(start_epoch, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device='cpu').to(data.train_users.device)
        total = 0.0
        for begin in range(0, n, cfg.batch_size):
            index = perm[begin:begin + cfg.batch_size]
            u, i, y = (data.train_users[index], data.train_items[index], data.train_ratings_raw[index])
            opt.zero_grad(set_to_none=True)
            loss = (model.forward_pairs(u, i) - y).square().mean()
            if factor_l2:
                loss = loss + factor_l2 * (model.U(u).square().sum(1) + model.V(i).square().sum(1)).mean()
            if bias_l2 and model.bu.weight.requires_grad:
                loss = loss + bias_l2 * (model.bu(u).square() + model.bi(i).square()).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite MF objective')
            loss.backward()
            _finite_gradients(model)
            opt.step()
            steps += 1
            total += float(loss.detach()) * len(index)
        if epoch == 1 or epoch % cfg.eval_every == 0 or epoch == cfg.max_epochs:
            model.eval()
            value = float(pub.evaluate_publication_model(model, data, 'val', metric_cfg=metric)['RMSE'])
            if not math.isfinite(value):
                raise FloatingPointError('Nonfinite MF validation RMSE')
            history.append(dict(epoch=epoch, loss=total / n, val_RMSE=value, optimizer_steps=steps))
            if value < best - 1e-08 or (getattr(model, '_study_fixed_epochs', False) and epoch == cfg.max_epochs):
                best, be, state, wait = (value, epoch, _snapshot(model), 0)
            else:
                wait += 1
        recovery.save(model, opt, None, dict(epoch=epoch, best=best, be=be, state=state, wait=wait, history=history, steps=steps), force=wait >= cfg.val_patience or epoch == cfg.max_epochs)
        if wait >= cfg.val_patience:
            break
    if state is None:
        raise RuntimeError('No finite MF checkpoint')
    model.load_state_dict(state)
    model.eval()
    return dict(best_epoch=be, best_val_RMSE=best, history=history, last_epoch=epoch, optimizer_steps=steps, best_checkpoint_at_budget=be == cfg.max_epochs, stopping_reason='validation_patience' if epoch < cfg.max_epochs else 'epoch_budget', elapsed_sec=time.perf_counter() - start)
