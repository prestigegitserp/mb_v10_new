"""Method2's supervised conditional second moments from pair-held-out experts."""
import copy

import torch
from torch import nn
from torch.nn.functional import softplus


class RiskCovariance(nn.Module):
    def __init__(self, width, cross_risk):
        super().__init__()
        self.cross_risk = cross_risk
        self.head = nn.Sequential(nn.Linear(8, width), nn.GELU(), nn.Linear(width, 3 if cross_risk else 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('center', torch.zeros(8))
        self.register_buffer('scale', torch.ones(8))
        self.register_buffer('error_scale', torch.tensor(1.))

    def forward(self, features):
        raw = self.head((features-self.center)/self.scale)
        a, b = (softplus(raw[:, :2])+.02).unbind(-1)
        l = raw[:, 2] if self.cross_risk else torch.zeros_like(a)
        return self.error_scale*torch.stack((a.square(), b.square()+l.square(), a*l), -1)


def fit_risk_covariance(model, features, experts, truth, users, folds, total_steps, generator):
    cfg, router = model.cfg, model.router
    model.eval()
    head = router.covariance
    x = features[:, :8].detach()
    residual = experts-truth[:, None]
    a, b = residual.unbind(-1)
    targets = torch.stack((a.square(), b.square(), a*b), -1)
    held_users = torch.randperm(model.nu, generator=generator)[:max(1, model.nu//5)].to(users.device)
    hold = torch.isin(users, held_users)
    # The fallback keeps a usable diagnostic on tiny synthetic populations.
    if hold.all() or not hold.any():
        hold = torch.arange(len(users), device=users.device) % 5 == 0
    fit = (~hold).nonzero(as_tuple=True)[0]
    with torch.no_grad():
        head.center.copy_(x[fit].mean(0))
        head.scale.copy_(x[fit].std(0, unbiased=False).clamp_min(.04))
        head.error_scale.copy_(targets[fit, :2].mean().clamp_min(.01))
        diff = experts[fit, 0]-experts[fit, 1]
        numerator = ((truth[fit]-experts[fit, 1])*diff).sum()
        router.lambda0.copy_((numerator/diff.square().sum().clamp_min(1e-7)).clamp(0, 1))
    head.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=.001)
    columns = 3 if cfg.router_cross_risk else 2
    importance = x.new_tensor([1., 1., 2.])[:columns]
    history = []
    steps, best_loss, best_state = 0, float('inf'), None

    def loss(rows):
        error = (head(x[rows])[:, :columns]-targets[rows, :columns])/head.error_scale
        return (error.square()*importance).mean()

    hold_rows = hold.nonzero(as_tuple=True)[0]
    max_steps = max(1, (len(fit)+cfg.batch_size-1)//cfg.batch_size)
    for epoch in range(cfg.router_epochs):
        order = torch.randperm(len(fit), generator=generator).to(users.device)
        for index in fit[order].split(cfg.batch_size):
            opt.zero_grad(set_to_none=True)
            objective = loss(index)
            objective.backward()
            nn.utils.clip_grad_norm_(head.parameters(), cfg.grad_clip or 5., error_if_nonfinite=True)
            opt.step()
            steps += 1
        with torch.no_grad():
            check = sum(len(rows)*float(loss(rows)) for rows in hold_rows.split(cfg.batch_size))/len(hold_rows)
        history.append(dict(epoch=epoch+1, objective=check, optimizer_steps=steps))
        if check < best_loss:
            best_loss, best_state = check, copy.deepcopy(head.state_dict())
        if steps >= 12*max_steps and epoch >= min(history, key=lambda row: row['objective'])['epoch']+6:
            break
    if best_state is None:
        raise FloatingPointError('No finite cross-fitted covariance checkpoint')
    head.load_state_dict(best_state)
    head.requires_grad_(False)
    with torch.no_grad():
        p1, p2 = experts[hold].unbind(-1)
        counts = torch.expm1(10*x[hold, :2]).clamp_min(0)
        support = (counts/(counts+cfg.count_tau)).prod(-1).sqrt()
        scores = []
        for strength in (0., .25, .5, 1.):
            router.strength.fill_(strength)
            gate, _ = router(x[hold], p1-p2)
            if cfg.router_support_shrinkage:
                gate = router.lambda0+support*(gate-router.lambda0)
            mse = (p2+gate*(p1-p2)-truth[hold]).square().mean()
            scores.append(dict(strength=strength, MSE=float(mse)))
        selected = min(scores, key=lambda item: (item['MSE'], item['strength']))
        router.strength.fill_(selected['strength'])
        router.fitted.fill_(True)
    model.clear_cache()
    return dict(folds=folds, oof_pairs=len(users), oof_expert_optimizer_steps=total_steps,
                router_optimizer_steps=steps, router_history=history, risk_kind='conditional_error_second_moment',
                cross_risk=cfg.router_cross_risk, fit_pairs=len(fit), hold_pairs=len(hold_rows),
                selected_lambda0=float(router.lambda0), selected_router_strength=selected['strength'],
                selected_oof_hold_MSE=selected['MSE'], strength_path=scores, validation_used=False)
