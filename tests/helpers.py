"""Tiny deterministic fixtures shared by the v10 tests (formerly in the V3 test module)."""
from types import SimpleNamespace

import torch


def tiny_data(continuous=False):
    gen = torch.Generator().manual_seed(608)
    pair = torch.randperm(12*16, generator=gen)
    u, i = pair//16, pair % 16
    y = (1+(u % 3)+(i % 3)).float().clamp(1, 5)
    if continuous:
        y = 1+.7*(y-1)+.123
    data = SimpleNamespace(num_users=12, num_items=16, rating_min=1., rating_max=5.,
                           rating_step=1., midpoint=3., half_range=2.)
    for name, sl in (("train", slice(0, 128)), ("val", slice(128, 168)), ("test", slice(168, None))):
        for part, arr in (("users", u[sl]), ("items", i[sl]), ("ratings_raw", y[sl])):
            setattr(data, f"{name}_{part}", arr.clone())
        for part in ("users", "items"):
            setattr(data, f"{name}_{part}_np", getattr(data, f"{name}_{part}").numpy())
        setattr(data, f"{name}_ratings_np", y[sl].numpy())
    data.train_timestamps = torch.arange(128, dtype=torch.float64)+1e9
    data.user_train_mean_raw = torch.stack([data.train_ratings_raw[data.train_users == user].mean() for user in range(12)])
    return data


def tiny_settings():
    """Small, fast values for every ModelConfig budget field."""
    return dict(latent_dim=4, hidden_dim=8, max_epochs=3, eval_every=1, val_patience=2, steps_per_epoch=1,
                warmup_steps=2, router_expert_epochs=2, router_epochs=3, router_replicates=2, shape_epochs=3,
                shape_patience=2, posterior_probes=3, posterior_cg_steps=12, graph_probes=3, cg_steps=20,
                angular_reference_pairs=128)


def training_pub():
    def evaluate(model, data, split, **kwargs):
        with torch.no_grad():
            model.eval()
            prediction = model.predict_raw_pairs(data, getattr(data, split+"_users"), getattr(data, split+"_items"))
            return {"RMSE": float((prediction-getattr(data, split+"_ratings_raw")).square().mean().sqrt())}
    return SimpleNamespace(MetricConfig=lambda **kw: SimpleNamespace(**kw), evaluate_publication_model=evaluate)


def small(method, **changes):
    from dataclasses import replace
    from v10.config import default_models
    values = tiny_settings()
    values.update(lineage='v8', hidden_dim=12, probability_fit=False)
    values.update(changes)
    return replace(default_models()[method], **values)
