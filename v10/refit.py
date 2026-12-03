"""Refit on TRAIN + VALIDATION after validation-based selection (secondary TEST table).

For every row of the primary locked test (method, outer split, model seed):
  * configuration  = the frozen validation winner (unchanged hyperparameters);
  * epochs         = that row's validation-selected best_epoch (E);
  * data           = TRAIN + VALIDATION, except a small monitor subset of VALIDATION
                     (default 10%, at least 30 ratings) that the trainers' checkpoint
                     code needs; with eval_every = E it only compares epoch 1 with E;
  * TEST           = evaluated once, exactly as in the primary table.
This mirrors the common 90/10 practice of tuning on a held-out part of TRAIN and
then training on all of it. The refit table is reported SEPARATELY from the primary
(train-only) table; nothing in it is used for any selection.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd

LARGE_PATIENCE = 1_000_000


def fix_epochs(cfg, method, epochs):
    """Run exactly `epochs` epochs with checkpoint ticks only at epoch 1 and `epochs`."""
    e = max(1, int(epochs))
    if method in cfg.v8.models:
        m = cfg.v8.models[method]
        m.max_epochs, m.eval_every, m.val_patience = e, e, LARGE_PATIENCE
        m.validate()
    elif method == "Method8":
        cfg.v8.method8 = {**cfg.v8.method8, "max_epochs": e, "eval_every": e, "val_patience": LARGE_PATIENCE}
    elif method.startswith("MBMF-"):
        cfg.core_config.paper.max_epochs, cfg.core_config.paper.eval_every = e, e
        cfg.v8.mbmf_val_patience = LARGE_PATIENCE
    elif method in ("MF", "BiasMF"):
        cfg.biasmf.max_epochs, cfg.biasmf.eval_every, cfg.biasmf.val_patience = e, e, LARGE_PATIENCE
    elif method == "AutoRec":
        cfg.autorec.max_epochs, cfg.autorec.eval_every, cfg.autorec.val_patience = e, e, LARGE_PATIENCE
    elif method == "AEMC-NE":
        cfg.aemcne.max_epochs, cfg.aemcne.eval_every, cfg.aemcne.val_patience = e, e, LARGE_PATIENCE
        cfg.aemcne.warm_start_epochs = min(cfg.aemcne.warm_start_epochs, e)
    else:
        raise ValueError(method)
    return e


def run(pub, core, base, root, args):
    from . import engine, search
    from .selection import prepare_locked_plan
    from .paper_tables import build as build_tables
    root = Path(root)
    final_file = root / "final_locked_test_all.csv"
    if not final_file.is_file():
        raise ValueError("Run the primary test stage before refit")
    final = pd.read_csv(final_file)
    transferred = root / "final_transferred_winners.csv"
    winners = pd.read_csv(transferred if transferred.is_file() else root / "search" / "validation_winners.csv")
    jobs = search.build_jobs(pub, base, engine.numbers(args.k), args.scan_mode)
    plan, _ = prepare_locked_plan(base, root, winners, jobs)   # provenance check only
    fraction = float(getattr(args, "refit_monitor_fraction", .1) or .1)
    out = root / "refit"
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for _, row in final.iterrows():
        method, split, seed = str(row.method), int(row.split_seed), int(row.model_seed)
        if method not in base.methods:
            continue
        tag = str(row.selected_search_job)
        cfg = copy.deepcopy(plan[tag])
        cfg.methods = (method,)
        cfg.core_config.split_seeds, cfg.core_config.model_seeds = (split,), (seed,)
        k = int(row.K) if pd.notna(row.K) else int(base.core_config.latent_dims[0])
        cfg.core_config.latent_dims = (k,)
        if method.startswith("MBMF-"):
            cfg.core_config.paper.init_modes = (str(row.init_mode),)
        epochs = fix_epochs(cfg, method, row.best_epoch if pd.notna(row.best_epoch) else 1)
        cfg.v8.train_transform = dict(kind="refit", monitor_fraction=fraction)
        cfg.v8.analysis_anchor = {}
        cfg.validation_only = False
        if args.dry_run:
            print(f"[PLAN REFIT] {method} split={split} seed={seed} epochs={epochs} job={tag}")
            continue
        print(f"\n[REFIT TRAIN+VAL] {base.data.dataset} / {method} / split={split} seed={seed}: {epochs} epochs", flush=True)
        table = engine.run_job(pub, core, cfg, out / method / f"split_{split}" / f"seed_{seed}", args=args,
                               extra=dict(type="refit", job=tag, epochs=epochs)).copy()
        assignment = pd.read_csv(out / method / f"split_{split}" / f"seed_{seed}" / f"split_assignments_{split}.csv")
        table.insert(0, "selected_search_job", tag)
        table["refit_epochs"] = epochs
        table["refit_train_pairs"] = int((assignment.split == "train").sum())
        table["refit_monitor_pairs"] = int((assignment.split == "val").sum())
        table["primary_test_RMSE"] = float(row.test_RMSE)
        table["primary_config_key"] = str(row.config_key)
        frames.append(table)
    if not frames:
        return
    refit = pd.concat(frames, ignore_index=True, sort=False)
    refit.to_csv(out / "refit_locked_test_all.csv", index=False)
    protocol = base.v8.protocol + "+refit"
    build_tables(out, refit, protocol)
    rows = []
    for method, g in refit.groupby("method"):
        primary = final[final.method == method]
        rows.append(dict(method=method, outer_splits=int(g.split_seed.nunique()),
                         primary_test_RMSE=float(primary.test_RMSE.mean()),
                         refit_test_RMSE=float(g.test_RMSE.mean()),
                         change=float(g.test_RMSE.mean() - primary.test_RMSE.mean()),
                         primary_test_MAE=float(primary.test_MAE.mean()) if "test_MAE" in primary else None,
                         refit_test_MAE=float(g.test_MAE.mean()) if "test_MAE" in g else None,
                         mean_epochs=float(g.refit_epochs.mean()),
                         last_epoch_used_rate=float((g.best_epoch == g.refit_epochs).mean()) if "best_epoch" in g else None,
                         mean_train_pairs=float(g.refit_train_pairs.mean())))
    pd.DataFrame(rows).to_csv(out / "REFIT_VS_PRIMARY.csv", index=False)
    engine.json_write(out / "REFIT_PROTOCOL.json", dict(
        selection="validation winner and validation best_epoch from the primary study",
        training_data="TRAIN + VALIDATION except a monitor subset", monitor_fraction=fraction,
        epochs="fixed to the primary validation best_epoch; checkpoint ticks only at epoch 1 and the last epoch",
        test_used_for_selection=False, reported="separately from the primary train-only table"))
