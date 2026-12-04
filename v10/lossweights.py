"""alpha/beta loss-weight study for the composite objectives of Methods 1-7.

    Methods 1-6:  L = alpha * L_pred + beta * L_aux + fixed priors
                  alpha = prediction_weight, beta = mechanism_auxiliary_weight
                  (L_aux contains the AE/decoder reconstruction and mechanism terms)
    Method 7:     L = (1-beta) * L_member + beta * L_ensemble + fixed priors
                  beta = ensemble_mean_weight (already a convex pair)

Protocol (validation-only selection, TEST only at the very end):
  1. grid beta in {0, .1, ..., .9, 1} with alpha = 1 - beta (boundaries are ablations);
  2. refinement at best beta +/- refine_step;
  3. the validation-best (alpha, beta) is frozen and evaluated once on TEST with the
     same split/seeds as the original-weight anchor ("original" vs "optimized").
Gradient norms of the prediction and auxiliary terms on the shared encoder are
recorded (gradient_diagnostics) together with per-epoch loss components.
Because Adam is invariant to a global rescaling of the loss, only beta/alpha
(relative to the fixed priors) changes training; normalized original weights
alpha0 = 1/(1+w), beta0 = w/(1+w) are therefore reported next to the raw ones.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path

import pandas as pd

GRID = (0.0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0)


def beta_parameter(method):
    return "ensemble_mean_weight" if method == "Method7" else "mechanism_auxiliary_weight"


def weights_of(cfg):
    """Return (alpha, beta) of a ModelConfig and their normalized (sum=1) form."""
    if cfg.method == "Method7":
        beta = float(cfg.ensemble_mean_weight)
        return 1.0 - beta, beta, 1.0 - beta, beta
    alpha, beta = float(cfg.prediction_weight), float(cfg.mechanism_auxiliary_weight)
    total = alpha + beta
    return alpha, beta, (alpha / total if total else float("nan")), (beta / total if total else float("nan"))


def with_weights(cfg, beta):
    beta = round(float(beta), 6)
    if cfg.method == "Method7":
        return replace(cfg, ensemble_mean_weight=beta, gradient_diagnostics=True,
                       gradient_diagnostics_every=1).validate()
    return replace(cfg, prediction_weight=round(1.0 - beta, 6), mechanism_auxiliary_weight=beta,
                   gradient_diagnostics=True, gradient_diagnostics_every=1).validate()


def _histories(folder):
    path = Path(folder) / "training_histories.json"
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf8"))
    rows = []
    for key, records in payload.items():
        for record in records or []:
            if isinstance(record, dict) and "epoch" in record:
                rows.append({"history_id": key, **{k: v for k, v in record.items()
                                                    if isinstance(v, (int, float, str, bool)) or v is None}})
    return rows


def run(pub, core, base, root, args):
    from .studies import frozen_configurations, anchor_protocol
    from . import engine
    anchors = [(tag, a) for tag, a in frozen_configurations(pub, base, root, args)
               if a.methods[0] in a.v8.models]
    chosen = set(args.loss_methods.split(",")) if getattr(args, "loss_methods", None) else None
    if chosen:
        anchors = [(tag, a) for tag, a in anchors if a.methods[0] in chosen]
    grid = tuple(float(x) for x in str(getattr(args, "loss_grid", None) or ",".join(map(str, GRID))).split(","))
    refine = float(getattr(args, "loss_refine_step", .05) or 0)
    folder = Path(root) / "lossweights"
    folder.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    criterion = 'val_base_RMSE' if base.v8.base_mean_selection else 'val_RMSE'

    def trial(tag, anchor, beta, kind):
        method = anchor.methods[0]
        cfg = anchor.v8.models[method]
        job = copy.deepcopy(anchor)
        job.v8.models[method] = with_weights(cfg, beta)
        job.validation_only = True
        job.save_predictions = False; job.save_selected_checkpoints = False; job.save_candidate_checkpoints = False
        name = engine.basename(f"{tag}__beta={beta:g}")
        target = folder / "jobs" / name
        table = engine.run_job(pub, core, job, target, args=args, validation_only=True,
                               extra=dict(type="loss-weight", anchor=tag, beta=beta, stage=kind))
        alpha, b, na, nb = weights_of(job.v8.models[method])
        for _, row in table.iterrows():
            rows.append(dict(method=method, anchor=tag, stage=kind, alpha=alpha, beta=b,
                             split_seed=int(row.split_seed), model_seed=int(row.model_seed), K=row.K,
                             train_RMSE=row.get("train_RMSE"), train_MAE=row.get("train_MAE"),
                             **{k: row[k] for k in table.columns if k.startswith("val_")},
                             best_epoch=row.get("best_epoch"), config_key=row.config_key))
        for record in _histories(target):
            curves.append(dict(method=method, anchor=tag, alpha=alpha, beta=b, **record))
        engine.json_write(target / "V8_AGGREGATE_ONLY.json", dict(reason="loss-weight validation trial"))
        pd.DataFrame(rows).to_csv(folder / "loss_weight_validation.csv", index=False)
        pd.DataFrame(curves).to_csv(folder / "loss_weight_epoch_components.csv", index=False)

    winners = {}
    for tag, anchor in anchors:
        method = anchor.methods[0]
        print(f"\n[LOSS WEIGHTS] {method}: grid beta={grid} (alpha=1-beta); validation only", flush=True)
        for beta in grid:
            trial(tag, anchor, beta, "grid")
        frame = pd.DataFrame(rows)
        frame = frame[(frame.anchor == tag)]
        mean = frame.groupby('beta')[criterion].mean().sort_index()
        # For Methods 1–6, alpha=0 is a descriptive ablation.
        eligible = mean if method == 'Method7' else mean[mean.index < 1.]
        best = float(eligible.idxmin())
        if refine > 0:
            for beta in (best - refine, best + refine):
                beta = round(min(1.0, max(0.0, beta)), 6)
                if not any(math.isclose(beta, b) for b in mean.index):
                    trial(tag, anchor, beta, "refine")
            frame = pd.DataFrame(rows)
            mean = frame[frame.anchor == tag].groupby('beta')[criterion].mean().sort_index()
        # alpha=0 removes the rating loss entirely; it is an ablation, never a winner.
        eligible = mean[[b < 1.0 for b in mean.index]] if method != "Method7" else mean
        winners[tag] = float(eligible.idxmin())

    # Locked TEST: original anchor vs validation-optimized weights (same split/seeds).
    locked = []
    for tag, anchor in anchors:
        method = anchor.methods[0]
        original = anchor.v8.models[method]
        optimized = with_weights(original, winners[tag])
        optimized = replace(optimized, gradient_diagnostics=original.gradient_diagnostics,
                            gradient_diagnostics_every=original.gradient_diagnostics_every)
        for kind, cfg in (("original", original), ("optimized", optimized)):
            job = copy.deepcopy(anchor)
            job.v8.models[method] = cfg
            job.v8.analysis_anchor = {}
            if getattr(args, "dry_run", False):
                continue
            table = engine.run_job(pub, core, job, folder / "locked" / kind / engine.basename(tag), args=args,
                                   extra=dict(type="loss-weight-locked", anchor=tag, weights=kind))
            a0, b0, na0, nb0 = weights_of(cfg)
            table = table.copy()
            table.insert(0, "weights", kind)
            table.insert(1, "alpha", a0); table.insert(2, "beta", b0)
            table.insert(3, "alpha_normalized", na0); table.insert(4, "beta_normalized", nb0)
            locked.append(table)
    if locked:
        full = pd.concat(locked, ignore_index=True, sort=False)
        full.to_csv(folder / "loss_weight_locked_test_runs.csv", index=False)
        summary = summarise(full)
        summary.to_csv(folder / "LOSS_WEIGHT_SUMMARY.csv", index=False)
    engine.json_write(folder / "LOSS_WEIGHT_PROTOCOL.json", anchor_protocol(
        anchors, kind="alpha/beta loss-weight study", grid=list(grid), refine_step=refine,
        weight_selection=f'Mean {criterion} over model seeds. Methods 1–6 require alpha > 0 for selection.',
        test_evaluated="once, for original and optimized weights only",
        adam_scale_note="Only beta/alpha relative to fixed priors changes Adam training"))
    plots(folder)


def summarise(full):
    rows = []
    for method, group in full.groupby("method"):
        def stat(kind, column):
            values = group[group.weights == kind][column]
            return float(values.mean()) if len(values) else float("nan")
        o, z = group[group.weights == "original"], group[group.weights == "optimized"]
        rows.append(dict(
            Model=method,
            Original_weights=f"alpha={o.alpha.iloc[0]:g}, beta={o.beta.iloc[0]:g}" if len(o) else "",
            Original_normalized=f"{o.alpha_normalized.iloc[0]:.3f}/{o.beta_normalized.iloc[0]:.3f}" if len(o) else "",
            Optimized_weights=f"alpha={z.alpha.iloc[0]:g}, beta={z.beta.iloc[0]:g}" if len(z) else "",
            Original_val_RMSE=stat("original", "val_RMSE"), Optimized_val_RMSE=stat("optimized", "val_RMSE"),
            Original_test_RMSE=stat("original", "test_RMSE"), Optimized_test_RMSE=stat("optimized", "test_RMSE"),
            Original_test_MAE=stat("original", "test_MAE"), Optimized_test_MAE=stat("optimized", "test_MAE"),
            Test_RMSE_improvement=stat("original", "test_RMSE") - stat("optimized", "test_RMSE")))
    return pd.DataFrame(rows)


def plots(folder):
    folder = Path(folder)
    path = folder / "loss_weight_validation.csv"
    if not path.is_file():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import _save
    from .publication import STYLE
    from .reporting import COLORS
    table = pd.read_csv(path)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained")
        for ax, metric in zip(axes, ("val_RMSE", "val_MAE")):
            if metric not in table:
                continue
            for method, group in table.groupby("method"):
                line = group.groupby("alpha")[metric].agg(["mean", "std"]).reset_index().sort_values("alpha")
                color = COLORS.get(method, "#667085")
                ax.plot(line.alpha, line["mean"], "o-", ms=3.5, label=method, color=color)
            ax.set(xlabel="alpha (prediction weight); beta = 1 - alpha", ylabel=metric.replace("_", " "),
                   title=f"VALIDATION {metric.split('_')[1]} vs alpha")
            ax.grid(alpha=.3)
        axes[0].legend(fontsize=7, ncol=2)
        _save(fig, folder / "figures", "loss_weight_validation_vs_alpha", False)
    curves = folder / "loss_weight_epoch_components.csv"
    if not curves.is_file():
        return
    c = pd.read_csv(curves)
    for method, group in c.groupby("method"):
        with plt.rc_context(STYLE):
            fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
            for beta, line in group.groupby("beta"):
                line = line.groupby("epoch").mean(numeric_only=True).reset_index()
                for ax, column in zip(axes, ("L_pred", "L_auxiliary", "val_RMSE")):
                    if column in line:
                        ax.plot(line.epoch, line[column], lw=1, label=f"beta={beta:g}")
            for ax, title in zip(axes, ("TRAIN prediction loss", "TRAIN auxiliary loss", "VALIDATION RMSE")):
                ax.set(title=f"{method}: {title}", xlabel="epoch"); ax.grid(alpha=.3)
            axes[2].legend(fontsize=6, ncol=2)
            _save(fig, folder / "figures", f"loss_components_{method}", False)
        if {"prediction_gradient_norm", "auxiliary_gradient_norm"} <= set(group.columns):
            with plt.rc_context(STYLE):
                fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
                g = group.groupby("beta")[["prediction_gradient_norm", "auxiliary_gradient_norm"]].mean().reset_index()
                ax.plot(1 - g.beta, g.prediction_gradient_norm, "o-", label="||grad L_pred|| (shared encoder)")
                ax.plot(1 - g.beta, g.auxiliary_gradient_norm, "s-", label="||grad L_aux|| (shared encoder)")
                ax.set(xlabel="alpha", ylabel="mean gradient norm", title=f"{method}: gradient balance", yscale="log")
                ax.grid(alpha=.3); ax.legend(fontsize=7)
                _save(fig, folder / "figures", f"gradient_norms_{method}", False)
