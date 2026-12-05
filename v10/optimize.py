"""Controlled optimisation of Methods 1-7 (validation only; TEST once at the end).

For each method, starting from its default or frozen winner on the screening split:

  A  one-factor sweep of architecture / feature extraction / fusion / regularisation /
     optimiser settings (encoder width, bottleneck K, encoder depth, activation,
     normalisation, history signal, readout fusion, collaborative L2, dropout, lr);
  B  greedy combination: factors that improved VALIDATION are added one at a time
     (largest gain first) and kept only if VALIDATION improves again;
  C  loss weighting on the B result: loss-scale and gradient-norm analysis at the
     original weights, fixed grid beta (alpha = 1 - beta), and adaptive schemes
     (uncertainty weighting, GradNorm-style balancing, DWA);
  D  optional locked TEST: original, +architecture, +architecture+loss.

The idea of each method is never removed: only settings that the method already
exposes are changed, and new options (encoder depth, adaptive weighting) are
identity/off by default. The selected configurations are written to
OPTIMIZED_CONFIGS.json; pass that file to a paper run with --optimized-configs so
the main TEST table selects among {original search, optimized} by VALIDATION only.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

MIN_GAIN = 5e-4   # VALIDATION RMSE gain required to keep a change


def factors(cfg, k, light):
    """Candidate one-factor changes: name -> list of (label, model changes, K or None)."""
    m = cfg.method
    out = {}
    widths = (64, 256) if light else (64, 128, 256, 512)
    out["hidden_dim"] = [(f"hidden={w}", dict(hidden_dim=w), None) for w in widths if w != cfg.hidden_dim]
    ks = (10, 32) if light else (10, 32, 50)
    out["bottleneck_K"] = [(f"K={x}", {}, x) for x in ks if x != k]
    out["encoder_depth"] = [("depth=2", dict(history_depth=2), None)]
    acts = ("relu",) if light else ("relu", "sigmoid", "tanh")
    out["activation"] = [(f"act={a}", dict(history_activation=a), None) for a in acts if a != cfg.history_activation]
    if not light:
        other = "none" if cfg.history_normalization == "layernorm" else "layernorm"
        out["normalization"] = [(f"norm={other}", dict(history_normalization=other), None)]
    signals = ("residual", "gated", "raw")
    out["history_signal"] = [(f"signal={s}", dict(history_signal=s), None) for s in signals if s != cfg.history_signal]
    readouts = ("geometric", "coupled", "residual")
    out["fusion_readout"] = [(f"readout={r}", dict(readout_mode=r), None) for r in readouts if r != cfg.readout_mode]
    l2s = (0., 100.) if light else (0., 10., 100., 1000.)
    out["collaborative_l2"] = [(f"l2={v:g}", dict(collaborative_l2=v), None) for v in l2s if v != cfg.collaborative_l2]
    if m == "Method7":
        drops = (0., .3) if light else (0., .15, .3, .45)
        out["feature_dropout"] = [(f"dropout={d:g}", dict(feature_dropout=d), None) for d in drops if d != cfg.feature_dropout]
    lrs = (.5, 2.)
    out["learning_rate"] = [(f"lr x{f:g}", dict(lr=cfg.lr*f, direction_lr=cfg.direction_lr*f, bias_lr=cfg.bias_lr*f), None)
                            for f in lrs]
    mechanism_fields = {
        'Method1': 'tangent_robust_scale',
        'Method3': 'radius_degree_precision',
        'Method4': 'moment_dispersion_weight' if cfg.moment_coordinates else None,
        'Method5': 'posterior_variance_mix',
        'Method6': 'angular_reference_weight' if cfg.smooth_transport_reference else None,
        'Method7': 'factor_history_ridge' if cfg.factor_history_rank else None,
    }
    active = [mechanism_fields.get(m), 'context_anchor_scale' if cfg.context_anchor else None]
    for name in filter(None, active):
        value = getattr(cfg, name)
        if value:
            multipliers = (.65,) if light else (.5, 1.5)
            out[name] = [(f'{name} x{scale:g}', {name: value*scale}, None) for scale in multipliers]
    valid = {}
    for name, options in out.items():
        kept = []
        for label, change, kk in options:
            try:
                replace(cfg, **change).validate()
            except ValueError:
                continue
            kept.append((label, change, kk))
        if kept:
            valid[name] = kept
    return valid


def loss_options(cfg, light):
    """(label, model changes) for phase C."""
    if cfg.method == "Method7":
        grid = (0., .25, .5, .75, 1.) if light else (0., .1, .25, .4, .5, .6, .75, .9, 1.)
        return [(f"fixed ensemble beta={b:g}", dict(ensemble_mean_weight=b)) for b in grid]
    grid = (0., .25, .5, .75) if light else (0., .1, .2, .3, .4, .5, .6, .7, .8, .9)
    beta0 = cfg.mechanism_auxiliary_weight if cfg.mechanism_auxiliary_weight > 0 else .25
    options = [(f"fixed alpha={1-b:g},beta={b:g}", dict(prediction_weight=round(1-b, 6), mechanism_auxiliary_weight=b))
               for b in grid]
    options += [("adaptive uncertainty", dict(loss_weighting="uncertainty", mechanism_auxiliary_weight=beta0)),
                ("adaptive dwa", dict(loss_weighting="dwa", mechanism_auxiliary_weight=beta0))]
    ratios = (.25,) if light else (.1, .25, 1.)
    options += [(f"adaptive gradnorm r={r:g}", dict(loss_weighting="gradnorm", gradnorm_ratio=r,
                                                       mechanism_auxiliary_weight=beta0)) for r in ratios]
    return options


def _histories(folder):
    from .lossweights import _histories as read
    return read(folder)


def run(pub, core, base, root, args):
    from .studies import frozen_configurations, anchor_protocol
    from . import engine
    light = getattr(args, "optimize_level", "full") == "light"
    root = Path(root)
    folder = root / "optimize"
    folder.mkdir(parents=True, exist_ok=True)
    screening_split = base.core_config.split_seeds[0]
    if args.analysis_source == 'defaults':
        anchors = []
        for method in base.methods:
            if method in base.v8.models:
                anchor = copy.deepcopy(base)
                anchor.methods = (method,)
                anchor.core_config.split_seeds = (screening_split,)
                anchors.append((f'{method}/split_{screening_split}', anchor))
    else:
        anchors = [(tag, anchor) for tag, anchor in frozen_configurations(pub, base, root, args)
                   if anchor.methods[0] in anchor.v8.models and anchor.core_config.split_seeds == (screening_split,)]
    chosen = set(args.loss_methods.split(",")) if getattr(args, "loss_methods", None) else None
    if chosen:
        anchors = [(tag, a) for tag, a in anchors if a.methods[0] in chosen]
    if not anchors:
        raise ValueError('Optimize requires a requested Method1–Method7 on the screening split')
    trials, curves, final_configs, locked = [], [], {}, []

    def train(tag, anchor, model_cfg, k, phase, factor, label, diagnostics=False):
        method = anchor.methods[0]
        job = copy.deepcopy(anchor)
        cfg = model_cfg
        if diagnostics:
            cfg = replace(cfg, gradient_diagnostics=True, gradient_diagnostics_every=1)
        job.v8.models[method] = cfg.validate()
        job.core_config.latent_dims = (int(k),)
        job.validation_only = True
        job.save_predictions = job.save_selected_checkpoints = job.save_candidate_checkpoints = False
        name = engine.basename(f"{tag}__{phase}__{label}")
        target = folder / "jobs" / name
        table = engine.run_job(pub, core, job, target, args=args, validation_only=True,
                               extra=dict(type="optimize", anchor=tag, phase=phase, factor=factor, value=label))
        mean_prefix = 'val_base_' if job.v8.base_mean_selection else 'val_'
        val = float(table[mean_prefix+'RMSE'].mean())
        record = dict(method=method, anchor=tag, phase=phase, factor=factor, setting=label, K=int(k),
                      val_RMSE=val, val_MAE=float(table[mean_prefix+'MAE'].mean()) if mean_prefix+'MAE' in table else math.nan,
                      selection_basis='base_mean' if job.v8.base_mean_selection else 'native_mean',
                      val_native_RMSE=float(table.val_RMSE.mean()),
                      train_RMSE=float(table.train_RMSE.mean()) if "train_RMSE" in table else math.nan,
                      parameters=float(table.parameter_count.mean()) if "parameter_count" in table else math.nan,
                      train_sec=float(table.train_wall_sec.mean()) if "train_wall_sec" in table else math.nan,
                      best_epoch=float(table.best_epoch.mean()) if "best_epoch" in table else math.nan,
                      config=json.dumps(asdict(cfg), sort_keys=True, default=str))
        trials.append(record)
        if diagnostics or phase == "C":
            for history in _histories(target):
                curves.append(dict(method=method, setting=label, **history))
        engine.json_write(target / "V8_AGGREGATE_ONLY.json", dict(reason="optimisation trial"))
        pd.DataFrame(trials).to_csv(folder / "OPTIMIZE_TRIALS.csv", index=False)
        if curves:
            pd.DataFrame(curves).to_csv(folder / "optimize_epoch_components.csv", index=False)
        return val

    for tag, anchor in anchors:
        method = anchor.methods[0]
        original = anchor.v8.models[method]
        k0 = int(anchor.core_config.latent_dims[0])
        print(f"\n[OPTIMIZE] {method}: phase A (one-factor architecture sweep, VALIDATION only)", flush=True)
        base_val = train(tag, anchor, original, k0, "A", "original", "original", diagnostics=True)
        gains = []
        for factor, options in factors(original, k0, light).items():
            best = None
            for label, change, kk in options:
                value = train(tag, anchor, replace(original, **change), kk or k0, "A", factor, label)
                if best is None or value < best[0]:
                    best = (value, label, change, kk)
            if best and base_val - best[0] > MIN_GAIN:
                gains.append((base_val - best[0], factor, best))
        print(f"[OPTIMIZE] {method}: phase B (greedy combination of {len(gains)} improving factors)", flush=True)
        current, current_k, current_val = original, k0, base_val
        accepted = []
        for gain, factor, (value, label, change, kk) in sorted(gains, key=lambda x: -x[0]):
            if not accepted:   # the single best factor was already measured in A
                current, current_k, current_val = replace(current, **change), kk or current_k, value
                accepted.append(label)
                continue
            try:
                candidate = replace(current, **change).validate()
            except ValueError:
                continue
            v = train(tag, anchor, candidate, kk or current_k, "B", factor, "+".join(accepted + [label]))
            if current_val - v > MIN_GAIN:
                current, current_k, current_val = candidate, kk or current_k, v
                accepted.append(label)
        arch_cfg, arch_k, arch_val = current, current_k, current_val
        print(f"[OPTIMIZE] {method}: phase C (loss scale, fixed grid and adaptive weighting)", flush=True)
        best_loss = (arch_val, "as phase B", {})
        for label, change in loss_options(arch_cfg, light):
            try:
                candidate = replace(arch_cfg, **change).validate()
            except ValueError:
                continue
            is_degenerate = change.get("prediction_weight", 1) == 0
            v = train(tag, anchor, candidate, arch_k, "C", "loss_weighting", label, diagnostics=True)
            if not is_degenerate and v < best_loss[0] - MIN_GAIN:
                best_loss = (v, label, change)
        loss_cfg = replace(arch_cfg, **best_loss[2]).validate()
        final_configs[method] = dict(config=asdict(loss_cfg), K=arch_k, architecture_changes=accepted,
                                     loss_setting=best_loss[1], val_original=base_val, val_architecture=arch_val,
                                     val_final=best_loss[0], screening_split=list(anchor.core_config.split_seeds))
        engine.json_write(folder / "OPTIMIZED_CONFIGS.json", dict(
            dataset=base.data.dataset, protocol=base.v8.protocol,
            selected_on="VALIDATION of the screening split only",
            selection_basis='base_mean' if base.v8.base_mean_selection else 'native_mean',
            methods=final_configs))
        if args.optimize_validation_only:
            continue
        print(f"[OPTIMIZE] {method}: phase D (one locked TEST each: original / +arch / +arch+loss)", flush=True)
        for kind, cfg, k in (("original", original, k0), ("architecture", arch_cfg, arch_k), ("architecture+loss", loss_cfg, arch_k)):
            job = copy.deepcopy(anchor)
            job.v8.models[method] = cfg
            job.core_config.latent_dims = (int(k),)
            job.v8.analysis_anchor = {}
            table = engine.run_job(pub, core, job, folder / "locked" / engine.basename(f"{tag}__{kind}"), args=args,
                                   extra=dict(type="loss-weight-locked", anchor=tag, weights=kind)).copy()
            table.insert(0, "optimization", kind)
            locked.append(table)
        pd.concat(locked, ignore_index=True, sort=False).to_csv(folder / "optimize_locked_test_runs.csv", index=False)
    summarise(folder)
    engine.json_write(folder / "OPTIMIZE_PROTOCOL.json", anchor_protocol(
        anchors, kind="controlled architecture + loss-weight optimisation", min_gain=MIN_GAIN,
        level="light" if light else "full", optimisation_selection="VALIDATION only",
        locked_test_comparisons=not args.optimize_validation_only,
        use_in_paper_run="--optimized-configs <this folder>/OPTIMIZED_CONFIGS.json"))
    if base.auto_generate_plots:
        plots(folder)


def summarise(folder):
    folder = Path(folder)
    trials = folder / "OPTIMIZE_TRIALS.csv"
    if not trials.is_file():
        return
    t = pd.read_csv(trials)
    original = t[(t.phase == "A") & (t.factor == "original")].set_index("method")
    rows = []
    for (method, factor), g in t[(t.phase == "A") & (t.factor != "original")].groupby(["method", "factor"]):
        best = g.loc[g.val_RMSE.idxmin()]
        rows.append(dict(method=method, factor=factor, best_setting=best.setting,
                         val_RMSE_original=float(original.loc[method, "val_RMSE"]), val_RMSE_best=float(best.val_RMSE),
                         gain=float(original.loc[method, "val_RMSE"] - best.val_RMSE)))
    pd.DataFrame(rows).to_csv(folder / "ARCHITECTURE_FACTOR_EFFECTS.csv", index=False)
    scale = []
    c = t[t.phase == "C"]
    curves = folder / "optimize_epoch_components.csv"
    if curves.is_file():
        e = pd.read_csv(curves)
        for (method, setting), g in e.groupby(["method", "setting"]):
            row = dict(method=method, setting=setting)
            for col in ("L_pred", "L_mechanism_auxiliary", "L_auxiliary", "prediction_gradient_norm",
                        "auxiliary_gradient_norm", "prediction_auxiliary_gradient_cosine", "weight_pred", "weight_aux"):
                if col in g:
                    row[col] = float(pd.to_numeric(g[col], errors="coerce").mean())
            if row.get("prediction_gradient_norm") and row.get("auxiliary_gradient_norm"):
                row["grad_ratio_aux_over_pred"] = row["auxiliary_gradient_norm"]/row["prediction_gradient_norm"]
            scale.append(row)
        pd.DataFrame(scale).to_csv(folder / "LOSS_SCALE_ANALYSIS.csv", index=False)
    configs = folder / "OPTIMIZED_CONFIGS.json"
    locked = folder / "optimize_locked_test_runs.csv"
    if configs.is_file():
        chosen = json.loads(configs.read_text())["methods"]
        lock = pd.read_csv(locked) if locked.is_file() else pd.DataFrame()
        out = []
        for method, record in chosen.items():
            def test(kind, column="test_RMSE"):
                if lock.empty or column not in lock:
                    return math.nan
                v = lock[(lock.method == method) & (lock.optimization == kind)][column]
                return float(v.mean()) if len(v) else math.nan
            def params(kind):
                if lock.empty or "parameter_count" not in lock:
                    return math.nan
                v = lock[(lock.method == method) & (lock.optimization == kind)]["parameter_count"]
                return float(v.mean()) if len(v) else math.nan
            out.append(dict(Method=method,
                            Architecture_changes=" + ".join(record["architecture_changes"]) or "none",
                            Loss_setting=record["loss_setting"], K=record["K"],
                            VAL_original=record["val_original"], VAL_architecture=record["val_architecture"],
                            VAL_final=record["val_final"],
                            TEST_RMSE_original=test("original"), TEST_RMSE_architecture=test("architecture"),
                            TEST_RMSE_final=test("architecture+loss"),
                            TEST_MAE_original=test("original", "test_MAE"), TEST_MAE_final=test("architecture+loss", "test_MAE"),
                            Params_original=params("original"), Params_final=params("architecture+loss"),
                            TEST_RMSE_improvement=test("original") - test("architecture+loss")))
        pd.DataFrame(out).to_csv(folder / "OPTIMIZATION_SUMMARY.csv", index=False)


def plots(folder):
    folder = Path(folder)
    effects = folder / "ARCHITECTURE_FACTOR_EFFECTS.csv"
    trials = folder / "OPTIMIZE_TRIALS.csv"
    if not trials.is_file():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import _save
    from .publication import STYLE
    t = pd.read_csv(trials)
    for method, g in t.groupby("method"):
        base = g[(g.phase == "A") & (g.factor == "original")].val_RMSE
        if base.empty:
            continue
        base = float(base.iloc[0])
        a = g[(g.phase == "A") & (g.factor != "original")].copy()
        if not a.empty:
            a["delta"] = a.val_RMSE - base
            a = a.sort_values("delta")
            with plt.rc_context(STYLE):
                fig, ax = plt.subplots(figsize=(6.4, max(2.6, .24 * len(a))), layout="constrained")
                colors = ["#2E7D32" if d < -MIN_GAIN else "#9E9E9E" if d < MIN_GAIN else "#C62828" for d in a.delta]
                ax.barh(range(len(a)), a.delta, color=colors)
                ax.set_yticks(range(len(a)), [f"{f}: {s}" for f, s in zip(a.factor, a.setting)], fontsize=7)
                ax.axvline(0, color="#333", lw=.8)
                ax.set(xlabel="VALIDATION RMSE change vs original (negative = better)",
                       title=f"{method}: one-factor architecture sweep")
                _save(fig, folder / "figures", f"architecture_effects_{method}", False)
        c = g[g.phase == "C"].sort_values("val_RMSE")
        if not c.empty:
            with plt.rc_context(STYLE):
                fig, ax = plt.subplots(figsize=(6.4, max(2.6, .26 * len(c))), layout="constrained")
                ax.barh(range(len(c)), c.val_RMSE - base, color=["#1565C0" if "adaptive" in s else "#90A4AE" for s in c.setting])
                ax.set_yticks(range(len(c)), c.setting, fontsize=7)
                ax.axvline(0, color="#333", lw=.8)
                ax.set(xlabel="VALIDATION RMSE change vs original", title=f"{method}: loss weighting (blue = adaptive)")
                _save(fig, folder / "figures", f"loss_weighting_{method}", False)
    curves = folder / "optimize_epoch_components.csv"
    if curves.is_file():
        e = pd.read_csv(curves)
        for method, g in e.groupby("method"):
            cols = [c for c in ("L_pred", "L_mechanism_auxiliary", "prediction_gradient_norm", "auxiliary_gradient_norm") if c in g]
            if not cols:
                continue
            with plt.rc_context(STYLE):
                fig, axes = plt.subplots(1, len(cols), figsize=(3.6 * len(cols), 3.2), layout="constrained", squeeze=False)
                for ax, col in zip(axes[0], cols):
                    for setting, line in g.groupby("setting"):
                        if not (setting == "original" or "adaptive" in setting):
                            continue
                        line = line.groupby("epoch")[col].mean()
                        ax.plot(line.index, line.values, lw=1, label=setting)
                    ax.set(title=col.replace("_", " "), xlabel="epoch"); ax.grid(alpha=.3)
                    if "gradient" in col:
                        ax.set_yscale("log")
                axes[0][-1].legend(fontsize=6)
                _save(fig, folder / "figures", f"loss_scale_{method}", False)
