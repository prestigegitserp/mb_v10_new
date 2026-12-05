"""Print and save the exact effective settings of a stage before any training starts.

RUN_SETTINGS_<command>.md / .json are written in the dataset output folder and the
same table is printed to the console, so every epoch budget, learning rate, batch
size, loss weight and regularizer that will actually be used is visible up front.
"""
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path


def _baselines(base):
    p = base.core_config.paper
    v = base.v8
    rows = {
        "MF / BiasMF": dict(
            model="MF = mu_train + p_u.q_i (mu fixed); BiasMF = mu + b_u + b_i + p_u.q_i",
            optimizer="Adam (mini-batch)", lr=base.biasmf.lr, weight_decay=base.biasmf.weight_decay,
            factor_l2=getattr(base.biasmf, 'factor_l2', 0.), bias_l2=getattr(base.biasmf, 'bias_l2', 0.),
            batch_size=base.biasmf.batch_size, max_epochs=base.biasmf.max_epochs,
            eval_every=base.biasmf.eval_every, val_patience=base.biasmf.val_patience),
        "MBMF-F/C/N": dict(
            model="spherical factors with fixed (F) / historical (C,N) magnitudes, Eq.42 rho=%g" % p.rho,
            optimizer=("paper adaptive-step GD" if v.mbmf_optimizer == "paper" else f"Adam lr={v.mbmf_adam_lr}"),
            initial_lr=p.initial_lr, lr_increase=p.lr_increase, lr_decrease=p.lr_decrease,
            max_epochs=p.max_epochs, eval_every=p.eval_every, val_patience=v.mbmf_val_patience,
            checkpoint=v.mbmf_checkpoint_policy, init_modes=list(p.init_modes)),
        "AutoRec": dict(
            model="I-AutoRec, sigmoid hidden, linear output, unseen pairs -> 3",
            hidden_dim=base.autorec.hidden_dim, lambda_l2=base.autorec.lambda_l2,
            optimizer=base.autorec.optimizer, lr=base.autorec.lr, max_epochs=base.autorec.max_epochs,
            eval_every=base.autorec.eval_every, val_patience=base.autorec.val_patience,
            batch="full observed objective"),
        "AEMC-NE": {k: getattr(base.aemcne, k) for k in (
            "main_hidden_dim", "element_hidden_dim", "lambda_main", "lambda_element", "lr",
            "element_lr_scale", "max_epochs", "eval_every", "val_patience", "main_activation",
            "element_activation", "initialization", "item_batch_size", "warm_start_epochs",
            "element_skip") if hasattr(base.aemcne, k)},
    }
    return rows


MODEL_FIELDS = ("latent_dim", "hidden_dim", "max_epochs", "steps_per_epoch", "eval_every", "val_patience",
                "batch_size", "lr", "direction_lr", "bias_lr", "grad_clip", "mask_fraction",
                "mask_fraction_jitter", "encoder_decay_horizon_epochs", "encoder_decay_reference_epochs",
                "prediction_weight", "mechanism_auxiliary_weight", "reconstruction_weight",
                "auxiliary_weight", "consistency_weight", "ensemble_mean_weight", "collaborative_l2",
                "full_history_weight", "loo_reconstruction_weight", "loo_query_cap", "readout_mode",
                "adaptive_view_readout", "support_readout_strength", "checkpoint_response_fit",
                "history_signal", "quadratic_history", "conditional_response", "nested_response_validation", "spectral_response", "spectral_rank",
                "spectral_neighbors", "spectral_exposure", "spectral_curvature", "spectral_degree_penalty", "spectral_ridge", "joint_spectral_weight",
                "spectral_innovation_weight", "spectral_innovation_folds", "learned_innovation_gate", "innovation_proposal_weight",
                "innovation_anchor_ridge", "co_rating_innovation",
                "kernel_history", "kernel_history_ridge", "kernel_history_landmarks", "kernel_history_exposure",
                "tangent_robust_scale", "router_covariance", "router_cross_risk", "radius_degree_precision",
                "moment_coordinates", "posterior_variance_mix", "smooth_transport_reference",
                "factor_history_rank", "factor_history_ridge", "factor_history_iterations",
                "innovation_support_interactions", "innovation_offset_strength",
                "context_anchor", "context_anchor_scale", "context_anchor_ridge",
                "probability_fit", "joint_probability_weight", "joint_probability_cap", "ordinal_law")


def collect(base, args):
    v = base.v8
    settings = dict(
        dataset=base.data.dataset, command=args.command, protocol=v.protocol,
        split=dict(mode=base.data.split_mode, train=base.data.train_fraction, val=base.data.val_fraction,
                   test=base.data.test_fraction, split_seeds=list(base.core_config.split_seeds),
                   model_seeds=list(base.core_config.model_seeds),
                   validation_roles_split=v.split_validation_roles,
                   independent_mean_response=v.independent_mean_response,
                   validation_response_fit_fraction=v.validation_calibration_fraction if v.independent_mean_response else None,
                   validation_selection_fraction=v.validation_selection_fraction if v.split_validation_roles else 1.0),
        latent_dims_K=list(base.core_config.latent_dims), methods=list(base.methods),
        search=dict(scan_mode=getattr(args, "scan_mode", None), search_jobs_per_method=v.search_jobs_per_method,
                    search_profile=v.search_profile, ablation_set=getattr(v, "ablation_set", "core"),
                    base_mean_selection=v.base_mean_selection),
        device=base.execution.device if hasattr(base, "execution") else "auto",
        baselines=_baselines(base),
        methods_1_7={m: {k: getattr(c, k) for k in MODEL_FIELDS if hasattr(c, k)} for m, c in v.models.items()
                     if m in base.methods},
        method8=dict(v.method8),
    )
    try:
        from .method8 import configuration
        settings["method8"] = asdict(configuration(v.method8))
    except Exception:
        pass
    return settings


def _markdown(s):
    out = [f"# Effective settings — {s['dataset']} / `{s['command']}`", "",
           f"- protocol: `{s['protocol']}`; split: {s['split']['mode']} "
           f"train/val/test = {s['split']['train']}/{s['split']['val']}/{s['split']['test']}",
           f"- outer split seeds: {s['split']['split_seeds']} | model seeds: {s['split']['model_seeds']} | K: {s['latent_dims_K']}",
           f"- search: {s['search']} | device: {s['device']}",
           f"- methods: {', '.join(s['methods'])}", "", "## Baselines", ""]
    for name, values in s["baselines"].items():
        out.append(f"- **{name}**: " + ", ".join(f"{k}={v}" for k, v in values.items()))
    out += ["", "## Proposed methods (before validation search changes any value)", ""]
    if s["methods_1_7"]:
        keys = list(next(iter(s["methods_1_7"].values())))
        out.append("| setting | " + " | ".join(s["methods_1_7"]) + " |")
        out.append("|---" * (len(s["methods_1_7"]) + 1) + "|")
        for key in keys:
            out.append(f"| {key} | " + " | ".join(str(c.get(key)) for c in s["methods_1_7"].values()) + " |")
    out += ["", "**Method8**: " +
            ", ".join(f"{k}={v}" for k, v in s["method8"].items()), "",
            "Search jobs may change these values; the selected values of each winner are in "
            "`search/best_configurations.json` and `final_locked_test_all.csv` (config_key)."]
    return "\n".join(out) + "\n"


def write_settings(base, args, root):
    s = collect(base, args)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    text = _markdown(s)
    (root / f"RUN_SETTINGS_{args.command}.md").write_text(text, encoding="utf-8")
    (root / f"RUN_SETTINGS_{args.command}.json").write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
    print("\n" + "=" * 100 + "\n" + text + "=" * 100 + "\n", flush=True)
    return s
