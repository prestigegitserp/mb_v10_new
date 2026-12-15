"""Recompute the referee diagnostics from frozen arrays and export paper tables."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from review_metrics import interval_coverage
from study_paths import ARTIFACT, NUMERICAL, OUTPUT, PUBLICATION, WORK


PLAN = json.loads((ARTIFACT / "config/referee_extension.json").read_text())
POINT_MODES = ["base", "shared", "bank_shared"]


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def cohort_audit(folder, scope, rows):
    cohort = json_file(folder / "cohort.json")
    tag = {k: cohort[k] for k in ("dataset", "split", "phase")}
    tag["study"] = scope
    scale = 2.25 if cohort["dataset"] == "bookcrossing_case" else 1.
    level = np.linspace(1., 5., 10 if scale != 1. else 5)
    if not (folder / "responses.npz").is_file():
        return
    lock = json_file(folder / "LOCK.json")
    if digest(folder / "responses.npz") != lock["responses_sha256"]:
        raise ValueError(f"{folder}: the point archive differs from the frozen fit.")

    def errors(kind, values, truth):
        diff = (values - truth) * scale
        rows["point_proposals"].append({
            **tag, "code": kind, "test_pairs": len(diff),
            "RMSE": np.sqrt(np.mean(diff ** 2)), "MAE": np.mean(abs(diff)),
        })

    with np.load(folder / "responses.npz", allow_pickle=False) as raw:
        truth = raw["test_y"].astype(float)
        if scope == "temporal" and "test_warm_pair" in raw:
            warm = raw["test_warm_pair"]
            for key in raw.files:
                parts = key.split("__")
                if len(parts) != 3 or parts[0] not in POINT_MODES or parts[2] != "test":
                    continue
                mode, code, _ = parts
                for subset, mask in (("warm", warm), ("cold", ~warm)):
                    if mask.any():
                        error = (raw[key][mask] - truth[mask]) * scale
                        rows["temporal_support_errors"].append({
                            **tag, "mode": mode, "code": code, "subset": subset, "test_pairs": len(error),
                            "RMSE": np.sqrt(np.mean(error**2)), "MAE": np.mean(abs(error)),
                        })
        if "test_proposal" in raw:
            errors("lean_raw_proposal", raw["test_proposal"], truth)
        if "complete_test_evidence_correction" in raw:
            arrays = {
                "evidence_correction": raw["complete_test_evidence_correction"],
                "complete_minus_anchor": raw["base__full__test"] - raw["complete_test_anchor"],
            }
            for name, value in arrays.items():
                q05, q50, q95 = np.quantile(value * scale, [.05, .50, .95])
                rows["complete_correction"].append({
                    **tag, "component": name, "test_pairs": len(value),
                    "p05": q05, "p50": q50, "p95": q95,
                    "p95_absolute": np.quantile(abs(value) * scale, .95),
                })
        for mode in ("shared", "bank_shared"):
            record_path = folder / f"{mode}.json"
            if not record_path.is_file():
                continue
            for code, record in json_file(record_path).items():
                status = record["status"]
                rows["shared_acceptance"].append({
                    **tag, "code": code, "mode": mode, "status": status,
                    "accepted": status == "HOLD_ACCEPTED",
                    "hold_RMSE": record.get("hold_raw_RMSE"),
                    "candidate_hold_RMSE": record.get("hold_candidate_RMSE"),
                })
        ordinal = folder / "ordinal_round2_probs.npz"
        if ordinal.is_file():
            pmf_lock = json_file(folder / "ordinal_round2_lock.json")
            if (pmf_lock["responses_sha256"] != lock["responses_sha256"]
                    or pmf_lock["probabilities_sha256"] != digest(ordinal)):
                raise ValueError(f"{folder}: the ordinal archive differs from its fitted parameters.")
            metrics = pd.read_csv(folder / "ordinal_round2_metrics.csv")
            metrics = metrics.set_index(["mode", "code", "head"], verify_integrity=True)
            with np.load(ordinal, allow_pickle=False) as probabilities:
                if not np.array_equal(probabilities["test_y"], raw["test_y"]):
                    raise ValueError(f"{folder}: point and ordinal TEST labels are misaligned.")
                for key in probabilities.files:
                    parts = key.split("__")
                    if len(parts) != 3:
                        continue
                    mode, code, head = parts
                    p = probabilities[key].astype(float)
                    rows["ordinal_coverage"].append({
                        **tag, "mode": mode, "code": code, "head": head, "test_pairs": len(truth),
                        **metrics.loc[(mode, code, head), ["NLL", "normalized_RPS", "ECE"]].to_dict(),
                        **interval_coverage(p, level, truth),
                    })
                    p /= p.sum(axis=1, keepdims=True)
                    mean = p @ level
                    median = level[(p.cumsum(axis=1) >= .5).argmax(axis=1)]
                    indices = np.floor((mean - level[0]) / (level[1] - level[0]) + .5).astype(int)
                    nearest = level[np.clip(indices, 0, len(level) - 1)]
                    rows["decision_errors"].append({
                        **tag, "mode": mode, "code": code, "head": head, "test_pairs": len(truth),
                        "mean_MAE": abs(mean - truth).mean() * scale,
                        "nearest_MAE": abs(nearest - truth).mean() * scale,
                        "median_MAE": abs(median - truth).mean() * scale,
                    })
        for code in ("nade", "nade_wide"):
            npz = folder / f"{code}_probabilities.npz"
            checkpoint = folder / f"{code}.pt"
            metrics_path = folder / f"{code}_metrics.csv"
            if not metrics_path.is_file():
                continue
            metrics = pd.read_csv(metrics_path).iloc[0]
            if npz.is_file():
                with np.load(npz, allow_pickle=False) as probabilities:
                    p = probabilities["test"]
            elif checkpoint.is_file():
                import torch
                p = torch.load(checkpoint, weights_only=True, map_location="cpu")["probabilities"]["test"].numpy()
            else:
                continue
            rows["ordinal_coverage"].append({
                **tag, "mode": "base", "code": code, "head": "local_end_to_end",
                **metrics[["NLL", "normalized_RPS", "ECE"]].to_dict(),
                "test_pairs": len(truth), **interval_coverage(p, level, truth),
            })
    for role, window in cohort["roles"].get("temporal_windows", {}).items():
        rows["temporal_windows"].append({**tag, "role": role, **window})


def confirmation_statistics(frame):
    out = []
    for (dataset, mode), group in frame.groupby(["dataset", "mode"]):
        lead = group[group.code == "lean"][["split", "native_RMSE", "test", "train"]]
        for code, scores in group[group.code != "lean"].groupby("code"):
            matched = lead.merge(scores[["split", "native_RMSE"]], on="split", validate="one_to_one",
                                 suffixes=("_lean", "_other"))
            differences = matched.native_RMSE_lean - matched.native_RMSE_other
            count = len(differences)
            if not count:
                continue
            center = differences.mean()
            sd = differences.std()
            ratio = (matched.test / matched.train).mean()
            width = (t.ppf(.975, count - 1) * sd * math.sqrt(1 / count + ratio)) if count > 1 else np.nan
            out.append({"dataset": dataset, "mode": mode, "against": code, "splits": count,
                        "matched_split_ids": ",".join(map(str, sorted(matched.split))),
                        "mean_RMSE_difference": center, "paired_sd": sd,
                        "corrected_low": center - width, "corrected_high": center + width,
                        "lean_wins": int((differences < 0).sum())})
    return pd.DataFrame(out)


def draw_confirmation(frame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = frame[(frame["mode"] == "base") & (frame.splits >= 2)]
    if shown.empty:
        return
    datasets = list(shown.dataset.unique())
    fig, axes = plt.subplots(1, len(datasets), squeeze=False, figsize=(5 * len(datasets), 3.5), layout="constrained")
    for axis, dataset in zip(axes[0], datasets, strict=True):
        values = shown[shown.dataset == dataset].sort_values("against")
        center = values.mean_RMSE_difference
        bounds = [center - values.corrected_low, values.corrected_high - center]
        axis.errorbar(center, values.against, xerr=bounds, fmt="o", color="#236d79", capsize=3)
        axis.axvline(0, color="0.35", lw=.9)
        axis.set(xlabel="Paired Base RMSE difference (Lean minus control)", title=dataset)
        axis.grid(axis="x", alpha=.2)
    for ext in ("pdf", "png"):
        fig.savefig(PUBLICATION / "figures" / f"referee_confirmation.{ext}", dpi=240)
    plt.close(fig)


def draw_comparison(frame, name, category, group, metric, y_label, use_log=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = list(frame.groupby(["dataset", "split"]))
    fig, axes = plt.subplots(1, len(panels), squeeze=False,
                             figsize=(5 * len(panels), 3.35), layout="constrained")
    for axis, ((dataset, split), values) in zip(axes[0], panels, strict=True):
        panel = values.pivot(index=category, columns=group, values=metric)
        panel = panel.rename(columns={"base": "Base", "shared": "Shared-SL", "bank_shared": "Shared-Full"})
        panel.plot.bar(ax=axis, color=["#2a697a", "#b36941", "#849359"][:len(panel.columns)],
                       edgecolor="#32414a", linewidth=.5, rot=0, logy=use_log)
        axis.set(xlabel="", ylabel=y_label, title=f"{dataset} · {split}")
        axis.grid(axis="y", alpha=.2)
    for ext in ("pdf", "png"):
        fig.savefig(PUBLICATION / "figures" / f"{name}.{ext}", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", required=True)
    q = parser.parse_args()
    datasets = set(q.datasets.split(","))
    NUMERICAL.mkdir(parents=True, exist_ok=True)
    for name in ("tables", "figures"):
        (PUBLICATION / name).mkdir(parents=True, exist_ok=True)
    rows = {name: [] for name in ("point_proposals", "complete_correction", "shared_acceptance",
                                  "ordinal_coverage", "decision_errors", "temporal_windows",
                                  "temporal_support_errors")}
    frames = {}
    availability = []
    for scope in ("reference", "confirmation", "time-free", "temporal"):
        root = WORK if scope == "reference" else WORK / "followup" / scope
        series = []
        for folder in sorted((root / "round2_runs").glob("*/*/*")):
            if folder.parts[-3] not in datasets or not (folder / "LOCK.json").is_file():
                continue
            if WORK.is_relative_to(OUTPUT):
                from nade_control import restore_probability_exports
                restore_probability_exports(folder)
            cohort_audit(folder, scope, rows)
            summary = json_file(folder / "cohort.json")
            point = pd.read_csv(folder / "round2_metrics.csv")
            point["test_digest"] = summary["test_digest"]
            point["test"] = summary["test"]
            point["train"] = summary["train"]
            series.append(point)
        if series:
            frames[scope] = pd.concat(series, ignore_index=True)
        if scope == "reference":
            continue
        split_ids = PLAN["confirmation_splits"] if scope == "confirmation" else [
            PLAN["time_audit_split"] if scope == "time-free" else PLAN["temporal_split"]]
        for dataset in sorted(datasets):
            applicable = dataset != "bookcrossing_case"
            for split in split_ids[:len(split_ids) if applicable else 1]:
                folder = root / "round2_runs" / dataset / str(split) / "primary"
                files = ("LOCK.json", "responses.npz", "ordinal_round2_probs.npz")
                missing = [name for name in files if not (folder / name).is_file()]
                if (folder / "LOCK.json").is_file():
                    lock = json_file(folder / "LOCK.json")
                    missing.extend(sorted(set(["lean", *PLAN["core_controls"]]) - lock["frozen_base"].keys()))
                availability.append({"study": scope, "dataset": dataset, "split": split if applicable else None,
                                     "status": "not_applicable" if not applicable else "pending" if missing else "complete",
                                     "missing": " ".join(missing) if applicable else ""})
    for dataset in sorted(datasets - {"bookcrossing_case"}):
        split = PLAN["kernel_audit_split"]
        root = WORK / "followup" / "confirmation" / "round2_runs" / dataset / str(split) / "primary"
        lock = json_file(root / "LOCK.json") if (root / "LOCK.json").is_file() else {"frozen_base": {}}
        missing = sorted(set(PLAN["kernel_controls"]) - lock["frozen_base"].keys())
        availability.append({"study": "kernels", "dataset": dataset, "split": split,
                             "status": "pending" if missing else "complete", "missing": " ".join(missing)})
        measures = WORK / "followup" / "confirmation" / "fit_resources" / dataset / str(split)
        missing_fits = [f"{name}.json" for name in ("bank", "lean", *PLAN["core_controls"])
                        if not (measures / f"{name}.json").is_file()]
        availability.append({"study": "isolated_training", "dataset": dataset, "split": split,
                             "status": "pending" if missing_fits else "complete", "missing": " ".join(missing_fits)})
        timing = WORK / "runtime" / dataset / str(PLAN["benchmark_split"]) / "isolated_query.csv"
        availability.append({"study": "runtime", "dataset": dataset, "split": PLAN["benchmark_split"],
                             "status": "complete" if timing.is_file() else "pending",
                             "missing": "" if timing.is_file() else timing.name})
    tables = {name: pd.DataFrame(value) for name, value in rows.items() if value}
    tables["study_coverage"] = pd.DataFrame(availability)
    for scope in ("confirmation", "time-free", "temporal"):
        if scope in frames:
            tables[f"{scope.replace('-', '_')}_point"] = frames[scope]
    if "confirmation" in frames:
        core = frames["confirmation"]
        stats = confirmation_statistics(core[core["mode"].isin(POINT_MODES)])
        tables["confirmation_paired"] = stats
        if not stats.empty:
            draw_confirmation(stats)
    if {"reference", "time-free"} <= frames.keys():
        keys = ["dataset", "split", "phase", "mode", "code", "test_digest"]
        cols = keys + ["native_RMSE", "native_MAE"]
        joined = frames["reference"][cols].merge(frames["time-free"][cols], on=keys,
                                                  suffixes=("_with_time", "_time_free"), validate="one_to_one")
        for score in ("RMSE", "MAE"):
            joined[f"delta_{score}"] = joined[f"native_{score}_time_free"] - joined[f"native_{score}_with_time"]
        tables["time_free_paired"] = joined
    if "shared_acceptance" in tables:
        by = ["study", "dataset", "phase", "mode", "code"]
        tables["shared_acceptance_summary"] = tables["shared_acceptance"].groupby(by, as_index=False).agg(
            opportunities=("accepted", "size"), accepted=("accepted", "sum"))
    timings = [pd.read_csv(p) for p in sorted((WORK / "runtime").glob("*/*/isolated_query.csv")) if p.parts[-3] in datasets]
    if timings:
        tables["isolated_query"] = pd.concat(timings, ignore_index=True)
        draw_comparison(tables["isolated_query"], "referee_isolated_query", "code", "mode",
                        "warm_median_sec", "Warm query latency (s, log scale)", use_log=True)
    isolated_fits = []
    for folder in sorted((WORK / "followup/confirmation/fit_resources").glob("*/*")):
        if folder.parts[-2] not in datasets:
            continue
        bank_path = folder / "bank.json"
        bank = json_file(bank_path) if bank_path.is_file() else {}
        for path in sorted(folder.glob("*.json")):
            if path.name == "bank.json":
                continue
            row = json_file(path)
            charge = bank.get("bank_sec") if row["requires_bank"] else 0.
            row.update(
                isolated_bank_sec=charge,
                isolated_bank_peak_rss_bytes=bank.get("peak_rss_bytes") if row["requires_bank"] else None,
                accounted_base_fit_sec=None if charge is None else row["head_with_frozen_bank_sec"] + charge,
            )
            isolated_fits.append(row)
    if isolated_fits:
        tables["isolated_training"] = pd.DataFrame(isolated_fits)
    if "temporal_support_errors" in tables:
        temporal = tables["temporal_support_errors"]
        shown = temporal[(temporal["mode"] == "base") & temporal.code.isin(["lean", "full", "anchor", "aemc"])]
        if not shown.empty:
            draw_comparison(shown, "referee_temporal_support", "code", "subset", "RMSE", "Test RMSE")
    for name, frame in tables.items():
        frame.to_csv(NUMERICAL / f"referee_{name}.csv", index=False)
    layout = {
        "confirmation_paired": ["dataset", "mode", "against", "splits", "mean_RMSE_difference", "lean_wins"],
        "time_free_paired": ["dataset", "mode", "code", "delta_RMSE", "delta_MAE"],
        "isolated_query": ["dataset", "code", "mode", "test_pairs", "warm_median_sec", "process_peak_rss_bytes"],
        "isolated_training": ["dataset", "code", "device", "head_with_frozen_bank_sec", "isolated_bank_sec",
                              "accounted_base_fit_sec", "peak_rss_bytes", "isolated_bank_peak_rss_bytes"],
        "decision_errors": ["study", "dataset", "phase", "split", "mode", "code", "head", "nearest_MAE", "median_MAE"],
    }
    for name, columns in layout.items():
        if name in tables and not tables[name].empty:
            path = PUBLICATION / "tables" / f"referee_{name}.tex"
            tables[name][columns].to_latex(path, index=False, escape=True, longtable=True,
                                          float_format=lambda x: f"{x:.6g}")
    manifest = OUTPUT / "PAPER_FOLLOWUP_MANIFEST.json"
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "datasets": sorted(datasets),
        "tables": {f"referee_{name}.csv": len(frame) for name, frame in tables.items()},
        "study_status_counts": tables["study_coverage"].status.value_counts().to_dict(),
    }, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    print(f"Exported {len(tables)} referee tables.", flush=True)


if __name__ == "__main__":
    main()
