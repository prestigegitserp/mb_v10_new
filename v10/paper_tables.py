"""Manuscript-ready tables: one row per method, mean +/- SD over outer splits.

Written next to final_locked_test_all.csv:
  PAPER_TABLE.csv / PAPER_TABLE.md        TEST metrics (+ TRAIN/VAL RMSE) per method
  PAPER_REFERENCE_COMPARISON.csv          our TEST RMSE next to published numbers,
                                          with the protocol of each published number
Seeds are averaged inside each outer split first; the SD is across outer splits.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = (
    ("test_RMSE", "RMSE"), ("test_MAE", "MAE"), ("test_NMAE_range", "NMAE"),
    ("test_NDCG_testset@1", "NDCG@1"), ("test_NDCG_testset@5", "NDCG@5"),
    ("test_NDCG_testset@10", "NDCG@10"), ("test_NDCG_testset@50", "NDCG@50"),
    ("test_Precision_testset@10", "P@10"), ("test_Recall_testset@10", "R@10"),
    ("test_F1_trainThreshold_macro_user", "F1(user-mean thr.)"),
    ("test_Probability_NLL", "NLL"), ("test_RankedProbabilityScore", "RPS"),
    ("test_Brier_multiclass", "Brier"),
    ("train_RMSE", "TRAIN RMSE"), ("train_MAE", "TRAIN MAE"),
    ("val_RMSE", "VAL RMSE"), ("val_MAE", "VAL MAE"), ("train_wall_sec", "train sec"),
)

# Published numbers. Only values verified from the cited papers are listed.
# protocol: the data protocol under which the number was produced.
REFERENCES = [
    # AEMC-NE (Fan et al., ICLR 2024), Table 2: 90/10 random split, 5% of train for
    # tuning, 20 random splits; hidden 500/900/1000 (+200 element-wise), Adam.
    *[dict(source="AEMC-NE ICLR'24 Tab.2", protocol="aemc-paper", dataset=d, method=m, RMSE=v, pm=s)
      for m, vals in {
          "AEMC-NE": ((.8767, .0089), (.8248, .0024), (.7723, .0025)),
          "AutoRec": ((.8818, .0082), (.8291, .0021), (.7780, .0024)),   # "AEMC (AutoRec, reproduced)"
          "BiasMF": ((.911, None), (.845, None), (.803, None)),
      }.items() for d, (v, s) in zip(("ml-100k", "ml-1m", "ml-10m"), vals)],
    # AutoRec (Sedhain et al., WWW 2015): I-AutoRec, 90/10, 10% of train for tuning, 5 splits.
    dict(source="AutoRec WWW'15", protocol="autorec-paper", dataset="ml-1m", method="AutoRec", RMSE=.831, pm=.003),
    dict(source="AutoRec WWW'15", protocol="autorec-paper", dataset="ml-10m", method="AutoRec", RMSE=.782, pm=.003),
    # MBMF (Jiang, Li, Xu; arXiv 1807.05515, Tab. III): 50% historical / 50% present,
    # 10% of present = test fold, 5 folds, max 500 iterations. NOT the common protocol.
    *[dict(source="MBMF arXiv Tab.III (K=10/20/50 mean)", protocol="mbmf-historical-present",
           dataset=d, method=m, RMSE=v, pm=None)
      for d, m, v in (("jester", "MBMF-N", 4.6410), ("jester", "MBMF-C", 4.6760),
                      ("bookcrossing", "MBMF-N", 1.2620), ("bookcrossing", "MBMF-C", 1.1810))],
    # AEMC-NE Appendix F, Table 8 (single trial): TEST = ratings that went missing under
    # MCAR (p=0.10) or MNAR (p(r)=sigmoid(r)-0.15). "AEMC" in the paper = AutoRec.
    *[dict(source="AEMC-NE ICLR'24 Tab.8 (1 trial)", protocol=p, dataset=d, method=m, RMSE=v, pm=None)
      for d, p, autorec, aemcne in (("ml-100k", "aemc-mcar", .886, .878), ("ml-100k", "aemc-mnar", .988, .920),
                                    ("ml-1m", "aemc-mcar", .828, .825), ("ml-1m", "aemc-mnar", .902, .853),
                                    ("ml-10m", "aemc-mcar", .780, .773), ("ml-10m", "aemc-mnar", .830, .815))
      for m, v in (("AutoRec", autorec), ("AEMC-NE", aemcne))],
]

# Published numbers of the other metrics the competitor papers report
# (metric = label used in PAPER_TABLE; F1 as a fraction, not a percentage).
METRIC_REFERENCES = [
    # AEMC-NE Appendix E, Table 7: NDCG@k on each user's held-out rated items.
    *[dict(source="AEMC-NE ICLR'24 Tab.7", protocol="aemc-paper", dataset=d, method=m, metric=f"NDCG@{k}",
           value=v, pm=s)
      for d, m, values in (
          ("ml-100k", "AutoRec", ((.9059, .0041), (.9313, .0020), (.9451, .0013), (.9678, .0010))),
          ("ml-100k", "AEMC-NE", ((.9106, .0054), (.9328, .0025), (.9462, .0014), (.9686, .0009))),
          ("ml-1m", "AutoRec", ((.9197, .0019), (.9325, .0009), (.9441, .0006), (.9678, .0004))),
          ("ml-1m", "AEMC-NE", ((.9222, .0013), (.9339, .0007), (.9446, .0006), (.9681, .0003))))
      for k, (v, s) in zip((1, 5, 10, 50), values)],
    # MBMF arXiv Table III (mean over K=10/20/50): MAE and F1 with each user's mean rating as threshold.
    *[dict(source="MBMF arXiv Tab.III", protocol="mbmf-historical-present", dataset=d, method=m, metric=k,
           value=v, pm=None)
      for d, m, k, v in (("jester", "MBMF-N", "MAE", 3.7450), ("jester", "MBMF-C", "MAE", 3.8030),
                         ("jester", "MBMF-N", "F1(user-mean thr.)", .6563),
                         ("jester", "MBMF-C", "F1(user-mean thr.)", .6424),
                         ("bookcrossing", "MBMF-C", "MAE", .7825),
                         ("bookcrossing", "MBMF-N", "F1(user-mean thr.)", .8632))],
]


def _fmt(mean, sd, digits=4):
    if not np.isfinite(mean):
        return ""
    return f"{mean:.{digits}f}" + (f" ± {sd:.{digits}f}" if np.isfinite(sd) else "")


def variant_label(method, config_key):
    """Name a selected model variant explicitly (e.g. 'Method7 (+AR context)')."""
    try:
        config = json.loads(config_key).get("config", {})
    except (TypeError, ValueError, AttributeError):
        return method
    if isinstance(config, dict) and config.get("autorec_context"):
        return f"{method} (+AR context)"
    return method


def write_benchmark_gaps(root, runs, table, protocol, *, refit_coverage=None):
    keys = ['dataset', 'split_seed', 'model_seed']
    metrics = [col for col in ('test_RMSE', 'test_MAE') if col in runs]
    if not set(keys + ['method']) <= set(runs) or not metrics:
        return
    if runs.duplicated(keys + ['method']).any():
        raise ValueError('Expected one locked result per method, split and model seed')
    cohort_hashes = ('test_pair_sha256', 'test_labels_sha256')
    hashes = [col for col in cohort_hashes if col in runs]
    method_counts = runs.groupby(['dataset', 'method']).size()
    comparisons = []
    for baseline in ('AEMC-NE', 'AutoRec', 'MF', 'BiasMF', 'MBMF-F', 'MBMF-C', 'MBMF-N'):
        ref = runs[runs.method.eq(baseline)][keys + metrics + hashes]
        if ref.empty:
            continue
        paired = runs.loc[~runs.method.eq(baseline), keys + ['method'] + metrics + hashes].merge(
            ref, on=keys, suffixes=('', '_baseline'), validate='many_to_one')
        for col in hashes:
            both = paired[col].notna() & paired[col + '_baseline'].notna()
            if not paired.loc[both, col].eq(paired.loc[both, col + '_baseline']).all():
                raise ValueError(f'TEST cohort mismatch with {baseline}')
        for col in metrics:
            paired['delta_' + col] = paired[col] - paired[col + '_baseline']
        delta_cols = ['delta_' + col for col in metrics]
        for (dataset, method), group in paired.groupby(['dataset', 'method']):
            outer = group.groupby('split_seed')[delta_cols].mean()
            verified = {col for col in hashes if group[col].notna().all()
                        and group[col + '_baseline'].notna().all()}
            row = dict(dataset=dataset, method=method, baseline=baseline, protocol=protocol,
                       paired_runs=len(group), paired_splits=len(outer),
                       method_runs=int(method_counts.loc[dataset, method]),
                       baseline_runs=int(method_counts.loc[dataset, baseline]),
                       paired_test_hashes_verified=set(cohort_hashes) <= verified)
            for col in delta_cols:
                row.update({col + '_mean': outer[col].mean(), col + '_sd': outer[col].std(),
                            col + '_wins': int(outer[col].lt(0).sum())})
            comparisons.append(row)
    targets = pd.DataFrame(REFERENCES)
    targets = targets.loc[targets.method.eq('AEMC-NE'), ['dataset', 'RMSE', 'pm', 'source']]
    if 'RMSE mean' in table:
        gaps = table[['dataset', 'method', 'outer_splits', 'RMSE mean']].merge(targets, on='dataset')
        gaps = gaps.rename(columns={'RMSE': 'published_AEMC_RMSE', 'pm': 'published_plusminus'})
        gaps['gap_to_published_RMSE'] = gaps['RMSE mean'] - gaps.published_AEMC_RMSE
        gaps['protocol'] = protocol
        gaps['reference_protocol'] = 'aemc-paper'
        gaps['matches_reference_split_protocol'] = protocol.removesuffix('+refit') == 'aemc-paper'
        gaps['matches_reference_training_roles'] = protocol == 'aemc-paper' and not refit_coverage
        gaps['published_split_count'] = 20
        gaps['phase'] = 'refit' if refit_coverage else 'primary'
        if refit_coverage:
            gaps['refit_coverage'] = refit_coverage
    else:
        gaps = pd.DataFrame()
    for name, frame in [('PAIRED_BASELINES.csv', pd.DataFrame(comparisons)), ('PUBLISHED_TARGET_GAPS.csv', gaps)]:
        if not frame.empty:
            frame.to_csv(root / name, index=False)
            tables = root / 'publication' / 'tables'
            tables.mkdir(parents=True, exist_ok=True)
            frame.to_csv(tables / name.lower(), index=False)


def build(root, runs, protocol="common", *, coverage=None):
    root = Path(root)
    runs = runs.copy()
    # One row per method (per-split selection is part of the method); a named
    # variant chosen by validation is disclosed in its own column.
    variant_use = {}
    if 'selected_search_job' in runs:
        for method, frame in runs.groupby('method'):
            tags = frame.dropna(subset=['selected_search_job'])
            counts = tags.groupby('selected_search_job').split_seed.nunique()
            variant_use[method] = ', '.join(f'{tag.removesuffix("__" + method)} {count}/{frame.split_seed.nunique()}'
                                           for tag, count in counts.items())
    elif "config_key" in runs:
        labels = pd.Series([variant_label(m, k) for m, k in zip(runs.method, runs.config_key)], index=runs.index)
        for method, frame in runs.assign(_label=labels).groupby("method"):
            used = frame.loc[frame._label != method].split_seed.nunique()
            if used:
                name = frame.loc[frame._label != method, "_label"].iloc[0][len(method):].strip(" ()")
                variant_use[method] = f"{name} in {used}/{frame.split_seed.nunique()} splits"
    available = [(c, label) for c, label in METRICS if c in runs and runs[c].notna().any()]
    numeric = [c for c, _ in available]
    outer = runs.groupby(["dataset", "method", "split_seed"])[numeric].mean().reset_index()
    rows = []
    md = [f'Refit coverage is {coverage}. See `REFIT_REPORT_STATUS.json`.', ''] if coverage else []
    for (dataset, method), frame in outer.groupby(["dataset", "method"]):
        row = dict(dataset=dataset, method=method, protocol=protocol, selected_variant=variant_use.get(method, ""),
                   outer_splits=int(frame.split_seed.nunique()),
                   seeds_per_split=int(runs[(runs.dataset == dataset) & (runs.method == method)]
                                       .groupby("split_seed").size().max()))
        for column, label in available:
            values = frame[column].astype(float).dropna()
            row[label + " mean"] = values.mean() if len(values) else np.nan
            row[label + " sd"] = values.std(ddof=1) if len(values) > 1 else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table = table.sort_values(["dataset", "RMSE mean"] if "RMSE mean" in table else ["dataset"])
    table.to_csv(root / "PAPER_TABLE.csv", index=False)
    write_benchmark_gaps(root, runs, table, protocol, refit_coverage=coverage)
    shown = [label for _, label in available if label not in ("train sec",)]
    for dataset, block in table.groupby("dataset"):
        best = block["RMSE mean"].min() if "RMSE mean" in block else np.nan
        md += [f"### {dataset} — protocol `{protocol}` (TEST unless marked; mean ± SD over "
               f"{int(block.outer_splits.max())} outer split(s))", "",
               "| Method | " + " | ".join(shown) + " |", "|---" * (len(shown) + 1) + "|"]
        for _, r in block.iterrows():
            cells = []
            for label in shown:
                cell = _fmt(r.get(label + " mean", np.nan), r.get(label + " sd", np.nan))
                if label == "RMSE" and np.isfinite(best) and r.get("RMSE mean") == best:
                    cell = f"**{cell}**"
                cells.append(cell)
            name = r.method + (f" ({r.selected_variant})" if r.get("selected_variant") else "")
            md.append(f"| {name} | " + " | ".join(cells) + " |")
        md.append("")
    md.append("NDCG/P/R are computed on each user's held-out rated items (test-set ranking, as in "
              "AEMC-NE Appendix E), not full-catalog retrieval. NMAE = MAE / rating range.")
    if 'selection_scope' in runs:
        transferred = runs.selection_scope.eq('screening_transfer').sum()
        md.append(f'\nConfiguration transferred from a screening split for {transferred}/{len(runs)} fitted runs.')
    (root / "PAPER_TABLE.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    refs = pd.DataFrame(REFERENCES)
    merged = []
    for _, ref in refs.iterrows():
        ours = table[(table.dataset == ref.dataset) & (table.method == ref.method)]
        if ours.empty:
            continue
        o = ours.iloc[0]
        merged.append(dict(dataset=ref.dataset, method=ref.method, published_RMSE=ref.RMSE,
                           published_pm=ref.pm, published_protocol=ref.protocol, source=ref.source,
                           our_protocol=protocol, our_RMSE=o.get("RMSE mean"), our_sd=o.get("RMSE sd"),
                           our_outer_splits=o.outer_splits, difference=o.get("RMSE mean") - ref.RMSE,
                           # "+refit" = same split protocol, final model trained on TRAIN+VAL
                           same_protocol=bool(ref.protocol == protocol.split("+")[0] and ref.method != 'BiasMF'),
                           evaluation_stage='refit' if protocol.endswith('+refit') else 'primary',
                           coverage=coverage, score_is_descriptive=True))
    if merged:
        pd.DataFrame(merged).to_csv(root / "PAPER_REFERENCE_COMPARISON.csv", index=False)
    others = []
    for ref in METRIC_REFERENCES:
        ours = table[(table.dataset == ref["dataset"]) & (table.method == ref["method"])]
        column = ref["metric"] + " mean"
        if ours.empty or column not in ours:
            continue
        o = ours.iloc[0]
        others.append(dict(dataset=ref["dataset"], method=ref["method"], metric=ref["metric"],
                           published=ref["value"], published_pm=ref["pm"], published_protocol=ref["protocol"],
                           source=ref["source"], our_protocol=protocol, ours=o.get(column),
                           our_sd=o.get(ref["metric"] + " sd"), our_outer_splits=o.outer_splits,
                           difference=o.get(column) - ref["value"],
                           same_protocol=bool(ref["protocol"] == protocol.split("+")[0])))
    if others:
        pd.DataFrame(others).to_csv(root / "PAPER_REFERENCE_OTHER_METRICS.csv", index=False)
    return table
