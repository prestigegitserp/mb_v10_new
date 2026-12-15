#!/usr/bin/env python3
"""Copy existing MBMF analysis artifacts without running any models.

Each input can be a run folder (--output), a dataset folder inside a run, or
the parent of several run folders. Only the Python standard library is needed.
"""

import argparse
import csv
import json
import os
import re
import shutil
import zipfile
from itertools import count
from pathlib import Path

from paper_reproduction import collect_revision


DATASETS = ("ml-100k", "ml-1m", "ml-10m", "jester", "bookcrossing", "synthetic")
VERSIONS = ('10.0.0', '10.0.3', '10.0.4', '10.0.5', '10.0.6', '10.0.7', '10.0.8', '10.0.9', '10.0.10', '10.0.11')
RESULT_FILES = (
    "RUN_SETTINGS_*.json", "RUN_SETTINGS_*.md", "PAPER_TABLE.csv", "PAPER_TABLE.md",
    "PAPER_REFERENCE_*.csv", "final_*.csv", "final_*.json", "PAPER_OUTPUTS.md",
    "MANUSCRIPT_CHECKLIST.*", "V8_VALIDATION_AUDIT.json", "V8_STUDY_MODE.json",
    "V8_PAPER_OUTPUTS.json", "V8_ENVIRONMENT.json", "dataset_manifest.json",
    "PAIRED_BASELINES.csv", "PUBLISHED_TARGET_GAPS.csv",
)
REPORT_TABLES = (
    "epoch_history.csv", "auxiliary_phase_history.csv", "training_budget.csv",
    "candidate_resources.csv", "phase_and_execution_diagnostics.csv",
    "conditional_errors.csv", "absolute_error_ecdf.csv", "residual_histogram.csv",
    "point_prediction_calibration.csv", "probability_coverage.csv",
    "selected_configurations.csv", "paper_reference_comparison.csv",
    "recomputed_prediction_metrics.csv", "baseline_fidelity.csv",
    "outer_split_means.csv", "selected_rmse_panel.csv", "plot_*.csv",
    "search_budget.csv", "search_parameter_coverage.csv", "selection_trace.csv",
    "hyperparameter_sensitivity.csv", "study_summary.csv", "study_configurations.csv",
    "paired_baselines.csv", "published_target_gaps.csv", "refit*.csv",
    "ridge_coefficients.csv", "ridge_fit_summary.csv", "validation_ridge_paths.csv", "train_feature_folds.csv",
    "kernel_training_folds.csv", "factor_training_paths.csv", "router_strength_path.csv",
    "native_response_grid.csv", "validation_role_coverage.csv",
)
AGGREGATES = {
    "main": "main/locked_test_runs.csv",
    "search": "search/hyperparameter_validation_all.csv",
    "final": "final_locked_test_all.csv",
    "refit": "refit/refit_locked_test_all.csv",
    "ablations": "ablations/ablation_locked_test_runs.csv",
    "lossweights": "lossweights/LOSS_WEIGHT_PROTOCOL.json",
    "lossstudy": "lossstudy/loss_coefficient_validation.csv",
    "optimize": "optimize/OPTIMIZATION_SUMMARY.csv",
    "kstudy": "kstudy/all_fixed_k_locked_runs.csv",
    "sparsity": "sparsity/SPARSITY_PROTOCOL.json",
    "calibration": "calibration/calibration_locked_test_runs.csv",
    "convergence": "convergence/publication/tables/study_all_runs.csv",
    "synthetic_density": "synthetic_density/all_density_runs.csv",
    "ensemble": "ensemble/ensemble_locked_test_runs.csv",
}
JOB_SCORES = ("candidate_validation_runs.csv", "locked_test_runs.csv")
PRUNED_DIRS = {"attempts", "recovery", "cache", "checkpoints", "predictions",
               "publication", "figures", "id_maps", "per_pair"}


def discover_runs(source):
    """Return (study root, dataset folder) pairs from one user input."""
    if not source.is_dir():
        raise ValueError(f"Input folder not found: {source}")

    def has_output(folder):
        if not folder.is_dir() or (folder / "V10_RECIPE.json").is_file():
            return False
        markers = ("main", "search", "final", "refit", "ablations", "publication", "temporal",
                   "MANUSCRIPT_CHECKLIST.json", "PAPER_TABLE.csv", "final_locked_test_all.csv")
        return any((folder / name).exists() for name in markers) or any(folder.glob("RUN_SETTINGS_*"))

    def datasets_at(root):
        root = root.resolve()
        return [(root, root / name) for name in DATASETS if has_output(root / name)]

    direct = datasets_at(source)
    if direct:
        return direct
    if source.name in DATASETS and has_output(source):
        return [(source.parent, source)]
    found = [run for child in sorted(source.iterdir()) if child.is_dir() for run in datasets_at(child)]
    if not found:
        raise ValueError(f"No V10 dataset outputs found in {source} or its immediate run folders")
    return found


def select_run_files(root, datasets, tables_only, include_predictions=False):
    selected = set()

    def add(directory, patterns):
        for pattern in patterns:
            for path in directory.glob(pattern):
                if path.is_file() and root in path.resolve().parents:
                    selected.add(path)

    def figures(directory):
        add(directory, ("FIGURE_PROVENANCE.json", "*.csv"))
        if tables_only:
            return
        by_stem = {}
        for extension in (".svg", ".pdf", ".png"):
            for path in directory.glob(f"*{extension}"):
                if path.is_file() and root in path.resolve().parents:
                    by_stem[path.stem] = path
        selected.update(by_stem.values())

    def report(directory):
        publication = directory / "publication"
        add(publication, ("*MANIFEST.json",))
        add(publication / "tables", REPORT_TABLES)
        add(publication / "tables" / "candidate_fits", REPORT_TABLES)
        if not tables_only:
            add(directory, ("*.xlsx", "*.ods"))
            add(publication, ("*.xlsx", "*.ods"))
        figures(publication / "figures")
        figures(publication / "figures" / "candidate_fits")
        figures(directory / "figures")
        figures(directory / "audit_figures")

    def jobs(scope, stage, aggregate):
        stage_name = stage.name
        winners = set()
        winner_file = stage / "validation_winners.csv"
        if stage_name == "search" and winner_file.is_file():
            with winner_file.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("scan_job"):
                        winners.add(re.sub(r"[^a-zA-Z0-9_.=-]", "_", row["scan_job"]))
        sampled = set()
        complete_table = (scope / aggregate).is_file()
        for directory, children, names in os.walk(stage):
            children[:] = sorted(name for name in children if name not in PRUNED_DIRS)
            if "V8_JOB_STATUS.json" not in names and not set(JOB_SCORES).intersection(names):
                continue
            job = Path(directory)
            add(job, ("V8_JOB_STATUS.json", "V8_PROTOCOL_*.json"))
            if not complete_table:
                add(job, JOB_SCORES)
            state_path = job / "V8_JOB_STATUS.json"
            try:
                status = json.loads(state_path.read_text(encoding="utf-8")).get("status")
            except (OSError, ValueError, AttributeError):
                status = None
            if status in {"FAILED", "REPORT_FAILED", "RUNNING", "REPORT_PENDING"}:
                add(job, (*JOB_SCORES, "V8_JOB_PROCESS.json", "V8_SPLIT_CACHE.json", "*.log"))
            relative = job.relative_to(stage).parts
            key = relative[0] if stage_name in {"final", "refit"} and relative else stage_name
            inspect_job = key not in sampled or job.name in winners or status in {"FAILED", "REPORT_FAILED"}
            if inspect_job:
                sampled.add(key)
                add(job, ("V8_ENVIRONMENT.json", "dataset_manifest.json", "config.json",
                          "BASELINE_FIDELITY.*", "V8_EPOCH_METRICS.csv", "training_histories.json",
                          "mechanisms/*/DEVICE_AND_STORAGE.json"))

    add(root, ("V10_RECIPE.json", "V10_RECIPE_RUNS.jsonl", "*.log"))
    if not tables_only:
        add(root, ("*.xlsx", "*.ods"))
    availability = {}
    for dataset in sorted(datasets):
        scopes = [dataset]
        if (dataset / "temporal").is_dir():
            scopes.append(dataset / "temporal")
        for scope in scopes:
            add(scope, RESULT_FILES)
            report(scope)
            aggregates = dict(AGGREGATES)
            for stage in scope.glob("ablations_matched_K_*"):
                if stage.is_dir():
                    aggregates[stage.name] = f"{stage.name}/ablation_locked_test_runs.csv"
            availability[scope.relative_to(root).as_posix()] = {
                stage: (scope / path).is_file() for stage, path in aggregates.items()
            }
            for side in ('primary', 'refit'):
                paired = scope/'paired_response'/side
                paired_manifest = paired/'PAIRED_RESPONSE_MANIFEST.json'
                availability[scope.relative_to(root).as_posix()]['paired_response_'+side] = paired_manifest.is_file()
                if paired_manifest.is_file():
                    add(paired, ('README.md', '*MANIFEST.json'))
                    add(paired/'tables', ('*.csv',))
                    add(paired/'fits', ('FROZEN_RESPONSE_FIT_*.json',))
                    if not tables_only:
                        add(paired, ('*.xlsx',))
                    figures(paired/'figures')
            for stage_name, aggregate in aggregates.items():
                stage = scope / stage_name
                if not stage.is_dir():
                    continue
                add(stage, ("*.csv", "*.json", "*.md", "*.jsonl"))
                report(stage)
                jobs(scope, stage, aggregate)
            if include_predictions:
                for phase in ("final", "refit"):
                    for pattern in ("predictions/*.npz", "V8_PROTOCOL_*.json"):
                        for path in (scope / phase).rglob(pattern):
                            if path.is_file() and root in path.resolve().parents:
                                selected.add(path)
            add(scope, ("kstudy/K_*/locked_test_runs.csv", "sparsity/keep_*/locked_test_runs.csv",
                        "synthetic_density/density_*/locked_test_runs.csv",
                        "convergence/publication/tables/study_all_runs.csv"))
    return sorted(selected), availability


def new_directory(requested):
    """Keep any earlier collection intact when using the same output name again."""
    candidate = requested
    for number in count(2):
        try:
            candidate.mkdir(parents=True)
            return candidate
        except FileExistsError:
            candidate = requested.with_name(f"{requested.name}_{number}")


def copy_run(root, datasets, destination, tables_only, include_predictions=False):
    sources, availability = select_run_files(root, datasets, tables_only, include_predictions)
    copied, failures = [], []
    for source in sources:
        relative = source.relative_to(root)
        target = destination / relative
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied.append({"path": relative.as_posix(), "bytes": target.stat().st_size})
        except OSError as error:
            target.unlink(missing_ok=True)
            failures.append({"path": relative.as_posix(), "error": str(error)})
    total = sum(item["bytes"] for item in copied)
    print(f"{destination}: {len(copied)} files, {total / 1_000_000:.2f} MB")
    for error in failures:
        print(f"  Copy failed: {error['path']} ({error['error']})")
    return {"source": str(root), "destination": str(destination), "aggregate_files_present": availability,
            "files": copied, "copy_errors": failures, "bytes": total}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    options = {f'v{version}': 'v' + version.replace('.', '') for version in VERSIONS}
    for version, flag in options.items():
        parser.add_argument(f'--{flag}', action='append', type=Path, default=[], metavar='FOLDER',
                            help=f'{version} run or results folder. Repeat for more folders.')
    parser.add_argument("--output", type=Path, default=Path("v10_analysis_copy"), metavar="FOLDER",
                        help="Destination folder (default: ./v10_analysis_copy).")
    parser.add_argument("--tables-only", action="store_true", help="Copy data, logs and metadata only.")
    parser.add_argument("--paper-repro", type=Path, action="append", default=[])
    parser.add_argument("--paper-work", type=Path, help="Alternate revision_work for one report-only replay.")
    parser.add_argument("--paper-history", type=Path, help="Historical-evidence directory to include in the archive.")
    parser.add_argument("--paper-archive", choices=("summary", "replay", "resume"), default="summary",
                        help="Replay adds audit pairs. Resume also adds training caches/checkpoints/recovery.")
    parser.add_argument("--include-paper-pairs", action="store_true", help="Include manuscript and legacy extension NPZ arrays.")
    parser.add_argument("--include-paper-checkpoints", action="store_true", help="Include final manuscript checkpoints.")
    parser.add_argument("--include-predictions", action="store_true", help="Include original locked final/refit NPZ archives.")
    parser.add_argument("--zip", action="store_true", help="ZIP the selected collection.")
    args = parser.parse_args(argv)
    if not args.paper_repro and not any(getattr(args, flag) for flag in options.values()):
        parser.error("Supply --paper-repro FOLDER or a versioned study folder.")
    papers = set()
    studies = {}
    try:
        for version, flag in options.items():
            for folder in getattr(args, flag):
                source = folder.expanduser().resolve()
                if version in ("v10.0.10", "v10.0.11") and collect_revision.is_study(source):
                    papers.add(source)
                else:
                    for root, dataset in discover_runs(source):
                        studies.setdefault((version,root),set()).add(dataset)
        for folder in args.paper_repro:
            matches = collect_revision.discover(folder.expanduser().resolve())
            if not matches:
                raise ValueError(f"No manuscript outputs at {folder}")
            papers.update(matches)
        paper_work = args.paper_work.expanduser().resolve() if args.paper_work else None
        paper_history = args.paper_history.expanduser().resolve() if args.paper_history else None
        if paper_work and len(papers) != 1:
            raise ValueError("--paper-work requires exactly one paper result directory.")
        if paper_history and (not paper_history.is_dir() or not papers):
            raise ValueError("--paper-history requires an existing directory and at least one paper result.")
        if args.paper_archive != "summary" and not papers:
            raise ValueError("--paper-archive replay/resume requires a paper result directory.")
        output = args.output.expanduser().resolve()
        sources = {root for _,root in studies} | papers | {p for p in (paper_work, paper_history) if p}
        if any(output == root or root in output.parents for root in sources):
            raise ValueError("Choose a destination outside the selected run folders.")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    output = new_directory(output)
    results = []
    for (version, root), datasets in studies.items():
        target = new_directory(output / version / root.name)
        record = copy_run(root, datasets, target, args.tables_only, args.include_predictions)
        results.append({"version": version, **record})
    for root in sorted(papers):
        target = new_directory(output / "paper_reproduction" / root.name)
        try:
            results.append(collect_revision.collect(root,paper_work or root/"revision_work",target,
                tables_only=args.tables_only,pairs=args.include_paper_pairs or args.paper_archive != "summary",
                checkpoints=args.include_paper_checkpoints or args.paper_archive == "resume",
                resume=args.paper_archive == "resume", history=paper_history))
        except OSError as error:
            parser.error(str(error))
    total = sum(result["bytes"] for result in results)
    manifest = output / "COLLECTION_MANIFEST.json"
    manifest.write_text(json.dumps({"runs": results, "total_bytes": total}, ensure_ascii=False,
                                   indent=2) + "\n", encoding="utf-8")
    print(f"Total: {total / 1_000_000:.2f} MB | {manifest}")
    failed = any(result["copy_errors"] or not result["files"] for result in results)
    if args.zip and not failed:
        target = output.with_name(output.name+".zip")
        for number in count(2):
            if not target.exists():
                break
            target = output.with_name(f"{output.name}_{number}.zip")
        with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
            for path in sorted(output.rglob("*")):
                if path.is_file():
                    archive.write(path,path.relative_to(output).as_posix())
        print(f"ZIP: {target}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
