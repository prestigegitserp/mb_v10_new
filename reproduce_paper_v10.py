#!/usr/bin/env python3
"""Run or replay the BHE-CF study and its referee follow-up."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "paper_reproduction"
DATASETS = {
    "ml-100k": ("u.data", "06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490"),
    "ml-1m": ("ratings.dat", "506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f"),
    "bookcrossing_case": ("ratings.tsv", "22847fc8aa0b49a569425714f24f66c338e2bca36c0c2d45215f85a7f9775b4f"),
}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "smoke", "download", "all", "complete", "supplement",
                                          "report", "report-followup", "revised-figures", "verify", "review", "legacy"), default="plan")
    parser.add_argument("--profile", choices=("lean", "paper"), default="paper")
    parser.add_argument("--datasets", "--dataset", default="all")
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output", type=Path, default=ROOT / "results_paper_revision")
    parser.add_argument("--replay-work", type=Path, help="Existing revision_work used by report and verify.")
    parser.add_argument("--historical-evidence", type=Path, help="Optional archived development CSV directory.")
    parser.add_argument("--legacy-run", type=Path, action="append", default=[])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--first-split", action="store_true", help="One Primary split per selected corpus.")
    parser.add_argument("--include-reconstruction", action="store_true", help="Add AutoRec and AEMC-NE to lean.")
    parser.add_argument("--review-checks", action="store_true")
    parser.add_argument("--study", choices=("all", "confirm", "kernels", "time-free", "temporal", "runtime"),
                        default="all", help="Select one follow-up when using --stage supplement.")
    parser.add_argument("--kernel-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--kernel-all-splits", action="store_true")
    parser.add_argument("--benchmark-pairs", type=int, default=8192,
                        help="Pairs per isolated query pass; use 0 for the entire fixed TEST cohort.")
    parser.add_argument("--numerical-data", type=Path,
                        help="Complete numerical_data directory for --stage revised-figures.")
    args = parser.parse_args()
    data = list(DATASETS) if args.datasets == "all" else args.datasets.split(",")
    if len(set(data)) != len(data) or set(data) - DATASETS.keys() or args.threads < 1 or args.benchmark_pairs < 0:
        parser.error("Use ml-100k,ml-1m,bookcrossing_case or all and a positive thread count.")
    if args.replay_work and args.stage not in ("report", "report-followup", "verify", "plan"):
        parser.error("--replay-work supports report, report-followup, verify, or plan.")
    if args.stage == "legacy" and not args.legacy_run:
        parser.error("--stage legacy requires --legacy-run.")
    if args.stage == "complete" and args.profile != "paper":
        parser.error("--stage complete requires --profile paper.")
    if args.numerical_data and args.stage != "revised-figures":
        parser.error("--numerical-data is used only by --stage revised-figures.")
    out = args.output.resolve()
    work = args.replay_work.resolve() if args.replay_work else out / "revision_work"
    data_root = args.data_root.resolve()
    env = os.environ.copy()
    inherited = [str(Path(p).resolve()) for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env.update(PYTHONPATH=os.pathsep.join([str(CODE), str(CODE/"scripts"), str(ROOT), *inherited]),
               BHE_PAPER_WORK=str(work), BHE_PAPER_OUTPUT=str(out), BHE_PAPER_DATA=str(data_root))
    if args.historical_evidence:
        env["BHE_PAPER_HISTORY"] = str(args.historical_evidence.resolve())
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = str(args.threads)

    def run(script, *flags):
        print("RUN", script, *flags, flush=True)
        subprocess.run([sys.executable, str(CODE/script), *map(str, flags)], cwd=ROOT, env=env, check=True)

    def check_data(selected):
        for ds in selected:
            name, expected = DATASETS[ds]
            source = data_root / ds / name
            if not source.is_file():
                raise FileNotFoundError(f"{source}. Use --stage download or --data-root.")
            if sha(source) != expected:
                raise ValueError(f"Dataset bytes differ from the study source: {source}")

    datasets = ",".join(data)
    extension = json.loads((CODE / "config/referee_extension.json").read_text())
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    plan = {
        "schema": 1, "profile": args.profile, "protocol": "aemc-paper", "training_device": "cpu",
        "git_commit": commit, "python_version": sys.version.split()[0],
        "datasets": {ds: DATASETS[ds][1] for ds in data}, "model_seeds": [11,29],
        "primary": {ds: ([9301,9302,9303] if ds=="bookcrossing_case" else [9101,9102,9103,9104,9105])
                    [:1 if args.first_split else None] for ds in data},
        "refit": {ds:[9101] for ds in data if ds!="bookcrossing_case" and not args.first_split},
        "confirmation": {ds:[9201] for ds in data if ds!="bookcrossing_case" and args.profile=="paper" and not args.first_split},
        "work_directory": str(work), "threads": args.threads,
        "config_sha256": {p.name:sha(p) for p in sorted((CODE/"config").glob("*.json"))},
        "referee_followup": {
            ds: {"confirmation": extension["confirmation_splits"][:1 if args.first_split else None],
                 "confirmation_controls": ["lean", *extension["core_controls"]],
                 "compact_kernel_comparators": extension["kernel_controls"],
                 "compact_kernel_splits": extension["confirmation_splits"][:1 if args.first_split else None]
                 if args.kernel_all_splits else [extension["kernel_audit_split"]],
                 "time_free": extension["time_audit_split"], "temporal": extension["temporal_split"],
                 "isolated_base_fit": extension["kernel_audit_split"],
                 "runtime": None if args.first_split else extension["benchmark_split"]}
            for ds in data if ds != "bookcrossing_case"
        },
    }
    if args.stage == "plan":
        print(json.dumps(plan, indent=2))
        return
    if args.stage == "smoke":
        return run("run_study.py","--profile","smoke","--threads",args.threads)
    if args.stage == "download":
        return run("download_data.py")
    out.mkdir(parents=True,exist_ok=True)
    if args.stage == "revised-figures":
        return run("scripts/rebuild_referee_paper.py", "--numerical", (args.numerical_data or out / "numerical_data").resolve(),
                   "--output", out)
    if args.stage == "report-followup":
        return run("scripts/referee_exports.py", "--datasets", datasets)
    if args.stage == "verify":
        verified = False
        if any((work / "round2_runs").glob("*/*/*/LOCK.json")):
            run("scripts/verify_round2.py","--output",out/"paper_integrity.json")
            verified = True
        for scope in ("confirmation", "time-free", "temporal"):
            directory = work / "followup" / scope / "round2_runs"
            if any(directory.glob("*/*/*/LOCK.json")):
                run("scripts/verify_round2.py", "--root", directory, "--output", out / f"integrity_{scope}.json")
                verified = True
        if not verified:
            raise FileNotFoundError(f"No locked cohorts in {work}.")
        return
    if args.stage in ("all", "complete"):
        from filelock import FileLock
        work.mkdir(parents=True,exist_ok=True)
        with FileLock(str(work/".study.lock"),timeout=0):
            check_data(data)
            path=out/"PAPER_REPRODUCTION_RUN.json"
            if path.exists():
                old=json.loads(path.read_text(encoding="utf8"))
                if (any(old.get(k)!=plan[k] for k in ("protocol","training_device"))
                        or any(plan["config_sha256"].get(name) != value
                               for name, value in old["config_sha256"].items())):
                    raise ValueError("Configuration changed. Use a new --output for independent provenance.")
                for key in ("datasets","primary","refit","confirmation","referee_followup"):
                    plan[key]={**old.get(key, {}),**plan[key]}
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(plan,indent=2)+"\n",encoding="utf8")
            tmp.replace(path)
            for ds in data:
                extra=["--first-split"] if args.first_split else []
                if args.include_reconstruction:
                    extra+=["--include-reconstruction"]
                if args.stage == "complete":
                    extra += ["--all-ordinal-treatments"]
                run("run_study.py","--profile",args.profile,"--dataset",ds,"--threads",args.threads,*extra)
            if args.review_checks or args.stage == "complete":
                run("scripts/reviewer_checks.py","--datasets",datasets,"--threads",args.threads)
    if args.stage == "review":
        run("scripts/reviewer_checks.py","--datasets",datasets,"--threads",args.threads)
    if args.stage in ("complete", "supplement"):
        check_data(ds for ds in data if ds != "bookcrossing_case")
        run("scripts/referee_extension.py", "--datasets", datasets, "--threads", args.threads,
            "--study", "all" if args.stage == "complete" else args.study, "--kernel-device", args.kernel_device,
            "--benchmark-pairs", args.benchmark_pairs,
            *(["--first-split"] if args.first_split else []),
            *(["--kernel-all-splits"] if args.kernel_all_splits else []))
    if args.stage in ("all","complete","report"):
        run("scripts/publish_paper.py","--profile",args.profile,"--datasets",datasets,
            *(["--first-split"] if args.first_split else []))
    for position, path in enumerate(args.legacy_run,1):
        run("scripts/legacy_extension.py","--run",path.resolve(),"--output",
            out/"legacy"/f"{position:02d}_{path.resolve().name}","--threads",args.threads)


if __name__ == "__main__":
    main()
