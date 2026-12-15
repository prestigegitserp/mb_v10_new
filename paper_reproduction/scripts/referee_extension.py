"""Run the frozen confirmation suite and the targeted referee diagnostics."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from filelock import FileLock

from study_paths import ARTIFACT, WORK


PLAN_PATH = ARTIFACT / "config/referee_extension.json"
PLAN = json.loads(PLAN_PATH.read_text())
STUDIES = ("confirm", "kernels", "time-free", "temporal", "runtime")


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def root_for(study):
    return WORK / "followup" / study


def run_script(script, arguments, extra_env=None):
    command = [sys.executable, str(ARTIFACT / "scripts" / script), *map(str, arguments)]
    subprocess.run(command, cwd=ARTIFACT, env={**os.environ, **(extra_env or {})}, check=True)


def run_cohort(dataset, split, scope, controls, threads, kernel_device):
    workspace = root_for(scope)
    workspace.mkdir(parents=True, exist_ok=True)
    specification = workspace / "FOLLOWUP_PLAN.json"
    expected = {
        "study": scope,
        "split_plan_sha256": hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest(),
    }
    if specification.exists():
        existing = json.loads(specification.read_text())
        if any(existing.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{specification} differs from this run. Use a new --output.")
    if not specification.exists():
        atomic_json(specification, expected)
    design = "random" if scope == "confirmation" else scope
    env = {"BHE_PAPER_WORK": str(workspace), "BHE_PAPER_COHORT": design,
           "BHE_KERNEL_DEVICE": kernel_device}
    if scope == "time-free":
        env["BHE_REUSE_RECON_WORK"] = str(WORK)
    started = time.perf_counter()
    root = workspace / "round2_runs" / dataset / str(split) / "primary"
    if set(controls).intersection(PLAN["kernel_controls"]):
        root.mkdir(parents=True, exist_ok=True)
        configuration = root / "KERNEL_EXECUTION.json"
        if configuration.exists() and json.loads(configuration.read_text())["device"] != kernel_device:
            raise ValueError(f"{configuration} defines the already selected kernel device for this split.")
        if not configuration.exists():
            atomic_json(configuration, {"device": kernel_device})
    lock_path = root / "LOCK.json"
    ready = False
    if lock_path.is_file() and all((root / name).is_file() for name in ("responses.npz", "round2_metrics.csv")):
        ready = set(controls).issubset(json.loads(lock_path.read_text())["frozen_base"])
    if scope == "confirmation" and split == PLAN["kernel_audit_split"] and not ready:
        run_script("profile_base_fits.py", (dataset, split, "--threads", threads,
                                           "--controls", ",".join(controls)), env)
    run_script("lean_round2.py", (dataset, split, "--threads", threads, "--controls", ",".join(controls)), env)
    run_script("round2_prob.py", ("--dataset", dataset, "--split", split, "--phase", "primary",
                                "--all-treatments"), env)
    run_script("rounding_actions.py", ("--dataset", dataset, "--split", split, "--phase", "primary"), env)
    if not (root / "FOLLOWUP_WALL_TIME.json").exists():
        atomic_json(root / "FOLLOWUP_WALL_TIME.json", {
            "dataset": dataset, "split": split, "study": scope, "threads": threads,
            "seconds_including_cache_hits": time.perf_counter() - started, "controls": controls,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", required=True)
    parser.add_argument("--study", choices=("all", *STUDIES), default="all")
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--kernel-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--kernel-all-splits", action="store_true")
    parser.add_argument("--first-split", action="store_true")
    parser.add_argument("--benchmark-pairs", type=int, default=8192)
    q = parser.parse_args()
    if q.first_split and q.study == "runtime":
        parser.error("The isolated benchmark uses the saved 9201 reference model.")
    datasets = [ds for ds in q.datasets.split(",") if ds in {"ml-100k", "ml-1m"}]
    wanted = set(STUDIES if q.study == "all" else (q.study,))
    splits = PLAN["confirmation_splits"][:1] if q.first_split else PLAN["confirmation_splits"]
    WORK.mkdir(parents=True, exist_ok=True)
    with FileLock(str(WORK / ".followup.lock"), timeout=0):
        for dataset in datasets:
            if wanted & {"confirm", "kernels"}:
                # The kernel comparisons share the same trained cores and roles.
                active = splits if "confirm" in wanted or q.kernel_all_splits else [PLAN["kernel_audit_split"]]
                for split in active:
                    codes = PLAN["core_controls"].copy()
                    if "kernels" in wanted and (q.kernel_all_splits or split == PLAN["kernel_audit_split"]):
                        codes.extend(PLAN["kernel_controls"])
                    run_cohort(dataset, split, "confirmation", codes, q.threads, q.kernel_device)
            for scope, key in (("time-free", "time_audit_split"), ("temporal", "temporal_split")):
                if scope in wanted:
                    run_cohort(dataset, PLAN[key], scope, PLAN["core_controls"], q.threads, q.kernel_device)
            if "runtime" in wanted and not q.first_split:
                run_script("isolated_timing.py", (
                    dataset, "--split", PLAN["benchmark_split"], "--threads", min(q.threads, 2),
                    "--pairs", q.benchmark_pairs,
                ))
        run_script("referee_exports.py", ("--datasets", q.datasets))


if __name__ == "__main__":
    main()
