"""Use the required confirmation fits to measure isolated Base training costs."""

import argparse
import json
import os
import subprocess
import sys
import time

import torch

from isolated_timing import peak_rss_bytes
from lean_round2 import R2, lean_train, save
from run_fresh import (
    auxiliary_predictions, bank_cache, baseline_train, cfg_for, make_data,
    neural_train, slices, train_ridge,
)
from study_paths import WORK


INDEPENDENT = {"autorec", "aemc", "sparsefc_local", "glocalk_local"}


def write(path, row):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def worker(args, points, measurements, cache):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    method = args.worker
    data, _, _ = make_data(args.dataset, args.split, "primary")
    config = cfg_for(args.dataset)
    roles = slices(data)
    tag = {"dataset": args.dataset, "split": args.split, "threads": args.threads,
           "code": method, "process_id": os.getpid()}
    if method == "bank":
        if not cache.is_file():
            started = time.perf_counter()
            bank_cache(data, config, roles, cache)
            write(measurements / "bank.json", {
                **tag, "bank_sec": time.perf_counter() - started, "peak_rss_bytes": peak_rss_bytes(),
            })
        return

    checkpoint = points / f"{method}.pt"
    if checkpoint.exists():
        return
    needs_bank = method not in INDEPENDENT
    cuda = method in {"sparsefc_local", "glocalk_local"} and os.environ.get("BHE_KERNEL_DEVICE") == "cuda"
    if cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    if needs_bank:
        bank = bank_cache(data, config, roles, cache)
    started = time.perf_counter()
    if needs_bank:
        ridge = train_ridge(bank, data, config)
    if method == "lean":
        pack = lean_train(bank, data, roles, ridge, checkpoint, 11)
    else:
        extras = {}
        if method == "full":
            os.environ["BHE_POINT_RECOVERY_DIR"] = str(points / "point_recovery" / method)
            pred, report, extras = neural_train(bank, data, config, roles, method, 11)
        elif method in {"autorec", "aemc"}:
            os.environ["BHE_BASELINE_RECOVERY_DIR"] = str(points / f"{method}_recovery")
            pred, report = baseline_train(args.dataset, data, roles, method, 11)
        elif method in INDEPENDENT:
            from kernel_comparators import fit_kernel_comparator
            pred, report = fit_kernel_comparator(method, data, roles, args.dataset)
        else:
            pred, report = auxiliary_predictions(bank, data, config, ridge, roles, method)
        pack = {"pred": pred, "report": report, **extras}
        save(pack, checkpoint)
    if cuda:
        torch.cuda.synchronize()
    write(measurements / f"{method}.json", {
        **tag, "head_with_frozen_bank_sec": time.perf_counter() - started,
        "requires_bank": needs_bank, "peak_rss_bytes": peak_rss_bytes(),
        "device": pack["report"].get("device", "cpu"),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("split", type=int)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--controls", required=True)
    parser.add_argument("--worker")
    args = parser.parse_args()
    points = R2 / args.dataset / str(args.split) / "primary"
    measurements = WORK / "fit_resources" / args.dataset / str(args.split)
    cache = WORK / "cache" / args.dataset / f"{args.split}_primary.pt"
    points.mkdir(parents=True, exist_ok=True)
    measurements.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args, points, measurements, cache)
        return

    # Keep one bank for all the methods. Starting one process per required
    # fit gives method-level RSS without duplicating any mandatory fit.
    commands = ["bank", "lean", *args.controls.split(",")]
    for method in commands:
        if (method == "bank" and cache.is_file()) or (points / f"{method}.pt").is_file():
            continue
        subprocess.run(
            [sys.executable, __file__, args.dataset, str(args.split), "--threads", str(args.threads),
             "--controls", args.controls, "--worker", method],
            check=True,
        )


if __name__ == "__main__":
    main()
