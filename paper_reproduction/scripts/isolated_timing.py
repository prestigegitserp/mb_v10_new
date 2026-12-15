"""CPU query latency and process-memory audit of frozen bank-based estimators."""

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from bhe.conditional_response import _shift
from bhe.history import make_history
from bhe.innovation import SpectralInnovation
from bhe.models import instantiate
from bhe.config import ModelConfig
from bhe.spectral_response import SpectralResponse
from bhe.spectral_training import innovation_views
from lean_round2 import LeanDecoder, R2, bounded, context, save
from run_fresh import bank_cache, cfg_for, make_data, response_design, slices, train_ridge
from study_paths import WORK


def peak_rss_bytes():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in ("peak", "current", "paged_peak", "paged", "nonpaged_peak", "nonpaged", "pagefile", "pagefile_peak")
            ]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        try:
            found = ctypes.windll.psapi.GetProcessMemoryInfo(
                wintypes.HANDLE(-1), ctypes.byref(counters), counters.size
            )
        except AttributeError:
            return None
        return counters.peak if found else None
    import resource

    scale = 1 if sys.platform == "darwin" else 1024
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * scale


def prepare_bank(dataset, split, target):
    if target.exists():
        return
    data, _, _ = make_data(dataset, split, "primary")
    cache = WORK / "cache" / dataset / f"{split}_primary.pt"
    if cache.is_file():
        fitted = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        fitted = bank_cache(data, cfg_for(dataset), slices(data), cache)
    if fitted["train_hash"] != data.study_protocol["data_signature"]["train_sha256"]:
        raise ValueError(f"{cache} does not match the benchmark TRAIN cohort.")
    anchor = train_ridge(fitted, data, cfg_for(dataset))
    save({"state": fitted["state"], "anchor": anchor.anchor_weights, "train_hash": fitted["train_hash"]}, target)


@torch.no_grad()
def measure(q, frozen, bank_path):
    torch.set_num_threads(q.threads)
    torch.set_num_interop_threads(1)
    process_start = peak_rss_bytes()
    data, _, _ = make_data(q.dataset, q.split, "primary")
    if q.pairs == 0:
        indices = np.arange(len(data.test_users))
    else:
        selector = np.random.default_rng(9429)
        indices = np.sort(selector.choice(len(data.test_users), min(q.pairs, len(data.test_users)), replace=False))
    users, items = data.test_users[indices], data.test_items[indices]
    packed = torch.load(bank_path, map_location="cpu", weights_only=True)
    if packed["train_hash"] != data.study_protocol["data_signature"]["train_sha256"]:
        raise ValueError("The benchmark bank does not match its TRAIN cohort.")
    cfg = cfg_for(q.dataset)
    ridge = SpectralInnovation(learned=False, kernel=True, factor=True, support_interactions=True,
                               anchor_ridge=cfg.innovation_anchor_ridge)
    ridge.anchor_weights.copy_(packed["anchor"])
    history = make_history(data)
    if q.method == "full":
        point = torch.load(frozen / "full.pt", map_location="cpu", weights_only=True)
        if "model_state" not in point:
            raise ValueError("This Complete checkpoint has no point state. Use the 9201 reference checkpoint.")
        model = instantiate(data, ModelConfig(**point["report"]["config"]), 11, "cpu")
        model.load_state_dict(point["model_state"])
        model.eval()
        history, encoded = model.eval_state()
        bank = model.spectral
        del point
    else:
        bank = SpectralResponse(data.num_users, data.num_items, cfg)
        if q.method == "lean":
            point = torch.load(frozen / "lean.pt", map_location="cpu", weights_only=True)
            model = LeanDecoder(data, int(point["report"]["config"]["width"]))
            model.load_state_dict(point["model"])
            model.eval()
            encoded = model.encode(context(data))
            del point
    bank.load_state_dict(packed["state"])
    bank.clear_cache()
    del packed

    response_weights = None
    if q.mode != "base":
        records = json.loads((frozen / f"{q.mode}.json").read_text())
        record = records[q.method]
        if record["status"] == "HOLD_ACCEPTED":
            response_weights = torch.tensor(record["coefficients"], dtype=torch.float64)

    def query():
        evidence = innovation_views(bank, data, users, items, 4.)
        if q.method == "full":
            forecast = model.member_predictions(history, encoded, users, items, spectral_prior=evidence).mean(0)
        else:
            forecast = ridge.anchor_point(evidence, 4., 3.).clamp(1.00004, 4.99996)
            if q.method == "lean":
                forecast = bounded(forecast, model.proposal(encoded, users, items))
        if response_weights is not None:
            design, point, low, high = response_design(history, forecast, evidence, users, items, ridge, q.mode)
            forecast = point + _shift(design.double(), response_weights, low.double(), high.double(), .5).to(point)
        return forecast

    with np.load(frozen / "responses.npz", allow_pickle=False) as archive:
        expected = archive[f"{q.mode}__{q.method}__test"][indices]
    gc.collect()
    ready_peak = peak_rss_bytes()
    t = time.perf_counter()
    output = query()
    cold = time.perf_counter() - t
    error = float(np.abs(output.numpy() - expected).max())
    if error > 2e-5:
        raise AssertionError(f"Query replay differs from frozen predictions by {error:.7g}.")
    samples = []
    for _ in range(q.repeat):
        t = time.perf_counter()
        query()
        samples.append(time.perf_counter() - t)
    return {
        "dataset": q.dataset, "split": q.split, "code": q.method, "mode": q.mode,
        "device": "cpu", "threads": q.threads, "test_pairs": len(indices),
        "cold_query_sec": cold, "warm_median_sec": float(np.median(samples)),
        "warm_p90_sec": float(np.quantile(samples, .90)), "warm_samples_sec": samples,
        "process_initial_peak_rss_bytes": process_start,
        "process_ready_peak_rss_bytes": ready_peak, "process_peak_rss_bytes": peak_rss_bytes(),
        "prediction_max_abs_difference": error, "process_id": os.getpid(),
        "platform": platform.platform(), "torch": torch.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--split", type=int, default=9201)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=8192)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--method", choices=("lean", "full", "anchor"))
    parser.add_argument("--mode", choices=("base", "shared", "bank_shared"), default="base")
    q = parser.parse_args()
    if q.threads < 1 or q.pairs < 0 or q.repeat < 1:
        parser.error("Use positive threads and repeats, and a nonnegative query count.")
    root = WORK / "runtime" / q.dataset / str(q.split)
    bank_path = root / "inference_bank.pt"
    frozen = R2 / q.dataset / str(q.split) / "primary"
    if q.method:
        print(json.dumps(measure(q, frozen, bank_path)))
        return
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(q.threads)
    prepare_bank(q.dataset, q.split, bank_path)
    rows = []
    env = dict(os.environ, OMP_NUM_THREADS=str(q.threads), MKL_NUM_THREADS=str(q.threads),
               OPENBLAS_NUM_THREADS=str(q.threads))
    for method in ("lean", "full", "anchor"):
        for mode in ("base", "shared", "bank_shared"):
            command = [sys.executable, __file__, q.dataset, "--split", str(q.split),
                       "--threads", str(q.threads), "--pairs", str(q.pairs), "--repeat", str(q.repeat),
                       "--method", method, "--mode", mode]
            row = json.loads(subprocess.check_output(command, env=env, text=True))
            rows.append(row)
    (root / "isolated_query.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).drop(columns="warm_samples_sec").to_csv(root / "isolated_query.csv", index=False)
    print(f"Recorded {len(rows)} isolated query measurements for {q.dataset}.", flush=True)


if __name__ == "__main__":
    main()
