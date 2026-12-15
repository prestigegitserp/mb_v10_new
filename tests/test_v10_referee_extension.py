import csv
import hashlib
import json

import numpy as np

from paper_reproduction.collect_revision import collect
from paper_reproduction.scripts.review_cohorts import temporal_partition
from paper_reproduction.scripts.review_metrics import interval_coverage


def test_temporal_blocks_preserve_ties_and_cold_pairs():
    users = np.repeat(np.arange(20), 8)
    items = np.tile(np.arange(8), 20)
    times = np.repeat(np.arange(16), 10)
    blocks, audit = temporal_partition(users, items, times, num_items=8)
    assert sorted(np.concatenate(blocks).tolist()) == list(range(len(times)))
    assert all(times[left].max() < times[right].min() for left, right in zip(blocks, blocks[1:]))
    assert audit["test"]["retained_pairs"] == len(blocks[-1])
    assert audit["test"]["cold_pairs"] > 0
    assert audit["test"]["warm_pairs"] + audit["test"]["cold_pairs"] == len(blocks[-1])


def test_discrete_interval_width_and_native_rating_scale():
    p = np.array([[.01, .98, .01], [.20, .60, .20]])
    result = interval_coverage(p, np.array([1., 3., 5.]), np.array([1., 5.]))
    assert result == {"coverage_90": .5, "interval_levels": 2.}


def test_replay_keeps_top_level_and_nested_inputs_without_training_cache(tmp_path):
    root = tmp_path / "study"
    work = root / "revision_work"
    cohort = work / "followup/confirmation/round2_runs/ml-100k/9511/primary"
    cohort.mkdir(parents=True)
    (root / "PAPER_FOLLOWUP_MANIFEST.json").write_text("{}")
    for name in (
        "LOCK.json", "cohort.json", "round2_metrics.csv", "round2_pairs.csv", "gate_strata.csv",
        "shared.json", "bank_shared.json", "risk.json", "ordinal_round2_metrics.csv",
        "ordinal_round2_parameters.json", "ordinal_round2_lock.json", "ordinal_rounding_actions.csv",
    ):
        (cohort / name).write_text("{}")
    for name in ("responses.npz", "ordinal_round2_probs.npz"):
        np.savez(cohort / name, stub=np.array([1]))
    (cohort / "nade_metrics.csv").write_text("RMSE\n1\n")
    (cohort / "nade.pt").write_bytes(b"old ordinal checkpoint")
    (work / "anchor_sensitivity.csv").write_text("setting,RMSE\n0,1\n")
    cache = work / "cache"
    cache.mkdir()
    (cache / "bank.pt").write_bytes(b"training bank")
    history = tmp_path / "history"
    history.mkdir()
    (history / "historical_summary.csv").write_text("model,value\nlean,1\n")
    target = tmp_path / "delivery"
    target.mkdir()
    manifest = collect(root, work, target, pairs=True, history=history)
    assert manifest["replay_gaps"] == []
    assert manifest["copy_errors"] == []
    archived = target / "revision_work" / "anchor_sensitivity.csv"
    with archived.open() as handle:
        assert list(csv.DictReader(handle)) == [{"setting": "0", "RMSE": "1"}]
    saved = {item["path"]: item["sha256"] for item in manifest["files"]}
    assert saved["revision_work/anchor_sensitivity.csv"] == hashlib.sha256(archived.read_bytes()).hexdigest()
    assert (target / "historical_evidence/historical_summary.csv").is_file()
    assert any(path.endswith("/nade.pt") for path in saved)
    assert "revision_work/cache/bank.pt" not in saved
    assert json.loads((target / "PAPER_COLLECTION.json").read_text())["replay_gaps"] == []
