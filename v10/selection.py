"""Freeze selected configurations and data before any locked-test refit."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path


def transfer_winners(winners, split_seeds):
    """v10 screening-split protocol.

    The search runs on the first outer split only. Its validation winner for each
    method is frozen and evaluated, unchanged, on every requested outer split.
    Rows added here carry ``transferred_from_split``. Selection never sees TEST,
    and no split's own validation data is reused for another split's choice
    (common practice in AutoRec/AEMC-NE evaluations; disclosed in the report).
    """
    import pandas as pd
    searched = sorted(set(int(s) for s in winners.split_seed))
    rows = []
    for _, row in winners.iterrows():
        rows.append({**row.to_dict(), "transferred_from_split": int(row.split_seed)})
    source = searched[0]
    for seed in split_seeds:
        if int(seed) in searched:
            continue
        for _, row in winners[winners.split_seed == source].iterrows():
            rows.append({**row.to_dict(), "split_seed": int(seed), "transferred_from_split": source})
    return pd.DataFrame(rows)


def prepare_locked_plan(base, root, winners, jobs):
    """Validate archived scan provenance and restore final artifact settings.

    Search disables prediction/checkpoint retention to bound disk usage. Those
    switches must not leak into `all`'s final stage. Rebuilding a named scan job
    must also not silently substitute changed CLI settings or changed data.
    """
    from v10.core9.engine import basename
    if winners.empty or any(str(c).startswith("test_") for c in winners.columns):
        raise ValueError("Locked refit requires nonempty validation-only winners")
    plan, specifications = copy.deepcopy(jobs), {}
    transferred = "transferred_from_split" in winners.columns
    for _, row in winners.iterrows():
        method, tag, seed = str(row.method), str(row.scan_job), int(row.split_seed)
        if str(row.dataset) != base.data.dataset or method not in base.methods or tag not in plan:
            raise ValueError("Winner does not match the requested dataset, methods or scan plan")
        cfg = plan[tag]
        folder = Path(root)/"search"/"jobs"/basename(tag)
        path = folder/"config.json"
        if not path.is_file():
            raise ValueError(f"Missing frozen scan configuration: {path}; rerun scan")
        archived = json.loads(path.read_text(encoding="utf8"))
        current = asdict(cfg)
        comparisons = {"data protocol": (current["data"], archived["data"])}
        for key in ("model_seeds", "split_seeds"):
            if transferred:
                continue  # final evaluates more outer splits / model seeds than the screening search
            comparisons[key] = (current["core_config"][key], archived["core_config"][key])
        for key, value in current["v8"].items():
            if key != "models":
                comparisons["V8 "+key] = (value, archived["v8"].get(key))
        if method in cfg.v8.models:
            comparisons[method+" settings"] = (current["v8"]["models"][method], archived["v8"]["models"][method])
        baseline_attribute={"AutoRec":"autorec","AEMC-NE":"aemcne","MF":"biasmf","BiasMF":"biasmf"}.get(method)
        if baseline_attribute:
            comparisons[method+" settings"]=(current[baseline_attribute],archived[baseline_attribute])
        if method.startswith("MBMF-"):
            comparisons[method+" settings"]=(current["core_config"]["paper"],archived["core_config"]["paper"])
        for label, (now, before) in comparisons.items():
            if json.dumps(now, sort_keys=True) != json.dumps(before, sort_keys=True):
                raise ValueError(f"Frozen scan mismatch for {label}; rerun scan with the requested settings")
        key = method, seed
        if key in specifications:
            raise ValueError("Duplicate locked winner for a method/split")
        source = row.get("transferred_from_split") if transferred else None
        if source is not None and str(source) not in ("", "nan") and int(float(source)) != seed:
            # Frozen configuration from the screening split; this split's data were
            # never used by the search, so there is no scan data signature to match.
            specifications[key] = dict(config_key=str(row.config_key), data_signature=None,
                                       transferred_from_split=int(float(source)))
        else:
            protocol_file = folder/f"V8_PROTOCOL_{seed}.json"
            protocol = json.loads(protocol_file.read_text(encoding="utf8"))
            if "data_signature" not in protocol:
                raise ValueError("Frozen scan lacks a data signature; rerun scan")
            specifications[key] = dict(config_key=str(row.config_key), data_signature=protocol["data_signature"])
        cfg.save_predictions = base.save_predictions
        cfg.save_selected_checkpoints = base.save_selected_checkpoints
        cfg.validation_only = False
    return plan, specifications
