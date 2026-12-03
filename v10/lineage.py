"""Frozen starting configurations for Methods 1-7 (v10 keeps only the current implementation)."""
from dataclasses import fields
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / "configs/historical_incumbents.json"
FROZEN_CONTROLS = ROOT / "configs/frozen_legacy_controls.json"


def historical_records():
    return json.loads(HISTORICAL.read_text(encoding="utf8"))


def frozen_controls(namespace):
    """Archived V5/V7 default settings, frozen as JSON (no old package is imported)."""
    from .config import ModelConfig
    allowed = {f.name for f in fields(ModelConfig)}
    payload = json.loads(FROZEN_CONTROLS.read_text(encoding="utf8"))[namespace]
    out = {}
    for method, record in payload.items():
        # Controls that ran an archived V3/V4/V5.2 architecture cannot be
        # reproduced by the current implementation; they are skipped.
        if record.get("lineage") not in (None, "v7", "v8"):
            continue
        cfg = ModelConfig(**{k: v for k, v in record.items() if k in allowed})
        cfg.lineage = "v8"
        out[method] = cfg
    return out


def historical_models():
    from .config import ModelConfig
    allowed = {f.name for f in fields(ModelConfig)}
    out = {}
    for method, record in historical_records().items():
        cfg = ModelConfig(**{k: v for k, v in record["config"].items() if k in allowed})
        cfg.lineage = 'v8'
        # Encoder regularization has a declared, fixed reference horizon; its
        # strength no longer vanishes when max_epochs is raised.
        if method in ('Method1','Method2','Method6','Method7'):
            cfg.full_history_weight = 0.
            cfg.collaborative_l2 = 100.
            cfg.mechanism_auxiliary_weight = .25
        if method == "Method7":
            cfg.probability_fit = True
            cfg.hidden_dim = 128
            cfg.feature_dropout = .30
            cfg.val_patience = 8
        if method in ('Method1','Method2','Method3','Method5','Method7'):
            cfg.history_signal='gated'
        if method=='Method6':
            cfg.history_signal='raw'
        out[method] = cfg.validate()
    return out


def legacy_config(cfg):
    if cfg.lineage != "v8":
        raise ValueError("Archived lineages are not bundled in v10")
    return cfg


def make_legacy(data, cfg, seed, device):
    raise ValueError("Archived lineages are not bundled in v10")


def train_legacy(pub, adapter, data):
    raise ValueError("Archived lineages are not bundled in v10")
