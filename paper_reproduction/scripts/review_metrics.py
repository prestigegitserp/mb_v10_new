"""Metrics on frozen predictions for the referee follow-up."""

import numpy as np


def interval_coverage(probabilities, levels, truth, mass=.90):
    """Equal-tailed discrete interval. Width counts included rating levels."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape != (len(truth), len(levels)) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid ordinal probability array.")
    total = p.sum(axis=1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("Every ordinal probability row needs positive mass.")
    cdf = (p / total).cumsum(axis=1)
    tail = (1 - mass) / 2
    lo = (cdf < tail).sum(axis=1)
    hi = (cdf < 1 - tail).sum(axis=1)
    observed = np.rint((truth - levels[0]) / (levels[1] - levels[0])).astype(int)
    return {
        "coverage_90": float(((lo <= observed) & (observed <= hi)).mean()),
        "interval_levels": float((hi - lo + 1).mean()),
    }
