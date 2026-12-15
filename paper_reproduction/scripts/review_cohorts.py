"""Cohort rules for the prospective and timestamp experiments."""

import numpy as np


def temporal_partition(users, items, times, num_items):
    """Keep strictly ordered time blocks, including future cold-start pairs."""
    if times is None or not np.isfinite(times).all():
        raise ValueError("The chronological study needs finite rating timestamps.")
    if len(np.unique(users * num_items + items)) != len(users):
        raise ValueError("The chronological study requires one rating per user-item pair.")
    ordered = np.argsort(times, kind="stable")
    _, starts = np.unique(times[ordered], return_index=True)
    if len(starts) < 5:
        raise ValueError("The chronological study needs five distinct timestamp blocks.")
    cuts = []
    previous = 0
    for boundary, fraction in enumerate((.855, .882, .891, .900)):
        target = np.searchsorted(starts, round(fraction * len(ordered)))
        previous = int(np.clip(target, previous + 1, len(starts) - 4 + boundary))
        cuts.append(starts[previous])
    blocks = [np.sort(block) for block in np.split(ordered, cuts)]
    visible_users = np.unique(users[blocks[0]])
    visible_items = np.unique(items[blocks[0]])
    audit = {}
    for name, block in zip(("train", "selection", "fit", "hold", "test"), blocks, strict=True):
        warm = np.isin(users[block], visible_users) & np.isin(items[block], visible_items)
        audit[name] = {
            "first_timestamp": int(times[block].min()),
            "last_timestamp": int(times[block].max()),
            "candidate_pairs": len(block),
            "retained_pairs": len(block),
            "warm_pairs": int(warm.sum()),
            "cold_pairs": int((~warm).sum()),
        }
    return blocks, audit
