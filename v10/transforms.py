"""Deterministic data-role transforms applied after the outer split (in every job worker).

Rows are never removed from the split frame (the role cache requires the raw row
order); thinned TRAIN rows get the role ``drop`` and are removed only when the
tensors are built. VALIDATION and TEST rows are never altered by ``keep``; ``refit``
moves VALIDATION into TRAIN except a small monitor set. TEST is never touched.
"""
from __future__ import annotations

import numpy as np

DROP = "drop"


def thin_training(split, rate, seed):
    """Keep a fraction ``rate`` of TRAIN, preserving at least one TRAIN rating
    for every user and item that had one (so no entity becomes cold)."""
    if not 0 < rate <= 1:
        raise ValueError("keep rate must be in (0,1]")
    out = split.copy()
    if rate == 1:
        return out
    train = np.flatnonzero((out["split"] == "train").to_numpy())
    users = out["userId"].to_numpy()[train]
    items = out["movieId"].to_numpy()[train]
    order = np.random.default_rng(int(seed) + 1771).permutation(len(train))
    user_left = dict(zip(*np.unique(users, return_counts=True)))
    item_left = dict(zip(*np.unique(items, return_counts=True)))
    limit = max(0, len(train) - int(round(len(train) * rate)))
    dropped = []
    for position in order:
        if len(dropped) >= limit:
            break
        u, i = users[position], items[position]
        if user_left[u] > 1 and item_left[i] > 1:
            user_left[u] -= 1
            item_left[i] -= 1
            dropped.append(train[position])
    values = out["split"].astype(object).to_numpy().copy()
    values[np.asarray(dropped, dtype=np.int64)] = DROP
    out["split"] = values
    return out


def refit_roles(split, monitor_fraction, seed, minimum=30):
    """VALIDATION -> TRAIN except a monitor subset (needed only by the trainers'
    checkpoint code; with eval_every = epochs it compares epoch 1 with the last epoch)."""
    out = split.copy()
    val = np.flatnonzero((out["split"] == "val").to_numpy())
    if not len(val):
        raise ValueError("refit needs a validation partition")
    size = min(len(val), max(minimum, int(round(len(val) * monitor_fraction))))
    keep = np.random.default_rng(int(seed) + 991).choice(val, size=size, replace=False)
    moved = np.setdiff1d(val, keep)
    values = out["split"].astype(object).to_numpy().copy()
    values[moved] = "train"
    out["split"] = values
    return out


def role_preserving_refit(split, monitor_fraction, seed, settings, minimum=30):
    """Keep each Refit monitor in the same role it held before the merge."""
    from .protocol import assign_validation_roles
    val = np.flatnonzero(split['split'].to_numpy() == 'val')
    users = split['userId'].to_numpy()
    items = split['movieId'].to_numpy()
    catalog = np.unique(items)
    pairs = np.searchsorted(np.unique(users), users[val])*len(catalog)+np.searchsorted(catalog, items[val])
    roles = assign_validation_roles(pairs, settings, seed)
    fraction = min(1., max(monitor_fraction, minimum/len(np.unique(pairs))))
    rng = np.random.default_rng(int(seed)+991)
    kept = {}
    for role in (0, 1, 2):
        unique = np.unique(pairs[roles == role])
        size = min(len(unique), max(1, round(fraction*len(unique))))
        kept.update({int(pair): role for pair in rng.choice(unique, size, replace=False)})
    out = split.copy()
    values = out['split'].astype(object).to_numpy(copy=True)
    values[val[~np.isin(pairs, list(kept))]] = 'train'
    out['split'] = values
    return out, kept


MISSING_PROTOCOLS = {"aemc-mcar": "mcar", "aemc-mnar": "mnar"}


def missing_probability(ratings, mechanism):
    """Per-rating probability of being missing (= held out as TEST).

    AEMC-NE (ICLR'24) Appendix F / Table 8: MCAR = every rating is missing with
    probability 0.10; MNAR = higher ratings are more likely missing,
    p(r) = Sigmoid(r) - 0.15 with r the raw rating value (MovieLens 1..5 scale).
    """
    r = np.asarray(ratings, dtype=np.float64)
    if mechanism == "mcar":
        return np.full(r.shape, 0.10)
    if mechanism == "mnar":
        if r.size and (r.min() < 0 or r.max() > 10):
            raise ValueError("The AEMC-NE MNAR rule p(r)=sigmoid(r)-0.15 is defined for MovieLens-style "
                             "positive rating scales only")
        return np.clip(1 / (1 + np.exp(-r)) - 0.15, 0.0, 1.0)
    raise ValueError(f"Unknown missing-data mechanism: {mechanism}")


def missingness_roles(raw, mechanism, seed, tuning_fraction=0.05, rating_column="rating"):
    """Roles for the AEMC-NE MCAR/MNAR experiment.

    Each rating is missing (TEST) with probability p(r); of the observed ratings a
    random ``tuning_fraction`` (5%, as for the paper's tuning set) becomes VALIDATION
    and the rest TRAIN. The draw depends only on the split seed, so every model sees
    exactly the same TRAIN/VALIDATION/TEST rows.
    """
    out = raw.copy().reset_index(drop=True)
    rng = np.random.default_rng(int(seed) + 7919)
    missing = rng.random(len(out)) < missing_probability(out[rating_column].to_numpy(), mechanism)
    observed = np.flatnonzero(~missing)
    tuning = rng.choice(observed, size=int(round(len(observed) * tuning_fraction)), replace=False)
    role = np.full(len(out), "train", dtype=object)
    role[missing] = "test"
    role[tuning] = "val"
    out["split"] = role
    return out


def apply(split, transform, split_seed):
    if not transform:
        return split
    kind = transform["kind"]
    if kind == "keep":
        return thin_training(split, float(transform["rate"]), split_seed)
    if kind == "refit":
        return refit_roles(split, float(transform["monitor_fraction"]), split_seed)
    raise ValueError(kind)


def without_dropped(split):
    """Rows used to build tensors (thinned TRAIN rows removed)."""
    if (split["split"] == DROP).any():
        return split[split["split"] != DROP].copy()
    return split
