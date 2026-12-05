"""Deterministic validation roles, common to replacements and baselines."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def digest_tensors(*values):
    digest = hashlib.sha256()
    for value in values:
        if value is None:
            digest.update(b"absent")
            continue
        array = value.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def assign_validation_roles(pair, settings, split_seed):
    unique, inverse = np.unique(pair, return_inverse=True)
    if len(unique) < 3:
        raise ValueError("V8 requires at least three unique validation pairs")
    rng = np.random.default_rng(np.random.SeedSequence([settings.role_seed, int(split_seed)]))
    order = rng.permutation(len(unique))
    ns = min(max(1, int(len(unique)*settings.validation_selection_fraction)), len(unique)-2)
    nf = min(max(1, int(len(unique)*settings.validation_calibration_fraction)), len(unique)-ns-1)
    role = np.full(len(unique), 2, dtype=np.int64)
    role[order[:ns]] = 0
    role[order[ns:ns+nf]] = 1
    roles = role[inverse]
    return roles if settings.split_validation_roles else np.zeros_like(roles)


def validation_roles(data, settings, split_seed=2026, output=None, table_writer=None, *, locked_test=False,
                     input_content_sha256=None, inherited=None):
    """Keep TRAIN and TEST fixed and partition Validation by unique pair without Y."""
    settings.validate()
    out = copy.copy(data)
    u, i, y = data.val_users, data.val_items, data.val_ratings_raw
    pair = (u*int(data.num_items)+i).detach().cpu().numpy()
    if inherited is None:
        roles = assign_validation_roles(pair, settings, split_seed)
    else:
        if set(pair) != inherited.keys():
            raise ValueError('Refit monitor differs from the frozen Primary role subset')
        roles = np.asarray([inherited[x] for x in pair], dtype=np.int64)
    select = torch.as_tensor(roles == 0, device=u.device)
    for name, value in vars(data).items():
        if name.startswith("val_") and torch.is_tensor(value) and value.ndim and len(value) == len(u):
            setattr(out, name, value[select])
        elif name.startswith("val_") and isinstance(value, np.ndarray) and value.ndim and len(value) == len(u):
            setattr(out, name, value[roles == 0])
    for label, code in (("fit", 1), ("hold", 2)):
        mask = torch.as_tensor(roles == code, device=u.device)
        for part, value in zip(("users", "items", "ratings"), (u, i, y)):
            setattr(out, f"v8_calibration_{label}_{part}", value[mask])
    out.v8_role_signature = hashlib.sha256(np.column_stack([pair, roles]).astype("<i8").tobytes()).hexdigest()
    out.v8_protocol = dict(split_seed=int(split_seed), role_seed=settings.role_seed,
                           num_users=int(data.num_users),num_items=int(data.num_items),
                           train_pairs=len(data.train_users),test_pairs=len(data.test_users),
                           validation_original=len(u), selection=int((roles == 0).sum()),
                           calibration_fit=int((roles == 1).sum()), calibration_hold=int((roles == 2).sum()),
                           role_sha256=out.v8_role_signature,
                           train_and_test_preserved=True, assignment_uses_ratings=False,
                           validation_roles_split=settings.split_validation_roles,protocol=settings.protocol)
    out.v8_protocol['independent_mean_response'] = settings.independent_mean_response
    out.v8_protocol['refit_roles_inherited'] = inherited is not None
    out.v8_protocol["data_signature"] = data_signature(out)
    if locked_test:
        out.v8_protocol['test_labels_sha256'] = digest_tensors(out.test_ratings_raw)
        out.v8_protocol['input_content_sha256'] = input_content_sha256
    if output is not None:
        root = Path(output)
        root.mkdir(parents=True, exist_ok=True)
        names = np.asarray(["selection", "probability_fit", "probability_hold"])
        target=root/f"V8_ROLE_ASSIGNMENTS_{split_seed}.csv"
        factory=lambda:pd.DataFrame(dict(pair_id=pair, validation_role=names[roles]))
        if table_writer is None:factory().to_csv(target,index=False)
        else:table_writer(factory,target)
        (root/f"V8_PROTOCOL_{split_seed}.json").write_text(json.dumps(out.v8_protocol, indent=2))
    return out


def calibration_view(data, role):
    """Present the named held-out block through the Validation interface."""
    if role not in ('fit', 'hold'):
        raise ValueError('Expected calibration fit or hold')
    view = copy.copy(data)
    for part in ('users', 'items', 'ratings_raw'):
        source = 'ratings' if part == 'ratings_raw' else part
        setattr(view, f'val_{part}', getattr(data, f'v8_calibration_{role}_{source}'))
    return view


def data_signature(data):
    out = {key: getattr(data, key) for key in ("num_users", "num_items", "rating_min", "rating_max")}
    out["rating_step"] = getattr(data, "rating_step", None)
    out["train_sha256"] = digest_tensors(data.train_users, data.train_items, data.train_ratings_raw,
                                         getattr(data, "train_timestamps", None))
    out["selection_sha256"] = digest_tensors(data.val_users, data.val_items, data.val_ratings_raw)
    # Freeze TEST membership without consuming its labels during selection.
    out["test_pair_sha256"]=digest_tensors(data.test_users,data.test_items)
    for role in ("fit", "hold"):
        out[f"calibration_{role}_sha256"] = digest_tensors(*[
            getattr(data, f"v8_calibration_{role}_{part}", None) for part in ("users", "items", "ratings")])
    out["role_sha256"] = getattr(data, "v8_role_signature", None)
    return out
