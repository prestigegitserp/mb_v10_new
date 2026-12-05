"""Apply the same validation-fitted response to already frozen model predictions."""

import hashlib
from itertools import combinations
import json
import math
import re
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from .candidates import local_spectral_options
from .conditional_response import _inputs, _shift, feature_names, fit_design
from .config import ModelConfig
from .history import make_history
from .protocol import digest_tensors
from .spectral_response import SpectralResponse


DATASET_SHAPES = {'ml-100k': (943, 1682), 'ml-1m': (6040, 3706)}
IDENTITY = re.compile(r'(?P<method>.+?)__split(?P<split>\d+)__seed(?P<seed>\d+)__.+__val\.npz$')


def find_archives(dataset, folders):
    groups = {}
    for folder in map(Path, folders):
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for val in sorted(folder.rglob(f'{dataset}__*__val.npz')):
            match = IDENTITY.fullmatch(val.name.removeprefix(f'{dataset}__'))
            if match is None:
                continue
            files = {part: val.with_name(val.name.removesuffix('val.npz')+part+'.npz')
                     for part in ('train', 'val', 'test')}
            if not all(path.is_file() for path in files.values()):
                continue
            optional = {role: val.with_name(val.name.removesuffix('val.npz')+role+'.npz')
                        for role in ('response_fit', 'response_hold')}
            files.update({role: path for role, path in optional.items() if path.is_file()})
            key = int(match['split']), int(match['seed'])
            group = groups.setdefault(key, {})
            if match['method'] in group:
                raise ValueError(f'Duplicate forecast for {match["method"]} and split/model seed {key}')
            group[match['method']] = files
    if not groups:
        raise ValueError('No complete TRAIN, Validation and TEST prediction archive triplets found')
    return groups


def read_role(path, max_pair, *, use_prediction=True, expected_test=None, expected_role=None):
    with np.load(path, allow_pickle=False) as archive:
        ids = archive['pair_id']
        values = {'truth': archive['truth']}
        if use_prediction:
            values['prediction'] = archive['prediction']
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= max_pair):
        raise ValueError(f'Invalid pair IDs in {path}')
    if any(a.shape != ids.shape or not np.isfinite(a).all() for a in values.values()):
        raise ValueError(f'Invalid rating or forecast in {path}')
    if (values['truth'].min() < 1 or values['truth'].max() > 5):
        raise ValueError(f'Ratings out of the MovieLens scale in {path}')
    if expected_test is not None:
        ni, pairs, labels = expected_test
        encoded = torch.from_numpy(ids.astype(np.int64, copy=False))
        if (digest_tensors(encoded//ni, encoded % ni) != pairs or
                digest_tensors(torch.from_numpy(values['truth'])) != labels):
            raise ValueError(f'TEST archive does not match its locked cohort hash at {path}')
    if expected_role is not None:
        ni, digest = expected_role
        encoded = torch.from_numpy(ids.astype(np.int64, copy=False))
        if digest_tensors(encoded//ni, encoded % ni, torch.from_numpy(values['truth'])) != digest:
            raise ValueError(f'Validation archive does not match its declared role hash at {path}')
    # Deterministic duplicate order. The role match still requires both IDs and ratings.
    order = np.lexsort((values['truth'], ids))
    return {name: torch.from_numpy(np.ascontiguousarray(value[order]))
            for name, value in dict(pairs=ids.astype(np.int64), **values).items()}


def _match(reference, other, role):
    if any(not torch.equal(reference[key], other[key]) for key in ('pairs', 'truth')):
        raise ValueError(f'Methods have different {role} pairs or labels')


def _disjoint(first, second, roles):
    if np.intersect1d(first['pairs'].numpy(), second['pairs'].numpy()).size:
        raise ValueError(f'Pair overlap between {roles}')


class FrozenPointResponse:
    """One TRAIN representation and the same 10.0.6 ridge grid for all methods."""

    def __init__(self, dataset, train):
        nu, ni = DATASET_SHAPES[dataset]
        self.data = SimpleNamespace(num_users=nu, num_items=ni, rating_min=1., rating_max=5.,
                                    train_users=train['pairs']//ni, train_items=train['pairs'] % ni,
                                    train_ratings_raw=train['truth'].float())
        cfg = ModelConfig(**local_spectral_options(dataset)).validate()
        spectral = SpectralResponse(nu, ni, cfg)
        spectral.fit(self.data)
        self._point_model = SimpleNamespace(cfg=cfg, spectral=spectral, _data=self.data,
                                            lo=1., hi=5., width=4., mid=3., half=2.)
        self.history = make_history(self.data)

    @torch.no_grad()
    def features(self, pairs):
        ni = self.data.num_items
        u, i = pairs//ni, pairs % ni
        model = self._point_model
        raw = torch.stack(model.spectral(u, i, model.width), -1)
        local = torch.stack(model.spectral.local(self.data, u, i, model.width), -1)
        return u, i, raw, local

    def design(self, features, point):
        u, i, spectral, local = features
        # _inputs is the version 10.0.6 feature map. Method-specific decoder
        # disagreement is zero for every model in this portable comparison.
        view = SimpleNamespace(**vars(self._point_model))
        view.spectral = _PreparedViews(spectral, local)
        return _inputs(view, self.history, point, {}, u, i)


class _PreparedViews:
    def __init__(self, spectral, local):
        self._spectral, self._local = spectral.unbind(-1), local.unbind(-1)

    def __call__(self, users, items, width):
        return self._spectral

    def local(self, data, users, items, width):
        return self._local


def _standalone(features):
    _, _, means, residuals = features
    return (means.mean(-1)+.60*residuals.sum(-1)).clamp(1., 5.)


def _matrices(guard, combined, role):
    features = guard.features(role['pairs'])
    for name, values in combined.items():
        score = _standalone(features) if name == 'Spectral-only' else values['prediction']
        yield name, guard.design(features, score)


def _metric(prediction, truth):
    error = prediction.double()-truth.double()
    return float(error.square().mean().sqrt()), float(error.abs().mean())


def _exposure_rows(bank, pairs, truth, scores, keys):
    u, i = pairs//bank.data.num_items, pairs % bank.data.num_items
    bands = ('0', '1–4', '5–20', '21–100', '101+')
    boundaries = torch.tensor([0, 4, 20, 100])
    histories = [('user', bank.history.user_counts[u]), ('item', bank.history.item_counts[i])]
    for axis, counts in histories:
        buckets = torch.bucketize(counts, boundaries)
        for index, band in enumerate(bands):
            mask = buckets == index
            n = int(mask.sum())
            if n:
                for view, prediction in scores.items():
                    rmse, mae = _metric(prediction[mask], truth[mask])
                    yield dict(**keys, axis=axis, train_ratings=band, view=view,
                               test_pairs=n, RMSE=rmse, MAE=mae)


def _verified_metric(prediction, truth, expected, role):
    result = _metric(prediction, truth)
    if any(not math.isclose(actual, locked, rel_tol=0., abs_tol=2.e-6)
           for actual, locked in zip(result, expected, strict=True)):
        raise ValueError(f'Archive {role} does not reproduce the locked RMSE and MAE')
    return result


def _read_validation_role(methods, role, max_pair):
    values = {name: read_role(files[role], max_pair, expected_role=files.get(role+'_signature'))
              for name, files in methods.items()}
    first = next(iter(values.values()))
    for item in values.values():
        _match(first, item, role)
    return values, first


def _conditional_paired_gaps(pairs, truth, scores, num_items, seed, draws=1000):
    """Paired user bootstrap with both fitted predictors and the split fixed."""
    if 'Method7' not in scores:
        return []
    users, inverse = np.unique((pairs//num_items).numpy(), return_inverse=True)
    if len(users) < 2:
        return []
    y = truth.double().numpy()
    counts = np.bincount(inverse)
    rows = []
    for rival in ('AEMC-NE', 'AutoRec'):
        if rival not in scores:
            continue
        for view in ('base', 'shared'):
            a, b = [scores[method][view].double().numpy()-y for method in ('Method7', rival)]
            per_user = np.column_stack([counts, *[np.bincount(inverse, weights=e) for e in
                                                    (a*a, b*b, abs(a), abs(b))]])
            rng = np.random.default_rng(seed)
            totals = []
            for start in range(0, draws, 32):
                sample = rng.integers(len(users), size=(min(32, draws-start), len(users)))
                totals.append(per_user[sample].sum(1))
            n, aa, bb, absa, absb = np.concatenate(totals).T
            rmse = np.quantile(np.sqrt(aa/n)-np.sqrt(bb/n), [.025, .975])
            mae = np.quantile((absa-absb)/n, [.025, .975])
            rows.append(dict(method='Method7', opponent=rival, view=view, users=len(users), draws=draws,
                             RMSE_low=rmse[0], RMSE_high=rmse[1], MAE_low=mae[0], MAE_high=mae[1],
                             uncertainty='conditional on fixed predictors and one TEST split'))
    return rows


def compare(dataset, groups, out, *, nested=False, strict_base=False, paired_intervals=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    num_users, num_items = DATASET_SHAPES[dataset]
    max_pair = num_users*num_items
    rows, exposure, intervals = [], [], []
    for (split, seed), methods in sorted(groups.items()):
        start = perf_counter()
        train = None
        for files in methods.values():
            current = read_role(files['train'], max_pair, use_prediction=False)
            if train is None:
                train = current
            else:
                _match(train, current, 'TRAIN')
        val, reference = _read_validation_role(methods, 'val', max_pair)
        required = {'response_fit', 'response_hold'}
        independent = [required & files.keys() for files in methods.values()]
        if any(independent) and not all(s == required for s in independent):
            raise ValueError('The same complete response fit and hold roles are required for every method')
        roles = {'TRAIN': train, 'Validation selection': reference}
        fit_values, fit_ref, held_designs = val.copy(), reference, {}
        bank = FrozenPointResponse(dataset, train)
        if all(independent):
            fit_values, fit_ref = _read_validation_role(methods, 'response_fit', max_pair)
            held_values, held_ref = _read_validation_role(methods, 'response_hold', max_pair)
            roles.update(response_fit=fit_ref, response_hold=held_ref)
            held_values['Spectral-only'] = None
        for (first, x), (second, y) in combinations(roles.items(), 2):
            _disjoint(x, y, f'{first} and {second}')
        if all(independent):
            held_designs = {name: (*design, held_ref['truth']) for name, design in _matrices(bank, held_values, held_ref)}
        fits, reports = {}, {}
        fit_values['Spectral-only'] = None
        for name, design in _matrices(bank, fit_values, fit_ref):
            fits[name], reports[name] = fit_design(*design, fit_ref['truth'], fit_ref['pairs'], 4.,
                                                    local=True, nested=nested, hold=held_designs.get(name))
        elapsed = perf_counter()-start
        record = dict(dataset=dataset, split_seed=split, model_seed=seed, train_pairs=len(train['pairs']),
                      validation_pairs=len(reference['pairs']), fitted_without_test=True, neural_updates=0,
                      response_validation_scope='independent_fit_hold' if all(independent) else 'legacy_validation',
                      role_rows={name: len(row['pairs']) for name, row in roles.items()},
                      feature_names=feature_names(bank._point_model.cfg),
                      forecast_origin='base_mean' if strict_base else 'archived', nested_penalty_selection=nested,
                      shared_fit_wall_sec=elapsed, models={name: dict(report, weights=None if fits[name] is None else fits[name].tolist())
                                                         for name, report in reports.items()})
        (out/f'FROZEN_RESPONSE_FIT_{split}_{seed}.json').write_text(json.dumps(record, indent=2)+'\n')

        # The archive fit is frozen for every method before any TEST archive is opened.
        test = {name: read_role(files['test'], max_pair, expected_test=files['signature']) if strict_base
                else read_role(files['test'], max_pair) for name, files in methods.items()}
        test_reference = next(iter(test.values()))
        for name, split_role in roles.items():
            _disjoint(split_role, test_reference, f'{name} and TEST')
        for item in test.values():
            _match(test_reference, item, 'TEST')
        test_digest = hashlib.sha256(test_reference['pairs'].numpy().tobytes()+test_reference['truth'].numpy().tobytes()).hexdigest()
        test['Spectral-only'] = None
        interval_scores = {}
        for name, (x, point, low, high) in _matrices(bank, test, test_reference):
            adjusted = point if fits[name] is None else point+_shift(x.double(), fits[name], low.double(), high.double(), .5)
            truth = test_reference['truth']
            raw_rmse, raw_mae = _metric(point, truth)
            rmse, mae = _metric(adjusted, truth)
            clipped_rmse, clipped_mae = _metric(point.clamp(1., 5.), truth)
            keys = dict(dataset=dataset, split_seed=split, model_seed=seed, method=name,
                        test_cohort_sha256=test_digest)
            if paired_intervals and name in ('Method7', 'AEMC-NE', 'AutoRec'):
                interval_scores[name] = dict(base=point, shared=adjusted)
            native_metrics = {}
            if strict_base and name in methods:
                files = methods[name]
                _verified_metric(val[name]['prediction'], reference['truth'], files['validation_metrics'], 'base Validation')
                _verified_metric(point, truth, files['base_metrics'], 'base TEST')
                native = point
                if files['native'] != files['test']:
                    native_role = read_role(files['native'], max_pair, expected_test=files['signature'])
                    _match(test_reference, native_role, 'native TEST')
                    native = native_role['prediction']
                native_rmse, native_mae = _verified_metric(native, truth, files['native_metrics'], 'native TEST')
                native_metrics = dict(native_test_RMSE=native_rmse, native_test_MAE=native_mae)
                scores = dict(base=point, native=native, shared=adjusted)
                exposure.extend(_exposure_rows(bank, test_reference['pairs'], truth, scores, keys))
            rows.append(dict(**keys,
                             raw_test_RMSE=raw_rmse, corrected_test_RMSE=rmse, delta_RMSE=rmse-raw_rmse,
                             raw_test_MAE=raw_mae, corrected_test_MAE=mae, delta_MAE=mae-raw_mae,
                             clip_only_test_RMSE=clipped_rmse, clip_only_test_MAE=clipped_mae,
                             base_out_of_range_fraction=float(((point < 1.) | (point > 5.)).float().mean()),
                             shared_minus_clip_RMSE=rmse-clipped_rmse, shared_minus_clip_MAE=mae-clipped_mae,
                             raw_val_RMSE=reports[name].get('raw_val_RMSE'),
                             crossfit_val_RMSE=reports[name].get('crossfit_val_RMSE'),
                             fit_status=reports[name]['status'], test_pairs=len(test_reference['pairs']),
                             **native_metrics))
        intervals.extend(dict(dataset=dataset, split_seed=split, model_seed=seed, test_cohort_sha256=test_digest, **r)
                         for r in _conditional_paired_gaps(test_reference['pairs'], test_reference['truth'],
                                                          interval_scores, num_items, seed=70573+int(split)))
    table = pd.DataFrame(rows)
    table.to_csv(out/'FROZEN_RESPONSE_COMPARISON.csv', index=False)
    if strict_base:
        pd.DataFrame(exposure).to_csv(out/'FROZEN_RESPONSE_EXPOSURE.csv', index=False)
    if intervals:
        pd.DataFrame(intervals).to_csv(out/'FROZEN_PAIRED_USER_INTERVALS.csv', index=False)
    return table
