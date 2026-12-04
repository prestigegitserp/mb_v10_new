"""Apply the same validation-fitted response to already frozen model predictions."""

import hashlib
import json
import re
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from .candidates import local_spectral_options
from .conditional_response import _inputs, _shift, fit_design
from .config import ModelConfig
from .history import make_history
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
            key = int(match['split']), int(match['seed'])
            group = groups.setdefault(key, {})
            if match['method'] in group:
                raise ValueError(f'Duplicate forecast for {match["method"]} and split/model seed {key}')
            group[match['method']] = files
    if not groups:
        raise ValueError('No complete TRAIN, Validation and TEST prediction archive triplets found')
    return groups


def read_role(path, max_pair, *, use_prediction=True):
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


def compare(dataset, groups, out, *, nested=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    num_users, num_items = DATASET_SHAPES[dataset]
    max_pair = num_users*num_items
    rows = []
    for (split, seed), methods in sorted(groups.items()):
        start = perf_counter()
        train, val = None, {}
        for name, files in methods.items():
            current = read_role(files['train'], max_pair, use_prediction=False)
            if train is None:
                train = current
            else:
                _match(train, current, 'TRAIN')
            val[name] = read_role(files['val'], max_pair)
            _match(next(iter(val.values())), val[name], 'Validation')
        reference = next(iter(val.values()))
        _disjoint(train, reference, 'TRAIN and Validation')
        bank = FrozenPointResponse(dataset, train)
        fits, reports = {}, {}
        val['Spectral-only'] = None
        for name, design in _matrices(bank, val, reference):
            fits[name], reports[name] = fit_design(*design, reference['truth'], reference['pairs'], 4.,
                                                    local=True, nested=nested)
        elapsed = perf_counter()-start
        record = dict(dataset=dataset, split_seed=split, model_seed=seed, train_pairs=len(train['pairs']),
                      validation_pairs=len(reference['pairs']), fitted_without_test=True, neural_updates=0,
                      shared_fit_wall_sec=elapsed, models={name: dict(report, weights=None if fits[name] is None else fits[name].tolist())
                                                         for name, report in reports.items()})
        (out/f'FROZEN_RESPONSE_FIT_{split}_{seed}.json').write_text(json.dumps(record, indent=2)+'\n')

        # The archive fit is frozen for every method before any TEST archive is opened.
        test = {name: read_role(files['test'], max_pair) for name, files in methods.items()}
        test_reference = next(iter(test.values()))
        _disjoint(train, test_reference, 'TRAIN and TEST')
        _disjoint(reference, test_reference, 'Validation and TEST')
        for item in test.values():
            _match(test_reference, item, 'TEST')
        test_digest = hashlib.sha256(test_reference['pairs'].numpy().tobytes()+test_reference['truth'].numpy().tobytes()).hexdigest()
        test['Spectral-only'] = None
        for name, (x, point, low, high) in _matrices(bank, test, test_reference):
            adjusted = point if fits[name] is None else point+_shift(x.double(), fits[name], low.double(), high.double(), .5)
            raw_rmse, raw_mae = _metric(point, test_reference['truth'])
            rmse, mae = _metric(adjusted, test_reference['truth'])
            rows.append(dict(dataset=dataset, split_seed=split, model_seed=seed, method=name,
                             raw_test_RMSE=raw_rmse, corrected_test_RMSE=rmse, delta_RMSE=rmse-raw_rmse,
                             raw_test_MAE=raw_mae, corrected_test_MAE=mae, delta_MAE=mae-raw_mae,
                             raw_val_RMSE=reports[name].get('raw_val_RMSE'),
                             crossfit_val_RMSE=reports[name].get('crossfit_val_RMSE'),
                             fit_status=reports[name]['status'], test_pairs=len(test_reference['pairs']),
                             test_cohort_sha256=test_digest))
    table = pd.DataFrame(rows)
    table.to_csv(out/'FROZEN_RESPONSE_COMPARISON.csv', index=False)
    return table
