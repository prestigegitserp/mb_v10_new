import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from v10 import frozen_response
from v10.paired_response import COHORT_KEYS, PHASE_TABLES, report_study
from v10.protocol import digest_tensors
from v10.response import base_forecast


def test_base_forecast_restores_native_state_on_success_and_error():
    model = torch.nn.Module()
    for name, value in dict(conditional_fitted=True, response_fitted=True, response_scale=.3, geometry_scale=.25).items():
        model.register_buffer(name, torch.tensor(value))
    y = torch.tensor([4., 3.])

    def predict(*args):
        assert not model.training and not model.conditional_fitted and not model.response_fitted
        assert model.response_scale == model.geometry_scale == 1.
        return y-.5

    pub = SimpleNamespace(_split_tensors=lambda *args: (None, None, y), _predict_raw_chunked=predict)
    saved = {key: value.clone() for key, value in model.state_dict().items()}
    pred, rmse, mae = base_forecast(pub, model, None, 'val', 12)
    np.testing.assert_array_equal(pred, [3.5, 2.5])
    assert rmse == mae == .5

    def invalid(*args):
        raise RuntimeError('failed forecast')

    pub._predict_raw_chunked = invalid
    with pytest.raises(RuntimeError, match='failed forecast'):
        base_forecast(pub, model, None, 'val', 12)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, saved[key])
    assert model.training


def _write_phase(root, dataset, phase, pairs):
    end = 900 if phase == 'primary' else 950
    parts = {'train': pairs[:end], 'val': pairs[end:1350], 'test': pairs[1350:]}

    def truth(ids):
        return (1+(ids//40+ids % 40) % 5).astype(np.float32)

    pair_t = torch.from_numpy(parts['test'])
    signatures = dict(zip(COHORT_KEYS, (digest_tensors(pair_t//40, pair_t % 40),
                                        digest_tensors(torch.from_numpy(truth(parts['test'])))), strict=True))
    rows = []
    for name, shift in [('Method7', .2), ('AutoRec', -.25), ('AEMC-NE', .35)]:
        folder = root/('final' if phase == 'primary' else 'refit')/name/'split_1'
        if phase == 'refit':
            folder /= 'seed_2'
        archive = folder/'predictions'
        archive.mkdir(parents=True)
        row = dict(dataset=dataset, method=name, split_seed=1, model_seed=2, selection_basis='base_mean',
                   selection_scope='same_split', **signatures)
        info = dict(protocol='aemc-paper', split_seed=1, test_labels_sha256=signatures['test_labels_sha256'],
                    data_signature=dict(num_users=40, num_items=40, test_pair_sha256=signatures['test_pair_sha256']))
        (folder/'V8_PROTOCOL_1.json').write_text(json.dumps(info))
        for role, ids in parts.items():
            target = truth(ids)
            levels = [('base', shift)] if role in ('train', 'val') else [('base', shift), ('native', shift*.5)]
            for view, bias in levels:
                pred = (target+bias).clip(1., 5.)
                path = archive/f'{role}_{view}.npz'
                np.savez(path, pair_id=ids, truth=target, prediction=pred)
                stem = role+'_base' if role != 'train' and view == 'base' else role
                row[stem+'_prediction_file'] = 'D:\\moved_study\\'+path.name
                error = pred-target
                row[stem+'_RMSE'] = float(np.sqrt(np.mean(error**2)))
                row[stem+'_MAE'] = float(np.mean(np.abs(error)))
        rows.append(row)
    table = root/PHASE_TABLES[phase]
    pd.DataFrame(rows).to_csv(table, index=False)
    return table


def test_paired_phases_report_exact_cohorts_and_keep_native_distinct(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    dataset = 'ml-100k'
    monkeypatch.setitem(frozen_response.DATASET_SHAPES, dataset, (40, 40))
    rng = np.random.default_rng(33)
    pairs = rng.permutation(1600)
    primary = _write_phase(tmp_path, dataset, 'primary', pairs)
    refit = _write_phase(tmp_path, dataset, 'refit', pairs)
    first, second = report_study(tmp_path, dataset, 'aemc-paper')
    for root in (first, second):
        assert (root/'research_tables.xlsx').stat().st_size > 1000
        assert (root/'figures/paired_gaps.pdf').stat().st_size > 1000
        report = pd.read_csv(root/'tables/scoring_modes.csv')
        method = report[report.method.eq('Method7')].set_index('view')
        assert method.loc['native', 'RMSE'] < method.loc['base', 'RMSE']
        assert method.loc['shared', 'RMSE'] != method.loc['native', 'RMSE']
    scores = pd.read_csv(primary)
    file = tmp_path/'final/Method7/split_1/predictions/test_base.npz'
    with np.load(file) as archive:
        changed = dict(archive)
    changed['truth'][0] = 1. if changed['truth'][0] != 1. else 2.
    np.savez(file, **changed)
    with pytest.raises(ValueError, match='locked cohort hash'):
        report_study(tmp_path, dataset, 'aemc-paper', phase='primary', plots=False)
    scores[scores.method.ne('AutoRec')].to_csv(refit, index=False)
    with pytest.raises(ValueError, match='both AutoRec and AEMC-NE'):
        report_study(tmp_path, dataset, 'aemc-paper', plots=False)
