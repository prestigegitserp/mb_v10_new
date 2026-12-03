"""Encoder depth, adaptive loss weighting and the optimize stage."""
import json
from dataclasses import replace
import pandas as pd
import pytest
import torch

pytest.importorskip('xlsxwriter')

from helpers import tiny_data, training_pub, small
from v10.config import StudyConfig
from v10.models import instantiate
from v10.protocol import validation_roles
from v10.training import train_v8


def test_depth_two_starts_identical_and_depth_one_is_unchanged():
    torch.set_num_threads(1)
    data = validation_roles(tiny_data(), StudyConfig())
    one = instantiate(data, small('Method1'), 3)
    two = instantiate(data, small('Method1', history_depth=2), 3)
    missing = two.load_state_dict(one.state_dict(), strict=False)
    assert all('.blocks.' in k for k in missing.missing_keys) and missing.missing_keys
    one.eval(); two.eval()
    with torch.no_grad():
        torch.testing.assert_close(one.predict_raw_pairs(data, data.val_users, data.val_items),
                                   two.predict_raw_pairs(data, data.val_users, data.val_items), atol=1e-6, rtol=0)
    # depth=1 adds no parameters at all (V8 checkpoints/initialisation unchanged)
    assert not any('.blocks.' in k for k in one.state_dict())


@pytest.mark.parametrize('mode', ['uncertainty', 'gradnorm', 'dwa'])
@pytest.mark.parametrize('method', ['Method1', 'Method5'])
def test_adaptive_weighting_trains_and_logs_weights(mode, method):
    torch.set_num_threads(1)
    data = validation_roles(tiny_data(), StudyConfig())
    data.test_ratings_raw.fill_(float('nan'))
    cfg = small(method, loss_weighting=mode, max_epochs=4)
    model = instantiate(data, cfg, 13)
    result = train_v8(training_pub(), model, data, cfg, None)
    weights = [r.get('weight_aux') for r in result['history'] if 'weight_aux' in r]
    assert weights and all(w == w and w > 0 for w in weights)
    if mode == 'uncertainty':
        assert model.loss_log_variance.grad is not None or model.loss_log_variance.requires_grad


def test_method7_rejects_aux_weighting():
    with pytest.raises(ValueError):
        small('Method7', loss_weighting='gradnorm').validate()


def test_optimize_stage_end_to_end_and_feeds_the_scan(tmp_path):
    from v10.entry import run
    torch.set_num_threads(1)
    file = tmp_path / 'settings.json'
    file.write_text(json.dumps(dict(split_validation_roles=False,
        models={f'Method{i}': dict(hidden_dim=12, probability_fit=False) for i in range(1, 8)})))
    args = ['--datasets', 'synthetic', '--methods', 'Method4,Method7', '--quick', '--k', '4',
            '--split-seeds', '4101', '--model-seeds', '11', '--v8-config', str(file), '--v8-threads', '1',
            '--v8-search-jobs-per-method', '1', '--no-v8-isolate-jobs', '--v8-no-plots', '--v8-storage', 'resident',
            '--output', str(tmp_path / 'run')]
    import v10.engine as engine
    original = engine.make_base
    def tiny(pub, a, dataset):
        cfg = original(pub, a, dataset)
        cfg.data.synthetic_users = 18; cfg.data.synthetic_items = 22; cfg.data.synthetic_rank = 3; cfg.data.synthetic_density = .7
        return cfg
    engine.make_base = tiny
    try:
        run(['scan', '--scan-only', *args])
        run(['optimize', '--optimize-level', 'light', *args])
        root = tmp_path / 'run/synthetic/optimize'
        trials = pd.read_csv(root / 'OPTIMIZE_TRIALS.csv')
        assert not any(c.startswith('test_') for c in trials)
        assert set(trials.phase) >= {'A', 'C'} and set(trials.method) == {'Method4', 'Method7'}
        assert {'bottleneck_K', 'encoder_depth', 'fusion_readout', 'collaborative_l2'} <= set(trials.factor)
        assert any('adaptive' in s for s in trials[trials.method == 'Method4'].setting)
        summary = pd.read_csv(root / 'OPTIMIZATION_SUMMARY.csv')
        assert set(summary.Method) == {'Method4', 'Method7'} and summary.TEST_RMSE_final.notna().all()
        assert (root / 'LOSS_SCALE_ANALYSIS.csv').is_file() and (root / 'ARCHITECTURE_FACTOR_EFFECTS.csv').is_file()
        payload = json.loads((root / 'OPTIMIZED_CONFIGS.json').read_text())
        for record in payload['methods'].values():   # make sure it differs from the default job
            record['config']['collaborative_l2'] = 7.0
        configs = tmp_path / 'optimized.json'
        configs.write_text(json.dumps(payload))
        # A new study can select among search winners and the optimized configs by VALIDATION.
        args2 = [a if a != str(tmp_path / 'run') else str(tmp_path / 'run2') for a in args]
        args2[args2.index('--v8-search-jobs-per-method') + 1] = '2'
        run(['scan', '--scan-only', '--v8-optimized', str(configs), *args2])
        ranked = pd.read_csv(tmp_path / 'run2/synthetic/search/hyperparameter_validation_all.csv')
        assert {'optimized__Method4', 'optimized__Method7'} <= set(ranked.scan_job)
    finally:
        engine.make_base = original
