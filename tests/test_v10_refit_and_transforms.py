"""Data-role transforms (sparsity, refit) must reach the isolated job workers."""
import json
import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip('xlsxwriter')

from v10.transforms import thin_training, refit_roles, without_dropped
from v10.entry import run


def frame():
    rng = np.random.default_rng(0)
    rows = [(u, i, float(rng.integers(1, 6))) for u in range(20) for i in range(15) if rng.random() < .6]
    df = pd.DataFrame(rows, columns=['userId', 'movieId', 'rating'])
    df['split'] = rng.choice(['train', 'train', 'train', 'val', 'test'], size=len(df))
    return df


def test_thinning_relabels_train_only_and_keeps_support():
    df = frame()
    out = thin_training(df, .5, seed=7)
    assert out.index.equals(df.index) and len(out) == len(df)
    held = ~df.split.eq('train')
    assert out[held].split.equals(df[held].split)
    kept = without_dropped(out)
    train = kept[kept.split == 'train']
    assert 0.4 < len(train) / (df.split == 'train').sum() < 0.75
    assert set(train.userId) == set(df[df.split == 'train'].userId)
    assert set(train.movieId) == set(df[df.split == 'train'].movieId)


def test_refit_moves_validation_into_train_and_never_touches_test():
    df = frame()
    out = refit_roles(df, .1, seed=3, minimum=2)
    assert out[df.split == 'test'].split.eq('test').all()
    assert (out.split == 'val').sum() == max(2, round((df.split == 'val').sum() * .1))
    assert (out.split == 'train').sum() == (df.split == 'train').sum() + (df.split == 'val').sum() - (out.split == 'val').sum()


def test_refit_keeps_per_update_encoder_decay_from_the_primary_budget():
    from types import SimpleNamespace
    from helpers import small, tiny_data
    from v10.models import instantiate
    from v10.refit import fix_epochs
    from v10.training import optimizer_groups

    cfg = small('Method1', max_epochs=100, steps_per_epoch=2)
    data = tiny_data()
    _, primary = optimizer_groups(instantiate(data, cfg), 200)
    study = SimpleNamespace(v8=SimpleNamespace(models={'Method1': cfg}))
    assert fix_epochs(study, 'Method1', 10) == 10
    _, refit = optimizer_groups(instantiate(data, cfg), 20)
    assert refit == primary


def test_aemc_refit_can_retain_only_the_linear_warm_start():
    from types import SimpleNamespace
    from helpers import tiny_data, training_pub
    from v10.aemc_baseline import AEMCConfig, AEMCNE, train_aemcne
    from v10.refit import fix_epochs

    torch.set_num_threads(1)
    cfg = AEMCConfig(main_hidden_dim=4, element_hidden_dim=3, initialization='identity-transfer',
                     max_epochs=8, warm_start_epochs=2, eval_every=1, val_patience=3)
    study = SimpleNamespace(v8=SimpleNamespace(models={}), aemcne=cfg)
    assert fix_epochs(study, 'AEMC-NE', 0) == 0
    data = tiny_data()
    data.test_ratings_raw.fill_(float('nan'))
    model = AEMCNE(data, cfg, torch.device('cpu'))
    fitted = train_aemcne(training_pub(), model, data, cfg, chunk_size=32)
    assert fitted['best_epoch'] == fitted['final_optimizer_steps'] == 0
    assert fitted['warm_start_epochs'] == fitted['warm_start_optimizer_steps'] == 2


def arguments(tmp_path, methods):
    file = tmp_path / 'settings.json'
    file.write_text(json.dumps(dict(models={f'Method{i}': dict(hidden_dim=12, probability_fit=False) for i in range(1, 8)})))
    # Isolated workers ON (the default production path).
    return ['--datasets', 'synthetic', '--methods', methods, '--quick', '--k', '4',
            '--split-seeds', '4101', '--model-seeds', '11', '--v8-config', str(file),
            '--v8-threads', '1', '--v8-search-jobs-per-method', '1',
            '--v8-no-plots', '--v8-storage', 'resident', '--output', str(tmp_path / 'run')]


def test_sparsity_and_refit_are_applied_inside_isolated_workers(tmp_path, capsys):
    torch.set_num_threads(1)
    args = arguments(tmp_path, 'BiasMF,Method4')
    run(['scan', '--scan-only', *args])
    run(['final', *args])
    root = tmp_path / 'run/synthetic'
    run(['sparsity', '--keep-rates', '0.5', *args])
    sparse = pd.read_csv(root / 'sparsity/keep_0.5/locked_test_runs.csv')
    assert (sparse.train_keep_realized < .75).all(), sparse.train_keep_realized
    final = pd.read_csv(root / 'final_locked_test_all.csv')
    run(['refit', *args])
    refit = pd.read_csv(root / 'refit/refit_locked_test_all.csv')
    assert set(refit.method) == set(final.method)
    base_train = (pd.read_csv(root / 'final' / 'BiasMF' / 'split_4101' / 'split_assignments_4101.csv').split == 'train').sum()
    assert (refit.refit_train_pairs > base_train).all()
    assert refit.test_RMSE.notna().all()
    summary = pd.read_csv(root / 'refit/REFIT_VS_PRIMARY.csv')
    assert set(summary.method) == {'BiasMF', 'Method4'}
    assert (root / 'refit/PAPER_TABLE.md').is_file()
    assert refit.best_epoch.eq(refit.refit_epochs).all()
    assert set(refit.test_cohort_verification) == {'pairs_and_labels'}
    report = json.loads((root / 'refit/REFIT_REPORT_STATUS.json').read_text())
    assert report['paired_runs'] == report['primary_runs'] == 2
    assert (root / 'refit/publication/research_tables.xlsx').is_file()
    # The refit never changes the frozen hyperparameters except the epoch schedule.
    for _, row in refit.iterrows():
        primary = json.loads(row.primary_config_key)['config']
        current = json.loads(row.config_key)['config']
        changed = {k for k in primary if primary.get(k) != current.get(k)}
        assert changed <= {'max_epochs', 'val_patience', 'encoder_decay_reference_epochs'}, changed
        if 'encoder_decay_reference_epochs' in changed:
            assert current['encoder_decay_reference_epochs'] == primary['max_epochs']
    process_file = root / 'refit/BiasMF/split_4101/seed_11/V8_JOB_PROCESS.json'
    process_record = process_file.read_bytes()
    run(['refit', '--resume', *args])
    assert process_file.read_bytes() == process_record
    assert '[RESUME REPORT]' in capsys.readouterr().out


def test_refit_reports_only_matched_seeds_on_an_interrupted_study(tmp_path, monkeypatch):
    from v10.refit import rebuild
    from v10 import reporting

    monkeypatch.setattr(reporting, 'generate_report', lambda *args, **kwargs: None)
    folder = tmp_path / 'refit'
    folder.mkdir()
    config = json.dumps({'config': {}})
    rows = pd.DataFrame([dict(dataset='ml-1m', method='AutoRec', split_seed=1, model_seed=1,
                              test_RMSE=.8, test_MAE=.6, config_key=config),
                         dict(dataset='ml-1m', method='AutoRec', split_seed=2, model_seed=1,
                              test_RMSE=.9, test_MAE=.7, config_key=config)])
    rows.to_csv(tmp_path / 'final_locked_test_all.csv', index=False)
    rows.iloc[[0]].assign(test_RMSE=.79, test_MAE=.59).to_csv(folder / 'refit_locked_test_all.csv', index=False)
    status = rebuild(tmp_path, 'aemc-paper', plots=False)
    summary = pd.read_csv(folder / 'REFIT_VS_PRIMARY.csv').iloc[0]
    assert status['status'] == 'partial'
    assert summary.paired_runs == 1 and summary.primary_runs == 2
    assert summary.primary_test_RMSE == pytest.approx(.8)
    assert summary.change_test_RMSE == pytest.approx(-.01)
    search = tmp_path / 'search'
    job = search / 'jobs/default__AutoRec'
    job.mkdir(parents=True)
    rows.assign(scan_job='default__AutoRec', n=1).to_csv(search / 'validation_winners.csv', index=False)
    for seed in rows.split_seed:
        fitted = tmp_path / 'final' / 'AutoRec' / f'split_{seed}'
        fitted.mkdir(parents=True)
        (fitted / 'V8_JOB_STATUS.json').write_text(json.dumps({'status': 'COMPLETED', 'results_sha256': 'archived'}))
        for directory in (fitted, job):
            (directory / f'V8_PROTOCOL_{seed}.json').write_text(json.dumps({'data_signature': {}}))
    from v10.readiness import build_checklist
    checklist = build_checklist(tmp_path)
    assert checklist['complete_primary'] and checklist['missing_final_job_score_archives'] == 2
    assert checklist['refit'] == {'status': 'partial', 'paired_runs': 1, 'expected_runs': 2}
    assert not checklist['stages']['refit_train_plus_validation']
