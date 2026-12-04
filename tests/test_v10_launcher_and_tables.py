"""Launcher recipes, budgets, loss-weight algebra, MF definition and manuscript tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from paper_v10 import parser, resolve_recipe, build_commands, main, effective


def _stages(commands):
    return [(stage, cmd[2]) for _, stage, cmd in commands]


def _value(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_paper_profile_searches_one_split_and_tests_all_splits(tmp_path):
    a, _ = resolve_recipe(parser().parse_args(['--stage', 'all', '--profile', 'paper', '--datasets', 'ml-1m',
                                               '--output', str(tmp_path)]))
    commands = build_commands(a)
    stages = [stage for _, stage, _ in commands]
    assert stages[:3] == ['scan', 'test', 'lossweights']
    assert 'ablation-fixed' not in stages and 'lossstudy' not in stages
    scan = next(c for _, s, c in commands if s == 'scan')
    final = next(c for _, s, c in commands if s == 'test')
    assert _value(scan, '--split-seeds') == '4101' and _value(scan, '--model-seeds') == '11'
    assert _value(final, '--split-seeds') == '4101,4102,4103,4104,4105'
    assert _value(final, '--model-seeds') == '11,22'
    assert '--scan-only' in scan and final[2] == 'final'
    kstudy = next(c for _, s, c in commands if s == 'kstudy')
    assert _value(kstudy, '--k') == '10,20,50'
    loss = next(c for _, s, c in commands if s == 'lossweights')
    assert _value(loss, '--loss-grid') == '0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1'
    # Baselines are never truncated unless the user explicitly asks.
    assert all('--v8-baseline-max-epochs' not in c for _, _, c in commands)


@pytest.mark.parametrize('dataset', ['ml-100k', 'ml-1m'])
def test_paper_aemc_uses_archived_notebook_budget(tmp_path, dataset):
    a, _ = resolve_recipe(parser().parse_args(['--stage', 'develop', '--profile', 'paper', '--protocol', 'aemc-paper',
                                               '--datasets', dataset, '--include-refit', '--output', str(tmp_path)]))
    commands = build_commands(a)
    assert [s for _, s, _ in commands] == ['scan', 'test', 'refit']
    _, scan = commands[0][1:]
    assert _value(scan, '--split-seeds') == '4101'
    assert _value(scan, '--v8-search-jobs-per-method') == '10'
    assert _value(scan, '--v8-max-epochs') == '250' and _value(scan, '--v8-steps-per-epoch') == '3'
    for _, _, command in commands[1:]:
        assert _value(command, '--split-seeds') == ','.join(map(str, range(4101, 4121)))
        assert _value(command, '--model-seeds') == '11'
    assert _value(commands[2][2], '--refit-monitor-fraction') == ('0.45' if dataset == 'ml-100k' else '0.1')
    assert effective(a, dataset)['kstudy_k'] == '10,20,50'


def test_baseline_paper_replay_goes_through_all_paper_splits(tmp_path):
    args = ['--stage', 'all', '--profile', 'paper', '--protocol', 'aemc-paper', '--datasets', 'ml-1m',
            '--baseline-paper-replay', '--include-refit', '--output', str(tmp_path)]
    recipe, _ = resolve_recipe(parser().parse_args(args))
    commands = build_commands(recipe)
    assert [stage for _, stage, _ in commands] == ['scan', 'test', 'refit', 'report', 'audit']
    scan = commands[0][2]
    assert '--v8-paper-replay' in scan
    assert _value(scan, '--methods') == 'AEMC-NE,AutoRec'
    assert len(_value(scan, '--split-seeds').split(',')) == 20
    assert _value(scan, '--split-seeds') == _value(commands[1][2], '--split-seeds')


def test_dataset_budget_override_and_cli_precedence(tmp_path):
    a, _ = resolve_recipe(parser().parse_args(['--stage', 'plan', '--profile', 'paper', '--output', str(tmp_path),
                                               '--max-epochs', '77']))
    assert effective(a, 'ml-10m')['split_seeds'] == '4101,4102,4103'
    assert effective(a, 'ml-10m')['max_epochs'] == 77


def test_saved_recipe_restores_and_rejects_scientific_changes(tmp_path):
    args = ['--stage', 'scan', '--output', str(tmp_path), '--profile', 'light', '--protocol', 'aemc-paper',
            '--data-root', str(tmp_path / 'data')]
    a, path = resolve_recipe(parser().parse_args(args))
    payload = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    path.write_text(json.dumps({'settings': payload}))
    b, _ = resolve_recipe(parser().parse_args(['--stage', 'test', '--output', str(tmp_path)]))
    assert b.protocol == 'aemc-paper' and b.profile == 'light'
    command = build_commands(b)[0][2]
    assert _value(command, '--v8-protocol') == 'aemc-paper'
    with pytest.raises(ValueError, match='fresh'):
        resolve_recipe(parser().parse_args(['--stage', 'test', '--output', str(tmp_path), '--protocol', 'common']))


def test_optimize_output_can_join_study_before_scan(tmp_path):
    path = tmp_path / 'V10_RECIPE.json'
    path.write_text(json.dumps({'settings': {'optimized_configs': None}}))
    output = str(tmp_path / 'OPTIMIZED_CONFIGS.json')
    args = parser().parse_args(['--stage', 'scan', '--output', str(tmp_path), '--optimized-configs', output])
    resolved, _ = resolve_recipe(args)
    assert resolved.optimized_configs == output
    manifest = tmp_path / 'ml-100k/search/V8_SEARCH_PLAN.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{}')
    with pytest.raises(ValueError, match='fresh'):
        resolve_recipe(args)


def test_saved_effective_budget_and_fresh_optimize_scope(tmp_path):
    settings = {'datasets': 'ml-1m', 'protocol': 'aemc-paper', 'profile': 'paper'}
    from paper_v10 import budget_for
    budget = budget_for('paper', 'ml-1m', 'aemc-paper')
    budget['max_epochs'] = 219
    (tmp_path / 'V10_RECIPE.json').write_text(json.dumps({
        'settings': settings, 'effective_budgets': {'ml-1m': budget}}))
    recipe, _ = resolve_recipe(parser().parse_args(['--stage', 'optimize', '--output', str(tmp_path)]))
    cmd = build_commands(recipe)[0][2]
    assert _value(cmd, '--v8-max-epochs') == '219'
    assert _value(cmd, '--analysis-source') == 'defaults' and '--optimize-validation-only' in cmd
    assert _value(cmd, '--split-seeds') == '4101'


def test_estimator_uses_matching_aemc_paper_repetitions():
    from estimate_v10 import main as estimate
    plan = estimate(['--profile', 'paper', '--protocol', 'aemc-paper', '--dataset', 'ml-1m',
                     '--methods', 'Method7', '--include-refit'])
    counts = {row['stage'].split()[0]: row['trainings'] for row in plan['summary']}
    assert counts['scan'] == 10 and counts['test'] == counts['refit'] == 20


def test_smoke_uses_quick_scan_and_test(tmp_path):
    a, _ = resolve_recipe(parser().parse_args(['--stage', 'smoke', '--output', str(tmp_path)]))
    commands = build_commands(a)
    assert [s for _, s, _ in commands] == ['scan', 'test']
    assert all('--quick' in c for _, _, c in commands)


@pytest.mark.parametrize('stage', ['develop', 'smoke'])
def test_paired_recipe_locks_base_selection_and_builds_reports_after_refit(tmp_path, stage):
    args = ['--stage', stage, '--output', str(tmp_path), '--paired-response', '--include-refit']
    resolved, _ = resolve_recipe(parser().parse_args(args))
    commands = build_commands(resolved)
    assert [stage for _, stage, _ in commands] == ['scan', 'test', 'refit', 'response-report']
    assert all('--v8-base-mean-selection' in command for _, _, command in commands[:3])
    assert _value(commands[-1][2], '--phase') == 'all'


def test_status_reports_pending_test_without_training(tmp_path):
    assert main(['--stage', 'status', '--output', str(tmp_path)]) == 0
    result = json.loads((tmp_path / 'ml-100k/MANUSCRIPT_CHECKLIST.json').read_text())
    assert result['status'] == 'TEST_PENDING'


def test_alpha_beta_parameterisation_and_adam_normalisation():
    from helpers import small
    from v10.lossweights import weights_of, with_weights
    m1 = small('Method1', mechanism_auxiliary_weight=.25)
    assert weights_of(m1)[:2] == (1.0, .25)
    assert weights_of(m1)[2] == pytest.approx(.8)
    trial = with_weights(m1, .3)
    assert trial.prediction_weight == pytest.approx(.7) and trial.mechanism_auxiliary_weight == pytest.approx(.3)
    m7 = with_weights(small('Method7'), .5)
    assert m7.ensemble_mean_weight == .5 and weights_of(m7)[:2] == (.5, .5)


def test_alpha_scales_only_the_prediction_term():
    from helpers import tiny_data, training_pub, small
    from v10.config import StudyConfig
    from v10.models import instantiate
    from v10.protocol import validation_roles
    data = validation_roles(tiny_data(), StudyConfig())
    cfg = small('Method1')
    model = instantiate(data, cfg, 5)
    h = model.history(torch.ones(len(data.train_users), dtype=torch.bool))
    s = model.prepare(h)
    lp, la, _ = model.loss_for_targets(h, s, data.train_users, data.train_items, data.train_ratings_raw)
    assert torch.isfinite(lp) and torch.isfinite(la)
    with pytest.raises(ValueError):
        small('Method1', prediction_weight=1.5).validate()


def test_global_mean_mf_has_frozen_offset_and_no_biases():
    from types import SimpleNamespace
    import sys
    from v10.engine import load_v8
    core, pub = load_v8()
    from v10.baselines import make_global_mean_mf
    cfg = pub.BiasMFConfig(latent_dim=3, use_bias=False)
    model = make_global_mean_mf(pub.BiasMF(5, 4, cfg, torch.device('cpu')))
    with torch.no_grad():
        model.mu.fill_(3.5)
    u = torch.tensor([0, 1]); i = torch.tensor([2, 3])
    expected = 3.5 + (model.U(u) * model.V(i)).sum(1)
    torch.testing.assert_close(model.forward_pairs(u, i), expected)
    assert not model.mu.requires_grad and not model.bu.weight.requires_grad


def test_paper_table_mean_sd_over_outer_splits_and_reference_protocols(tmp_path):
    from v10.paper_tables import build
    rows = []
    for split, base in ((1, .84), (2, .86)):
        for seed in (11, 22):
            for method, shift in (('AEMC-NE', 0.), ('Method7', -.01)):
                rows.append(dict(dataset='ml-1m', method=method, split_seed=split, model_seed=seed,
                                 test_RMSE=base + shift, test_MAE=.66, val_RMSE=base, train_RMSE=.7,
                                 **{'test_NDCG_testset@10': .94}))
    table = build(tmp_path, pd.DataFrame(rows), protocol='aemc-paper')
    m7 = table[table.method == 'Method7'].iloc[0]
    assert m7['RMSE mean'] == pytest.approx(.84) and m7['RMSE sd'] == pytest.approx(np.std([.83, .85], ddof=1))
    assert m7.outer_splits == 2 and m7.seeds_per_split == 2
    ref = pd.read_csv(tmp_path / 'PAPER_REFERENCE_COMPARISON.csv')
    aemc = ref[ref.method == 'AEMC-NE'].iloc[0]
    assert aemc.published_RMSE == .8248 and bool(aemc.same_protocol)
    assert '**' in (tmp_path / 'PAPER_TABLE.md').read_text(encoding='utf-8')


def test_paired_results_distinguish_partial_coverage_and_missing_label_hashes(tmp_path):
    from v10.paper_tables import build

    splits = pd.DataFrame(dict(dataset=['ml-1m']*3, method=['Method1', 'AEMC-NE', 'Method1'],
                               split_seed=[4101, 4101, 4102], model_seed=[11]*3,
                               test_RMSE=[.83, .84, .82], test_pair_sha256=['a', 'a', 'b']))
    build(tmp_path, splits, 'aemc-paper')
    row = pd.read_csv(tmp_path/'PAIRED_BASELINES.csv').iloc[0]
    assert (row.paired_runs, row.method_runs, row.baseline_runs) == (1, 2, 1)
    assert not row.paired_test_hashes_verified


def test_frozen_controls_skip_archived_architectures():
    from v10.lineage import frozen_controls
    v7 = frozen_controls('v7')
    assert 'Method3' not in v7 and 'Method5' not in v7 and 'Method6' in v7
    assert all(cfg.lineage == 'v8' for cfg in v7.values())
