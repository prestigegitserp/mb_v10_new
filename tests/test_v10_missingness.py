"""AEMC-NE Appendix F protocols: MCAR (p=0.10) and MNAR (p(r)=sigmoid(r)-0.15)."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from v10.transforms import missing_probability, missingness_roles


def frame(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(dict(userId=rng.integers(0, 300, n), movieId=rng.integers(0, 400, n),
                             rating=rng.integers(1, 6, n).astype(float)))


def test_missing_probabilities_follow_the_paper():
    r = np.arange(1, 6, dtype=float)
    assert np.allclose(missing_probability(r, "mcar"), .10)
    expected = 1 / (1 + np.exp(-r)) - .15
    assert np.allclose(missing_probability(r, "mnar"), expected)
    assert math.isclose(expected[0], .5811, abs_tol=1e-4) and np.all(np.diff(expected) > 0)
    with pytest.raises(ValueError):
        missing_probability(np.array([-10., 10., 20.]), "mnar")


@pytest.mark.parametrize("mechanism", ["mcar", "mnar"])
def test_roles_are_deterministic_and_match_the_mechanism(mechanism):
    raw = frame()
    a = missingness_roles(raw, mechanism, 4101)
    b = missingness_roles(raw, mechanism, 4101)
    assert (a.split == b.split).all()
    assert not (a.split == missingness_roles(raw, mechanism, 4102).split).all()
    test = a.split == "test"
    expected = missing_probability(raw.rating.to_numpy(), mechanism).mean()
    assert abs(test.mean() - expected) < .015
    observed = (~test).sum()
    assert abs((a.split == "val").sum() - .05 * observed) <= 1
    if mechanism == "mnar":
        rate = a.assign(t=test).groupby("rating").t.mean()
        assert rate.is_monotonic_increasing and rate[5.] - rate[1.] > .2   # high ratings go missing more
    else:
        rate = a.assign(t=test).groupby("rating").t.mean()
        assert rate.max() - rate.min() < .03


def test_launcher_and_reference_tables_know_the_new_protocols(tmp_path):
    from paper_v10 import parser, resolve_recipe, build_commands
    from v10.paper_tables import build
    a, _ = resolve_recipe(parser().parse_args(['--stage', 'scan', '--output', str(tmp_path), '--profile', 'light',
                                               '--protocol', 'aemc-mnar', '--datasets', 'ml-100k']))
    command = build_commands(a)[0][2]
    assert command[command.index('--v8-protocol') + 1] == 'aemc-mnar'
    rows = [dict(dataset='ml-100k', method=m, split_seed=1, test_RMSE=v, test_NDCG_testset_1=.9)
            for m, v in (('AutoRec', .99), ('AEMC-NE', .93))]
    build(tmp_path, pd.DataFrame(rows), protocol='aemc-mnar')
    ref = pd.read_csv(tmp_path / 'PAPER_REFERENCE_COMPARISON.csv')
    mnar = ref[ref.published_protocol == 'aemc-mnar'].set_index('method')
    assert mnar.loc['AutoRec', 'published_RMSE'] == .988 and mnar.loc['AEMC-NE', 'published_RMSE'] == .920
    assert mnar.same_protocol.all() and not ref[ref.published_protocol == 'aemc-paper'].same_protocol.any()


def test_other_metric_references_are_written(tmp_path):
    from v10.paper_tables import build
    rows = [dict(dataset='ml-1m', method='AEMC-NE', split_seed=s, test_RMSE=.83, **{'test_NDCG_testset@1': .92,
                 'test_NDCG_testset@10': .944}) for s in (1, 2)]
    build(tmp_path, pd.DataFrame(rows), protocol='aemc-paper')
    other = pd.read_csv(tmp_path / 'PAPER_REFERENCE_OTHER_METRICS.csv').set_index('metric')
    assert other.loc['NDCG@1', 'published'] == .9222 and bool(other.loc['NDCG@1', 'same_protocol'])
    assert abs(other.loc['NDCG@10', 'difference'] - (.944 - .9446)) < 1e-9


def test_end_to_end_quick_run_uses_missing_test_roles(tmp_path):
    import torch
    from v10.entry import run
    torch.set_num_threads(1)
    file = tmp_path / 'settings.json'
    file.write_text(json.dumps(dict(models={f'Method{i}': dict(hidden_dim=12) for i in range(1, 8)})))
    import v10.engine as engine
    original = engine.make_base
    def tiny(pub, a, dataset):
        cfg = original(pub, a, dataset)
        cfg.data.synthetic_users = 30; cfg.data.synthetic_items = 36; cfg.data.synthetic_rank = 3
        cfg.data.synthetic_density = .8
        return cfg
    engine.make_base = tiny
    try:
        args = ['--datasets', 'synthetic', '--methods', 'Method7,AutoRec', '--quick', '--k', '4',
                '--split-seeds', '4101', '--model-seeds', '11', '--v8-config', str(file), '--v8-threads', '1',
                '--v8-search-jobs-per-method', '1', '--no-v8-isolate-jobs', '--v8-no-plots',
                '--v8-storage', 'resident', '--v8-protocol', 'aemc-mcar', '--output', str(tmp_path / 'run')]
        run(['scan', '--scan-only', *args])
        run(['final', *args])
        root = tmp_path / 'run/synthetic'
        protocol = json.loads(next(root.rglob('V8_PROTOCOL_4101.json')).read_text())
        assert protocol['protocol'] == 'aemc-mcar'
        total = protocol['train_pairs'] + protocol['validation_original'] + protocol['test_pairs']
        assert .04 < protocol['test_pairs'] / total < .17
        observed = protocol['train_pairs'] + protocol['validation_original']
        assert abs(protocol['validation_original'] - .05 * observed) <= 1
        final = pd.read_csv(root / 'final_locked_test_all.csv')
        assert set(final.method) == {'Method7', 'AutoRec'} and final.test_RMSE.notna().all()
    finally:
        engine.make_base = original
