"""Method7 + AR context: TRAIN-only, starts as Method7, no query-label leakage, restorable."""
from dataclasses import replace
import pytest
import torch

from helpers import tiny_data, training_pub, small
from v10.config import StudyConfig
from v10.models import instantiate
from v10.protocol import validation_roles
from v10.training import train_v8


def _pair(seed=5):
    torch.set_num_threads(1)
    data = validation_roles(tiny_data(), StudyConfig())
    base = small('Method7', autorec_hidden=6, autorec_epochs=3)
    plain = instantiate(data, base, seed)
    variant = instantiate(data, replace(base, autorec_context=True), seed)
    return data, base, plain, variant


def test_variant_starts_exactly_as_method7():
    data, base, plain, variant = _pair()
    state = {k: v for k, v in plain.state_dict().items()}
    missing = variant.load_state_dict(state, strict=False)
    assert all(k.startswith('ar_context.') for k in missing.missing_keys) and not missing.unexpected_keys
    plain.eval(); variant.eval()
    with torch.no_grad():
        a = plain.predict_raw_pairs(data, data.val_users, data.val_items)
        b = variant.predict_raw_pairs(data, data.val_users, data.val_items)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
    assert bool(variant.ar_context.fitted)


def test_autorec_context_is_fitted_on_train_only_and_ignores_heldout_labels():
    data, base, _, variant = _pair()
    data.val_ratings_raw.fill_(float('nan')); data.test_ratings_raw.fill_(float('nan'))
    variant.ar_context.fit(data, variant.cfg, 5)
    assert torch.isfinite(variant.ar_context.item_w).all() and torch.isfinite(variant.ar_context.user_w).all()


def test_query_ratings_do_not_enter_their_own_context_code():
    data, base, _, variant = _pair()
    variant.ar_context.fit(data, variant.cfg, 5)
    with torch.no_grad():
        variant.ar_context.item_proj.weight.normal_(); variant.ar_context.user_proj.weight.normal_()
    keep = torch.arange(len(data.train_users)) % 3 != 0
    h = variant.history(keep)
    before = [x.clone() for x in variant.ar_context.codes(h)]
    data.train_ratings_raw[~keep] = 999.
    h2 = variant.history(keep)
    after = variant.ar_context.codes(h2)
    for x, y in zip(before, after):
        torch.testing.assert_close(x, y, atol=0, rtol=0)


def test_variant_trains_and_round_trips_through_checkpoints(tmp_path):
    data, base, _, _ = _pair()
    data.test_ratings_raw.fill_(float('nan'))
    cfg = replace(base, autorec_context=True)
    model = instantiate(data, cfg, 9)
    train_v8(training_pub(), model, data, cfg, None)
    from v10.checkpoints import save, load
    p = model.predict_raw_pairs(data, data.val_users, data.val_items).detach()
    save(tmp_path / 'm.pt', model, config=cfg, data=data)
    restored, _ = load(tmp_path / 'm.pt', data, 'cpu')
    torch.testing.assert_close(p, restored.predict_raw_pairs(data, data.val_users, data.val_items), atol=0, rtol=0)


def test_variant_requires_method7_identity_codes():
    with pytest.raises(ValueError):
        small('Method7', autorec_context=True, identity_history=False).validate()
    with pytest.raises(ValueError):
        small('Method3', autorec_context=True).validate()


def test_paper_table_keeps_one_row_and_discloses_the_variant(tmp_path):
    import pandas as pd
    from v10.paper_tables import variant_label, build
    assert variant_label('Method7', '{"config": {"autorec_context": true}}') == 'Method7 (+AR context)'
    assert variant_label('Method7', '{"config": {"autorec_context": false}}') == 'Method7'
    keys = ['{"config": {"autorec_context": false}}', '{"config": {"autorec_context": true}}', '{"config": {}}']
    runs = pd.DataFrame(dict(dataset='ml-100k', method='Method7', split_seed=[1, 2, 3], model_seed=11,
                             config_key=keys, test_RMSE=[.89, .90, .91], test_MAE=.7))
    table = build(tmp_path, runs)
    assert len(table) == 1 and table.iloc[0]['RMSE mean'] == pytest.approx(.90)
    assert table.iloc[0].selected_variant == '+AR context in 1/3 splits'
    assert 'Method7 (+AR context in 1/3 splits)' in (tmp_path / 'PAPER_TABLE.md').read_text(encoding='utf-8')
