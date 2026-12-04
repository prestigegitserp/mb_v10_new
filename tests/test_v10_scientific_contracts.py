"""V8 coupling, exact calibration law, source isolation and real final refits."""
from dataclasses import replace
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import pytest
import torch
from helpers import tiny_data,training_pub,small
from v10.config import StudyConfig,default_models
from v10.models import instantiate
from v10.protocol import validation_roles
from v10.training import train_v8


def test_support_readout_starts_at_identity_and_learns_bounded_shift():
    torch.set_num_threads(1)
    data = tiny_data()
    original = instantiate(data, small('Method7'), 23)
    adjusted = instantiate(data, small('Method7', support_readout_strength=.2), 23)
    u, i = data.val_users, data.val_items
    original.eval()
    adjusted.eval()
    before = original.predict_raw_pairs(data, u, i).detach()
    torch.testing.assert_close(adjusted.predict_raw_pairs(data, u, i), before, atol=0, rtol=0)
    adjusted.predict_raw_pairs(data, u, i).mean().backward()
    assert adjusted.support_readout.grad.abs().sum() > 0
    with torch.no_grad():
        adjusted.support_readout[0] = 100.
        after = adjusted.predict_raw_pairs(data, u, i)
    assert torch.all(after > before) and after.max() <= data.rating_max


def test_adaptive_decoder_views_start_at_the_equal_mix():
    torch.set_num_threads(1)
    data = tiny_data()
    original = instantiate(data, small('Method7'), 21).eval()
    gated = instantiate(data, small('Method7', adaptive_view_readout=True), 21).eval()
    u, i = data.val_users, data.val_items
    h, state = gated.eval_state()
    prediction, details = gated.predict(h, state, u, i)
    torch.testing.assert_close(prediction, original.predict_raw_pairs(data, u, i), atol=0, rtol=0)
    torch.testing.assert_close(details['item_view_weight'], torch.full_like(prediction, .5))
    prediction.mean().backward()
    assert gated.view_readout.grad.abs().sum() > 0


@pytest.mark.parametrize('quadratic', [False, True])
def test_leave_one_out_matches_an_explicit_mask_including_duplicate_ratings(quadratic):
    from v10.leave_one_out import LeaveOneOutHistory

    torch.set_num_threads(1)
    data = tiny_data()
    for attribute in ('train_users', 'train_items', 'train_ratings_raw', 'train_timestamps'):
        value = getattr(data, attribute)
        setattr(data, attribute, torch.cat([value, value[:1]]))
    cfg = small('Method7', readout_mode='decoder', history_signal='centered', full_history_weight=0.,
                loo_reconstruction_weight=.5, adaptive_view_readout=True, quadratic_history=quadratic)
    model = instantiate(data, cfg, 27).eval()
    if quadratic:
        with torch.no_grad():
            for encoder in (model.user_encoder, model.item_encoder):
                encoder.curvature.weight.normal_(std=.03)
    pairs = data.train_users*data.num_items+data.train_items
    _, inverse = pairs.unique(return_inverse=True)
    selected = torch.tensor([0])
    included = pairs != pairs[0]
    loo = LeaveOneOutHistory(data, inverse, quadratic=quadratic)
    direct = loo.predict(model, selected)
    h = model.history(included)
    explicit = model.predict(h, model.prepare(h), data.train_users[:1], data.train_items[:1])[0]
    margin = cfg.mean_interior_epsilon * model.width
    torch.testing.assert_close(direct.clamp(model.lo+margin, model.hi-margin), explicit, atol=2e-6, rtol=0)
    data.train_ratings_raw[~included] = 5.
    changed = LeaveOneOutHistory(data, inverse, quadratic=quadratic).predict(model, selected)
    torch.testing.assert_close(direct, changed, atol=2e-6, rtol=0)


def test_leave_one_out_trains_and_records_exposure_without_test_labels():
    torch.set_num_threads(1)
    data = validation_roles(tiny_data(), StudyConfig())
    data.test_ratings_raw.fill_(float('nan'))
    cfg = small('Method7', history_signal='centered', full_history_weight=0.,
                loo_reconstruction_weight=.5, loo_query_cap=3, adaptive_view_readout=True)
    model = instantiate(data, cfg, 28)
    result = train_v8(training_pub(), model, data, cfg, None)
    assert 0 < result['leave_one_out_targets_seen'] <= 3*result['mean_optimizer_steps']
    assert result['history'][-1]['L_leave_one_out_reconstruction'] > 0
    assert torch.isfinite(model.predict_raw_pairs(data, data.val_users, data.val_items)).all()


def test_quadratic_history_starts_at_identity_and_learns_from_masked_context():
    data = tiny_data()
    plain = instantiate(data, small('Method7'), 33).eval()
    quadratic = instantiate(data, small('Method7', quadratic_history=True), 33).eval()
    u, i = data.val_users, data.val_items
    expected = plain.predict_raw_pairs(data, u, i)
    actual = quadratic.predict_raw_pairs(data, u, i)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual.square().mean().backward()
    assert quadratic.user_encoder.curvature.weight.grad.abs().sum() > 0
    assert quadratic.item_encoder.curvature.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('method, spectral, local', [('Method1', False, False), ('Method7', False, False),
                                                    ('Method7', True, False), ('Method7', True, True)])
def test_conditional_response_cross_fits_and_restores_bounded_prediction(method, spectral, local, tmp_path):
    from v10.checkpoints import save, load
    from v10.conditional_response import fit, _folds

    torch.set_num_threads(1)
    data = tiny_data()
    data.num_users = data.num_items = 24
    data.test_ratings_raw.fill_(float('nan'))
    cfg = small(method, conditional_response=True, spectral_response=spectral, spectral_neighbors=local,
                spectral_rank=6, spectral_curvature=.5 if local else 0.)
    model = instantiate(data, cfg, 33).eval()
    pairs = torch.arange(24*24)
    observed = data.train_users*24+data.train_items
    pairs = pairs[~torch.isin(pairs, observed)][:240]
    data.val_users, data.val_items = pairs//24, pairs%24
    u, i = data.val_users, data.val_items
    before = model.predict_raw_pairs(data, u, i).detach()
    data.val_ratings_raw = (before+.2).clamp(1., 5.)
    report = fit(model,data)
    assert report['status'] == 'VALIDATION_SELECTED' and not report['test_used']
    assert report['spectral_rank'] == (6 if spectral else None)
    assert report['crossfit_val_RMSE'] < report['raw_val_RMSE']
    got = model.predict_raw_pairs(data, u, i)
    assert got.min() >= 1 and got.max() <= 5
    folds = _folds(pairs.repeat(2))
    assert torch.equal(folds[:len(pairs)], folds[len(pairs):])
    if method == 'Method7':
        with torch.no_grad():
            dist = model.distribution(data, u, i)
            torch.testing.assert_close((dist['probabilities']*model.levels).sum(-1), got, atol=2e-5, rtol=2e-6)
    path = tmp_path/'model.pt'
    save(path, model, config=cfg, data=data)
    restored, _ = load(path, data, 'cpu')
    torch.testing.assert_close(got, restored.predict_raw_pairs(data, u, i), atol=0, rtol=0)


def test_local_neighbor_self_exclusion_survives_bounded_bank():
    from v10.local_spectral import ResidualNeighbors

    rows = np.arange(5000)
    owners, targets = np.tile(rows, 2), np.repeat([0, 1], len(rows))
    projection = np.eye(2, dtype=np.float32)
    decoder = np.zeros((2, 2), dtype=np.float32)
    bank = np.linspace(-1., 1., len(rows), dtype=np.float32)
    sampled = np.linspace(0, len(rows)-1, 4096, dtype=np.int64)
    query = np.array([sampled[0], np.setdiff1d(rows, sampled)[0]])

    def predict(changed):
        signal = np.r_[bank, np.ones_like(bank)]
        signal[query] = changed
        codes = np.stack((signal[:len(rows)], signal[len(rows):]), -1) / np.sqrt(np.float32(2))
        neighbors = ResidualNeighbors(owners, targets, [signal], codes, projection, decoder)
        assert neighbors.predict(query[:0], targets[:0]).shape == (0,)
        return neighbors.predict(query, np.zeros(2, dtype=np.int64))

    # Change the two queried edges independently, covering owners sampled in
    # the bank and owners skipped by the deterministic cap.
    expected = predict(bank[query])
    changed = predict([12., bank[query[1]]])
    np.testing.assert_allclose(changed[0], expected[0], atol=1e-6)
    assert abs(changed[1]-expected[1]) > 1e-3
    np.testing.assert_allclose(predict([bank[query[0]], -15.])[1], expected[1], atol=1e-6)


def test_spectral_training_excludes_both_copies_of_each_query():
    from v10.spectral_training import out_of_fold_views

    torch.set_num_threads(1)
    data = tiny_data()
    for name in ('train_users', 'train_items', 'train_ratings_raw'):
        value = getattr(data, name)
        setattr(data, name, torch.cat((value, value[:1])))
    _, groups = (data.train_users*data.num_items+data.train_items).unique(return_inverse=True)
    cfg = small('Method7', spectral_response=True, spectral_rank=6, joint_spectral_weight=.55)
    expected = out_of_fold_views(data, cfg, groups)
    data.train_ratings_raw[[0, -1]] = 5.
    changed = out_of_fold_views(data, cfg, groups)
    torch.testing.assert_close(expected[[0, -1]], changed[[0, -1]], atol=0, rtol=0)
    assert (expected-changed).abs().max() > 1e-4


@pytest.mark.parametrize('co_rating', [False, True])
def test_innovation_prior_uses_the_exact_same_context_as_the_neural_mask(co_rating):
    from v10.spectral_training import FoldAlignedSampler, out_of_fold_views

    torch.set_num_threads(1)
    data = tiny_data()
    _, inverse = (data.train_users*data.num_items+data.train_items).unique(return_inverse=True)
    cfg = small('Method7', spectral_response=True, spectral_neighbors=True, spectral_rank=6,
                spectral_innovation_weight=.8, co_rating_innovation=co_rating)
    sampler = FoldAlignedSampler(inverse, cfg.spectral_innovation_folds)
    include, targets, fraction = sampler.sample(0)
    assert torch.equal(targets, sampler.membership == 0) and torch.equal(include, ~targets)
    assert fraction == pytest.approx(float(targets.float().mean()))
    before = out_of_fold_views(data, cfg, inverse, membership=sampler.membership)
    data.train_ratings_raw[targets] = 5.
    after = out_of_fold_views(data, cfg, inverse, membership=sampler.membership)
    assert before.shape == (len(inverse), 8 if co_rating else 4)
    torch.testing.assert_close(before[targets], after[targets], atol=0., rtol=0.)
    assert (before[include]-after[include]).abs().max() > 1e-4


def test_train_anchor_is_fitted_and_preserved_by_checkpoint():
    data = validation_roles(tiny_data(), StudyConfig())
    data.test_ratings_raw.fill_(float('nan'))
    cfg = small('Method7', spectral_response=True, spectral_neighbors=True, spectral_rank=6,
                spectral_innovation_weight=.8, co_rating_innovation=True, innovation_anchor_ridge=.001,
                full_history_weight=0., response_shrinkage=False).validate()
    model = instantiate(data, cfg, 26)
    result = train_v8(training_pub(), model, data, cfg, None)
    assert 'ridge anchor' in result['objective']
    assert model.innovation.anchor_weights.shape == (17,)
    assert model.innovation.anchor_weights.abs().sum() > 0
    pairs = data.val_users, data.val_items
    with torch.no_grad():
        before = model.predict_raw_pairs(data, *pairs)
        model.load_state_dict(model.state_dict())
        after = model.predict_raw_pairs(data, *pairs)
    torch.testing.assert_close(before, after)


def test_paired_router_uses_train_oof_gate():
    data = validation_roles(tiny_data(), StudyConfig())
    data.test_ratings_raw.fill_(float('nan'))
    cfg = small('Method2', router_enabled=True, router_support_shrinkage=True)
    model = instantiate(data, cfg, 26)
    model._v108_base_mean_selection = True
    result = train_v8(training_pub(), model, data, cfg, None)
    assert result['v8_routing']['selection_head'] == 'oof_expert_combination'
    assert result['v8_routing']['selected_oof_hold_MSE'] >= 0.
    assert result['v8_routing']['selected_final_val_MSE'] is None


@pytest.mark.parametrize('joint_probability', [0., .08])
def test_innovation_training_keeps_the_test_labels_out_and_learns_the_gate(joint_probability):
    torch.set_num_threads(1)
    data = validation_roles(tiny_data(), StudyConfig())
    data.test_ratings_raw.fill_(float('nan'))
    cfg = small('Method7', spectral_response=True, spectral_neighbors=True, spectral_rank=6,
                spectral_innovation_weight=.8, full_history_weight=0.,
                innovation_proposal_weight=.25,
                joint_probability_weight=joint_probability, ordinal_law='interval').validate()
    model = instantiate(data, cfg, 26)
    result = train_v8(training_pub(), model, data, cfg, None)
    assert result['spectral_mask_aligned'] and result['spectral_oof_folds'] == 5
    assert result['history'][-1]['L_innovation_proposal'] > 0.
    assert model.innovation.gate[-1].weight.abs().sum() > 0.
    u, i = data.val_users, data.val_items
    point = model.predict_raw_pairs(data, u, i)
    assert torch.isfinite(point).all() and point.min() >= 1 and point.max() <= 5
    if joint_probability:
        law = model.distribution(data, u, i)
        torch.testing.assert_close(law['probabilities'] @ law['levels'], point)


@pytest.mark.parametrize('continuous', [False, True])
def test_joint_probability_updates_mean_and_shape_without_test(continuous):
    torch.set_num_threads(1)
    data = validation_roles(tiny_data(continuous), StudyConfig())
    data.test_ratings_raw.fill_(float('nan'))
    point = small('Method7', spectral_response=True, spectral_rank=6,
                  joint_spectral_weight=.55, ordinal_law='interval')
    joint = replace(point, joint_probability_weight=.08, joint_probability_cap=5).validate()
    control = instantiate(data, point, 16)
    model = instantiate(data, joint, 16)
    train_v8(training_pub(), control, data, point, None)
    result = train_v8(training_pub(), model, data, joint, None)
    assert result['spectral_oof_folds'] == 5
    assert 0 < result['probability_targets_seen'] <= 5*result['mean_optimizer_steps']
    assert result['v8_probability']['status'] == 'JOINT_MASKED_TRAIN'
    assert any(head[-1].weight.abs().sum() > 0 for head in model.shape_heads)
    u, i = data.val_users, data.val_items
    pred = model.predict_raw_pairs(data, u, i)
    assert not torch.allclose(pred, control.predict_raw_pairs(data, u, i))
    law = model.distribution(data, u, i)
    torch.testing.assert_close(law['mean'], pred)
    if continuous:
        for member, (alpha, beta, _) in enumerate(law['beta_parameters']):
            mean = data.rating_min + model.width*alpha/(alpha+beta)
            torch.testing.assert_close(mean, law['member_means'][:, member, None].expand_as(mean))
    else:
        assert model.interval_law and torch.all(law['probabilities'] > 0)
        torch.testing.assert_close(law['probabilities'].sum(-1), torch.ones_like(pred))
        torch.testing.assert_close(law['probabilities'] @ law['levels'], pred)


def test_full_history_term_obeys_the_prediction_loss_weight():
    data = tiny_data()
    cfg = small('Method1', prediction_weight=.2, full_history_weight=.45,
                readout_mode='decoder', mechanism_auxiliary_weight=0.)
    model = instantiate(data, cfg, 29)
    assert set(model.prepare(model.history())) == {'zu', 'zi'}
    result = train_v8(training_pub(), model, data, cfg, None)
    row = result['history'][0]
    expected = .2*(.55*row['L_masked_prediction'] + .45*row['L_full_observed_reconstruction'])
    assert row['L_pred'] == pytest.approx(expected, rel=1e-6)


def test_checkpoint_uses_the_validation_metric_of_the_calibrated_predictor():
    data = tiny_data()
    data.test_ratings_raw.fill_(float('nan'))
    cfg = small('Method1', readout_mode='residual', checkpoint_response_fit=True)
    model = instantiate(data, cfg, 34)
    result = train_v8(training_pub(), model, data, cfg, None)
    assert result['checkpoint_selection'] == 'calibrated_validation_rmse'
    for row in result['history']:
        assert row['val_RMSE'] <= row['uncalibrated_val_RMSE'] + 1e-6
    best = min(record['val_RMSE'] for record in result['history'])
    actual = training_pub().evaluate_publication_model(model, data, 'val')['RMSE']
    assert best == pytest.approx(actual, abs=1e-7)


def test_chunked_gram_and_dense_readout_preserve_gradients():
    from v10.aggregation import pair_dot, sum_outer

    torch.manual_seed(38)
    owners = torch.tensor([0, 3, 0, 1, 3])
    rows = torch.randn(len(owners), 4, dtype=torch.float64, requires_grad=True)
    expected = rows.new_zeros((5, 4, 4)).index_add(0, owners, rows[:, :, None]*rows[:, None, :])
    actual = sum_outer(rows, owners, 5, chunk=2)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, rows, grad)[0],
                               torch.autograd.grad(expected, rows, grad)[0])

    left = torch.randn(10, 64, dtype=torch.float64, requires_grad=True)
    right = torch.randn(6, 64, dtype=torch.float64, requires_grad=True)
    counterpart = torch.tensor([5, 1, 5, 0, 1])
    actual = pair_dot(left, right, owners, counterpart, chunk=2)
    expected = (left[owners]*right[counterpart]).sum(-1)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    for a, b in zip(torch.autograd.grad(actual, (left, right), grad),
                    torch.autograd.grad(expected, (left, right), grad)):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize('method',[f'Method{i}' for i in range(1,8)])
def test_training_ignores_test_and_calibration_preserves_bounds(method,tmp_path):
    torch.set_num_threads(1)
    data=validation_roles(tiny_data(),StudyConfig())
    data.test_ratings_raw.fill_(float('nan'))
    cfg=small(method)
    model=instantiate(data,cfg,23)
    result=train_v8(training_pub(),model,data,cfg,None)
    r=result['v8_response']
    assert r['corrected_val_RMSE']<=r['raw_val_RMSE']+1e-7
    assert not r['test_used']
    p=model.predict_raw_pairs(data,data.val_users,data.val_items).detach()
    assert torch.isfinite(p).all() and (p>=1).all() and (p<=5).all()
    from v10.checkpoints import save,load
    file=tmp_path/'model.pt';save(file,model,config=cfg,data=data)
    restored,_=load(file,data,'cpu')
    torch.testing.assert_close(p,restored.predict_raw_pairs(data,data.val_users,data.val_items),atol=0,rtol=0)


def test_reliability_features_ignore_excluded_targets_and_gate_is_trainable():
    cfg=small('Method6')
    data=tiny_data();model=instantiate(data,cfg,9)
    keep=torch.arange(len(data.train_users))%3!=0
    u,i=data.train_users[~keep],data.train_items[~keep]
    def forward():
        model.clear_cache();h=model.history(keep);s=model.prepare(h)
        return model.predict(h,s,u,i)[0]
    before=forward().detach().clone()
    forward().square().sum().backward()
    assert model.readout_reliability.grad.abs().sum()>0
    data.train_ratings_raw[~keep]=999.
    torch.testing.assert_close(before,forward(),atol=0,rtol=0)


def test_method7_probability_mean_matches_jointly_calibrated_point():
    torch.set_num_threads(1)
    data=validation_roles(tiny_data(),StudyConfig())
    data.test_ratings_raw.fill_(float('nan'))
    cfg=small('Method7',probability_fit=True)
    model=instantiate(data,cfg,31)
    result=train_v8(training_pub(),model,data,cfg,None)
    assert result['v8_probability']['mean_parameters_unchanged']
    with torch.no_grad():
        for q,a in ((.25,.75),(0.,0.),(1.,1.)):
            model.geometry_scale.fill_(q);model.response_scale.fill_(a);model.clear_cache()
            dist=model.distribution(data,data.val_users,data.val_items)
            point=model.predict_raw_pairs(data,data.val_users,data.val_items)
            mean=(dist['probabilities']*model.levels).sum(-1)
            torch.testing.assert_close(mean,point,atol=2e-5,rtol=2e-6)
            torch.testing.assert_close(dist['probabilities'].sum(-1),torch.ones_like(point),atol=2e-6,rtol=0)


def test_method7_active_direction_penalty_is_in_registry():
    from v10.losses import coefficients
    cfg=small('Method7')
    assert 'direction_prior' in coefficients(cfg)
    assert 'mechanism_auxiliary_weight' not in coefficients(cfg)
    assert 'readout_gate_prior' in coefficients(cfg)


def test_fragmented_groupby_export_uses_a_consolidated_frame():
    frame=pd.DataFrame({'dataset':['x']*4,'method':['Method1']*4,'split_seed':[1]*4,
        **{f'test_m{i}':np.arange(4.) for i in range(180)}})
    metrics=[c for c in frame if c.startswith('test_')]
    variation=frame.groupby(['dataset','method','split_seed'])[metrics].agg(['mean','std','count'])
    variation.columns=[m+'__'+s for m,s in variation.columns]
    with warnings.catch_warnings():
        warnings.simplefilter('error',pd.errors.PerformanceWarning)
        exported=variation.copy().reset_index()
    assert exported.shape==(1,543)


def test_canonical_mbmf_key_preserves_optimizer_and_rejects_invalid_init():
    from types import SimpleNamespace
    from v10.configuration import canonical_candidate_key
    original=lambda method,cfg,mode:json.dumps({'method':method,'init_mode':mode,'config':vars(cfg)})
    all_modes=SimpleNamespace(init_modes=('a','b','c'),optimizer='adam',adam_lr=.01)
    one_mode=SimpleNamespace(init_modes=('b',),optimizer='adam',adam_lr=.01)
    a=canonical_candidate_key(original,'MBMF-C',all_modes,'b')
    b=canonical_candidate_key(original,'MBMF-C',one_mode,'b')
    assert a==b
    one_mode.adam_lr=.003
    assert a!=canonical_candidate_key(original,'MBMF-C',one_mode,'b')
    with pytest.raises(ValueError,match='absent'):
        canonical_candidate_key(original,'MBMF-C',one_mode,'a')


def test_host_memory_without_procfs(monkeypatch):
    from v10 import execution
    def unavailable():raise FileNotFoundError('/proc/meminfo')
    monkeypatch.setattr(execution.psutil,'virtual_memory',unavailable)
    available,total=execution.host_memory()
    assert 0<available<=total
