from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from v10.config import ModelConfig, StudyConfig
from v10.method8 import create, load, save, train
from v10.numerics import feasible_moment_coordinates
from v10.revision_candidates import method8_revision, revision_candidates
from v10.spectral_training import fold_membership, out_of_fold_views
from v10.models import instantiate
from v10.transport import AngularTransport, neighboring_cells


def data():
    users = torch.arange(12).repeat_interleave(10)
    items = torch.arange(10).repeat(12)
    pair = users*10+items
    train = pair.remainder(7) != 0
    y = 1.+((users+2*items).remainder(5)).float()
    return SimpleNamespace(num_users=12,num_items=10,rating_min=1.,rating_max=5.,rating_step=1.,
                           train_users=users[train],train_items=items[train],train_ratings_raw=y[train],
                           val_users=users[~train],val_items=items[~train],val_ratings_raw=y[~train])


@pytest.mark.parametrize('dataset',['ml-100k','ml-1m'])
def test_every_mechanism_has_a_valid_dataset_specific_candidate(dataset):
    for m in range(1,8):
        cfg = ModelConfig(method=f'Method{m}')
        names = {name for name,_ in revision_candidates(dataset,cfg)}
        assert {'redesign','redesign_regularized'} <= names
    StudyConfig(method8=method8_revision(dataset, {})).validate()


def test_ordinal_moment_coordinates_are_feasible_and_keep_the_mean():
    torch.manual_seed(87)
    base = 1+4*torch.rand(100)
    mean = 1+4*torch.rand(100)
    fraction = torch.rand(100)
    p,n = feasible_moment_coordinates(mean,base,fraction,1.,5.,1.).unbind(-1)
    assert (p >= -1e-7).all() and (n >= -1e-7).all()
    assert (p/(5-base)+n/(base-1) <= 1+1e-6).all()
    torch.testing.assert_close(base+p-n,mean)


def test_covariance_router_has_a_bounded_gate_for_dependent_views():
    from v10.models import RiskRouter
    cfg = ModelConfig(method='Method2',router_covariance=True,router_fine_benefit=False)
    router = RiskRouter(cfg)
    router.strength.fill_(1.)
    features = torch.randn(40,8)
    a,b,c = router.covariance(features).unbind(-1)
    assert ((a*b-c.square())>0).all()
    gate,_ = router(features,torch.randn(40))
    assert ((0<=gate)&(gate<=1)).all()


def test_covariance_router_expert_monitor_uses_only_train(tmp_path):
    from v10.training import fit_router

    d = data()
    # The outer selection split is deliberately unavailable. Both the expert
    # monitors and the covariance gate must still be trainable from TRAIN.
    d.val_users = d.val_items = d.val_ratings_raw = None
    candidate = dict(revision_candidates('ml-100k',ModelConfig(method='Method2')))['redesign_anchored']
    cfg = replace(candidate, latent_dim=5, hidden_dim=8, steps_per_epoch=1, max_epochs=1,
                  eval_every=1, router_expert_epochs=1, router_epochs=1, batch_size=64,
                  warmup_steps=1, spectral_rank=3)
    model = instantiate(d,cfg,11,'cpu')
    model._v8_artifact_dir = str(tmp_path)
    calls = []

    def evaluate(expert, subset, role, **kwargs):
        assert role == 'val' and subset.val_ratings_raw is not None
        calls.append(len(subset.val_users))
        point = expert.predict_raw_pairs(subset,subset.val_users,subset.val_items)
        return {'RMSE': float((point-subset.val_ratings_raw).square().mean().sqrt())}

    api = SimpleNamespace(MetricConfig=lambda **kwargs:None,evaluate_publication_model=evaluate)
    audit = fit_router(api,model,d)
    assert len(calls) == cfg.router_folds
    assert not audit['validation_used'] and model.router.fitted.item()


def test_interpolated_transport_is_bounded_and_anchored():
    bank=AngularTransport(8,learned=False,groups=12)
    baseline=torch.full((60,),.55)
    base=1+4*baseline
    cosine=torch.linspace(-1,1,60)
    cells,weights=neighboring_cells(torch.zeros(60,dtype=torch.long),baseline,baseline,3,4)
    residual=bank.anchored_residual(cosine,baseline,base,1.,5.,0,cells,None,cell_weights=weights)
    assert (residual.diff()>=-1e-6).all()
    neutral=bank.anchored_residual(torch.zeros_like(cosine),baseline,base,1.,5.,0,cells,None,cell_weights=weights)
    torch.testing.assert_close(neutral,torch.zeros_like(neutral))
    assert (base+residual>=1).all() and (base+residual<=5).all()


def test_factor_view_ignores_held_pair_values_and_alternation_reduces_training_loss():
    torch.set_num_threads(1)
    d=data()
    cfg=ModelConfig(method='Method7',spectral_response=True,spectral_neighbors=True,spectral_rank=4,
                    spectral_innovation_weight=.8,innovation_anchor_ridge=.001,factor_history_rank=4,
                    factor_history_iterations=3,innovation_support_interactions=True).validate()
    _, inverse=torch.unique(d.train_users*d.num_items+d.train_items,return_inverse=True)
    membership=fold_membership(inverse)
    trace=[]
    original=out_of_fold_views(d,cfg,inverse,membership=membership,audit=trace)
    d.train_ratings_raw[0]+=1.
    changed=out_of_fold_views(d,cfg,inverse,membership=membership)
    torch.testing.assert_close(original[membership==membership[0]],changed[membership==membership[0]])
    for fold in trace:
        objective=[x['penalized_objective'] for x in fold['factor_history']]
        assert objective[0]>=objective[1]>=objective[2]


def test_spherical_method8_excludes_value_and_mask_and_restores_fixed_epoch(tmp_path):
    d=data()
    values=method8_revision('ml-100k',dict(max_epochs=2,eval_every=1))
    values.update(hidden_dim=12,decoder_dim=10,masked_pairs=32,masked_steps=1)
    model,_=create(d,values,5,1,'cpu')
    # Hold fixed all parameters, including the trained bias initialization.
    without=SimpleNamespace(**vars(d))
    for name in ('users','items','ratings_raw'):
        setattr(without,'train_'+name,getattr(d,'train_'+name)[1:])
    restricted,_=create(without,values,5,1,'cpu')
    restricted.load_state_dict(model.state_dict())
    u,i,target=d.train_users[:1],d.train_items[:1],d.train_ratings_raw[:1]
    with torch.no_grad():
        actual=model.pair_predictions(u,i,remove=target)
        expected=restricted.pair_predictions(u,i)
    for a,b in zip(actual,expected,strict=True):
        torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-6)
    model._v104_fixed_epochs=True
    result=train(model,d)
    assert result['best_epoch']==2 and result['prediction_targets_seen']==64
    path=tmp_path/'method8.pt'
    save(path,model,data=d,train_info=result)
    other,_=load(path,d,'cpu')
    with torch.no_grad():
        point=model.predict_raw_pairs(d,d.val_users,d.val_items)
        restored=other.predict_raw_pairs(d,d.val_users,d.val_items)
    torch.testing.assert_close(point,restored)
    assert ((1<=point)&(point<=5)).all()
