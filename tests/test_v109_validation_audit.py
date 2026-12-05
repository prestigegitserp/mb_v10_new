from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from v10.conditional_response import fit_design
from v10.config import ModelConfig, StudyConfig
from v10.protocol import assign_validation_roles, validation_roles
from v10.spectral_training import fold_membership, out_of_fold_views
from v10.transforms import role_preserving_refit


def test_response_hold_can_veto_but_cannot_change_coefficients():
    n = 360
    point = torch.full((n,), 3.)
    design = torch.ones(n, 1)
    args = (design, point, 1.-point, 5.-point, point+.3, torch.arange(n), 4.)
    good = fit_design(*args, nested=True, hold=(*args[:4], point+.3))
    veto = fit_design(*args, nested=True, hold=(*args[:4], point))
    assert good[1]['status'] == 'HOLD_ACCEPTED'
    assert veto[1]['status'] == 'HOLD_IDENTITY' and veto[0] is None
    assert good[1]['coefficients'] == veto[1]['coefficients']
    assert good[1]['candidate_penalty'] == veto[1]['candidate_penalty']
    assert len(good[1]['penalty_fold_metrics']) == 9
    assert not good[1]['test_used']


@pytest.mark.parametrize('protocol', ['common','aemc-paper','autorec-paper','aemc-mcar','aemc-mnar'])
def test_refit_roles_are_subsets_and_test_is_invariant(protocol):
    settings = StudyConfig(protocol=protocol, base_mean_selection=True, independent_mean_response=True)
    frame = pd.DataFrame(dict(userId=np.repeat(np.arange(20), 8), movieId=np.tile(np.arange(8), 20),
                              rating=np.tile([3., 4.], 80), split=['train']*40+['val']*100+['test']*20))
    old = frame[frame.split.eq('val')]
    encoded = old.userId.to_numpy()*8+old.movieId.to_numpy()
    prior = dict(zip(encoded, assign_validation_roles(encoded,settings,4519),strict=True))
    refit, inherited = role_preserving_refit(frame,.25,4519,settings)
    assert len(inherited) == 30
    assert refit.rating.equals(frame.rating)
    assert frame.split.eq('test').equals(refit.split.eq('test'))
    assert set(inherited.values()) == {0, 1, 2}
    assert all(prior[pair] == role for pair, role in inherited.items())
    view = SimpleNamespace(num_users=20,num_items=8,rating_min=1.,rating_max=5.)
    for role in ('train','val','test'):
        rows = refit[refit.split.eq(role)]
        setattr(view,role+'_users',torch.tensor(rows.userId.to_numpy()))
        setattr(view,role+'_items',torch.tensor(rows.movieId.to_numpy()))
        setattr(view,role+'_ratings_raw',torch.tensor(rows.rating.to_numpy(),dtype=torch.float32))
    prepared = validation_roles(view,settings,4519,inherited=inherited)
    assert prepared.v8_protocol['refit_roles_inherited']
    assert prepared.test_ratings_raw is view.test_ratings_raw


def test_kernel_feature_fold_cannot_see_its_held_rating():
    torch.set_num_threads(1)
    u = torch.arange(20).repeat_interleave(7)
    i = torch.arange(7).repeat(20)
    y = (u+2*i).remainder(5).float()+1.
    data = SimpleNamespace(num_users=20, num_items=7, rating_min=1., rating_max=5.,
                           train_users=u, train_items=i, train_ratings_raw=y)
    cfg = ModelConfig(method='Method7', spectral_response=True, spectral_innovation_weight=.8,
                      spectral_rank=3, kernel_history=True, kernel_history_landmarks=3).validate()
    pair = u*7+i
    membership = fold_membership(pair,5)
    trace = []
    first = out_of_fold_views(data,cfg,pair,membership=membership,audit=trace)
    data.train_ratings_raw = y.clone()
    data.train_ratings_raw[0] += .9
    second = out_of_fold_views(data,cfg,pair,membership=membership)
    torch.testing.assert_close(first[membership == membership[0]], second[membership == membership[0]])
    assert len(trace) == 5 and first.shape == (len(y),6)
    assert any(direction['approximated_targets'] for fold in trace for direction in fold['kernel_directions'])
