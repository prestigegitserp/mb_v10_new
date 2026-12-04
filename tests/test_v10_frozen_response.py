import json

import numpy as np
import pytest
import torch

from v10 import frozen_response


@pytest.mark.parametrize('dataset', ['ml-100k', 'ml-1m'])
def test_frozen_response_opens_test_only_after_every_method_is_fit(dataset, tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setitem(frozen_response.DATASET_SHAPES, dataset, (40, 40))
    rng = np.random.default_rng(3)
    all_pairs = rng.permutation(1600)
    root, out = tmp_path/'input', tmp_path/'reports'
    root.mkdir()
    roles = {'train': all_pairs[:900], 'val': all_pairs[900:1350], 'test': all_pairs[1350:]}
    for name in ['AutoRec', 'Method7']:
        for tag, pairs in roles.items():
            truth = (1+(pairs//40+pairs%40) % 5).astype(np.float32)
            prediction = truth-.22 if name == 'AutoRec' else truth+.16
            np.savez(root/f'{dataset}__{name}__split1__seed2__KNA__NA__{tag}.npz',
                     pair_id=pairs, truth=truth, prediction=prediction)
    original = frozen_response.read_role

    def checked(path, max_pair, **kw):
        if path.name.endswith('__test.npz'):
            fitted = json.loads((out/'FROZEN_RESPONSE_FIT_1_2.json').read_text())
            assert fitted['fitted_without_test'] and fitted['neural_updates'] == 0
            assert {'AutoRec', 'Method7', 'Spectral-only'} == set(fitted['models'])
        return original(path, max_pair, **kw)

    monkeypatch.setattr(frozen_response, 'read_role', checked)
    groups = frozen_response.find_archives(dataset, [root])
    table = frozen_response.compare(dataset, groups, out, nested=True)
    assert table.test_cohort_sha256.nunique() == 1
    assert table.loc[table.method != 'Spectral-only', 'delta_RMSE'].lt(0).all()
    bad = groups[(1, 2)]['AutoRec']['test']
    with np.load(bad) as archive:
        contents = {key: archive[key] for key in archive.files}
    contents['truth'][0] = 2. if contents['truth'][0] != 2. else 3.
    np.savez(bad, **contents)
    with pytest.raises(ValueError, match='different TEST pairs or labels'):
        frozen_response.compare(dataset, groups, out, nested=True)
