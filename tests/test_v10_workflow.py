import json
from pathlib import Path
import pandas as pd
import pytest
import torch

pytest.importorskip('xlsxwriter',reason='v10 publication integrations require requirements.txt')

from v10 import engine,runtime
from v10.entry import run


@pytest.fixture
def tiny_engine(monkeypatch):
    original=engine.make_base
    def small(pub,args,dataset):
        cfg=original(pub,args,dataset)
        cfg.data.synthetic_users=18;cfg.data.synthetic_items=22
        cfg.data.synthetic_rank=3;cfg.data.synthetic_density=.7
        return cfg
    monkeypatch.setattr(engine,'make_base',small)
    torch.set_num_threads(1)


def arguments(tmp_path,methods='Method1,Method2,Method3,Method4,Method5,Method6,Method7,Method8,MBMF-C,MBMF-F,MBMF-N,MF,BiasMF,AutoRec,AEMC-NE'):
    file=tmp_path/'settings.json'
    file.write_text(json.dumps(dict(split_validation_roles=False,models={
        f'Method{i}':dict(hidden_dim=12,probability_fit=False) for i in range(1,8)},
        method8=dict(hidden_dim=12,decoder_dim=8))))
    return ['--datasets','synthetic','--methods',methods,'--quick','--k','4',
        '--split-seeds','4101','--model-seeds','11','--v8-config',str(file),
        '--v8-threads','1','--v8-search-jobs-per-method','1','--no-v8-isolate-jobs',
        '--v8-no-plots','--v8-storage','resident','--output',str(tmp_path/'run')]


def test_scan_then_final_all_eight_and_all_three_mbmf(tiny_engine,tmp_path,monkeypatch):
    args=arguments(tmp_path)
    run(['scan','--scan-only',*args])
    root=tmp_path/'run/synthetic'
    candidates=pd.read_csv(root/'search/hyperparameter_validation_all.csv')
    assert not any(c.startswith('test_') for c in candidates)
    assert not list((root/'search').rglob('*__test.npz'))
    run(['final',*args])
    final=pd.read_csv(root/'final_locked_test_all.csv')
    expected={f'Method{i}' for i in range(1,9)}|{'MBMF-C','MBMF-F','MBMF-N','MF','BiasMF','AutoRec','AEMC-NE'}
    assert set(final.method)==expected
    assert len(final)==len(expected)
    assert final.test_RMSE.notna().all()
    assert (root/'publication/research_tables.xlsx').is_file()
    table=pd.read_csv(root/'PAPER_TABLE.csv')
    assert set(table.method)==expected and 'NDCG@10 mean' in table and 'MAE mean' in table
    assert (root/'PAPER_TABLE.md').read_text(encoding='utf-8').count('|')>20
    assert (root/'RUN_SETTINGS_final.md').is_file()
    for key in final[final.method.str.startswith('MBMF-')].config_key:
        assert len(json.loads(key)['config']['init_modes'])==1
    def never(*a,**kw):raise AssertionError('Completed final retrained')
    monkeypatch.setattr(runtime,'execute_candidate',never)
    run(['final','--resume',*args])


def test_real_three_initialization_scan_refits_one_frozen_mbmf(tiny_engine,tmp_path):
    args=arguments(tmp_path,'MBMF-C,MBMF-F,MBMF-N')
    args.remove('--quick')
    args+=['--v8-max-epochs','3','--v8-baseline-max-epochs','3','--v8-steps-per-epoch','1']
    run(['scan','--scan-only',*args])
    root=tmp_path/'run/synthetic'
    scan=pd.read_csv(root/'search/hyperparameter_validation_all.csv')
    assert len(scan)==9
    assert scan.groupby('method').init_mode.nunique().eq(3).all()
    run(['test',*args])
    final=pd.read_csv(root/'final_locked_test_all.csv')
    assert len(final)==3 and final.test_RMSE.notna().all()
    from v10.audit import audit_selection
    assert audit_selection(root)['status']=='PASS'


def test_screening_split_winners_are_frozen_for_every_outer_split(tiny_engine,tmp_path):
    """Search on split 4101 only; TEST on 4101 and 4102 with two model seeds."""
    args=arguments(tmp_path,'Method4,BiasMF,AutoRec')
    args.remove('--quick')  # --quick keeps only the first split/seed by design
    args+=['--v8-max-epochs','3','--v8-baseline-max-epochs','3','--v8-steps-per-epoch','1']
    run(['scan','--scan-only',*args])
    root=tmp_path/'run/synthetic'
    final_args=[a for a in args]
    final_args[final_args.index('--split-seeds')+1]='4101,4102'
    final_args[final_args.index('--model-seeds')+1]='11,12'
    run(['final',*final_args])
    final=pd.read_csv(root/'final_locked_test_all.csv')
    assert set(final.split_seed)=={4101,4102}
    assert final.groupby(['method','split_seed']).size().eq(2).all()
    winners=pd.read_csv(root/'search/validation_winners.csv')
    for method,frame in final.groupby('method'):
        chosen=winners[winners.method==method].config_key.iloc[0]
        assert all(json.loads(k)==json.loads(chosen) for k in frame.config_key)
    transferred=pd.read_csv(root/'final_transferred_winners.csv')
    assert set(transferred.transferred_from_split)=={4101}
    from v10.readiness import build_checklist
    report=build_checklist(root)
    assert report['complete_primary'], report['errors']
    assert report['outer_splits']==2


def test_lossweights_grid_selects_on_validation_then_tests_once(tiny_engine,tmp_path):
    args=arguments(tmp_path,'Method1,Method7')
    run(['scan','--scan-only',*args])
    run(['lossweights','--loss-grid','0,0.5,1','--loss-refine-step','0',*args])
    root=tmp_path/'run/synthetic/lossweights'
    validation=pd.read_csv(root/'loss_weight_validation.csv')
    assert not any(c.startswith('test_') for c in validation)
    assert set(validation.method)=={'Method1','Method7'}
    assert set(validation.beta)=={0.,.5,1.}
    summary=pd.read_csv(root/'LOSS_WEIGHT_SUMMARY.csv')
    assert set(summary.Model)=={'Method1','Method7'}
    assert summary.Optimized_test_RMSE.notna().all()
    # alpha=0 (beta=1) removes the rating loss: an ablation, never the winner.
    assert not summary[summary.Model=='Method1'].Optimized_weights.str.endswith('beta=1').any()
