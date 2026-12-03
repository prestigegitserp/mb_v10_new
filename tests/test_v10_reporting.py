from pathlib import Path
import pandas as pd
from v10.reporting import _render


def test_actual_test_figure_exports_png_and_pdf_only(tmp_path):
    runs=pd.DataFrame(dict(dataset=['ml-100k']*3,method=['AutoRec','Method1','Method7'],
        split_seed=[2026]*3,model_seed=[1]*3,K=[20]*3,init_mode=['NA']*3,
        test_RMSE=[.9,.91,.905],test_MAE=[.7,.71,.705]))
    empty=pd.DataFrame()
    _render(tmp_path,runs,'test',empty,empty,empty,empty,empty,smoke=False)
    for ext in ('png','pdf'):
        assert (tmp_path/('rank_test_RMSE.'+ext)).stat().st_size>100
    assert not (tmp_path/'rank_test_RMSE.svg').exists()
    # Bound/OOB diagnostics stay in tables, not in extra figures.
    assert not list(tmp_path.glob('rank_test_*OOB*'))


def _installed_base(tmp_path,methods,jobs=6):
    from types import SimpleNamespace
    from v10.config import StudyConfig
    from v10.execution import ExecutionConfig
    from v10.runtime import installed
    from v10 import engine
    options=SimpleNamespace(study=StudyConfig(search_jobs_per_method=jobs),execution=ExecutionConfig(),
        max_epochs=120,baseline_max_epochs=None,steps_per_epoch=2,no_plots=True,
        retain_candidates='metrics',v8_recovery_interval=5,v8_isolate_jobs=False)
    args=SimpleNamespace(data_root=str(tmp_path),backend='auto',split_seeds='2026',model_seeds='1',k='20',
        methods=methods,eval_every=None,quick=False,resume=True)
    return installed(engine,options),engine,args


def test_six_job_search_keeps_current_implementation_controls(tmp_path):
    from v10 import search
    context,engine,args=_installed_base(tmp_path,'Method1,Method3,Method6')
    with context as (_,pub):
        base=engine.make_base(pub,args,'ml-100k')
        jobs=search.build_jobs(pub,base,(20,))
        for method in ('Method1','Method3','Method6'):
            assert sum(method in cfg.methods for cfg in jobs.values())==6
            for cfg in jobs.values():
                if method in cfg.methods:
                    assert cfg.v8.models[method].lineage=='v8'
        # V7 incumbents exist only where they ran on the current implementation.
        assert 'v7_incumbent__Method6' in jobs and 'v7_incumbent__Method3' not in jobs
        assert not any(tag.startswith('historical_') for tag in jobs)
        values={cfg.v8.models['Method6'].transport_moment_weight for cfg in jobs.values() if 'Method6' in cfg.methods}
        assert {0.,.02,.1}<=values


def test_all_competitors_run_on_every_dataset_and_baseline_caps_are_not_truncated(tmp_path):
    context,engine,args=_installed_base(tmp_path,None)
    with context as (_,pub):
        for dataset in ('synthetic','jester','bookcrossing','ml-100k'):
            base=engine.make_base(pub,args,dataset)
            assert {'AutoRec','AEMC-NE','MF','BiasMF','MBMF-F','MBMF-C','MBMF-N','Method8'}<=set(base.methods)
            assert base.biasmf.max_epochs>=1000 and base.core_config.paper.max_epochs>=5000
            assert base.autorec.max_epochs>=1000 and base.aemcne.max_epochs>=1000


def test_core_ablation_set_is_compact_and_full_set_is_available(tmp_path):
    from v10 import search
    context,engine,args=_installed_base(tmp_path,None)
    with context as (_,pub):
        base=engine.make_base(pub,args,'ml-100k')
        core=search.ablations(base)
        base.v8.ablation_set='full'
        full=search.ablations(base)
        assert 0<len(core)<len(full)
        for tag,_ in core:
            method,name=tag.split('__',1)
            assert name in search.CORE_ABLATIONS[method]
        assert {tag.split('__')[0] for tag,_ in core}>={f'Method{i}' for i in range(1,8)}
