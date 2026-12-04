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


def test_ml1m_method6_search_crosses_loss_and_transport(tmp_path):
    from v10.search import build_jobs

    context, engine, args = _installed_base(tmp_path, 'Method6', jobs=8)
    with context as (_, pub):
        jobs = build_jobs(pub, engine.make_base(pub, args, 'ml-1m'), (20,))
    cells = {(m.transport_enabled, m.prediction_weight, m.mechanism_auxiliary_weight)
             for tag, cfg in jobs.items() if tag.startswith(('v100x_', 'v104_'))
             for m in [cfg.v8.models['Method6']]}
    assert {(True, 1., .25), (False, 1., .25), (True, .25, .75), (False, .25, .75)} <= cells


def test_new_method7_candidates_are_kept_in_the_short_search(tmp_path):
    from v10.search import build_jobs

    context, engine, args = _installed_base(tmp_path, 'Method7', jobs=6)
    with context as (_, pub):
        for dataset, rank in [('ml-100k', 64), ('ml-1m', 192)]:
            jobs = build_jobs(pub, engine.make_base(pub, args, dataset), (20,))
            new = [cfg.v8.models['Method7'] for tag, cfg in jobs.items() if tag.startswith('v108_')]
            assert {model.co_rating_innovation for model in new} == {False, True}
            assert all(model.spectral_rank == rank and not model.response_shrinkage for model in new)


def test_paper_replay_covers_independent_aemc_penalties(tmp_path):
    from v10.search import build_jobs

    context, engine, args = _installed_base(tmp_path, 'AEMC-NE,AutoRec')
    with context as (_, pub):
        study = engine.make_base(pub, args, 'ml-1m')
        study.v8.search_profile = 'paper-replay'
        jobs = build_jobs(pub, study, (20,))
    aemc = {(cfg.aemcne.lambda_main, cfg.aemcne.lambda_element) for cfg in jobs.values() if cfg.methods == ('AEMC-NE',)}
    autorec = {cfg.autorec.lambda_l2 for cfg in jobs.values() if cfg.methods == ('AutoRec',)}
    assert len(aemc) == 64 and (.01, 500.) in aemc and (500., .01) in aemc
    assert autorec == {.001, .01, .1, 1., 100., 1000.}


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


def test_spectral_features_are_removed_from_geometry_and_statistics_controls(tmp_path):
    from v10 import search

    context,engine,args = _installed_base(tmp_path, 'Method7')
    with context as (_, pub):
        base = engine.make_base(pub, args, 'ml-1m')
        m = base.v8.models['Method7']
        m.conditional_response = m.spectral_response = m.spectral_neighbors = True
        m.joint_spectral_weight, m.joint_probability_weight = .55, .08
        variants = {tag: cfg.v8.models['Method7'].validate() for tag,cfg in search.ablations(base)}
    assert variants['Method7__full'].spectral_response
    assert not variants['Method7__statistics_only'].spectral_response
    assert not variants['Method7__statistics_only'].joint_spectral_weight
    assert not variants['Method7__geometry_only'].conditional_response
    assert not variants['Method7__no_spectral_response'].spectral_response
    assert variants['Method7__no_spectral_response'].conditional_response
    assert not variants['Method7__no_local_spectral'].spectral_neighbors
    assert variants['Method7__no_local_spectral'].joint_spectral_weight == .55
    assert not variants['Method7__no_joint_probability'].joint_probability_weight
    assert not variants['Method7__no_joint_spectral'].joint_spectral_weight
    assert variants['Method7__no_joint_spectral'].spectral_neighbors


def test_innovation_ablations_keep_only_the_intended_pathways(tmp_path):
    from v10 import search

    context, engine, args = _installed_base(tmp_path, 'Method7')
    with context as (_, pub):
        base = engine.make_base(pub, args, 'ml-1m')
        m = base.v8.models['Method7']
        m.conditional_response = m.spectral_response = m.spectral_neighbors = True
        m.spectral_innovation_weight = .8
        m.innovation_proposal_weight = .22
        variants = {tag: cfg.v8.models['Method7'].validate() for tag, cfg in search.ablations(base)}
    assert variants['Method7__fixed_innovation_gate'].spectral_innovation_weight == .8
    assert not variants['Method7__fixed_innovation_gate'].learned_innovation_gate
    assert variants['Method7__no_conditional_response'].spectral_neighbors
    assert not variants['Method7__no_conditional_response'].conditional_response
    assert variants['Method7__no_spectral_innovation'].spectral_neighbors
    assert not variants['Method7__no_spectral_innovation'].spectral_innovation_weight
    assert not variants['Method7__geometry_only'].spectral_innovation_weight
    assert not variants['Method7__geometry_only'].innovation_proposal_weight
    assert not variants['Method7__no_innovation_proposal_loss'].innovation_proposal_weight
