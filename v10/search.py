"""Search and mechanism ablations that actually change V8 computations."""
from __future__ import annotations
import copy
import itertools
from dataclasses import fields, replace


def paper_replay_jobs(base):
    """Independent published penalty grids, with optimizer assumptions recorded."""
    jobs = {}
    for method in base.methods:
        if method == 'AEMC-NE':
            penalties = (.01, .1, 1., 10., 50., 100., 200., 500.)
            for main, element in itertools.product(penalties, repeat=2):
                cfg = copy.deepcopy(base)
                cfg.methods, cfg.validation_only = (method,), True
                cfg.aemcne.lambda_main, cfg.aemcne.lambda_element = main, element
                jobs[f'replay_l2={main:g},{element:g}__{method}'] = cfg
        elif method == 'AutoRec':
            for penalty in (.001, .01, .1, 1., 100., 1000.):
                cfg = copy.deepcopy(base)
                cfg.methods, cfg.validation_only = (method,), True
                cfg.autorec.lambda_l2 = penalty
                jobs[f'replay_l2={penalty:g}__{method}'] = cfg
    return jobs


def build_jobs(pub, base, ks, mode="hybrid"):
    """Curated development or comprehensive search, never historical test selection."""
    if base.v8.search_profile == 'paper-replay':
        return paper_replay_jobs(base)
    from .candidates import EXPERIMENTAL_READOUTS, archived_controls, archived_model, audited_trials
    from .revision_candidates import MOVIELENS, revision_candidates, method8_revision
    from .config import ModelConfig
    from .lineage import historical_records
    from v10.core9.selection import fingerprint_config
    jobs, seen = {}, set()
    limit = base.v8.search_jobs_per_method

    def insert(tag, cfg):
        cfg.methods = tuple(m for m in cfg.methods if m in base.methods and
                            pub.method_supported_on_dataset_v8(m, base.data.dataset))
        cfg.validation_only = True
        if not cfg.methods:
            return
        identity = fingerprint_config(cfg)
        if identity not in seen:
            if tag in jobs:
                raise ValueError("Ambiguous search job tag: " + tag)
            jobs[tag] = cfg
            seen.add(identity)

    def model_trial(method, tag, model):
        c = copy.deepcopy(base)
        c.methods = (method,)
        c.v8.models[method] = model.validate()
        insert(tag + "__" + method, c)

    import random
    from .losses import coefficients,trial_values,coefficient_overrides
    joint_rng=random.Random(base.v8.search_seed)
    import json
    from pathlib import Path
    prior_records=json.loads((Path(__file__).resolve().parents[1]/"configs/validated_candidates.json").read_text())
    records = historical_records()
    allowed = {f.name for f in fields(ModelConfig)}
    from .lineage import frozen_controls
    # V7 release defaults, frozen as JSON. Only entries that ran on the current
    # (V7/V8) implementation are retained; archived V3/V4/V5.2 wrappers are not bundled.
    incumbents=frozen_controls("v7")
    controls = archived_controls(base.data.dataset)
    for method in base.methods:
        if method not in base.v8.models:
            c = copy.deepcopy(base); c.methods = (method,); insert("default__" + method, c)
            continue
        original = base.v8.models[method]
        # A method's draws must not change when a different method is omitted.
        import hashlib
        joint_rng=random.Random(int.from_bytes(hashlib.sha256(
            f'{base.v8.search_seed}:{method}'.encode()).digest()[:8],'little'))
        model_trial(method, "default", copy.deepcopy(original))
        anchor = original
        if method in controls:
            control = controls[method]
            anchor = archived_model(original, control)
            source_tag = control['source_tag'].split('__')[0]
            model_trial(method, 'v100x_' + source_tag, anchor)
        for name, model in revision_candidates(base.data.dataset, anchor):
            model_trial(method, 'v110_'+name, model)
        for rank, (name, variant) in enumerate(audited_trials(base.data.dataset, anchor)):
            exploratory_1m = base.data.dataset == 'ml-1m' and name.startswith('quadratic_')
            prefix = 'experimental' if name in EXPERIMENTAL_READOUTS or exploratory_1m else 'v104'
            if name in ('co_rating_anchor', 'train_anchor'):
                prefix = 'v108'
            if name in ('kernel_anchor', 'kernel_corating_anchor'):
                prefix = 'v109'
            model_trial(method, f'{prefix}_{rank}_{name}', variant)
        record = (base.v8.optimized_models or {}).get(method)
        if record:
            # Configuration found by the `optimize` stage on a screening split.
            optimized = ModelConfig(**{k: v for k, v in record["config"].items() if k in allowed})
            for key in ("max_epochs","steps_per_epoch","eval_every","val_patience","router_expert_epochs","router_epochs",
                        "shape_epochs","shape_patience","graph_probes","cg_steps","posterior_probes","posterior_cg_steps"):
                setattr(optimized, key, getattr(original, key))
            c = copy.deepcopy(base); c.methods = (method,)
            c.v8.models[method] = optimized.validate()
            if record.get("K"):
                c.core_config.latent_dims = (int(record["K"]),)
            insert("optimized__" + method, c)
        if method in incumbents:
            incumbent=ModelConfig(**vars(incumbents[method]))
            for key in ('max_epochs','steps_per_epoch','hidden_dim','eval_every','val_patience',
                        'router_expert_epochs','router_epochs','shape_epochs','shape_patience',
                        'graph_probes','cg_steps','posterior_probes','posterior_cg_steps','probability_fit'):
                setattr(incumbent,key,getattr(original,key))
            incumbent.adaptive_readout=False
            incumbent.calibrate_geometry=False
            incumbent.continuous_response=False
            if method=='Method7' and incumbent.probability_fit:
                incumbent.response_shrinkage=False # V7's probability mean was uncorrected.
            model_trial(method,'v7_incumbent',incumbent)
        parameter,low,high={
            'Method1':('auxiliary_gradient_ratio',.075,.6),
            'Method2':('router_context_penalty',0.,1.),
            'Method3':('radius_precision',.5,8.),
            'Method4':('moment_dispersion_weight',0.,.4),
            'Method5':('posterior_precision',5.,80.),
            'Method6':('transport_moment_weight',0.,.1),
            'Method7':('ensemble_mean_weight',0.,.75),
        }[method]
        for tag,value in (('mechanism_low',low),('mechanism_high',high)):
            changes=coefficient_overrides(original,{parameter:value})
            model_trial(method,tag,replace(original,**changes))
        model_trial(method,'fixed_readout_control',replace(original,
            adaptive_readout=False,calibrate_geometry=False,continuous_response=False))
        # v10: the archived V3/V4/V5.2 architectures ("historical_*" controls) are
        # no longer bundled; only current-implementation candidates are searched.
        modern = replace(original, lineage="v8", response_shrinkage=True,
                         prediction_loss_units="mse", full_history_weight=0.)
        model_trial(method, "modern_mechanism", modern)
        prior_record=prior_records[method]["config"]
        if prior_record.get("lineage","v8")=="v8":
            prior=ModelConfig(**{k:v for k,v in prior_record.items() if k in allowed})
            for key in ("max_epochs","steps_per_epoch","eval_every","router_expert_epochs","router_epochs","shape_epochs","graph_probes","cg_steps","posterior_probes","posterior_cg_steps","probability_fit"):
                setattr(prior,key,getattr(original,key))
            model_trial(method,"prior_validated_v6",prior)
        model_trial(method, "gated_context", replace(modern,history_signal="gated"))
        model_trial(method, "support_gated_context", replace(modern,history_signal="gated",history_gate_support_shrinkage=True))
        model_trial(method, "mixed_context", replace(modern,history_signal="mixed"))
        # Joint coefficient draws are prioritized before exhaustive enumeration.
        for trial in range(4):
            values={name:joint_rng.choice(trial_values(modern,name)) for name in coefficients(modern)}
            model_trial(method,"loss_joint_"+str(trial),replace(modern,**coefficient_overrides(modern,values)))
        model_trial(method, "raw_history_signal", replace(modern,history_signal="raw"))
        model_trial(method, "compact_regularized", replace(modern, hidden_dim=128,
                    collaborative_l2=100., mechanism_auxiliary_weight=.25,
                    wide_context_readout=True,readout_mode="residual"))
        model_trial(method, "wide_regularized", replace(modern, hidden_dim=500,
                    collaborative_l2=100., mechanism_auxiliary_weight=.25,
                    wide_context_readout=True,readout_mode="residual"))
        model_trial(method, "full_history_control", replace(modern, full_history_weight=.25,
                    collaborative_l2=10.))
        model_trial(method, "geometric_control", replace(modern, readout_mode="geometric",
                    hidden_dim=32 if method in ("Method3","Method4") else 128,
                    wide_context_readout=False, collaborative_l2=0.))
        model_trial(method, "lower_lr", replace(modern, lr=modern.lr*.5,
                    direction_lr=modern.direction_lr*.5,bias_lr=modern.bias_lr*.5))
        if method == "Method1":
            model_trial(method,"cavity_regularized",replace(modern,cavity_strength=.1,
                        information_ridge=10.,mechanism_auxiliary_weight=.1))
        if method == "Method2":
            model_trial(method,"router_regularized",replace(modern,router_ridge=.08,
                        router_context_penalty=1.,consistency_weight=.1))
        if method == "Method3":
            model_trial(method,"radius_regularized",replace(modern,radius_precision=8.,
                        radius_noise=.4,mechanism_auxiliary_weight=.25))
        if method == "Method4":
            model_trial(method,"signed_moments",replace(modern,moment_projection_mode="mean-priority",
                        moment_refinement_link="tanh",moment_refinement_scale=.25,
                        moment_projection_weight=.1,moment_dispersion_weight=.1))
        if method == "Method5":
            model_trial(method,"posterior_regularized",replace(modern,posterior_precision=80.,
                        posterior_relaxation=.1,posterior_preconditioned=True))
        if method == "Method6":
            model_trial(method,"transport_regularized",replace(modern,transport_moment_weight=.1,
                        context_strength=.5,angular_reference_weight=.5))
        if method == "Method7":
            model_trial(method,"ensemble_regularized",replace(modern,hidden_dim=128,
                        collaborative_l2=100.,feature_dropout=.30,ensemble_mean_weight=.5))
            if original.identity_history:
                # v10 named variant "Method7 + AR context" (see models.AutoRecContext).
                model_trial(method,"autorec_context",replace(original,autorec_context=True))

    if "Method8" in base.methods:
        if base.data.dataset in MOVIELENS:
            for name, regularized in (('redesign', False), ('redesign_regularized', True)):
                c = copy.deepcopy(base)
                c.methods = ('Method8',)
                c.v8.method8 = method8_revision(base.data.dataset, c.v8.method8, regularized=regularized)
                insert(f'v110_{name}__Method8', c)
        widths = (128, 256) if base.data.dataset == 'ml-1m' else (64, 128)
        controls8 = (('incumbent_lr', dict(lr=.003)),
                     ('compact_decoder', dict(lr=.003, hidden_dim=widths[0], decoder_dim=64)),
                     ('wide_decoder', dict(lr=.001, hidden_dim=widths[1], decoder_dim=128)),
                     ('regularized', dict(lr=.003, weight_decay=1e-5)),
                     ('radius_temperature', dict(lr=.003, radius_temperature=.5)),
                     ('lower_lr', dict(lr=.0003)))
        for name, changes in controls8:
            c = copy.deepcopy(base)
            c.methods = ('Method8',)
            c.v8.method8.update(changes)
            insert(f'v104_{name}__Method8', c)
    modern_base = copy.deepcopy(base)
    modern_base.v8.search_jobs_per_method = 0
    modern_base.methods=tuple(m for m in modern_base.methods if m!="Method8")
    modern_base.aemcne.warm_start_epochs = 0
    for cfg in modern_base.v8.models.values():
        cfg.lineage = "v8"
    full = (_modern_grid(pub, modern_base, ks, mode)
            if base.v8.search_profile == "comprehensive" else {})
    # Put useful baseline diversity before comprehensive enumeration so a
    # bounded search never spends its budget on weak L2 settings alone.
    for method in ('MF', 'BiasMF'):
        if method not in base.methods: continue
        batch = 32768 if base.data.dataset in ('ml-1m', 'ml-10m') else 8192
        for lr, factor_l2 in ((.01, .02), (.01, .08), (.004, .02), (.004, .005)):
            c = copy.deepcopy(base)
            c.methods = (method,)
            c.biasmf.lr, c.biasmf.batch_size, c.biasmf.weight_decay = lr, batch, 0.
            c.biasmf.factor_l2, c.biasmf.bias_l2 = factor_l2, .005
            insert(f'v104_observed_l2={factor_l2:g},lr={lr:g}__{method}', c)
        for lr, decay in ((.003,1e-4),(.01,1e-4),(.003,.001),(.01,.001),(.001,.001),(.003,.01)):
            c=copy.deepcopy(base);c.methods=(method,)
            c.biasmf.lr,c.biasmf.weight_decay=lr,decay
            insert(f"regularized_lr={lr},wd={decay}__{method}",c)
    for method in ("MBMF-F","MBMF-C","MBMF-N"):
        if method not in base.methods:continue
        for lr in (.003,.01,.001):
            c=copy.deepcopy(base);c.methods=(method,)
            c.v8.mbmf_optimizer="adam";c.v8.mbmf_adam_lr=lr
            insert(f"adam_lr={lr}__{method}",c)
    if "AutoRec" in base.methods:
        # AutoRec paper: lambda tuned in {0.001,...,1000}, k=500, L-BFGS/Rprop.
        # Measured v10 probe (ML-100K, AEMC protocol): lambda 100 -> 0.884, 10 -> 0.906, 1 -> 0.914.
        anchor = 300. if base.data.dataset == 'ml-1m' else 100.
        for penalty, hidden, optimizer, lr in ((anchor,500,'rprop',.01),(anchor,500,'adam',.001),
                (anchor,900,'adam',.001),(anchor,500,'rprop',.003),
                (100.,500,'adam',.001),(1000.,500,'rprop',.01),(30.,500,'rprop',.01),
                (10.,500,'rprop',.01)):
            c=copy.deepcopy(base);c.methods=("AutoRec",)
            c.autorec.lambda_l2,c.autorec.hidden_dim=penalty,hidden
            c.autorec.optimizer,c.autorec.lr=optimizer,lr
            insert(f"tuned_l2={penalty},h={hidden},{optimizer},lr={lr}__AutoRec",c)
    if "AEMC-NE" in base.methods:
        # AEMC-NE paper: lambda_W and lambda_Theta chosen independently from
        # {0.01,0.1,1,10,50,100,200,500}; Adam (lr/epochs/batch not reported).
        # v10 keeps full-batch Adam with the stabilised element-network lr and
        # spends the bounded budget on the reported penalty grid first.
        anchor = (200., 200.) if base.data.dataset == 'ml-1m' else (100., 500.)
        for main, element in (anchor, (200., 50.), (50., 50.), (500., 100.), (200., 200.), (10., 10.)):
            c=copy.deepcopy(base);c.methods=("AEMC-NE",)
            c.aemcne.lambda_main,c.aemcne.lambda_element=main,element
            insert(f"paper_penalties={main:g},{element:g}__AEMC-NE",c)
        for lr, scale, initialization in ((.001,.3,'identity-transfer'),(.002,.1,'identity-transfer'),
                                           (.001,1.,'xavier'),(.0005,1.,'torch')):
            c=copy.deepcopy(base);c.methods=("AEMC-NE",)
            c.aemcne.lr,c.aemcne.element_lr_scale=lr,scale
            c.aemcne.initialization = initialization
            if initialization != 'identity-transfer':
                c.aemcne.warm_start_epochs = 0
            c.aemcne.lambda_main, c.aemcne.lambda_element = anchor
            insert(f"v104_optimizer_lr={lr:g},element_scale={scale:g},{initialization}__AEMC-NE",c)
    if base.v8.search_profile == "comprehensive":
        if "AEMC-NE" in base.methods:
            # Complete independent 8x8 penalty grid of the paper.
            for main,element in itertools.product((.01,.1,1.,10.,50.,100.,200.,500.),repeat=2):
                c=copy.deepcopy(base);c.methods=("AEMC-NE",)
                c.aemcne.lambda_main,c.aemcne.lambda_element=main,element
                insert(f"paper_penalties={main:g},{element:g}__AEMC-NE",c)
        for tag,cfg in full.items():
            cfg.v8.search_jobs_per_method=limit
            insert("comprehensive__"+tag,cfg)
    counts={m:0 for m in base.methods};retained={}
    mechanism_prefixes=("cavity_regularized__","router_regularized__","radius_regularized__",
                        "signed_moments__","posterior_regularized__","transport_regularized__",
                        "ensemble_regularized__")
    def order(item):
        tag=item[0]
        # autorec_context: no validation gain on ML-100K (3 splits, mean +0.0002),
        # so it competes after the established candidates (inside paper budgets).
        return (0 if tag.startswith('default__') else .25 if tag.startswith('optimized__')
                else .30 if tag.startswith('v100x_')
                else .33 if tag.startswith('v110_redesign_anchored__')
                else .51 if tag == 'v110_redesign__Method6'
                else .35 if tag.startswith('v110_redesign__')
                else .40 if tag == 'v7_incumbent__Method6' and base.data.dataset == 'ml-100k'
                else .41 if tag.startswith('v104_') and tag.endswith((
                    '_transport_weight_zero__Method6', '_transport_weight_high__Method6',
                    '_no_transport__Method6', '_balanced_loss__Method6', '_no_transport_balanced_loss__Method6'))
                else .45 if tag.startswith('paper_penalties=')
                else .46 if tag.startswith('v109_') and '_kernel_anchor__' in tag
                else .49 if tag.startswith('v108_')
                else .495 if tag.startswith('v110_')
                else .50 if tag.startswith(('v104_', 'v109_'))
                else 1 if tag.startswith('v7_incumbent__')
                else 8.7 if tag.startswith('autorec_context__')
                else 2 if tag.startswith('prior_validated_v6')
                else 3 if tag.startswith('mechanism_low__') else 4 if tag.startswith('mechanism_high__')
                else 5 if tag.startswith('loss_joint_0__') else 6 if tag.startswith('fixed_readout_control__')
                else 7 if tag.startswith('historical_') else 8 if tag.startswith('gated_context')
                else 8.5 if tag.startswith('support_gated_context')
                else 9.5 if tag.startswith('experimental_')
                else 9 if tag.startswith('loss_joint_') else 10 if tag.startswith(mechanism_prefixes) else 11)
    for tag,cfg in sorted(jobs.items(),key=order):
        applicable=tuple(m for m in cfg.methods if not limit or counts[m]<limit)
        if applicable:
            cfg.methods=applicable;retained[tag]=cfg
            for method in applicable:counts[method]+=1
    return retained


def _modern_grid(pub, base, ks, mode="hybrid"):
    if mode not in ("one-factor", "hybrid", "joint"):
        raise ValueError(mode)
    jobs, identities = {}, set()
    from v10.core9.selection import fingerprint_config
    def insert(tag, cfg):
        cfg.validation_only = True
        cfg.methods = tuple(m for m in cfg.methods if m in base.methods
                            and pub.method_supported_on_dataset_v8(m, base.data.dataset))
        if not cfg.methods:
            return
        identity = fingerprint_config(cfg)
        if identity not in identities:
            jobs[tag] = cfg
            identities.add(identity)
    for method in base.methods:
        cfg = copy.deepcopy(base)
        cfg.methods = (method,)
        insert(f"default__{method}", cfg)
    # The paper chose the two AEMC penalties independently. A tied-lambda grid
    # is an explicitly smaller search and must not masquerade as reproduction.
    if 'AEMC-NE' in base.methods:
        penalties=(.01,.1,1.,10.,50.,100.,200.,500.)
        for main,element in itertools.product(penalties,penalties):
            c=copy.deepcopy(base);c.methods=('AEMC-NE',)
            c.aemcne.lambda_main,c.aemcne.lambda_element=main,element
            insert(f'paper_penalties={main},{element}__AEMC-NE',c)
    # Baseline tuning remains the existing baseline search, with no proposed
    # method accidentally routed through legacy angle/loss hyperparameters.
    from v10.core9.search import build_jobs as baseline_jobs
    baseline = copy.deepcopy(base)
    baseline.methods = tuple(m for m in base.methods if m not in base.v8.models)
    baseline_plan=list(baseline_jobs(pub,baseline,ks,mode).items()) if baseline.methods else []
    knobs = {
        "Method1": {"information_ridge": (.1, 1., 10.), "cavity_strength": (.1, .5, 1.)},
        "Method2": {"router_ridge": (.005, .02, .08), "router_context_penalty": (0., .25, 1.), "consistency_weight": (0., .02, .1)},
        "Method3": {"radius_precision": (.5, 2., 8.), "radius_noise": (.15, .25, .4)},
        "Method4": {"moment_dispersion_weight": (.02, .1, .3), "prior_interior_median": (.4, .6, .8)},
        "Method5": {"posterior_precision": (5., 20., 80.), "posterior_relaxation": (.1, .25, .5)},
        "Method6": {"transport_moment_weight": (0., .02, .1), "radius_temperature": (1., 2., 4.)},
        "Method7": {"ensemble_mean_weight": (0., .25, .5), "feature_dropout": (0., .15, .3)},
    }
    for method in base.methods:
        if method not in base.v8.models:
            continue
        def variant(tag, values):
            cfg = copy.deepcopy(base)
            cfg.methods = (method,)
            for key, value in values.items():
                setattr(cfg.v8.models[method], key, value)
            # Preserve the declared loss/geometry coupling when searching its
            # shared dispersion coefficient; an independent Euclidean control
            # is exposed by the mechanism ablations below.
            if method == "Method4" and "moment_dispersion_weight" in values:
                current=base.v8.models[method]
                if current.moment_projection_weight == current.moment_dispersion_weight:
                    cfg.v8.models[method].moment_projection_weight=values["moment_dispersion_weight"]
            cfg.v8.validate()
            insert(tag+"__"+method, cfg)
        for factor in (.5, 2.):
            original = base.v8.models[method]
            variant(f"lr_factor={factor}", dict(lr=original.lr*factor,
                    direction_lr=original.direction_lr*factor, bias_lr=original.bias_lr*factor))
        for jitter in (0., .15):
            if jitter < min(base.v8.models[method].mask_fraction, 1-base.v8.models[method].mask_fraction):
                variant(f"mask_jitter={jitter}",dict(mask_fraction_jitter=jitter))
        for readout in ("geometric","coupled","decoder"):
            variant("readout="+readout,dict(readout_mode=readout))
        for penalty in (0.,10.,100.,1000.):
            variant(f'collaborative_l2={penalty}',dict(collaborative_l2=penalty))
        if method=="Method4":
            for link,scale in (("linear",.25),("linear",1.),("tanh",.25),("tanh",1.)):
                variant(f"moment_transfer={link},{scale}",dict(moment_refinement_link=link,moment_refinement_scale=scale))
        if mode in ("one-factor", "hybrid"):
            for key, values in knobs[method].items():
                for value in values:
                    variant(f"{key}={value}", {key: value})
        if mode in ("joint", "hybrid"):
            names = tuple(knobs[method])
            for values in itertools.product(*(knobs[method][name][::2] for name in names)):
                variant("joint_"+"_".join(f"{k}={v}" for k, v in zip(names, values)), dict(zip(names, values)))
            for hidden in (32, 128):
                variant(f"hidden={hidden}", dict(hidden_dim=hidden))
    for method,attribute,names,values in (
        ("AutoRec","autorec",("lambda_l2",),(.001,.01,.1,1.,10.,100.,1000.)),
        ("AEMC-NE","aemcne",("lambda_main","lambda_element"),(.01,.1,1.,10.,50.,100.,200.,500.))):
        if method not in base.methods:continue
        for value in values:
            cfg=copy.deepcopy(base);cfg.methods=(method,)
            for name in names:setattr(getattr(cfg,attribute),name,value)
            insert(f"paper_regularization={value}__{method}",cfg)
    if "AEMC-NE" in base.methods and mode in ("joint","hybrid"):
        for main,element in itertools.product((.01,.1,1.,10.,50.,100.,200.,500.),repeat=2):
            if main==element:continue
            cfg=copy.deepcopy(base);cfg.methods=("AEMC-NE",)
            cfg.aemcne.lambda_main,cfg.aemcne.lambda_element=main,element
            insert(f"paper_joint_regularization={main},{element}__AEMC-NE",cfg)
    # Audit activation/initialization/batch assumptions rather than labelling
    # the old ReLU/full-batch choices as verified author code.
    if "AEMC-NE" in base.methods:
        for activation,initialization,batch in itertools.product(("relu","sigmoid","tanh"),("torch","identity-transfer"),(0,64)):
            for penalty in (1.,100.):
                c=copy.deepcopy(base);c.methods=("AEMC-NE",)
                c.aemcne.main_activation=activation;c.aemcne.element_activation="relu"
                c.aemcne.initialization=initialization;c.aemcne.item_batch_size=batch
                c.aemcne.warm_start_epochs=0
                c.aemcne.lambda_main=c.aemcne.lambda_element=penalty
                c.aemcne.validate()
                insert(f"aemc_control={activation},{initialization},batch{batch},l2{penalty}__AEMC-NE",c)
    # The strong path avoids forcing every decoder through the geometric K.
    # Its shared encoder still feeds each distinct geometric mechanism.
    from .config import ModelConfig
    from .lineage import frozen_controls
    legacy=frozen_controls("v5")
    for method in base.methods:
        if method not in base.v8.models:continue
        if method in legacy:
            c=copy.deepcopy(base);c.methods=(method,)
            c.v8.models[method]=ModelConfig(**vars(legacy[method]))
            c.v8.models[method].probability_fit=base.v8.models[method].probability_fit
            c.v8.models[method].max_epochs=base.v8.models[method].max_epochs
            c.v8.models[method].steps_per_epoch=base.v8.models[method].steps_per_epoch
            insert("v5_parameter_control_in_v8__"+method,c)
        for hidden,penalty,weight in itertools.product((128,500),(0.,1.,10.,100.),(0.,.25)):
            c=copy.deepcopy(base);c.methods=(method,);m=c.v8.models[method]
            m.hidden_dim=hidden;m.history_activation="sigmoid";m.history_normalization="none"
            m.history_pooling_power=0.;m.history_degree_gate=False;m.wide_context_readout=True
            m.readout_mode="residual";m.readout_weight=.25;m.readout_count_adaptive=False
            m.collaborative_l2=penalty;m.full_history_weight=weight;m.validate()
            insert(f"wide_residual={hidden},l2{penalty},hybrid{weight}__"+method,c)
        c=copy.deepcopy(base);c.methods=(method,);m=c.v8.models[method]
        m.readout_mode="decoder";m.wide_context_readout=True
        m.mechanism_auxiliary_weight=0.;m.consistency_weight=0.;m.code_prior=0.;m.direction_prior=0.
        insert("wide_decoder_only_null__"+method,c)
    for tag,cfg in baseline_plan:insert("baseline__"+tag,cfg)
    if base.v8.mbmf_checkpoint_policy=='validation':
        for method in ('MBMF-F','MBMF-C','MBMF-N'):
            if method not in base.methods:continue
            for lr in (.001,.003,.01):
                cfg=copy.deepcopy(base);cfg.methods=(method,)
                cfg.v8.mbmf_optimizer='adam';cfg.v8.mbmf_adam_lr=lr
                insert(f'optimizer=adam,lr={lr}__{method}',cfg)
    if "AutoRec" in base.methods:
        for lr in (.001,.01,.1):
            cfg=copy.deepcopy(base);cfg.methods=("AutoRec",)
            cfg.autorec.optimizer,cfg.autorec.lr="rprop",lr
            insert(f"rprop_lr={lr}__AutoRec",cfg)
        if base.data.dataset=='ml-100k':
            # Carry the measured, near-matched-capacity controls into the main
            # scan, rather than leaving stronger baselines in a side study.
            for hidden,penalty in itertools.product((146,265),(10.,100.)):
                cfg=copy.deepcopy(base);cfg.methods=("AutoRec",)
                cfg.autorec.hidden_dim,cfg.autorec.lambda_l2=hidden,penalty
                cfg.autorec.optimizer,cfg.autorec.lr="rprop",.01
                insert(f"capacity_hidden={hidden},l2={penalty}__AutoRec",cfg)
    limit=base.v8.search_jobs_per_method
    if limit:
        # A bounded exploratory grid must still expose strong competitors.
        # Do not let insertion order spend every AutoRec slot on weak L2 values.
        chosen={method:set() for method in base.methods}
        def priority(method,tag,cfg):
            if tag==f'default__{method}':return 0
            if method=="AEMC-NE" and tag.startswith("aemc_control=sigmoid,identity-transfer,batch64,l2100"):return .5
            if method in cfg.v8.models and tag.startswith("wide_residual=500,l210.0,hybrid0.25"):return .5
            if method=='AutoRec' and cfg.autorec.lambda_l2==100. and cfg.autorec.optimizer=='rprop':return 1
            if method=='AEMC-NE' and cfg.aemcne.lambda_main==cfg.aemcne.lambda_element==100.:return 1
            if method.startswith('MBMF-') and cfg.v8.mbmf_optimizer=='adam':return 1 if cfg.v8.mbmf_adam_lr==.01 else 2
            if method in cfg.v8.models and tag.startswith('collaborative_l2=1000.'):return 1
            if method in cfg.v8.models and tag.startswith('readout=coupled'):return 2
            return 3
        for method in base.methods:
            candidates=[(index,tag,cfg) for index,(tag,cfg) in enumerate(jobs.items()) if method in cfg.methods]
            candidates.sort(key=lambda item:(priority(method,item[1],item[2]),item[0]))
            chosen[method]={tag for _,tag,_ in candidates[:limit]}
        retained={}
        for tag,cfg in jobs.items():
            applicable=tuple(m for m in cfg.methods if tag in chosen[m])
            if applicable:
                cfg.methods=applicable;retained[tag]=cfg
        return retained
    return jobs


def ablations(base):
    from .revision_candidates import MECHANISM_CUTS
    changes = {
        "Method1": {"no_cavity":dict(tangent_cavity=False), "no_information_filter": dict(information_filter=False),
                    "no_gradient_surgery": dict(gradient_surgery=False),
                    "no_steering": dict(steering_enabled=False),
                    "fixed_radii": dict(radius_enabled=False)},
        "Method2": {"coarse_conditional_risk":dict(router_fine_benefit=False), "observed_curvature":dict(router_curvature=False), "legacy_router":dict(router_curvature=False,router_context_only=False), "fixed_gate": dict(router_enabled=False),
                    "count_only_gate": dict(router_counts_only=True),
                    "no_within_view_consistency": dict(consistency_weight=0.)},
        "Method3": {"global_radius":dict(context_radius=False), "no_context_directions":dict(graph_context_directions=False), "no_graph_uncertainty": dict(graph_uncertainty=False),
                    "strong_radius_prior": dict(radius_precision=20.)},
        "Method4": {"euclidean_moment_metric":dict(moment_projection_mode="metric",moment_projection_weight=1.), "weighted_moment_metric":dict(moment_projection_mode="metric",moment_projection_weight=base.v8.models["Method4"].moment_projection_weight), "no_moment_refinement":dict(moment_refinement=False), "legacy_moment_loss":dict(orthogonal_moment_loss=False), "single_signed_head": dict(signed_moments=False),
                    "no_moment_polygon": dict(project_moments=False)},
        "Method5": {"plugin_mean":dict(posterior_mean_steps=0), "legacy_solver":dict(posterior_preconditioned=False,posterior_cg_steps=12), "independent_posterior": dict(joint_posterior=False),
                    "zero_cross_covariance": dict(posterior_cross_covariance=False),
                    "no_reconstruction": dict(reconstruction_weight=0.)},
        "Method6": {"hard_balance":dict(hard_transport_balance=True), "legacy_reference":dict(hierarchical_reference=False), "no_moment_prior":dict(transport_moment_weight=0.), "analytic_transport": dict(learned_transport=False),
                    "no_transport": dict(transport_enabled=False),
                    "isotropic_reference": dict(angular_reference_weight=0.),
                    "degree_only_reference": dict(conditional_reference=False),
                    "fixed_radii": dict(radius_enabled=False),
                    "no_decoder_coupling": dict(decoder_coupling=False)},
        "Method7": {"statistics_only":dict(identity_history=False, spectral_response=False,
                                            spectral_neighbors=False, joint_spectral_weight=0., spectral_innovation_weight=0.),
                    "nll_only_shape":dict(probability_rps_weight=0.), "no_ensemble_mean_loss":dict(ensemble_mean_weight=0.), "one_mean_member": dict(ensemble_members=1),
                    "restricted_shape": dict(shape_full=False),
                    "fixed_radii": dict(radius_enabled=False)},
    }
    additions={
        'Method1':{'degree_normalized_cavity_information':dict(cavity_degree_normalization=True)},
        'Method2':{'no_support_shrinkage':dict(router_support_shrinkage=False)},
        'Method3':{'no_radius_line_search':dict(radius_line_search=False)},
        'Method4':{'symmetric_amplitude_prior':dict(moment_context_prior=False)},
        'Method5':{'degree_scaled_posterior_precision':dict(posterior_degree_precision=True)},
        'Method6':{'no_transport_support_shrinkage':dict(transport_support_shrinkage=False)},
        'Method7':{'full_bootstrap_variance':dict(ensemble_bootstrap_temperature=1.)}}
    for method in changes:
        changes[method].update(additions[method])
        model = base.v8.models[method]
        if method != 'Method2' or model.router_covariance:
            cut, options = MECHANISM_CUTS[method]
            changes[method][cut] = options
        if model.context_anchor:
            changes[method]['train_anchor_only'] = dict(context_anchor_scale=0.)
            changes[method]['without_train_context_anchor'] = dict(context_anchor=False, spectral_response=False,
                                                                    spectral_neighbors=False)
        if base.v8.models[method].support_readout_strength:
            changes[method]['no_support_readout'] = dict(support_readout_strength=0.)
        if base.v8.models[method].adaptive_view_readout:
            changes[method]['equal_decoder_views'] = dict(adaptive_view_readout=False)
        if base.v8.models[method].loo_reconstruction_weight:
            changes[method]['no_leave_one_out'] = dict(loo_reconstruction_weight=0.)
        if base.v8.models[method].checkpoint_response_fit:
            changes[method]['raw_checkpoint_selection'] = dict(checkpoint_response_fit=False)
        if base.v8.models[method].quadratic_history:
            changes[method]['linear_rating_history'] = dict(quadratic_history=False)
        if model.conditional_response:
            changes[method]['no_conditional_response'] = dict(conditional_response=False,
                spectral_neighbors=bool(model.spectral_neighbors and model.spectral_innovation_weight),
                spectral_response=bool(model.joint_spectral_weight or model.spectral_innovation_weight))
        if base.v8.models[method].spectral_response:
            changes[method]['no_spectral_response'] = dict(spectral_response=False, spectral_neighbors=False,
                                                           joint_spectral_weight=0., spectral_innovation_weight=0.)
        if base.v8.models[method].spectral_neighbors:
            changes[method]['no_local_spectral'] = dict(spectral_neighbors=False)
        if base.v8.models[method].joint_probability_weight:
            changes[method]['no_joint_probability'] = dict(joint_probability_weight=0.)
        if base.v8.models[method].joint_spectral_weight:
            changes[method]['no_joint_spectral'] = dict(joint_spectral_weight=0.)
        if model.spectral_innovation_weight:
            changes[method]['fixed_innovation_gate'] = dict(learned_innovation_gate=False)
            changes[method]['no_spectral_innovation'] = dict(spectral_innovation_weight=0.,
                spectral_response=model.conditional_response,
                spectral_neighbors=model.conditional_response and model.spectral_neighbors)
            if model.innovation_proposal_weight:
                changes[method]['no_innovation_proposal_loss'] = dict(innovation_proposal_weight=0.)
            if model.innovation_anchor_ridge:
                changes[method]['no_train_anchor'] = dict(innovation_anchor_ridge=0.)
            if model.co_rating_innovation:
                changes[method]['no_co_rating'] = dict(co_rating_innovation=False)
            if model.kernel_history:
                changes[method]['no_kernel_history'] = dict(kernel_history=False)
        changes[method]["no_response_correction"] = dict(response_shrinkage=False, checkpoint_response_fit=False,
                                                         conditional_response=False,
                                                         spectral_response=bool(model.joint_spectral_weight or model.spectral_innovation_weight or model.context_anchor),
                                                         spectral_neighbors=bool(model.spectral_neighbors and (model.spectral_innovation_weight or model.context_anchor)))
        if base.v8.models[method].lineage=='v8':
            changes[method]['no_adaptive_reliability']=dict(adaptive_readout=False)
            changes[method]['no_geometry_calibration']=dict(calibrate_geometry=False)
            changes[method]['discrete_response_only']=dict(continuous_response=False)
        gated=base.v8.models[method].history_degree_gate
        changes[method]['no_history_degree_gate' if gated else 'degree_gated_history']=dict(history_degree_gate=not gated)
        changes[method]['no_history_residual_skip']=dict(history_residual_skip=False)
        if base.v8.models[method].readout_mode!='geometric':
            changes[method]['no_wide_decoder']=dict(wide_context_readout=False)
        if base.v8.models[method].history_signal=='gated':
            changes[method]['residual_only_signal']=dict(history_signal='residual',history_gate_support_shrinkage=False)
            changes[method]['raw_only_signal']=dict(history_signal='raw',history_gate_support_shrinkage=False)
            if base.v8.models[method].history_gate_support_shrinkage:
                changes[method]['no_gate_support_shrinkage']=dict(history_gate_support_shrinkage=False)
        changes[method]['no_full_history_term']=dict(full_history_weight=0.)
        if method!='Method7':changes[method]['no_mechanism_auxiliary']=dict(mechanism_auxiliary_weight=0.)
        if method=='Method7' and base.v8.models[method].autorec_context:
            # The AR variant needs identity codes; removing them removes the AR context too.
            changes[method]['statistics_only']=dict(identity_history=False,autorec_context=False,spectral_response=False,
                                                    spectral_neighbors=False,joint_spectral_weight=0.,spectral_innovation_weight=0.)
            changes[method]['no_autorec_context']=dict(autorec_context=False)
        if base.v8.models[method].readout_mode=='residual':
            changes[method]['no_geometric_residual']=dict(readout_weight=0.)
            changes[method]['wide_decoder_training_null']=dict(readout_mode='decoder',mechanism_auxiliary_weight=0.,consistency_weight=0.,code_prior=0.,direction_prior=0.)
        changes[method]['layernorm_encoder_control']=dict(history_normalization='layernorm',history_activation='gelu',history_pooling_power=.5)
    result = []
    for method in base.methods:
        if method not in changes:
            continue
        for tag, values in [("full", {})]+list(changes[method].items()):
            if method=="Method7" and not base.v8.models[method].probability_fit and values and set(values)<={
                    "probability_rps_weight","shape_full","shape_epochs","shape_lr","shape_patience"}:
                continue
            cfg = copy.deepcopy(base)
            cfg.methods = (method,)
            for key, value in values.items():
                setattr(cfg.v8.models[method], key, value)
            changed = cfg.v8.models[method]
            if not changed.spectral_response:
                changed.context_anchor = False
            if not changed.spectral_innovation_weight:
                changed.innovation_proposal_weight = changed.innovation_anchor_ridge = changed.innovation_offset_strength = 0.
                changed.co_rating_innovation = changed.kernel_history = changed.innovation_support_interactions = False
                changed.factor_history_rank = 0
            if not changed.innovation_anchor_ridge:
                changed.innovation_support_interactions = False
            if not changed.context_radius:
                changed.radius_degree_precision = 0.
            if not changed.router_context_only or changed.router_counts_only:
                changed.router_covariance = False
                if method == 'Method2' and changed.context_anchor:
                    changed.context_anchor = False
                    changed.spectral_response = changed.spectral_neighbors = False
            if not changed.project_moments or not changed.signed_moments:
                changed.moment_coordinates = False
            if not changed.conditional_reference or changed.hard_transport_balance:
                changed.smooth_transport_reference = False
            # Cutting a parent representation also removes its dependent readout;
            # disclose the resulting config in the ablation provenance table.
            if (method=="Method7" and not cfg.v8.models[method].identity_history) or (method=="Method3" and not cfg.v8.models[method].context_radius):
                cfg.v8.models[method].readout_mode="geometric"
            if cfg.v8.models[method].readout_mode == 'geometric' or not cfg.v8.models[method].wide_context_readout:
                cfg.v8.models[method].loo_reconstruction_weight = 0.
            if tag!='full' and vars(cfg.v8.models[method])==vars(base.v8.models[method]):continue
            result.append((method+"__"+tag, cfg))
        current=base.v8.models[method]
        for tag,overrides in (("geometry_only",dict(readout_mode="geometric", conditional_response=False,
                                                  spectral_response=False, spectral_neighbors=False,
                                                  joint_spectral_weight=0., spectral_innovation_weight=0., innovation_proposal_weight=0.,
                                                  innovation_anchor_ridge=0., co_rating_innovation=False, kernel_history=False,
                                                  factor_history_rank=0, innovation_support_interactions=False,
                                                  innovation_offset_strength=0.)),
                              ("decoder_only_null",dict(readout_mode="decoder")),
                              ("fixed_readout_gate",dict(readout_mode="coupled",readout_count_adaptive=False)),
                              ("no_collaborative_l2",dict(collaborative_l2=0.))):
            cfg=copy.deepcopy(base);cfg.methods=(method,)
            for key,value in overrides.items():setattr(cfg.v8.models[method],key,value)
            if not cfg.v8.models[method].spectral_response:
                cfg.v8.models[method].context_anchor = False
            if cfg.v8.models[method].readout_mode == 'geometric':
                cfg.v8.models[method].loo_reconstruction_weight = 0.
            if vars(cfg.v8.models[method])!=vars(current):result.append((method+"__"+tag,cfg))
        if method=='Method4' and (current.moment_refinement_link!='tanh' or current.moment_refinement_scale!=.25):
            for tag,penalty in (('legacy_moment_readout',current.collaborative_l2),('legacy_readout_no_l2',0.)):
                cfg=copy.deepcopy(base);cfg.methods=(method,)
                cfg.v8.models[method].moment_refinement_link='tanh';cfg.v8.models[method].moment_refinement_scale=.25
                cfg.v8.models[method].collaborative_l2=penalty
                if tag=='legacy_readout_no_l2' and current.collaborative_l2==0.:continue
                result.append((method+'__'+tag,cfg))
    # v10 core ablation set: keep the mechanism-revealing cuts that a reviewer
    # needs (one per architectural component) and drop near-duplicate controls.
    # `--ablation-set full` restores every v8 variant.
    if getattr(base.v8, "ablation_set", "core") == "core":
        keep = CORE_ABLATIONS
        result = [(tag, cfg) for tag, cfg in result
                  if tag.split("__", 1)[1] in (*keep.get(tag.split("__", 1)[0], ()),
                                              'equal_decoder_views', 'no_leave_one_out', 'raw_checkpoint_selection',
                                              'linear_rating_history', 'no_conditional_response', 'no_spectral_response',
                                              'no_local_spectral', 'no_joint_probability', 'no_joint_spectral',
                                              'fixed_innovation_gate', 'no_spectral_innovation', 'no_innovation_proposal_loss',
                                              'no_train_anchor', 'no_co_rating', 'no_kernel_history',
                                              'train_anchor_only', 'without_train_context_anchor',
                                              *(name for name, _ in MECHANISM_CUTS.values()))]
    if 'Method8' in base.methods and 'masked_pairs' in base.v8.method8:
        for tag, options in [('full', {}), ('no_exposure_channel', {'exposure_channel':False}),
                             ('only_fused_loss', {'directional_loss':0.})]:
            cfg = copy.deepcopy(base)
            cfg.methods = ('Method8',)
            cfg.v8.method8.update(options)
            result.append(('Method8__'+tag, cfg))
    return result


# One entry per mechanism of each proposed method, plus the shared
# "no auxiliary/AE loss" and "geometry/decoder-only" controls.
CORE_ABLATIONS = {
    "Method1": ("full", "no_cavity", "no_steering", "fixed_radii", "no_mechanism_auxiliary",
                "geometry_only", "decoder_only_null"),
    "Method2": ("full", "fixed_gate", "count_only_gate", "no_within_view_consistency",
                "no_mechanism_auxiliary", "geometry_only", "decoder_only_null"),
    "Method3": ("full", "global_radius", "no_context_directions", "no_graph_uncertainty",
                "no_mechanism_auxiliary", "geometry_only", "decoder_only_null"),
    "Method4": ("full", "no_moment_refinement", "single_signed_head", "no_moment_polygon",
                "no_mechanism_auxiliary", "geometry_only", "decoder_only_null"),
    "Method5": ("full", "plugin_mean", "independent_posterior", "no_reconstruction",
                "no_mechanism_auxiliary", "geometry_only", "decoder_only_null"),
    "Method6": ("full", "no_transport", "fixed_radii", "no_decoder_coupling",
                "no_mechanism_auxiliary", "geometry_only", "decoder_only_null"),
    "Method7": ("full", "statistics_only", "one_mean_member", "fixed_radii",
                "no_ensemble_mean_loss", "geometry_only", "decoder_only_null", "no_autorec_context"),
}
