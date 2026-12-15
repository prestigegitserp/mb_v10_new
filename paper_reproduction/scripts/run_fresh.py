"""Frozen-configuration fresh-cohort study; cache exactly the same TRAIN-only banks.
Internal reproducibility driver; public manuscript uses scientific model names.
"""
from pathlib import Path
import os,sys,time,json,hashlib,copy,types,argparse,gc
from dataclasses import replace,asdict
from types import SimpleNamespace
import numpy as np, pandas as pd
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from bhe.config import ModelConfig,StudyConfig
from bhe.models import instantiate
from bhe.history import make_history
from bhe.spectral_response import SpectralResponse
from bhe.spectral_training import innovation_views,fold_membership,out_of_fold_views
from bhe.innovation import SpectralInnovation
from bhe.protocol import validation_roles,assign_validation_roles,digest_tensors
from bhe.training import train_point
from bhe import spectral_training as st
from bhe import readout
from bhe.aemc_baseline import AEMCConfig,AEMCNE,train_aemcne
from bhe.baselines import train_autorec
from bhe.autorec import AutoRecConfig,ItemAutoRec
from bhe.conditional_response import _inputs,fit_design,_shift

from study_paths import ARTIFACT as ROOT, WORK, DATA
from review_cohorts import temporal_partition
PKG=ROOT
PLAN=json.load(open(ROOT/'config/study_plan.json'))
ALIASES={'full':'BHE-CF','anchor':'Ridge anchor','mlp':'Bank MLP','boost':'Bank boosting','als':'Residual ALS',
         'autorec':'AutoRec','aemc':'AEMC-NE','no_kernel':'No kernel (retrained)','no_factor':'No factor (retrained)',
         'fixed_radii':'Fixed radii','decoder':'Decoder-only proposal','unaligned':'Unaligned contexts',
         'one_member':'Single member','no_proposal':'No proposal supervision','fixed_gate':'Fixed innovation gate',
         'clip':'Symmetric clipping readout','sigmoid':'Sigmoid readout','linear':'Linear innovation',
         'seed29':'BHE-CF (seed 29)','nested':'Nested anchor cross-fitting','bmc':'BMC-ADMM','svdpp':'SVD++','biasmf':'BiasMF'}
def jsonw(p,a): p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(a,indent=2,default=str)+'\n')
def cfg_for(ds):
    source_ds='ml-100k' if ds=='bookcrossing_case' else ds
    cfg=ModelConfig(**json.load(open(ROOT/'config'/f'{source_ds}_point.json')))
    return replace(cfg,max_epochs=110 if ds!='ml-1m' else 85,encoder_decay_reference_epochs=70 if ds!='ml-1m' else 85,
                   val_patience=12,probability_fit=False, response_shrinkage=False,calibrate_geometry=False).validate()
def make_data(ds,split,phase):
    cohort = os.environ.get("BHE_PAPER_COHORT", "random")
    if cohort not in {"random", "time-free", "temporal"}:
        raise ValueError(f"Unknown cohort design: {cohort}")
    if ds=='bookcrossing_case':
        path=DATA/ds/'ratings.tsv'
        f=pd.read_csv(path,sep='\t',names=['u','i','rating']);ts=None
    else:
        path=DATA/ds/('u.data' if ds=='ml-100k' else 'ratings.dat')
        f=pd.read_csv(path,sep='\t' if ds=='ml-100k' else '::',engine='c' if ds=='ml-100k' else 'python',names=['u','i','rating','timestamp'])
        ts=f.timestamp.to_numpy(np.float64)
    u=pd.factorize(f.u,sort=True)[0];i=pd.factorize(f.i,sort=True)[0]
    y=f.rating.to_numpy(np.float32)
    n=len(f);nu=int(u.max()+1);ni=int(i.max()+1)
    settings=StudyConfig(protocol='aemc-paper',base_mean_selection=True,independent_mean_response=True)
    if cohort == "temporal":
        if phase != "primary":
            raise ValueError("The chronological diagnostic is defined for Primary only.")
        (tr, selection, fit, hold, te), time_audit = temporal_partition(u, i, ts, ni)
        va = np.concatenate((selection, fit, hold))
        roles = np.repeat((0, 1, 2), (len(selection), len(fit), len(hold)))
    else:
        order=np.random.default_rng(split).permutation(n);a=round(.855*n);b=a+round(.045*n)
        tr=np.sort(order[:a]);va=np.sort(order[a:b]);te=np.sort(order[b:])
        roles=assign_validation_roles(u[va]*ni+i[va],settings,split)
    inherited=None
    if phase=='refit':
        selection=va[roles==0]
        keep=np.random.default_rng(np.random.SeedSequence([split,8429])).choice(selection,size=max(1,round(.2*len(selection))),replace=False)
        keep_mask=(roles!=0)|np.isin(va,keep)
        tr=np.sort(np.r_[tr,va[~keep_mask]])
        va,roles=va[keep_mask],roles[keep_mask]
        inherited=dict(zip((u[va]*ni+i[va]).tolist(),roles.tolist()))
    if cohort == "temporal":
        inherited = dict(zip((u[va] * ni + i[va]).tolist(), roles.tolist(), strict=True))
    d=SimpleNamespace(num_users=nu,num_items=ni,rating_min=1.,rating_max=5.,rating_step=4./9. if ds=='bookcrossing_case' else 1.)
    for name,idx in [('train',tr),('val',va),('test',te)]:
        setattr(d,name+'_users',torch.tensor(u[idx],dtype=torch.long))
        setattr(d,name+'_items',torch.tensor(i[idx],dtype=torch.long))
        # TEST labels remain separate until all named point fits are recorded.
        if name!='test':setattr(d,name+'_ratings_raw',torch.tensor(y[idx]))
        else:setattr(d,'test_ratings_raw',torch.zeros(len(idx)))
    if ts is not None and cohort != "time-free":
        d.train_timestamps = torch.tensor(ts[tr], dtype=torch.float64)
    d=validation_roles(d,settings,split,inherited=inherited)
    if cohort != "random":
        d.study_protocol.update(cohort_design=cohort, train_timestamps_used=hasattr(d, "train_timestamps"))
    if cohort == "temporal":
        d.study_protocol.update(temporal_windows=time_audit, refit_roles_inherited=False)
    return d,torch.tensor(y[te]),{'file':path.name,'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()}
def slices(data):
    x={}
    for key in ['val','fit','hold','test']:
        if key in ('fit','hold'):
            x[key]=tuple(getattr(data,'study_calibration_'+key+'_'+k) for k in ('users','items','ratings'))
        else:x[key]=tuple(getattr(data,key+'_'+k) for k in ('users','items','ratings_raw'))
    return x
def scores(p,y):
    e=(p.double()-y.double());return float(e.square().mean().sqrt()),float(e.abs().mean())
def cut_views(x,cfg,fullcfg):
    indices=list(range(4))
    if cfg.kernel_history: indices += [4,5]
    if cfg.factor_history_rank: indices += [6]
    if cfg.innovation_support_interactions: indices += [7,8]
    return x[:,indices].contiguous()
def bank_cache(d,cfg,roles,path):
    started=time.perf_counter()
    pair=d.train_users*d.num_items+d.train_items
    _,inverse=torch.unique(pair,return_inverse=True)
    membership=fold_membership(inverse,5)
    key=d.study_protocol['data_signature']['train_sha256']
    groups={}
    if path.exists():
        p=torch.load(path,map_location='cpu',weights_only=True);assert p['train_hash']==key
        assert torch.equal(p['membership'],membership)
        print('BANK CACHE HIT',path,flush=True)
        return p
    audit=[]
    oof=out_of_fold_views(d,cfg,inverse,membership=membership,audit=audit)
    print('OOF ready',time.perf_counter()-started,flush=True)
    bank=SpectralResponse(d.num_users,d.num_items,cfg)
    bank.fit(d)
    # Features read no labels in VAL/TEST. Cache them once across all fits.
    for role,(u,i,_) in roles.items():
        groups[role]=innovation_views(bank,d,u,i,4.,co_rating=False)
    # Inference bank buffer footprint; runtime cache memory measured separately.
    buf={k:v.detach().cpu().clone() for k,v in bank.state_dict().items()}
    size=sum(v.numel()*v.element_size() for v in buf.values())
    out={'train_hash':key,'membership':membership,'oof':oof,'state':buf,'role_views':groups,
         'bank_sec':time.perf_counter()-started,'bank_buffer_bytes':size}
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(out,tmp);os.replace(tmp,path)
    jsonw(path.with_suffix('.json'),{'train_hash':key,'bank_sec':out['bank_sec'],'bank_buffer_bytes':size,'folds':audit})
    print('BANK READY',path,out['bank_sec'],flush=True)
    return out
def train_ridge(b,d,cfg):
    obj=SpectralInnovation(learned=False,kernel=True,factor=True,
      anchor_ridge=cfg.innovation_anchor_ridge,support_interactions=True)
    obj.fit_anchor(b['oof'],d.train_ratings_raw,width=4.,midpoint=3.)
    return obj
def anchor_design(ridge,x):
    p,F=ridge._anchor_features(x,4.,3.)
    a=ridge.anchor_point(x,4.,3.).clamp(1.00004,4.99996)
    return a,F
def auxiliary_predictions(b,d,cfg,ridge,roles,which):
    a,x=anchor_design(ridge,b['oof'])
    xt={};at={}
    for k,v in b['role_views'].items():at[k],xt[k]=anchor_design(ridge,v)
    started=time.perf_counter();params=0;sel_epoch=0;detail={}
    if which=='anchor':
        pred={k:at[k] for k in at};params=ridge.anchor_weights.numel()
        # leverage: conditional on feature matrix. This does not remove indirect dependence.
        F=x.double();G=F.T@F+len(F)*cfg.innovation_anchor_ridge*torch.eye(F.shape[1],dtype=torch.float64)
        Ginv=torch.linalg.inv(G)
        lev=(F*(F@Ginv)).sum(1)
        detail={'leverage_mean':float(lev.mean()),'leverage_p95':float(lev.quantile(.95)),'leverage_max':float(lev.max()),
                'effective_df':float(lev.sum()),'ridge':cfg.innovation_anchor_ridge}
    elif which=='als':
        pred={k:(.5*(b['role_views'][k][:,0]+b['role_views'][k][:,1])+b['role_views'][k][:,6]).clamp(1.,5.) for k in at}
    elif which=='mlp':
        torch.manual_seed(1102)
        # Same 27 columns plus pooled anchor, with bounded residual. Train on all OOF training rows.
        A=torch.cat([x,a[:,None]],1); mu=A.mean(0);std=A.std(0).clamp(min=.03);AA=(A-mu)/std
        net=nn.Sequential(nn.Linear(A.shape[1],32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        def apply(k):return (at[k]+net((torch.cat([xt[k],at[k][:,None]],1)-mu)/std).squeeze(1)).clamp(1.,5.)
        best=float('inf');state=None;wait=0
        for ep in range(1,41):
            net.train()
            for ids in torch.randperm(len(A)).split(8192):
                opt.zero_grad();p=(a[ids]+net(AA[ids]).squeeze(1)).clamp(1.,5.);loss=(p-d.train_ratings_raw[ids]).square().mean();loss.backward();opt.step()
            net.eval()
            with torch.no_grad():v=scores(apply('val'),roles['val'][2])[0]
            if v<best-1e-7:best=v;state=copy.deepcopy(net.state_dict());sel_epoch=ep;wait=0
            else:wait+=1
            if wait>=8:break
        net.load_state_dict(state);net.eval()
        with torch.no_grad():pred={k:apply(k) for k in at}
        params=sum(p.numel() for p in net.parameters())+ridge.anchor_weights.numel()
        detail={'selected_epoch':sel_epoch,'max_epochs':40,'hidden':32,'lr':.001,'selection_rmse':best,'fit_on':'OOF train features','MLP_inputs':28}
    elif which=='boost':
        # Deterministic validation selection among three sizes on identical OOF evidence.
        arr=torch.cat([x,a[:,None]],1).numpy();y=d.train_ratings_raw.numpy()-a.numpy()
        vmat=torch.cat([xt['val'],at['val'][:,None]],1).numpy()
        best=float('inf');best_model=None;trials=[]
        for leaf in [7,15,31]:
            m=HistGradientBoostingRegressor(max_iter=160,learning_rate=.06,max_leaf_nodes=leaf,l2_regularization=1.,
                                           min_samples_leaf=40,early_stopping=False,random_state=11)
            with threadpool_limits(limits=torch.get_num_threads()):m.fit(arr,y);pv=(at['val']+torch.as_tensor(m.predict(vmat))).clamp(1.,5.)
            s=scores(pv,roles['val'][2])[0];trials.append({'leaves':leaf,'val_RMSE':s})
            if s<best:best=s;best_model=m;sel_epoch=leaf
        with threadpool_limits(limits=torch.get_num_threads()):pred={k:(at[k]+torch.as_tensor(best_model.predict(torch.cat([xt[k],at[k][:,None]],1).numpy()))).clamp(1.,5.).float() for k in at}
        detail={'trials':trials,'chosen_leaves':sel_epoch,'iterations':160,'fit_on':'OOF train features'}
    else:raise ValueError(which)
    return pred,{'fit_sec':time.perf_counter()-started,'parameters':params,'selection':scores(pred['val'],roles['val'][2])[0],**detail}
def neural_train(b,d,cfg,roles,which,seed,fixed_epoch=None):
    cc=cfg
    flags={'no_kernel':{'kernel_history':False},'no_factor':{'factor_history_rank':0},
           'fixed_radii':{'radius_enabled':False},'decoder':{'readout_mode':'decoder'},
           'one_member':{'ensemble_members':1},'no_proposal':{'innovation_proposal_weight':0.},
           'fixed_gate':{'learned_innovation_gate':False}}
    if which in flags:cc=replace(cc,**flags[which]).validate()
    if fixed_epoch is not None:cc=replace(cc,max_epochs=int(fixed_epoch)).validate()
    mod=instantiate(d,cc,seed,'cpu');mod._study_base_mean_selection=True
    mod._study_model_seed=seed;mod._study_fixed_epochs=fixed_epoch is not None
    point_recovery=os.environ.get('BHE_POINT_RECOVERY_DIR')
    if point_recovery:
        mod._study_artifact_dir=Path(point_recovery)
        mod._study_resume=True
        mod._study_recovery_interval=10
    # Exact TRAIN bank reuse: all retained channels are based on the same context/folds.
    old_fit=mod.spectral.fit
    def cached_fit(data):
        assert data is d
        target=mod.spectral.state_dict()
        mod.spectral.load_state_dict({k:b['state'][k] for k in target})
        mod.spectral.clear_cache()
    mod.spectral.fit=cached_fit
    old_oof=st.out_of_fold_views;old_sampler=st.FoldAlignedSampler;old_readout=readout._unadjusted_mean
    def cached_oof(data,config,inverse,*,membership=None,audit=None):
        assert data is d and torch.equal(membership,b['membership'])
        if audit is not None:
            for fold in range(5):audit.append({'fold':fold,'held_pairs':int((membership==fold).sum()),'cached_exact_views':True})
        return cut_views(b['oof'],cc,cfg)
    st.out_of_fold_views=cached_oof
    if which=='nested':
        # A separate fit for each outer query fold; inner banks exclude the outer
        # fold as well as each inner target fold. The inference anchor is unchanged.
        nested_weights=[]
        for fold in range(5):
            keep=b['membership']!=fold
            inner=SimpleNamespace(num_users=d.num_users,num_items=d.num_items,
                        rating_min=d.rating_min,rating_max=d.rating_max,
                        train_users=d.train_users[keep],train_items=d.train_items[keep],
                        train_ratings_raw=d.train_ratings_raw[keep])
            _,inv=torch.unique(inner.train_users*d.num_items+inner.train_items,return_inverse=True)
            memb=fold_membership(inv,2)
            X=old_oof(inner,cc,inv,membership=memb)
            rid=SpectralInnovation(learned=False,kernel=True,factor=True,
                  anchor_ridge=cc.innovation_anchor_ridge,support_interactions=True)
            rid.fit_anchor(X,inner.train_ratings_raw,width=4.,midpoint=3.)
            nested_weights.append(rid.anchor_weights.detach().clone())
        original_anchor=mod.innovation.anchor_point
        def nested_point(evidence,width,midpoint):
            if not mod.training:return original_anchor(evidence,width,midpoint)
            p,F=mod.innovation._anchor_features(evidence,width,midpoint)
            return p+(F@nested_weights[mod._step%5].to(F)).clamp(-.25*width,.25*width)
        mod.innovation.anchor_point=nested_point
    if which=='unaligned':
        class IndependentSampler(old_sampler):
            def __init__(self,inverse,num_folds):
                super().__init__(inverse,num_folds)
                groups=int(inverse.max())+1
                keys=torch.randperm(groups,generator=torch.Generator().manual_seed(80931))%num_folds
                self.independent=keys[inverse.cpu()].to(inverse.device)
            def sample(self,step):
                q=self.independent==step%self.n_folds
                return ~q,q,float(q.float().mean())
        st.FoldAlignedSampler=IndependentSampler
    if which in ('clip','sigmoid'):
        def alternate(model,h,state,u,i,g):
            pred,info=old_readout(model,h,state,u,i,g)
            a=info['decoder_mean'].clamp(1.,5.);t=info['context_readout_gate']*info['geometric_residual']
            if which=='clip':val=(a+2*t).clamp(1.,5.)
            else:val=1+4*torch.sigmoid(torch.logit(((a-1)/4).clamp(1e-5,1-1e-5))+2*t)
            return val,info
        readout._unadjusted_mean=alternate
    if which=='linear':
        old_forward=mod.innovation.forward
        def alternate(means,evidence,h,u,i,**kwargs):
            pred,eta=old_forward(means,evidence,h,u,i,**kwargs)
            a=mod.innovation.anchor_point(evidence,4.,3.)
            return pred+eta*((means-a)-torch.tanh(means-a)),eta
        mod.innovation.forward=alternate
    def evaluate(_,data,role,**kwargs):
        assert role=='val' and data is d
        mod.eval();u,i,y=roles['val'];ev=cut_views(b['role_views']['val'],cc,cfg)
        with torch.no_grad():
            h,s=mod.eval_state();p=mod.predict(h,s,u,i,spectral_prior=ev)[0]
        r,m=scores(p,y);return {'RMSE':r,'MAE':m}
    api=SimpleNamespace(MetricConfig=lambda **kwargs:None,evaluate_publication_model=evaluate)
    started=time.perf_counter()
    try:
        info=train_point(api,mod,d,cc,SimpleNamespace(study=StudyConfig(protocol='aemc-paper',base_mean_selection=True,independent_mean_response=True)))
        mod.eval();pred={};mem={};shape={};lat=0.;components={}
        with torch.no_grad():
            h,s=mod.eval_state()
            for k,(u,i,y) in roles.items():
                t=time.perf_counter();ev=cut_views(b['role_views'][k],cc,cfg)
                means=mod.member_predictions(h,s,u,i,spectral_prior=ev)
                p=means.mean(0);pred[k]=p.detach().cpu()
                if k=='test':lat=time.perf_counter()-t
                if k == "test" and which == "full":
                    anchor, correction, _, _ = mod.innovation.components(
                        ev, h, u, i, width=mod.width, midpoint=mod.mid,
                        strength=cc.spectral_innovation_weight,
                    )
                    components = {"test_anchor": anchor.cpu(), "test_evidence_correction": correction.cpu()}
                if which in ('full','seed29'):
                    fs=torch.stack([mod._shape_features(h,part,means[j],u,i) for j,part in enumerate(s['members'])])
                    mem[k]=means.detach().cpu();shape[k]=fs.detach().cpu()
        report={'fit_sec':time.perf_counter()-started,'parameters':sum(p.numel() for p in mod.parameters() if p.requires_grad),
                'all_parameters':sum(p.numel() for p in mod.parameters()),'selected_epoch':info['best_epoch'],'epoch_cap':cc.max_epochs,
                'selection':scores(pred['val'],roles['val'][2])[0],'test_neural_sec':lat,'stop':info['stopping_reason'],
                'best_at_cap':info['best_checkpoint_at_budget'],'optimizer_steps':info['mean_optimizer_steps'],
                'history':info['history'],'config':asdict(cc)}
        special={'member_means':mem,'shape_features':shape}
        if components:
            special["complete_components"] = components
        if os.environ.get('BHE_SAVE_POINT_STATE')=='1':
            special['model_state']={k:v.detach().cpu().clone() for k,v in mod.state_dict().items()}
        return pred,report,special
    finally:
        st.out_of_fold_views=old_oof;st.FoldAlignedSampler=old_sampler;readout._unadjusted_mean=old_readout
def baseline_train(ds,d,roles,which,seed,fixed_epoch=None,overrides=None):
    torch.manual_seed(seed)
    started=time.perf_counter()
    source_ds='ml-100k' if ds=='bookcrossing_case' else ds
    config=json.load(open(ROOT/'config'/f'{source_ds}_baselines.json'))
    if not hasattr(d,'train_mask') and which=='autorec' and ds!='bookcrossing_case':
        d.midpoint=3.;d.train_mask=torch.zeros(d.num_users,d.num_items,dtype=torch.bool)
        d.train_mask[d.train_users,d.train_items]=True
        d.train_values_centered=torch.zeros_like(d.train_mask,dtype=torch.float32)
        d.train_values_centered[d.train_users,d.train_items]=d.train_ratings_raw-3.
    conf=dict(config['aemcne' if which=='aemc' else 'autorec'])
    if overrides:conf.update(overrides)
    conf.update(max_epochs=int(fixed_epoch or 1000),eval_every=10,val_patience=12 if which=='autorec' else 16)
    if which=='aemc':cfg=AEMCConfig(**conf);mod=AEMCNE(d,cfg,'cpu')
    else:
        cfg=AutoRecConfig(**conf);mod=ItemAutoRec(d,cfg,'cpu')
    # Sparse algebra on the wider, very sparse external book matrix. This is
    # the same zero-filled encoder product, not a different training objective.
    algebra='default'
    if ds=='bookcrossing_case':
        raw=torch.sparse_coo_tensor(torch.stack([d.train_items,d.train_users]),d.train_ratings_raw,
                                   (d.num_items,d.num_users)).coalesce().to_sparse_csr()
        if which=='aemc':d._study_aemc_raw_matrix=raw
        else:
            def hidden(data):
                return torch.sigmoid(torch.sparse.mm(raw,mod.encoder.weight.T)+mod.encoder.bias)
            mod.item_hidden=hidden
        algebra='CSR zero-filled input'
    mod._study_model_seed=seed;mod._study_fixed_epochs=fixed_epoch is not None
    # Opt-in, interruption-safe checkpoints; no change to the loss or epoch selection.
    recovery_dir=os.environ.get('BHE_BASELINE_RECOVERY_DIR')
    if recovery_dir:
        mod._study_artifact_dir=Path(recovery_dir)
        mod._study_resume=True
        mod._study_recovery_interval=25
    eval_counter=[0]
    def point(role):
        u,i,y=roles[role];mod.eval()
        with torch.no_grad():return torch.cat([mod.predict_raw_pairs(d,uu,ii) for uu,ii in zip(u.split(8192),i.split(8192),strict=True)])
    def evaluate(_,data,role,**kwargs):
        assert role=='val';r,m=scores(point(role),roles[role][2])
        eval_counter[0]+=1
        if recovery_dir:print('VAL CHECK',eval_counter[0],round(r,7),'elapsed',round(time.perf_counter()-started,1),flush=True)
        return {'RMSE':r,'MAE':m}
    api=SimpleNamespace(MetricConfig=lambda **kwargs:None,evaluate_publication_model=evaluate)
    info=train_aemcne(api,mod,d,cfg,chunk_size=32768) if which=='aemc' else train_autorec(api,mod,d,cfg,chunk_size=32768)
    pred={}
    for k in roles:pred[k]=point(k)
    return pred,{'fit_sec':time.perf_counter()-started,'parameters':sum(p.numel() for p in mod.parameters()),
           'selection':scores(pred['val'],roles['val'][2])[0],'selected_epoch':info['best_epoch'],'epoch_cap':cfg.max_epochs,'config':asdict(cfg),'history':info.get('history',[]),'input_algebra':algebra}

def response_design(h, p, ev, u, i, ridge, mode):
    model = SimpleNamespace(
        cfg=SimpleNamespace(spectral_response=True, spectral_neighbors=True),
        mid=3., half=2., lo=1., hi=5., width=4.,
    )
    mat, point, low, high = _inputs(model, h, p, {"spectral_innovation_evidence": ev[:, :4]}, u, i)
    if mode == "bank_shared":
        anchor = ridge.anchor_point(ev, 4., 3.)
        cu, ci = h.user_counts[u], h.item_counts[i]
        su, si = cu / (cu + 50.), ci / (ci + 100.)
        pool = .5 * (ev[:, 0] + ev[:, 1])
        extra = torch.stack((ev[:, 4] + pool - p, ev[:, 5] + pool - p, ev[:, 6] + pool - p, anchor - p), -1)
        mat = torch.cat((mat, extra, extra * su[:, None], extra * si[:, None]), 1)
    return mat, point, low, high


def shared_views(d,b,roles,all_preds,ridge,mode,*,all_roles=False):
    h=make_history(d)
    def design(k,p):
        u,i,_=roles[k]
        return response_design(h, p, b['role_views'][k], u, i, ridge, mode)
    adjusted={};details={}
    for name,x in all_preds.items():
        # same penalty family and acceptance rule; all models receive same data & features
        fit=design('fit',x['fit']);hold=design('hold',x['hold']);u,i,y=roles['fit']
        started=time.perf_counter()
        weights,record=fit_design(*fit,y,u*d.num_items+i,4.,local=True,nested=True,hold=(*hold,roles['hold'][2]))
        record['response_fit_sec']=time.perf_counter()-started
        def apply(k):
            mat,p,low,high=design(k,x[k])
            return p if weights is None else p+_shift(mat.double(),weights,low.double(),high.double(),.5).to(p)
        started=time.perf_counter()
        adjusted[name]={k:apply(k) for k in x} if all_roles else apply('test')
        record['response_predict_sec']=time.perf_counter()-started
        details[name]=record
    return adjusted,details

def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    ds,seed,phase=a.dataset,a.split,a.phase
    out=WORK/'runs'/ds/f'{seed}'/phase;out.mkdir(parents=True,exist_ok=True)
    from filelock import FileLock
    import atexit
    lock=FileLock(str(out/'.run.lock'));lock.acquire();atexit.register(lock.release)
    cfg=cfg_for(ds);d,ytest,src=make_data(ds,seed,phase);roles=slices(d)
    tag={'dataset':ds,'split':seed,'phase':phase,'train':len(d.train_users),'select':len(d.val_users),
         'fit':len(roles['fit'][0]),'hold':len(roles['hold'][0]),'test':len(ytest),
         'roles':d.study_protocol,'source':src,'test_digest':digest_tensors(d.test_users,d.test_items,ytest)}
    jsonw(out/'cohort.json',tag)
    b=bank_cache(d,cfg,roles,WORK/'cache'/ds/f'{seed}_{phase}.pt')
    ridge=train_ridge(b,d,cfg);all_p={};reports={}
    methods=a.methods.split(',')
    for key in methods:
        path=out/(key+'.pt')
        if path.exists():
            p=torch.load(path,map_location='cpu',weights_only=False);all_p[key]=p['pred'];reports[key]=p['report'];continue
        print('START',ds,seed,phase,key,flush=True)
        fixed=None
        if phase=='refit' and key not in ['anchor','als','boost','mlp']:
            primary=WORK/'runs'/ds/f'{seed}'/'primary'/(key+'.pt')
            fixed=torch.load(primary,map_location='cpu',weights_only=False)['report']['selected_epoch']
        if key in ['anchor','als','mlp','boost']:
            pred,report=auxiliary_predictions(b,d,cfg,ridge,roles,key);special={}
        elif key in ['aemc','autorec']:
            pred,report=baseline_train(ds,d,roles,key,11,fixed);special={}
        else:
            prior_recovery=os.environ.get('BHE_POINT_RECOVERY_DIR')
            os.environ['BHE_POINT_RECOVERY_DIR']=str(out/'point_recovery'/key)
            try:pred,report,special=neural_train(b,d,cfg,roles,key,29 if key=='seed29' else 11,fixed)
            finally:
                if prior_recovery:os.environ['BHE_POINT_RECOVERY_DIR']=prior_recovery
                else:os.environ.pop('BHE_POINT_RECOVERY_DIR',None)
        # no test score in report or logs before the chosen prediction tensors are saved.
        tmp=path.with_suffix('.tmp');torch.save({'pred':pred,'report':report,**special},tmp);os.replace(tmp,path)
        all_p[key]=pred;reports[key]=report
        print('FROZEN',ds,seed,phase,key,report['fit_sec'],'selection',report.get('selection'),flush=True)
        gc.collect()
    if a.train_only:return
    # Include previously frozen models on the same split/phase. Report all variants,
    # without selecting the architecture using its TEST scores.
    for key in ALIASES:
        path=out/(key+'.pt')
        if path.exists() and key not in all_p:
            p=torch.load(path,map_location='cpu',weights_only=False);all_p[key]=p['pred'];reports[key]=p['report']
    jsonw(out/'LOCK.json',{'cohort':tag,'models':{k:hashlib.file_digest((out/(k+'.pt')).open('rb'),'sha256').hexdigest() for k in all_p},
                           'point_selection':'validation only','config_frozen_before_test_scoring':True})
    fits={'base':{name:x['test'] for name,x in all_p.items()}}
    for mode in ['shared','bank_shared']:
        p,detail=shared_views(d,b,roles,all_p,ridge,mode);fits[mode]=p;jsonw(out/(mode+'.json'),detail)
    rows=[];arr={}
    for mode,collection in fits.items():
        for name,p in collection.items():
            r,m=scores(p,ytest)
            rows.append({'dataset':ds,'split':seed,'phase':phase,'method':ALIASES[name],'code':name,'mode':mode,'RMSE':r,'MAE':m,
              'selection_RMSE':reports[name].get('selection'),'fit_sec':reports[name].get('fit_sec'),
              'bank_sec':b['bank_sec'],'bank_buffer_bytes':b['bank_buffer_bytes'],'parameters':reports[name].get('parameters'),
              'selected_epoch':reports[name].get('selected_epoch'),'test_pairs':len(ytest)})
            arr[mode+'_'+name]=p.numpy().astype('float32')
    np.savez_compressed(out/'predictions.npz',truth=ytest.numpy(),pair=(d.test_users*d.num_items+d.test_items).numpy(),**arr)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    # Portable probability features (only train history and predicted mean).
    h=make_history(d)
    feats={}
    for k,(u,i,y) in roles.items():
        feats[k]=torch.cat([h.user_features[u],h.item_features[i]],1).numpy()
    np.savez_compressed(out/'ordinal_features.npz',**{k+'_features':v for k,v in feats.items()},
                        fit_y=roles['fit'][2].numpy(),hold_y=roles['hold'][2].numpy(),test_y=ytest.numpy(),
                        test_user=d.test_users.numpy())
    print('COMPLETE',ds,seed,phase,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('split',type=int)
    p.add_argument('--phase',default='primary',choices=['primary','refit']);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--methods',default='anchor,full,mlp,boost,als,autorec,aemc')
    p.add_argument('--train-only',action='store_true')
    run(p.parse_args())
