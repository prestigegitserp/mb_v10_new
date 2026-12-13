"""Matched point-head and shared-bank latency, using actual saved confirmation models.
The head comparison conditions on precomputed evidence. Bank feature creation is
timed independently for the same queried test pairs. CPU-only controlled repeats.
"""
from pathlib import Path
import argparse,time,json,copy,gc
import numpy as np,pandas as pd,torch
from run_fresh import ROOT,WORK,make_data,slices,cfg_for,train_ridge,shared_views
from lean_round2 import R2,LeanDecoder,context,bounded
from bhe.config import ModelConfig
from bhe.models import instantiate
from bhe.spectral_training import innovation_views
def timing(fn,repeat):
    out=[];result=None
    for j in range(repeat):
        gc.collect();t=time.perf_counter();result=fn();out.append(time.perf_counter()-t)
    return np.array(out),result
def run(ds,repeat=7):
    out=R2/ds/'9201/primary';d,y,_=make_data(ds,9201,'primary');roles=slices(d)
    b=torch.load(WORK/'cache'/ds/'9201_primary.pt',map_location='cpu',weights_only=True)
    pk=torch.load(out/'full.pt',map_location='cpu',weights_only=False);lp=torch.load(out/'lean.pt',map_location='cpu',weights_only=True)
    cfg=ModelConfig(**pk['report']['config']);full=instantiate(d,cfg,11,'cpu')
    full.load_state_dict(pk['model_state']);full.eval()
    lean=LeanDecoder(d,int(lp['report']['config']['width']));lean.load_state_dict(lp['model']);lean.eval()
    uu,ii,_=roles['test'];ev=b['role_views']['test'];A=lp['anchor']['test']
    rows=[]
    def summary(name,part,values):
        rows.append(dict(dataset=ds,split=9201,method=name,component=part,passes=len(values),median_sec=float(np.median(values)),min_sec=float(np.min(values)),
            p90_sec=float(np.quantile(values,.90)),test_pairs=len(uu),threads=torch.get_num_threads()))
    with torch.no_grad():
        h,state=full.eval_state();C=context(d);ls=lean.encode(C)
        def fw():return full.member_predictions(h,state,uu,ii,spectral_prior=ev).mean(0)
        def lw():return bounded(A,lean.proposal(ls,uu,ii))
        f,l=fw(),lw();df=float((f-pk['pred']['test']).abs().max());dl=float((l-lp['pred']['test']).abs().max())
        assert max(df,dl)<2e-5,(ds,df,dl)
        # Interleave the two head timings to reduce predictable measurement order.
        fv=[];lv=[]
        for j in range(repeat):
            for fn,dest in ((fw,fv),(lw,lv)) if j%2==0 else ((lw,lv),(fw,fv)):
                t=time.perf_counter();fn();dest.append(time.perf_counter()-t)
        summary('complete','warm_head',fv);summary('lean','warm_head',lv)
        def cold_full():
            full.clear_cache();H,S=full.eval_state()
            return full.member_predictions(H,S,uu,ii,spectral_prior=ev).mean(0)
        def cold_lean():
            H=context(d);s=lean.encode(H);return bounded(A,lean.proposal(s,uu,ii))
        cf,_=timing(cold_full,repeat);cl,_=timing(cold_lean,repeat)
        summary('complete','cold_context_and_head',cf);summary('lean','cold_context_and_head',cl)
        # Reconstruct the shared features from the same trained bank. Warm bank
        # here reuses internal kernels/neighbor indices but not the queried outputs.
        full.spectral.clear_cache()
        t=time.perf_counter();ee=innovation_views(full.spectral,d,uu,ii,4.);first=time.perf_counter()-t
        assert torch.allclose(ee,ev,atol=2e-5,rtol=1e-5)
        summary('bank','cold_query_features',[first])
        v,_=timing(lambda:innovation_views(full.spectral,d,uu,ii,4.),5)
        summary('bank','warm_query_features',v)
    pd.DataFrame(rows).to_csv(out/'inference_round2.csv',index=False)
    (out/'inference_round2_audit.json').write_text(json.dumps({'full_prediction_max_abs_diff':df,'lean_prediction_max_abs_diff':dl,'bank_warm_passes':5,'head_warm_passes':repeat},indent=2))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

def time_shared(ds):
    d,y,_=make_data(ds,9101,'primary');roles=slices(d);b=torch.load(WORK/'cache'/ds/'9101_primary.pt',weights_only=True,map_location='cpu')
    ridge=train_ridge(b,d,cfg_for(ds))
    main=WORK/'runs'/ds/'9101/primary';r2=R2/ds/'9101/primary'
    p={k:torch.load(main/(k+'.pt'),map_location='cpu',weights_only=False)['pred'] for k in ['full','anchor','mlp','boost','autorec','aemc']}
    p['lean']=torch.load(r2/'lean.pt',map_location='cpu',weights_only=True)['pred']
    raw,records=shared_views(d,b,roles,p,ridge,'bank_shared',all_roles=True)
    z=np.load(r2/'responses.npz');rows=[]
    for k,v in raw.items():
        err=float(np.max(abs(v['test'].numpy()-z[f'bank_shared__{k}__test'])))
        assert err<2e-5,(ds,k,err)
        rows.append(dict(dataset=ds,split=9101,code=k,response_fit_sec=records[k]['response_fit_sec'],response_apply_all_roles_sec=records[k]['response_predict_sec'],
                         max_abs_prediction_diff=err,test_pairs=len(y),threads=torch.get_num_threads()))
    pd.DataFrame(rows).to_csv(r2/'response_timing_round2.csv',index=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('dataset');a.add_argument('--threads',type=int,default=2);a.add_argument('--shared-only',action='store_true');q=a.parse_args()
    torch.set_num_threads(q.threads);torch.set_num_interop_threads(1)
    if not q.shared_only:run(q.dataset)
    time_shared(q.dataset)
