"""Portable exact-mean ordinal heads on frozen Base/Shared-Full point forecasts.

The BookCrossing law uses all ten native categories, not quantized five-star
labels. Fit and evaluation are on normalized coordinates; actions are converted
back to native units. Shape fitting is conditional on the response already fit.
"""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np,pandas as pd
from scipy.special import softmax
from scipy.optimize import minimize
from study_paths import WORK
R2=WORK/'round2_runs'
EPS=4e-5

def tilt(logits,m,levels):
    m=np.clip(m,levels[0]+EPS,levels[-1]-EPS)
    width=levels[-1]-levels[0];l=logits-logits[:,:1]-(logits[:,-1]-logits[:,0])[:,None]*(levels-levels[0])/width
    dif=np.diff(levels);b=np.max(abs(np.diff(l,axis=1)/dif),axis=1)+64/dif.min()
    left=-b;right=b
    for i in range(38):
        mid=(left+right)/2
        p=softmax(l+mid[:,None]*levels,axis=1)
        below=(p*levels).sum(1)<m
        left=np.where(below,mid,left);right=np.where(below,right,mid)
    return softmax(l+((left+right)/2)[:,None]*levels,axis=1)

def encode(raw,feats):
    X={k:np.column_stack([feats[k],(raw[k]-3.)/4.]) for k in raw}
    mu=X['fit'].mean(0);sd=X['fit'].std(0).clip(.03,None)
    return {k:np.column_stack([np.ones(len(v)),(v-mu)/sd]) for k,v in X.items()},mu,sd

def fit_hard(X,m,y,levels, *, regularization=.001):
    L=len(levels);p0=X.shape[1]
    one=np.eye(L)[y];rows=np.arange(len(y))
    def obj(w):
        W=w.reshape(p0,L);p=tilt(X@W,m,levels)
        nll=-np.log(p[rows,y].clip(1e-30,None)).mean()
        mean=(p*levels).sum(1);v=p*(levels[None]-mean[:,None])
        var=(v*(levels[None]-mean[:,None])).sum(1).clip(1e-13,None)
        grad=p-one-((mean-levels[y])/var)[:,None]*v
        pen=W.copy();pen[0]=0;reg=regularization
        return nll+.5*reg*np.sum(pen**2),(X.T@grad/len(y)+reg*pen).reshape(-1)
    fit=minimize(obj,np.zeros(p0*L),jac=True,method='L-BFGS-B',options={'maxiter':150,'ftol':1e-8})
    return fit.x.reshape(p0,L),{'iterations':int(fit.nit),'converged':bool(fit.success),'status':str(fit.message),'fit_objective':float(fit.fun)}

def paired_median(p,m,y,u):
    _,ix=np.unique(u,return_inverse=True);n=np.bincount(ix);s=np.bincount(ix,weights=np.abs(p-y)-np.abs(m-y))
    rng=np.random.default_rng(12107);out=[]
    for _ in range(5):
        inds=rng.integers(0,len(n),(200,len(n)))
        out.extend(s[inds].sum(1)/n[inds].sum(1))
    return [float(v) for v in np.quantile(out,[.025,.975])]

def score(p,m,y,levels,u,raw,scale):
    assert np.isfinite(p).all() and np.max(abs(p.sum(1)-1))<1e-8
    y_idx=np.rint((y-levels[0])/(levels[1]-levels[0])).astype(int)
    assert ((y_idx>=0)&(y_idx<len(levels))).all()
    mean=(p*levels).sum(1);cdf=p.cumsum(1);med=levels[(cdf>=.5).argmax(1)]
    nll=-np.log(p[np.arange(len(y)),y_idx].clip(1e-30,None));obs=(y_idx[:,None]<=np.arange(len(levels)-1))
    rps=((cdf[:,:-1]-obs)**2).sum(1)
    ece=0.
    for j in range(len(levels)-1):
        idx=(cdf[:,j]*10).astype(int).clip(0,9)
        for b in range(10):
            k=idx==b
            if k.any():ece+=float(k.sum())*abs(cdf[k,j].mean()-obs[k,j].mean())
    drift=np.abs(mean-m);assert drift.max()<1e-6
    def err(pred):
        e=(pred-y)*scale;return np.sqrt(np.mean(e*e)),np.abs(e).mean(),np.quantile(np.abs(e),.95)
    r0,m0,t0=err(mean);r1,m1,t1=err(med);lo,hi=paired_median(med,mean,y,u)
    return {'NLL':float(nll.mean()),'RPS':float(rps.mean()),'normalized_RPS':float(rps.mean()/(len(levels)-1)),
            'ECE':ece/(len(y)*(len(levels)-1)),
            'mean_RMSE':r0,'mean_MAE':m0,'mean_P95AE':t0,'median_RMSE':r1,'median_MAE':m1,'median_P95AE':t1,
            'median_minus_mean_MAE':m1-m0,'median_MAE_lo':lo*scale,'median_MAE_hi':hi*scale,
            'max_mean_constraint_error':float(drift.max()),'native_mean_drift':float(np.abs(mean-raw).mean()*scale),
            'levels':len(levels),'test_pairs':len(y)}

def run(path, all_treatments=False):
    data=path/'responses.npz';digest=hashlib.sha256(data.read_bytes()).hexdigest()
    if (path/'ordinal_round2_lock.json').exists():
        prev=json.load(open(path/'ordinal_round2_lock.json'))
        if (prev['responses_sha256']==digest and (path/'ordinal_round2_metrics.csv').exists()
                and (path/'ordinal_round2_probs.npz').exists()
                and (prev.get("all_treatments") or not all_treatments)):
            print('ORDINAL CACHE',path,flush=True);return
    ds,split,phase=path.parts[-3:]
    with np.load(data) as z:
        levels=np.linspace(1,5,10 if ds=='bookcrossing_case' else 5)
        y=z['test_y'].astype(float);fit_y=np.rint((z['fit_y']-1)/(levels[1]-levels[0])).astype(int);u=z['test_users']
        features={k:z[k+'_features'].astype(float) for k in ['fit','hold','test']}
        scale=9/4 if ds=='bookcrossing_case' else 1.
        rows=[];probabilities={};params={}
        treatments=[(mode,k) for mode in ['base','bank_shared'] for k in ['lean','full','anchor','autorec','aemc']]
        if all_treatments:
            treatments = []
            for key in z.files:
                parts = key.split("__")
                if len(parts) == 3 and parts[0] in {"base", "shared", "bank_shared"} and parts[2] == "fit":
                    treatments.append((parts[0], parts[1]))
            treatments.sort()
        treatments += [('policy','risk')]
        reused = {}
        for mode,k in treatments:
            if mode+'__'+k+'__fit' not in z:continue
            raw={r:z[f'{mode}__{k}__{r}'].astype(float) for r in features}
            m={r:v.clip(1+EPS,5-EPS) for r,v in raw.items()}
            signature = tuple(hashlib.sha256(v.tobytes()).digest() for v in raw.values())
            X,mu,sd=encode(m,features)
            for head in ['max_entropy','hard_linear']:
                t=time.perf_counter();meta={}
                key=f'{mode}__{k}__{head}'
                common = reused.get((head, signature))
                if common is not None:
                    prior_key, score0 = common
                    p = probabilities[prior_key]
                    params[key] = params[prior_key]
                else:
                    if head=='max_entropy':
                        logits=np.zeros((len(y),len(levels)));W=None
                    else:
                        W,meta=fit_hard(X['fit'],m['fit'],fit_y,levels);logits=X['test']@W
                    p=tilt(logits,m['test'],levels)
                    score0=score(p,m['test'],y,levels,u,raw['test'],scale)
                    params[key]={**meta,'w':None if W is None else W.tolist(),'feature_mean':mu.tolist(),'feature_std':sd.tolist()}
                    reused[head, signature] = key, score0
                tag={'dataset':ds,'split':int(split),'phase':phase,'mode':mode,'code':k,'head':head}
                weights = params[key]["w"]
                rows.append({**tag,**score0,'fit_sec':time.perf_counter()-t,
                             'parameters':0 if weights is None else np.size(weights),
                             'reused_forecast':common is not None})
                probabilities[key]=p.astype('float32', copy=False)
                print('ORDINAL',ds,split,phase,mode,k,head,round(score0['NLL'],5),round(score0['median_minus_mean_MAE'],5),flush=True)
        pd.DataFrame(rows).to_csv(path/'ordinal_round2_metrics.csv',index=False)
        np.savez_compressed(path/'ordinal_round2_probs.npz',**probabilities,levels=levels,test_y=y.astype('float32'),test_users=u)
        (path/'ordinal_round2_parameters.json').write_text(json.dumps(params,indent=2)+'\n')
        (path/'ordinal_round2_lock.json').write_text(json.dumps({'responses_sha256':digest,'probabilities_sha256':hashlib.sha256((path/'ordinal_round2_probs.npz').read_bytes()).hexdigest(),'fit_labels_only':True,'all_treatments':all_treatments},indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--dataset',default='all');a.add_argument('--split',type=int);a.add_argument('--phase');a.add_argument('--all-treatments',action='store_true');q=a.parse_args()
    for path in sorted(R2.glob('*/*/*')):
        if not (path/'LOCK.json').exists():continue
        ds,split,phase=path.parts[-3:]
        if q.dataset!='all' and ds!=q.dataset:continue
        if q.split and int(split)!=q.split:continue
        if q.phase and phase!=q.phase:continue
        run(path, q.all_treatments)
