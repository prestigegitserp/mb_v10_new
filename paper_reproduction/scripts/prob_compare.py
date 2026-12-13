"""Predeclared shape-only tests. Point predictions are never selected or retrained.
Fits use only response-fit labels; neural checkpoint selection uses response-hold.
Other heads use fixed regularization and training-loss convergence.
"""
import argparse, copy, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit,softmax
from scipy.optimize import minimize
import torch
from torch import nn
from bhe.laws import mean_tilt
from study_paths import ARTIFACT as ROOT, WORK
R=np.arange(1.,6.); TH=R[:-1]; EPS=4e-5
LEVELS=torch.arange(1.,6.)
def stable_tilt(l,m):
    # Gauge removal and bracket directly equivalent to the implementation.
    m=np.clip(m,1+EPS,5-EPS)
    l=l-l[:,:1]-(l[:,-1]-l[:,0])[:,None]*(R-1)/4
    b=np.max(abs(np.diff(l,axis=1)),axis=1)+64
    lo=-b;hi=b
    for k in range(40):
        a=(lo+hi)/2;p=softmax(l+a[:,None]*R,axis=1);s=p@R<m
        lo=np.where(s,a,lo);hi=np.where(s,hi,a)
    return softmax(l+(.5*(lo+hi))[:,None]*R,axis=1)
def feat(z,m):
    return np.column_stack((z,(m-3)/4))
def pm_features(z,raw):
    fit=feat(z['fit_features'],raw['fit']);mu=fit.mean(0);sd=fit.std(0).clip(.03)
    return {k:np.column_stack([np.ones(len(raw[k])),(feat(z[k+'_features'],raw[k])-mu)/sd]) for k in ('fit','hold','test')}
def obj_logit(w,x,m,y,mode):
    W=w.reshape(-1,5);n=len(y);logit=x@W;one=np.eye(5)[y]
    p=stable_tilt(logit,m) if mode=='hard_linear' else softmax(logit,axis=1)
    grad=p-one;nll=-np.log(p[np.arange(n),y].clip(1e-30)).mean()
    mu=p@R
    if mode=='hard_linear':
        v=p*(R-mu[:,None]);var=(v*(R-mu[:,None])).sum(1).clip(1e-13)
        grad-=((mu-(y+1))/var)[:,None]*v
    elif mode=='soft_mean':
        # squared drift in units of full width; fixed weight 10.
        d=mu-m;nll+=10*np.mean((d/4)**2);grad+=(20*d/16)[:,None]*p*(R-mu[:,None])
    reg=.001;pen=W.copy();pen[0]=0
    return nll+.5*reg*(pen**2).sum(),(x.T@grad/n+reg*pen).ravel()
def ordinal(w,x):
    # Global ordered thresholds, latent location from the same 27 covariates.
    # Nonnegative threshold spacing via softplus; no redundant score intercept.
    theta=np.r_[w[0],w[0]+np.cumsum(np.logaddexp(0,w[1:4])+.01)]
    eta=x[:,1:]@w[4:]
    c=expit(theta[None,:]-eta[:,None])
    probs=np.diff(np.column_stack([np.zeros(len(x)),c,np.ones(len(x))]),axis=1)
    return probs,c,theta
def obj_ord(w,x,y):
    p,c,th=ordinal(w,x);n=len(y);pf=p[np.arange(n),y].clip(1e-20)
    # derivative of chosen category mass with respect to each cumulative CDF
    dc=np.zeros_like(c)
    ok=y<4;dc[np.arange(n)[ok],y[ok]]=-1/pf[ok]
    ok=y>0;dc[np.arange(n)[ok],y[ok]-1]=1/pf[ok]
    dt=dc*c*(1-c)/n
    gth=dt.sum(0);gtheta=np.r_[gth.sum(),np.array([gth[j:].sum() for j in range(1,4)])*expit(w[1:4])]
    geta=-dt.sum(1);reg=.001
    return -np.log(pf).mean()+.5*reg*(w[4:]**2).sum(),np.r_[gtheta,x[:,1:].T@geta+reg*w[4:]]
def nll_rps(p,y):
    nll=-p[torch.arange(len(y)),y].clamp_min(1e-30).log().mean()
    rps=(p.cumsum(-1)[:,:-1]-(y[:,None]<=torch.arange(4)).float()).square().sum(-1).mean()
    return nll+.05*rps
def member_head(pack,z,single=False,cap=80):
    torch.manual_seed(707)
    means,features=pack['member_means'],pack['shape_features']
    if single:
        means={k:v.mean(0,keepdim=True) for k,v in means.items()}
        features={k:torch.cat([pack['shape_features'][k][0,:,:26],((means[k][0]-3)/4)[:,None],pack['shape_features'][k][:,:,-1].mean(0)[:,None]],1)[None] for k in means}
    M=means['fit'].shape[0];dim=features['fit'].shape[-1]
    heads=nn.ModuleList([nn.Sequential(nn.Linear(dim,32),nn.GELU(),nn.Linear(32,5)) for _ in range(M)])
    for h in heads:nn.init.zeros_(h[-1].weight);nn.init.zeros_(h[-1].bias)
    opt=torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.001)
    def apply(k,ix):
        return torch.stack([mean_tilt(head(features[k][j,ix]),means[k][j,ix],LEVELS)
                         for j,head in enumerate(heads)],dim=0)
    fit=torch.from_numpy(z['fit_y']).long()-1;hold=torch.from_numpy(z['hold_y']).long()-1
    best=float('inf');be=0;state=None;wait=0
    for ep in range(cap):
        for ids in torch.randperm(len(fit)).split(4096):
            opt.zero_grad(set_to_none=True);loss=nll_rps(apply('fit',ids).mean(0),fit[ids]);loss.backward()
            nn.utils.clip_grad_norm_(heads.parameters(),5.);opt.step()
        with torch.no_grad():
            score=sum(len(ids)*float(nll_rps(apply('hold',ids).mean(0),hold[ids])) for ids in torch.arange(len(hold)).split(4096))/len(hold)
        if score<best-1e-7:best=score;state=copy.deepcopy(heads.state_dict());be=ep+1;wait=0
        else:wait+=1
        if wait>=12:break
    heads.load_state_dict(state);heads.eval()
    return heads,means,features,{'selected_epoch':be,'epoch_cap':cap,'hold_objective':best,'parameters':sum(p.numel() for p in heads.parameters())}
def score_prob(p,raw,y,u,tag):
    assert np.isfinite(p).all() and p.min()>=-1e-8 and np.max(abs(p.sum(1)-1))<2e-6
    p=p.astype(np.float64);m=p@R;cu=np.cumsum(p,axis=1);obs=y[:,None]<=np.arange(1,5);n=len(y)
    nll=-np.log(np.maximum(p[np.arange(n),y-1],1e-30));rps=((cu[:,:4]-obs)**2).sum(1)
    var=(p*(R-m[:,None])**2).sum(1)
    row={**tag,'NLL':nll.mean(),'RPS':rps.mean(),'RMSE':np.sqrt(np.mean((m-y)**2)),
         'MAE':np.abs(m-y).mean(),'max_abs_mean_drift':np.max(abs(m-raw)),'mean_abs_drift':np.mean(abs(m-raw)),
         'variance':var.mean(),'test_pairs':n}
    rel=[];ece=0.;cov=[];spread=[]
    for l in range(4):
        bins=(cu[:,l]*10).astype(int).clip(0,9)
        for j in range(10):
            keep=bins==j
            if keep.any():
                f=cu[keep,l].mean();o=obs[keep,l].mean();n0=int(keep.sum())
                rel.append({**tag,'threshold':l+1,'bin':j,'n':n0,'forecast':f,'observed':o})
                ece+=n0*abs(f-o)
    row['ECE']=ece/(4*n)
    for x in (.5,.8,.9,.95):
        lo=(cu>=(1-x)/2).argmax(1)+1
        hi=(cu>=(1+x)/2).argmax(1)+1
        cov.append({**tag,'nominal':x,'coverage':np.mean((y>=lo)&(y<=hi)),'interval_levels':np.mean(hi-lo+1)})
    for l,h in [(0,.5),(.5,1),(1,1.5),(1.5,2),(2,4.1)]:
        k=(var>=l)&(var<h)
        if k.any():spread.append({**tag,'low':l,'high':h,'pairs':int(k.sum()),'mean_variance':var[k].mean(),
              'MSE':((y[k]-m[k])**2).mean()})
    return row,rel,cov,spread,nll,rps
def paired(a,b,u,seed=3181):
    # conditional user-cluster resampling on a fixed fitted predictor.
    _,ix=np.unique(u,return_inverse=True);n=np.bincount(ix)
    s=np.bincount(ix,weights=a-b);rng=np.random.default_rng(seed)
    samples=rng.integers(0,len(n),(1500,len(n)))
    z=s[samples].sum(1)/n[samples].sum(1)
    return float(np.mean(a-b)),float(np.quantile(z,.025)),float(np.quantile(z,.975))
def run(path,threads,methods):
    torch.set_num_threads(threads);z=np.load(path/'ordinal_features.npz');y=z['test_y'].astype(int);u=z['test_user']
    data=json.load(open(path/'cohort.json'));tag={k:data[k] for k in ['dataset','split','phase']}
    rows=[];rel=[];cov=[];spread=[];deltas=[];details={}
    for base in methods:
        f=path/(base+'.pt')
        if not f.exists():continue
        pack=torch.load(f,map_location='cpu',weights_only=False)
        raw={k:v.numpy().astype(np.float64).copy() for k,v in pack['pred'].items() if k in ('fit','hold','test')}
        dig=hashlib.sha256(b''.join(v.tobytes() for v in raw.values())).hexdigest()
        # Boundary predictions are moved by at most EPS to define a positive finite law.
        anchor={k:v.clip(1+EPS,5-EPS) for k,v in raw.items()}
        X=pm_features(z,anchor);yy=z['fit_y'].astype(int)-1;d=X['fit'].shape[1]
        params={};pred={};loss={}
        chosen=['max_entropy','hard_linear']
        if base=='full':chosen+=['soft_mean','free_softmax','proportional_odds']
        for head in chosen:
            t=time.perf_counter()
            if head=='max_entropy':
                pred[head]=stable_tilt(np.zeros((len(y),5)),anchor['test']);params[head]={'parameters':0}
            elif head=='proportional_odds':
                init=np.zeros(d+3);init[:4]=[-1.5,.5,.5,.5]
                fit=minimize(obj_ord,init,args=(X['fit'],yy),jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-9})
                pred[head]=ordinal(fit.x,X['test'])[0];params[head]={'success':bool(fit.success),'n_iter':fit.nit,'fit_loss':fit.fun,'parameters':len(fit.x)}
            else:
                fit=minimize(obj_logit,np.zeros(5*d),args=(X['fit'],anchor['fit'],yy,head),
                             jac=True,method='L-BFGS-B',options={'maxiter':150 if head=='hard_linear' else 300,'ftol':1e-8})
                logits=X['test']@fit.x.reshape(-1,5)
                pred[head]=stable_tilt(logits,anchor['test']) if head=='hard_linear' else softmax(logits,axis=1)
                params[head]={'success':bool(fit.success),'n_iter':fit.nit,'fit_loss':fit.fun,'parameters':len(fit.x)}
            params[head]['sec']=time.perf_counter()-t
        if base=='full':
            for head,single in [('member_shape',False),('single_shape',True)]:
                t=time.perf_counter()
                heads,m,fs,meta=member_head(pack,z,single)
                with torch.no_grad():logits=[h(fs['test'][j]).numpy().astype(np.float64) for j,h in enumerate(heads)]
                memberp=np.stack([stable_tilt(logits[j],m['test'][j].numpy()) for j in range(len(heads))])
                pred[head]=memberp.mean(0); between=m['test'].numpy().var(axis=0)
                meta['mean_between']=float(between.mean());meta['mean_within']=float(np.mean(np.sum(memberp*(R-m['test'].numpy()[...,None])**2,-1)))
                params[head]={**meta,'sec':time.perf_counter()-t}
        assert dig==hashlib.sha256(b''.join(v.tobytes() for v in raw.values())).hexdigest()
        for head,p in pred.items():
            r,l,c,s,nll,rps=score_prob(p,raw['test'],y,u,{**tag,'base':base,'head':head})
            r['max_constraint_error']=float(np.max(abs(p@R-anchor['test'])))
            r['clipped_point_fraction']=float(np.mean(anchor['test']!=raw['test']))
            if head in ['member_shape','single_shape','max_entropy','hard_linear']:assert r['max_constraint_error']<5e-5,r
            rows.append({**r,'fit_sec':params[head]['sec'],'parameters':params[head]['parameters']});rel+=l;cov+=c;spread+=s;loss[head]=(nll,rps)
            print(tag,base,head,r['NLL'],r['RPS'],flush=True)
        ref='member_shape' if base=='full' else 'hard_linear'
        for name,vals in loss.items():
            if name==ref:continue
            for j,metric in enumerate(['NLL','RPS']):
                mean,lo,hi=paired(loss[ref][j],vals[j],u)
                deltas.append({**tag,'base':base,'head':ref,'other':name,'metric':metric,'difference':mean,'lo':lo,'hi':hi})
        details[base]=params
    for name,rs in [('prob_metrics',rows),('prob_reliability',rel),('prob_coverage',cov),('prob_spread',spread),('prob_pairs',deltas)]:

        fn=path/(name+'.csv');new=pd.DataFrame(rs)
        if fn.exists():
            old=pd.read_csv(fn);new=pd.concat([old[~old['base'].isin(details)],new],ignore_index=True)
        new.to_csv(fn,index=False)
    det=path/'prob_fit.json'
    if det.exists():prior=json.load(open(det));prior.update(details);details=prior
    det.write_text(json.dumps(details,indent=2,default=lambda x:x.item()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('split',type=int);p.add_argument('--phase',default='primary');p.add_argument('--threads',type=int,default=1);p.add_argument('--bases',default='full,anchor,autorec,aemc')
    a=p.parse_args();run(WORK/'runs'/a.dataset/str(a.split)/a.phase,a.threads,a.bases.split(','))
