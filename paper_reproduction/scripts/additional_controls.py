"""Independent ratings-only controls: dense reference ADMM and SVD++.
Validation selects all hyperparameters and stopping iterations. TEST labels are
not involved. Dense ADMM implements the published split subproblems, using
randomized rank-k SVD instead of PROPACK, and E=P_notOmega(Z) as in the derivation.
"""
from pathlib import Path
import argparse,time,json,copy
import numpy as np, pandas as pd
import torch
from torch import nn
from sklearn.utils.extmath import randomized_svd
from scipy.sparse import csr_matrix
from run_fresh import make_data,slices,scores,WORK,jsonw
from bhe.spectral_response import _biases
from bhe.factor_history import _group,_update
from threadpoolctl import threadpool_limits

def bmc(data,roles,trial):
    u,i,y=[v.numpy() for v in (data.train_users,data.train_items,data.train_ratings_raw)]
    nu,ni=data.num_users,data.num_items
    mu,bu,bi=_biases(u,i,y,nu,ni)
    Z=np.clip(mu+bu[:,None]+bi[None,:],1,5).astype('float32')
    W=Z.copy();U1=np.zeros(len(u),np.float32);U2=np.zeros_like(Z)
    cap=180;k,lam=trial
    best=float('inf');pred=None;history=[];be=0;wait=0
    idx={key:(a.numpy(),b.numpy()) for key,(a,b,_) in roles.items()}
    vy=roles['val'][2].numpy();start=time.perf_counter()
    for ep in range(1,cap+1):
        # rho1=rho2=1; X has nonzero entries only on Omega.
        x=(y+Z[u,i]-U1)*.5
        # E=Z outside Omega, zero on Omega; eliminate E explicitly.
        A=.5*(Z+W-U2)
        A[u,i]+=.5*(x+U1-Z[u,i])
        Q,S,V=randomized_svd(A,k,n_iter=2,random_state=11)
        Z=(Q*np.maximum(S-lam/2,0))@V
        W=np.clip(Z+U2,1.,5.)
        U1+=x-Z[u,i];U2+=Z-W
        if ep%5==0 or ep==cap:
            val=np.sqrt(np.mean((W[idx['val']]-vy)**2,dtype=np.float64))
            history.append({'epoch':ep,'RMSE':float(val),'primal_observed_rmse':float(np.sqrt(np.mean((x-Z[u,i])**2))),
                           'primal_box_rmse':float(np.sqrt(np.mean((Z-W)**2)))})
            if val<best-1e-6:
                best=val;be=ep;pred={key:torch.tensor(W[z].copy()) for key,z in idx.items()};wait=0
            else:wait+=1
            if wait>=10:break
    return pred,{'rank':k,'lambda':lam,'rho1':1.,'rho2':1.,'epoch_cap':cap,'selected_epoch':be,'selection':best,
                 'fit_sec':time.perf_counter()-start,'history':history,'parameters':k*(nu+ni)}
def svd(data,roles,trial,implicit=True):
    k,lam=trial;torch.manual_seed(11)
    u,i,y=data.train_users,data.train_items,data.train_ratings_raw;nu,ni=data.num_users,data.num_items
    mu,bu,bi=_biases(u.numpy(),i.numpy(),y.numpy(),nu,ni)
    p=nn.Parameter(torch.randn(nu,k)*.05);q=nn.Parameter(torch.randn(ni,k)*.05)
    bu=nn.Parameter(torch.from_numpy(bu.copy()));bi=nn.Parameter(torch.from_numpy(bi.copy()))
    p0=nn.Parameter(torch.tensor(float(mu)));items=nn.Parameter(torch.randn(ni,k)*.025)
    n=torch.bincount(u,minlength=nu).float().clamp_min(1.)
    ni_count=torch.bincount(i,minlength=ni).float()
    # Sparse matrix times implicit item embeddings to form SVD++ user histories.
    A=torch.sparse_coo_tensor(torch.stack([u,i]),n[u].rsqrt(),(nu,ni)).coalesce().to_sparse_csr()
    pars=[p,q,bu,bi,p0]+([items] if implicit else [])
    opt=torch.optim.Adam(pars,lr=.015)
    def apply(uu,ii,code):return p0+bu[uu]+bi[ii]+(code[uu]*q[ii]).sum(1)
    def get_code():return p+torch.sparse.mm(A,items) if implicit else p
    best=float('inf');be=0;wait=0;pred=None;history=[];start=time.perf_counter();cap=180
    for ep in range(1,cap+1):
        opt.zero_grad();code=get_code()
        pp=apply(u,i,code)
        loss=(pp-y).square().mean()
        # per-observation factor and bias penalties; implicit item penalty
        # weighted by their observed count (rather than all potential pairs).
        reg=(n*(p.square().sum(1)+bu.square())).sum()+(ni_count*(q.square().sum(1)+bi.square())).sum()
        if implicit:reg+=(ni_count*items.square().sum(1)).sum()
        loss=loss+lam*reg/len(y)
        loss.backward();opt.step()
        if ep%5==0 or ep==cap:
            with torch.no_grad():
                code=get_code();pv=apply(*roles['val'][:2],code);s=scores(pv,roles['val'][2])[0]
                history.append({'epoch':ep,'RMSE':s})
                if s<best-1e-7:
                    be=ep;best=s;pred={key:apply(a,b,code).detach().clone() for key,(a,b,c) in roles.items()};wait=0
                else:wait+=1
                if wait>=10:break
    return pred,{'rank':k,'lambda':lam,'optimizer':'Adam','lr':.015,'epoch_cap':cap,'selected_epoch':be,
                 'selection':best,'fit_sec':time.perf_counter()-start,'history':history,'parameters':sum(z.numel() for z in pars)}
def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);d,y,src=make_data(a.dataset,a.split,'primary');rs=slices(d)
    out=WORK/'runs'/a.dataset/str(a.split)/'primary';out.mkdir(parents=True,exist_ok=True)
    for name in a.methods.split(','):
        f=out/(name+'.pt')
        if f.exists():continue
        grid=[(10,10.),(10,100.),(30,10.),(30,100.),(30,1.),(10,1.)] if name=='bmc' else [(20,.02),(20,.08),(40,.02),(40,.08)]
        all_trials=[];best=float('inf');records=None;t=time.perf_counter()
        for trial in grid:
            pp,rr=bmc(d,rs,trial) if name=='bmc' else svd(d,rs,trial,implicit=name=='svdpp')
            print(a.dataset,a.split,name,trial,rr['selection'],rr['selected_epoch'],flush=True)
            all_trials.append(rr)
            if rr['selection']<best:best=rr['selection'];records=(pp,rr.copy())
        pred,report=records;report['search_sec']=time.perf_counter()-t;report['trials']=all_trials
        torch.save({'pred':pred,'report':report},f);print('FROZEN',name,report['selection'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('split',type=int);p.add_argument('--methods',default='bmc,svdpp,biasmf');p.add_argument('--threads',type=int,default=1)
    run(p.parse_args())
