"""Local OrdRec (Koren & Sill 2011, 2013) structural reimplementation.
SVD++ latent utility, personalized ordered cumulative-logit thresholds.
Independent TRAIN likelihood fit; selection NLL determines rank, penalty and cap.
"""
import sys,copy,time,json
import numpy as np,pandas as pd,torch
from torch import nn
from run_fresh import WORK,make_data,slices
from prob_compare import score_prob
def fit(d,roles,rank,lam):
    torch.manual_seed(11)
    u,i,y=d.train_users,d.train_items,d.train_ratings_raw.long()-1
    nu,ni=d.num_users,d.num_items;n=torch.bincount(u,minlength=nu).float().clamp_min(1);cnt=torch.bincount(i,minlength=ni).float()
    P=nn.Parameter(torch.randn(nu,rank)*.05);Q=nn.Parameter(torch.randn(ni,rank)*.05);X=nn.Parameter(torch.randn(ni,rank)*.025)
    bu=nn.Parameter(torch.zeros(nu));bi=nn.Parameter(torch.zeros(ni))
    global_cdf=(torch.bincount(y,minlength=5).cumsum(0)[:4].float()/len(y)).clamp(.001,.999)
    theta=torch.logit(global_cdf);init=torch.cat([theta[:1],theta.diff().log()])
    T=nn.Parameter(init[None].expand(nu,4).clone())
    mat=torch.sparse_coo_tensor(torch.stack([u,i]),n[u].rsqrt(),(nu,ni)).coalesce().to_sparse_csr()
    pars=[P,Q,X,bu,bi,T];opt=torch.optim.Adam(pars,lr=.015)
    def probs(uu,ii,code):
        utility=bu[uu]+bi[ii]+(code[uu]*Q[ii]).sum(-1)
        tt=T[uu];th=torch.cat([tt[:,:1],tt[:,:1]+tt[:,1:].clamp(-4.,4.).exp().cumsum(1)],1)
        cdf=(th-utility[:,None]).sigmoid()
        return torch.diff(torch.cat([torch.zeros_like(cdf[:,:1]),cdf,torch.ones_like(cdf[:,:1])],1),dim=1)
    best=np.inf;be=0;wait=0;pred=None;t=time.perf_counter();hist=[]
    for ep in range(1,181):
        opt.zero_grad();code=P+torch.sparse.mm(mat,X)
        prob=probs(u,i,code);loss=-prob[torch.arange(len(y)),y].clamp_min(1e-12).log().mean()
        reg=(n*(P.square().sum(1)+bu.square())).sum()+(cnt*(Q.square().sum(1)+X.square().sum(1)+bi.square())).sum()
        thr=(n*(T-init).square().sum(1)).sum()
        loss=loss+(lam*reg+.02*thr)/len(y);loss.backward();opt.step()
        if ep%5==0:
            with torch.no_grad():
                code=P+torch.sparse.mm(mat,X);a,b,c=roles['val'];q=probs(a,b,code);s=float(-q[torch.arange(len(c)),c.long()-1].clamp_min(1e-12).log().mean())
                hist.append({'epoch':ep,'val_NLL':s})
                if s<best-1e-7:
                    best=s;be=ep;wait=0;pred={k:probs(a,b,code).numpy().copy() for k,(a,b,c) in roles.items()}
                else:wait+=1
                if wait>=10:break
    return pred,{'rank':rank,'factor_l2':lam,'threshold_l2':.02,'max_epochs':180,'selected_epoch':be,'selection_NLL':best,'fit_sec':time.perf_counter()-t,
                 'parameters':sum(z.numel() for z in pars),'history':hist}
def main(seed,ds='ml-100k'):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d,y,src=make_data(ds,seed,'primary');rs=slices(d)
    path=WORK/'runs'/ds/str(seed)/'primary';out=[];best=float('inf');saved=None;t=time.perf_counter()
    for k,lam in [(20,.02),(20,.08),(40,.02),(40,.08)]:
        p,r=fit(d,rs,k,lam);out.append(r)
        if r['selection_NLL']<best:best=r['selection_NLL'];saved=(p,r.copy())
    p,r=saved
    # Only after selecting by validation NLL do we evaluate test probability.
    result=p['test'].astype(np.float64);raw=result@np.arange(1.,6.)
    rr,rel,cov, spread,nll,rps=score_prob(result,raw,y.numpy().astype(int),d.test_users.numpy(),
                         {'dataset':ds,'split':seed,'phase':'primary','base':'ordrec','head':'personal_thresholds'})
    rr.update({k:v for k,v in r.items() if k!='history'});rr['search_sec']=time.perf_counter()-t
    pd.DataFrame([rr]).to_csv(path/'ordrec_metrics.csv',index=False)
    pd.DataFrame(cov).to_csv(path/'ordrec_coverage.csv',index=False)
    pd.DataFrame(rel).to_csv(path/'ordrec_reliability.csv',index=False)
    (path/'ordrec_search.json').write_text(json.dumps(out,indent=2))
    np.savez_compressed(path/'ordrec_predictions.npz',prob=result.astype(np.float32),truth=y.numpy(),pair=(d.test_users*d.num_items+d.test_items).numpy())
    print(ds,seed,{k:rr[k] for k in ['RMSE','MAE','NLL','RPS','ECE','selected_epoch','rank','factor_l2','search_sec']},flush=True)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'ml-100k')
