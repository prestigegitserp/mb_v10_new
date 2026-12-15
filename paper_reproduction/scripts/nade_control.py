"""Local factored I-CF-NADE-S hybrid comparator (Zheng et al., ICML 2016).
Cumulative rating weights, factorization, and random-prefix weighted objective
follow Eqs. (9)--(12), (17)--(21). A normalized regular softmax is the reported
predictive law. A smaller CPU budget and hybrid weight are explicit local choices.
"""
from pathlib import Path
import argparse,copy,json,time,hashlib,os
import numpy as np,pandas as pd,torch
from torch import nn
from run_fresh import make_data,slices,scores,ROOT,WORK
from lean_round2 import R2,save
from review_metrics import interval_coverage


def export_probabilities(folder, prefix, probabilities):
    target = folder / (prefix + "_probabilities.npz")
    temporary = folder / (prefix + "_probabilities.tmp.npz")
    np.savez_compressed(temporary, **{r: p.cpu().numpy() for r, p in probabilities.items()})
    temporary.replace(target)


def restore_probability_exports(cohort):
    """Recover compact NADE arrays from old checkpoints without fitting."""
    for prefix in ("nade", "nade_wide"):
        checkpoint = cohort / (prefix + ".pt")
        target = cohort / (prefix + "_probabilities.npz")
        if checkpoint.is_file() and not target.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            export_probabilities(cohort, prefix, saved["probabilities"])

class FactoredNade(nn.Module):
    def __init__(self,d,L,rank=24,hid=128):
        super().__init__();self.L=L;self.rank=rank;self.nu=d.num_users;self.ni=d.num_items
        self.increments=nn.Parameter(torch.randn(d.num_users,L,rank)*.025)
        self.out=nn.Parameter(torch.randn(d.num_users,L,rank)*.025)
        self.B=nn.Linear(rank,hid);self.Q=nn.Linear(hid,rank,bias=False)
        self.bias=nn.Parameter(torch.zeros(d.num_users,L))
        y=torch.round((d.train_ratings_raw-1)*(L-1)/4).long()
        prior=torch.bincount(y,minlength=L).float()+1
        lp=prior.log();lp=lp-lp[-1]
        with torch.no_grad():self.bias.copy_(torch.cat([lp[:1],lp[1:]-lp[:-1]])[None].expand_as(self.bias))
        self.register_buffer('levels',torch.linspace(1.,5.,L))
    def encode(self,u,i,y,n):
        weight=self.increments.cumsum(1);a=weight[u,y]
        pooled=torch.zeros((n,self.rank),dtype=a.dtype).index_add(0,i,a)
        return self.Q(torch.tanh(self.B(pooled)))
    def logits(self,h,u,i):
        w=self.out.cumsum(1)[u];b=self.bias.cumsum(1)[u]
        return (w*h[i,None,:]).sum(-1)+b
    def probabilities(self,d,u,i,code=None,ordinal=False):
        if code is None:
            y=torch.round((d.train_ratings_raw-1)*(self.L-1)/4).long()
            code=self.encode(d.train_users,d.train_items,y,d.num_items)
        out=[]
        for uu,ii in zip(u.split(8192),i.split(8192)):
            logits=self.logits(code,uu,ii)
            if ordinal:
                lower=(torch.logcumsumexp(logits,dim=1)-logits).cumsum(1)
                upper=(torch.logcumsumexp(logits.flip(1),dim=1).flip(1)-logits).flip(1).cumsum(1).flip(1)
                logits=-(lower+upper)
            out.append(torch.softmax(logits,-1))
        return torch.cat(out)
def ordinal_loss(logits,y):
    # Ranking log-likelihood, not itself normalized over rating labels.
    k=torch.arange(logits.shape[1])[None]
    down=torch.logcumsumexp(logits,dim=1)-logits
    up=torch.logcumsumexp(logits.flip(1),dim=1).flip(1)-logits
    return (down*(k<=y[:,None])+up*(k>=y[:,None])).sum(1)

def train(ds,split,threads,wide=False):
    out=R2/ds/str(split)/'primary';out.mkdir(parents=True,exist_ok=True)
    prefix='nade_wide' if wide else 'nade'
    f=out/(prefix+'.pt')
    if f.exists() and (out/(prefix+'_metrics.csv')).exists():
        restore_probability_exports(out)
        return
    start=time.perf_counter();d,ytest,_=make_data(ds,split,'primary');roles=slices(d)
    L=10 if ds=='bookcrossing_case' else 5
    torch.manual_seed(11);rng=np.random.default_rng(11911)
    rank,hid,weight,lr=(50,500,1.,.001) if wide else (24,128,.5,.002)
    model=FactoredNade(d,L,rank,hid);opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.015)
    yy=torch.round((d.train_ratings_raw-1)*(L-1)/4).long()
    items=d.train_items.numpy();order=np.argsort(items,kind='stable');br=np.searchsorted(items[order],np.arange(d.num_items+1))
    groups=[order[br[i]:br[i+1]] for i in range(d.num_items) if br[i+1]>br[i]]
    cap=80 if ds!='ml-1m' else 65;best=float('inf');state=None;wait=0;be=0;hist=[];start_ep=1
    resume=out/(prefix+'_resume.pt')
    if resume.exists():
        r=torch.load(resume,map_location='cpu',weights_only=False)
        model.load_state_dict(r['state']);opt.load_state_dict(r['optimizer']);rng.bit_generator.state=r['rng'];best=r['best'];state=r['best_state'];wait=r['wait'];be=r['be'];hist=r['history'];start_ep=r['epoch']+1
    target=roles['val'][2];vy=torch.round((target-1)*(L-1)/4).long()
    for ep in range(start_ep,cap+1):
        model.train()
        for ids in np.array_split(rng.permutation(len(groups)),max(1,(len(groups)+127)//128)):
            ix=[];cx=[];ci=[];qi=[];ww=[]
            for j,g in enumerate(ids):
                arr=rng.permutation(groups[g]);D=len(arr);cut=rng.integers(D);q=arr[cut:];c=arr[:cut]
                ix.append(q);cx.append(c);ci.append(np.full(len(c),j,np.int64));qi.append(np.full(len(q),j,np.int64))
                ww.append(np.full(len(q),D/len(q),np.float32))
            q=torch.from_numpy(np.concatenate(ix));c=torch.from_numpy(np.concatenate(cx))
            local_q=torch.from_numpy(np.concatenate(qi));local_c=torch.from_numpy(np.concatenate(ci))
            w=torch.from_numpy(np.concatenate(ww))
            h=model.encode(d.train_users[c],local_c,yy[c],len(ids))
            logits=model.logits(h,d.train_users[q],local_q)
            reg=nn.functional.cross_entropy(logits,yy[q],reduction='none')
            ordloss=ordinal_loss(logits,yy[q]);loss=(w*((1-weight)*reg+weight*ordloss)).sum()/w.sum()
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
        if ep==1 or ep%5==0 or ep==cap:
            model.eval()
            with torch.no_grad():
                pv=model.probabilities(d,*roles['val'][:2],ordinal=wide);vl=float(-pv[torch.arange(len(vy)),vy].clamp_min(1e-20).log().mean());rm=scores(pv@model.levels,target)[0]
            hist.append({'epoch':ep,'selection_NLL':vl,'selection_RMSE':rm})
            if vl<best-1e-7:best=vl;be=ep;state=copy.deepcopy(model.state_dict());wait=0
            else:wait+=1
            save(dict(epoch=ep,state=model.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,best=best,best_state=state,wait=wait,be=be,history=hist),resume)
            print('NADE VAL',ds,split,ep,round(vl,5),round(rm,5),round(time.perf_counter()-start,1),flush=True)
            if wait>=8:break
    assert state is not None
    model.load_state_dict(state);model.eval()
    with torch.no_grad():
        code=model.encode(d.train_users,d.train_items,yy,d.num_items)
        probs={k:model.probabilities(d,u,i,code,ordinal=wide) for k,(u,i,y) in roles.items()}
    preds={k:p@model.levels for k,p in probs.items()}
    report={'fit_sec':time.perf_counter()-start,'parameters':sum(p.numel() for p in model.parameters()),'selection':scores(preds['val'],target)[0],
            'selection_NLL':best,'selected_epoch':be,'epoch_cap':cap,'history':hist,'config':{'rank':rank,'hidden':hid,'hybrid_ordinal_weight':weight,'lr':lr,'predictive_law':'normalized ordinal ranking likelihood' if wide else 'regular softmax','decoupled_weight_decay':.015,'batch_profiles':128,'orientation':'item','selection':'NLL'}}
    save({'pred':preds,'probabilities':probs,'report':report,'model':state},f);resume.unlink(missing_ok=True)
    export_probabilities(out, prefix, probs)
    # All predictions have been frozen. Scoring below reads only the outer test labels.
    p=probs['test'].numpy().astype(float);levels=model.levels.double().numpy();p/=p.sum(1,keepdims=True)
    y=ytest.double().numpy();ind=np.rint((y-1)*(L-1)/4).astype(int);med=levels[(p.cumsum(1)>=.5).argmax(1)]
    mu=p@levels;cdf=p.cumsum(1)[:,:-1];obs=ind[:,None]<=np.arange(L-1)
    nll=-np.log(p[np.arange(len(y)),ind].clip(1e-30,None)).mean();rps=np.mean(np.sum((cdf-obs)**2,1))
    ece=0.
    for j in range(L-1):
        bins=(cdf[:,j]*10).astype(int).clip(0,9)
        for k in range(10):
            a=bins==k
            if a.any():ece+=a.sum()*abs(cdf[a,j].mean()-obs[a,j].mean())
    scale=9/4 if L==10 else 1.
    result=dict(dataset=ds,split=split,phase='primary',code='nade_wide' if wide else 'nade_local',NLL=nll,RPS=rps,normalized_RPS=rps/(L-1),ECE=ece/(len(y)*(L-1)),RMSE=np.sqrt(np.mean((mu-y)**2))*scale,
                MAE=np.abs(mu-y).mean()*scale,median_MAE=np.abs(med-y).mean()*scale,median_RMSE=np.sqrt(np.mean((med-y)**2))*scale,fit_sec=report['fit_sec'],parameters=report['parameters'],
                selected_epoch=be,epoch_cap=cap,test_pairs=len(y))
    result.update(interval_coverage(p, levels, y))
    pd.DataFrame([result]).to_csv(out/(prefix+'_metrics.csv'),index=False);print('NADE COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('dataset');a.add_argument('split',type=int);a.add_argument('--threads',type=int,default=1);a.add_argument('--wide',action='store_true');q=a.parse_args()
    torch.set_num_threads(q.threads);torch.set_num_interop_threads(1);train(q.dataset,q.split,q.threads,q.wide)
