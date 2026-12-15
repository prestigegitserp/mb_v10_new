"""Predeclared lean bilateral model and validation-supported bounded response.

A fixed TRAIN/selection point estimate; risk and stacking are alternative
response treatments using exactly the Fit/Hold allocation, not native Base.
The outer test labels are isolated from all fitting functions.
"""
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import argparse,copy,gc,hashlib,json,math,os,time
import numpy as np,pandas as pd,torch
from torch import nn
from run_fresh import ROOT,WORK,cfg_for,make_data,slices,bank_cache,train_ridge,anchor_design,shared_views,scores,baseline_train,neural_train,auxiliary_predictions,jsonw
from bhe.aggregation import pair_dot
from bhe.history import make_history
from bhe.protocol import digest_tensors
from prob_compare import paired

PLAN=json.load(open(ROOT/'config/round2_plan.json'))
S=PLAN['lean'];ETA=float(S['fixed_gain'])
EPS=4e-5
R2=WORK/'round2_runs'
MKEY={'full':'BHE-CF complete','anchor':'Ridge anchor','mlp':'Bank MLP','boost':'Bank boosting','als':'Residual ALS','autorec':'AutoRec','aemc':'AEMC-NE','lean':'BHE-CF lean','lean29':'BHE-CF lean (seed 29)'}
MKEY.update(sparsefc_local="SparseFC (local, compact)", glocalk_local="GLocal-K (local, compact)")

def save(obj,path):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp);os.replace(tmp,path)

def hashfile(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

# Fixed sparse context matrices are built once per complementary TRAIN fold.
# Backpropagation requires only the transposed sparse multiplication.
class StaticMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx,M,MT,W):
        ctx.save_for_backward(MT);return torch.sparse.mm(M,W)
    @staticmethod
    def backward(ctx,G):
        MT,=ctx.saved_tensors;return None,None,torch.sparse.mm(MT,G)

def sparse_pair(u,i,values,nu,ni):
    m=torch.sparse_coo_tensor(torch.stack((u,i)),values,(nu,ni)).coalesce()
    return m.to_sparse_csr(),m.transpose(0,1).coalesce().to_sparse_csr()

def context(d,mask=None):
    u,i,y=(d.train_users,d.train_items,d.train_ratings_raw)
    if mask is not None:u,i,y=u[mask],i[mask],y[mask]
    v,vt=sparse_pair(u,i,(y-3.)/4.,d.num_users,d.num_items)
    m,mt=sparse_pair(u,i,torch.ones_like(y),d.num_users,d.num_items)
    cu=torch.bincount(u,minlength=d.num_users).float()
    ci=torch.bincount(i,minlength=d.num_items).float()
    return (v,vt,m,mt,cu,ci)

class LeanDecoder(nn.Module):
    def __init__(self,d,width):
        super().__init__();self.width=width
        def emb(n):
            e=nn.Embedding(n,width);nn.init.normal_(e.weight,std=.03);return e
        self.U_value,self.U_mask,self.U_decoder=emb(d.num_users),emb(d.num_users),emb(d.num_users)
        self.I_value,self.I_mask,self.I_decoder=emb(d.num_items),emb(d.num_items),emb(d.num_items)
        mean=((float(d.train_ratings_raw.mean())-1)/4)
        self.center=nn.Parameter(torch.tensor(math.log(mean/(1-mean))))
        self.user_bias=nn.Embedding(d.num_users,1);self.item_bias=nn.Embedding(d.num_items,1)
        nn.init.zeros_(self.user_bias.weight);nn.init.zeros_(self.item_bias.weight)
    def encode(self,c):
        v,vt,m,mt,cu,ci=c
        hu=torch.sigmoid(StaticMM.apply(v,vt,self.I_value.weight)+StaticMM.apply(m,mt,self.I_mask.weight))
        hi=torch.sigmoid(StaticMM.apply(vt,v,self.U_value.weight)+StaticMM.apply(mt,m,self.U_mask.weight))
        return hu,hi,cu,ci
    def proposal(self,state,u,i):
        hu,hi,cu,ci=state;tau=float(S['support_tau'])
        b=1+4*torch.sigmoid(self.center+cu[u]/(cu[u]+tau)*self.user_bias(u).squeeze(-1)+ci[i]/(ci[i]+tau)*self.item_bias(i).squeeze(-1))
        p=b+2*(pair_dot(hu,self.I_decoder.weight,u,i)+pair_dot(hi,self.U_decoder.weight,i,u))
        return p.clamp(1+EPS,5-EPS)
    def penalty(self,n):
        enc=sum(p.square().sum() for name,p in self.named_parameters() if any(z in name for z in ('value','mask','decoder')))
        bias=self.user_bias.weight.square().sum()+self.item_bias.weight.square().sum()
        return (.5*S['l2']*enc+S['bias_l2']*bias)/(16*n)

def bounded(A,Q,eta=ETA):
    return A+eta*torch.tanh(Q-A)

def lean_train(b,d,roles,ridge,path,seed,fixed_epoch=None, *, epoch_cap=None, innovation='tanh'):
    if innovation not in ('tanh','linear') or (epoch_cap is not None and (epoch_cap<1 or fixed_epoch is not None)):
        raise ValueError('Invalid Lean experiment')
    cap=int(fixed_epoch or epoch_cap or S['epoch_cap'])
    variant={'innovation':innovation,'cap':cap}
    def update(a,q):
        return bounded(a,q) if innovation=='tanh' else a+ETA*(q-a)
    if path.exists():
        pk=torch.load(path,map_location='cpu',weights_only=True)
        report=pk['report']
        assert report['seed']==seed and report['fixed_epoch']==fixed_epoch and report['bank_hash']==b['train_hash']
        if report.get('variant',{'innovation':'tanh','cap':report['epoch_cap']})!=variant:
            raise ValueError(f'Mismatched cached Lean experiment: {path}')
        return pk
    t=time.perf_counter();torch.manual_seed(seed)
    train_A=anchor_design(ridge,b['oof'])[0]; AA={k:anchor_design(ridge,v)[0] for k,v in b['role_views'].items()}
    masks=[b['membership']==j for j in range(5)]
    contexts=[context(d,~m) for m in masks];C=context(d);n=len(d.train_users)
    model=LeanDecoder(d,int(S['width'])); opt=torch.optim.AdamW(model.parameters(),lr=S['lr'],weight_decay=0.)
    history=[];start=1;step=0;be=0;wait=0;best=float('inf');best_state=None
    rec=path.with_name(path.stem+'_resume.pt')
    if rec.exists():
        z=torch.load(rec,map_location='cpu',weights_only=True)
        assert z['seed']==seed and z['cap']==cap and z['train_hash']==b['train_hash']
        if z.get('variant',{'innovation':'tanh','cap':cap})!=variant:
            raise ValueError(f'Mismatched recovery state: {rec}')
        model.load_state_dict(z['state']);opt.load_state_dict(z['optimizer']);history=z['history'];start=z['epoch']+1;step=z['step'];be=z['be'];wait=z['wait'];best=z['best'];best_state=z['best_state']
        print('LEAN RESUME',rec, start,flush=True)
    if wait>=S['patience_checks'] and fixed_epoch is None:start=cap+1
    def get(k,state):
        u,i,_=roles[k];q=model.proposal(state,u,i);return update(AA[k],q),q
    for ep in range(start,cap+1):
        model.train()
        for j in range(S['steps_per_epoch']):
            f=step%5;mask=masks[f];state=model.encode(contexts[f]);u,i,y=(d.train_users[mask],d.train_items[mask],d.train_ratings_raw[mask])
            q=model.proposal(state,u,i);p=update(train_A[mask],q)
            loss=((1-S['proposal_weight'])*(p-y).square().mean()+S['proposal_weight']*(q-y).square().mean())/16+model.penalty(n)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();step+=1
        if ep==1 or ep%S['eval_every']==0 or ep==cap:
            model.eval()
            with torch.no_grad():p,q=get('val',model.encode(C));rm,ma=scores(p,roles['val'][2])
            history.append({'epoch':ep,'selection_RMSE':rm,'selection_MAE':ma,'proposal_RMSE':scores(q,roles['val'][2])[0]})
            if rm<best-1e-8 or (fixed_epoch is not None and ep==cap):
                best,be,wait=rm,ep,0;best_state=copy.deepcopy(model.state_dict())
            else:wait+=1
            stop=(fixed_epoch is None and wait>=S['patience_checks']) or ep==cap
            save(dict(seed=seed,cap=cap,train_hash=b['train_hash'],state=model.state_dict(),optimizer=opt.state_dict(),
                      history=history,epoch=ep,step=step,be=be,wait=wait,best=best,best_state=best_state,variant=variant),rec)
            print('LEAN VAL',path.parent.parent.name,path.stem,ep,round(rm,6),round(time.perf_counter()-t,1),flush=True)
            if stop:break
    assert best_state is not None
    model.load_state_dict(best_state);model.eval()
    with torch.no_grad():
        state=model.encode(C);pred={};proposal={}
        for k in roles:pred[k],proposal[k]=get(k,state)
    report={'fit_sec':time.perf_counter()-t,'parameters':sum(p.numel() for p in model.parameters()),
            'selected_epoch':be,'epoch_cap':cap,'selection':best,'seed':seed,'fixed_epoch':fixed_epoch,'history':history,'config':S,
            'bank_hash':b['train_hash'],'train_steps':step,'variant':variant,
            'last_epoch':history[-1]['epoch'],'best_at_cap':be==cap}
    pk={'pred':pred,'proposal':proposal,'anchor':AA,'report':report,'model':model.state_dict()}
    save(pk,path);rec.unlink(missing_ok=True)
    return pk

def risk_and_stack(pack,b,d,roles,ridge):
    """Only Fit/Hold labels appear here. All parameters are frozen before TEST scores."""
    started=time.perf_counter()
    A={k:v.double().numpy() for k,v in pack['anchor'].items()}
    Q={k:v.double().numpy() for k,v in pack['proposal'].items()}
    D={k:np.tanh(Q[k]-A[k]) for k in A}
    hist=make_history(d)
    groups={};Xs={}
    for k,(u,i,_) in roles.items():
        support=np.minimum(hist.user_counts[u].numpy(),hist.item_counts[i].numpy())
        groups[k]=((support>=20).astype(int)*4+((A[k]<2.5)|(A[k]>=4)).astype(int)*2+(np.abs(Q[k]-A[k])>=.35).astype(int))
        _,design=anchor_design(ridge,b['role_views'][k])
        Xs[k]=np.column_stack([design.double().numpy(),A[k],Q[k]])
    y=roles['fit'][2].double().numpy();yh=roles['hold'][2].double().numpy()
    r=y-A['fit'];df=D['fit'];den=float(df@df)
    global_gain=float(np.clip((r@df)/(den+1e-12),0,1))
    pseudo=40*max(float(np.mean(df**2)),1e-8)
    gains=np.full(8,global_gain);counts=np.bincount(groups['fit'],minlength=8)
    for j in range(8):
        ix=groups['fit']==j
        if ix.sum()>=20:
            gains[j]=np.clip(((r[ix]*df[ix]).sum()+pseudo*global_gain)/((df[ix]**2).sum()+pseudo),0,1)
    z={'zero':0.,'fixed':ETA,'global':global_gain,'grouped':gains}
    tau=float(np.quantile(abs(r),.95))
    def risk(p,t):return float(np.mean((p-t)**2)),float(np.maximum(np.abs(p-t)-tau,0).mean())
    anchor_risk,anchor_tail=risk(A['hold'],yh)
    record={};gate_results={}
    for name,zz in z.items():
        gate_results[name]={k:A[k]+(zz[groups[k]] if isinstance(zz,np.ndarray) else zz)*D[k] for k in A}
        rm,tail=risk(gate_results[name]['hold'],yh)
        record[name]={'hold_MSE':rm,'hold_tail_excess':tail,'admissible':bool(rm<=anchor_risk+1e-12 and tail<=anchor_tail+1e-12)}
    # Zero wins numerical ties to avoid an unsupported innovation.
    win=min([k for k,v in record.items() if v['admissible']],key=lambda k:(round(record[k]['hold_MSE'],10),list(z).index(k)))
    pred={'risk':gate_results[win],'risk_global':gate_results['global'],'risk_grouped':gate_results['grouped']}
    gate_sec=time.perf_counter()-started
    # Identical raw proposal and bank features, fit on the same calibration rows.
    t=time.perf_counter()
    M=Xs['fit'].mean(0);sd=Xs['fit'].std(0).clip(.03,None)
    feats={k:np.column_stack([np.ones(len(A[k])),(Xs[k]-M)/sd]) for k in A}
    X=feats['fit'];pen=np.diag([0]+[1]*(X.shape[1]-1))
    linear=[]
    for lam in [.002,.02,.2]:
        w=np.linalg.solve(X.T@X+len(y)*lam*pen,X.T@r)
        p={k:np.clip(A[k]+feats[k]@w,1+EPS,5-EPS) for k in A}
        linear.append((risk(p['hold'],yh)[0],lam,p,w))
    _,lam,lp,lw=min(linear,key=lambda x:x[0])
    linear_accepted=risk(lp['hold'],yh)[0]<=anchor_risk;lp=lp if linear_accepted else A.copy()
    linear_meta={'chosen_penalty':lam,'parameters':int(len(lw)),'accepted':linear_accepted,'trials':[{'lambda':v[1],'hold_MSE':v[0]} for v in linear],'fit_sec':time.perf_counter()-t}
    t=time.perf_counter();torch.manual_seed(1181)
    tx={k:torch.from_numpy(feats[k][:,1:]).float() for k in A}
    ta={k:torch.from_numpy(A[k]).float() for k in A}
    net=nn.Sequential(nn.Linear(tx['fit'].shape[1],16),nn.GELU(),nn.Linear(16,1));nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02);target=torch.from_numpy(y).float();best=float('inf');state=None;be=0;wait=0
    def apply(k,ind=None):
        x=tx[k] if ind is None else tx[k][ind];a=ta[k] if ind is None else ta[k][ind]
        return (a+net(x).squeeze(-1)).clamp(1+EPS,5-EPS)
    for ep in range(1,81):
        for ix in torch.randperm(len(target)).split(512):
            opt.zero_grad(set_to_none=True);loss=(apply('fit',ix)-target[ix]).square().mean();loss.backward();opt.step()
        with torch.no_grad():metric=risk(apply('hold').numpy(),yh)[0]
        if metric<best-1e-8:best=metric;state=copy.deepcopy(net.state_dict());wait=0;be=ep
        else:wait+=1
        if wait>=12:break
    net.load_state_dict(state)
    with torch.no_grad():mp={k:apply(k).double().numpy() for k in A}
    accepted=best<=anchor_risk;pred.update(stack_linear=lp,stack_mlp=mp if accepted else A.copy())
    detail=dict(selected=win,response_sec=gate_sec,global_gain=global_gain,group_gains=gains.tolist(),fit_counts=counts.tolist(),
                tail_threshold=tau,anchor_hold_MSE=anchor_risk,anchor_hold_tail=anchor_tail,candidates=record,
                stack_linear=linear_meta,stack_mlp={'selected_epoch':be,'hold_MSE':best,'accepted':accepted,
                'parameters':sum(p.numel() for p in net.parameters()),'fit_sec':time.perf_counter()-t},
                input_dimension=int(X.shape[1]-1), fit_labels=len(y),hold_labels=len(yh))
    return {name:{k:torch.from_numpy(v).float() for k,v in pr.items()} for name,pr in pred.items()},detail,groups

def frozen_path(ds,split,phase):
    return WORK/'runs'/ds/str(split)/phase
def run(ds,split,phase,threads,controls,seedcheck=False):
    out=R2/ds/str(split)/phase;out.mkdir(parents=True,exist_ok=True)
    original=frozen_path(ds,split,phase);existing=(original/'full.pt').is_file()
    d,ytest,src=make_data(ds,split,phase);roles=slices(d);cfg=cfg_for(ds)
    cache=WORK/'cache'/ds/f'{split}_{phase}.pt'
    b=bank_cache(d,cfg,roles,cache);ridge=train_ridge(b,d,cfg)
    tag={'dataset':ds,'split':split,'phase':phase,'train':len(d.train_users),'select':len(d.val_users),
        'fit':len(roles['fit'][0]),'hold':len(roles['hold'][0]),'test':len(ytest),'roles':d.study_protocol,
        'source':src,'test_digest':digest_tensors(d.test_users,d.test_items,ytest)}
    jsonw(out/'cohort.json',tag)
    fixed=None
    if phase=='refit':
        fixed=torch.load(R2/ds/str(split)/'primary'/'lean.pt',weights_only=True,map_location='cpu')['report']['selected_epoch']
    pk=lean_train(b,d,roles,ridge,out/'lean.pt',11,fixed)
    if seedcheck:lean_train(b,d,roles,ridge,out/'lean29.pt',29,None)
    all_p={};reports={};components={}
    for k in controls:
        f=original/(k+'.pt') if (original/(k+'.pt')).is_file() else out/(k+'.pt')
        reuse_work = os.environ.get("BHE_REUSE_RECON_WORK")
        if (reuse_work and k in {"autorec", "aemc"} and not f.exists()
                and d.study_protocol.get("cohort_design") == "time-free"):
            reuse = Path(reuse_work)
            relative = Path(ds) / str(split) / phase
            previous = reuse / "round2_runs" / relative
            if (previous / "LOCK.json").is_file() and (previous / "cohort.json").is_file():
                lock = json.loads((previous / "LOCK.json").read_text())
                cohort = json.loads((previous / "cohort.json").read_text())
                before = cohort["roles"]["data_signature"]
                after = d.study_protocol["data_signature"]
                same_pairs = cohort["source"] == tag["source"] and tag["test_digest"] == cohort["test_digest"]
                same_pairs &= all(before[key] == value for key, value in after.items() if key != "train_sha256")
                if same_pairs:
                    for folder in (reuse / "runs" / relative, previous):
                        candidate = folder / (k + ".pt")
                        if candidate.is_file() and hashfile(candidate) == lock["frozen_base"].get(k):
                            reused = torch.load(candidate, map_location="cpu", weights_only=True)
                            reused["report"] = dict(reused["report"], paired_timestamp_insensitive_fit=True)
                            save(reused, f)
                            break
        if not f.exists():
            print('ROUND2 FIT',ds,split,k,flush=True)
            if k in ('autorec','aemc'):
                os.environ['BHE_BASELINE_RECOVERY_DIR']=str(out/(k+'_recovery'))
                pred,report=baseline_train(ds,d,roles,k,11);special={}
                os.environ.pop('BHE_BASELINE_RECOVERY_DIR',None)
            elif k=='full':
                if ds.startswith('ml-') and split==9201:os.environ['BHE_SAVE_POINT_STATE']='1'
                os.environ['BHE_POINT_RECOVERY_DIR']=str(out/'point_recovery'/k)
                try:pred,report,special=neural_train(b,d,cfg,roles,k,11)
                finally:
                    os.environ.pop('BHE_SAVE_POINT_STATE',None)
                    os.environ.pop('BHE_POINT_RECOVERY_DIR',None)
            elif k in ('anchor','mlp','boost','als'):pred,report=auxiliary_predictions(b,d,cfg,ridge,roles,k);special={}
            elif k in ("sparsefc_local", "glocalk_local"):
                from kernel_comparators import fit_kernel_comparator
                pred, report = fit_kernel_comparator(k, d, roles, ds)
                special = {}
            else:raise ValueError(k)
            save({'pred':pred,'report':report,**special},f)
        pack=torch.load(f,map_location='cpu',weights_only=False)
        all_p[k]=pack['pred'];reports[k]=pack['report']
        if k == "full":
            components = pack.get("complete_components", {})
        del pack
    for k in ['lean','lean29']:
        if (out/(k+'.pt')).exists():
            z=torch.load(out/(k+'.pt'),map_location='cpu',weights_only=True);all_p[k]=z['pred'];reports[k]=z['report']
    # Alternative bounded risk response and equal-input stack. All use only fit/hold.
    risk_preds,detail,groups=risk_and_stack(pk,b,d,roles,ridge)
    jsonw(out/'risk.json',detail)
    raw={'base':all_p,'clip':{k:{r:v.clamp(1.,5.) for r,v in p.items()} for k,p in all_p.items()}}
    for mode in ('shared','bank_shared'):
        raw[mode],recs=shared_views(d,b,roles,all_p,ridge,mode,all_roles=True)
        jsonw(out/(mode+'.json'),recs)
    raw['policy']={k:v for k,v in risk_preds.items()}
    # Store each role, with TEST labels kept separate up to this point.
    flat={mode+'__'+k+'__'+r:v.detach().cpu().numpy().astype('float32') for mode,models in raw.items() for k,p in models.items() for r,v in p.items()}
    for key, tensor in components.items():
        flat["complete_" + key] = tensor.numpy()
    for k in ['fit','hold','val']:flat[k+'_y']=roles[k][2].numpy()
    h=make_history(d)
    if d.study_protocol.get("cohort_design") == "temporal":
        flat["test_warm_pair"] = ((h.user_counts[d.test_users] > 0) & (h.item_counts[d.test_items] > 0)).numpy()
    for k,(u,i,yy) in roles.items():
        flat[k+'_features']=torch.cat([h.user_features[u],h.item_features[i]],1).numpy()
        flat[k+'_users']=u.numpy();flat[k+'_items']=i.numpy()
        flat[k+'_gate_group']=groups[k]
        flat[k+'_proposal']=pk['proposal'][k].numpy()
    # The score file records raw test predictions and native labels separately.
    response_tmp=out/'responses.tmp.npz'
    np.savez_compressed(response_tmp,**flat,test_y=ytest.numpy())
    response_tmp.replace(out/'responses.npz')
    rows=[];pair_rows=[];group_rows=[]
    truth=ytest.double().numpy();users=d.test_users.numpy()
    source_scale=9/4 if ds=='bookcrossing_case' else 1.
    def score(p):
        err=p.astype(float)-truth;ae=abs(err);return dict(RMSE=np.sqrt(np.mean(err**2)),MAE=ae.mean(),P95AE=np.quantile(ae,.95),**{'ES95':np.sort(ae)[-max(1,math.ceil(.05*len(ae))):].mean()},
            native_RMSE=source_scale*np.sqrt(np.mean(err**2)),native_MAE=source_scale*ae.mean())
    for mode,models in raw.items():
        for k,p0 in models.items():
            p=p0['test'].numpy();row={'dataset':ds,'split':split,'phase':phase,'mode':mode,'code':k,'test_pairs':len(truth),**score(p)}
            if k in reports:row.update(fit_sec=reports[k].get('fit_sec'),parameters=reports[k].get('parameters'),selected_epoch=reports[k].get('selected_epoch'))
            rows.append(row)
    for k in ['lean','full']:
        if k not in all_p:continue
        a=all_p['anchor']['test'].numpy()-truth;c=all_p[k]['test'].numpy()-truth
        for metric,loss1,loss0 in [('MSE',c*c,a*a),('MAE',abs(c),abs(a))]:
            v,lo,hi=paired(loss1,loss0,users);pair_rows.append({'dataset':ds,'split':split,'phase':phase,'mode':'base','code':k,'metric':metric,'difference':v,'lo':lo,'hi':hi})
    for k,p0 in {'lean':all_p['lean'],**risk_preds}.items():
        a=all_p['anchor']['test'].numpy()-truth;c=p0['test'].numpy()-truth
        for g in range(8):
            ix=groups['test']==g
            if ix.sum():group_rows.append({'dataset':ds,'split':split,'phase':phase,'code':k,'group':g,'n':int(ix.sum()),
                'MSE_difference':float(np.mean(c[ix]**2-a[ix]**2)),'MAE_difference':float(np.mean(abs(c[ix])-abs(a[ix]))),
                'test_support':int(g>=4),'predicted_extreme':int(g%4>=2),'proposal_disagreement':int(g%2)})
    pd.DataFrame(rows).to_csv(out/'round2_metrics.csv',index=False)
    pd.DataFrame(pair_rows).to_csv(out/'round2_pairs.csv',index=False)
    pd.DataFrame(group_rows).to_csv(out/'gate_strata.csv',index=False)
    jsonw(out/'LOCK.json',{'train_hash':b['train_hash'],'roles':tag['roles']['data_signature'],'plan_sha256':hashfile(ROOT/'config/round2_plan.json'),
        'frozen_base':{k:hashfile(original/(k+'.pt') if (original/(k+'.pt')).exists() else out/(k+'.pt')) for k in all_p},
        'responses_sha256':hashfile(out/'responses.npz'),'test_never_used_for_fit':True,'bank_sec':b['bank_sec'],
        'bank_bytes':b['bank_buffer_bytes'],'reports':{k:{nm:v for nm,v in r.items() if nm not in ['history','config']} for k,r in reports.items()}})
    print('ROUND2 COMPLETE',ds,split,phase,win if (win:=detail['selected']) else '',len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('split',type=int);p.add_argument('--phase',default='primary');p.add_argument('--threads',type=int,default=2)
    p.add_argument('--controls',default='anchor,full,mlp,boost,als');p.add_argument('--seedcheck',action='store_true');p.add_argument('--rerun',action='store_true')
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    out=R2/a.dataset/str(a.split)/a.phase;out.mkdir(parents=True,exist_ok=True)
    from filelock import FileLock
    with FileLock(str(out/'.round2.lock')):
        if (out/'LOCK.json').exists() and not a.rerun:
            f=json.load(open(out/'LOCK.json'))
            if ((out/'responses.npz').is_file() and (out/'round2_metrics.csv').is_file() and
                f['responses_sha256']==hashfile(out/'responses.npz') and
                set(a.controls.split(','))<=set(f['frozen_base']) and (not a.seedcheck or 'lean29' in f['frozen_base'])):print('ROUND2 CACHE HIT',out);raise SystemExit(0)
        run(a.dataset,a.split,a.phase,a.threads,a.controls.split(','),a.seedcheck)
