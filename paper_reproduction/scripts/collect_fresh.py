"""Collect ALL frozen model predictions; do not select models by TEST.
Additional ridge controls have a fixed training penalty. Test interval and
range-only comparisons, common response and support/rating diagnostics.
"""
from pathlib import Path
import argparse,json,time,hashlib,math,gc
import numpy as np,pandas as pd,torch
from run_fresh import ROOT,WORK,ALIASES,make_data,slices,cfg_for,train_ridge,anchor_design,shared_views,scores,cut_views
from bhe.innovation import SpectralInnovation
from bhe.history import make_history
from prob_compare import paired
ALIASES.update({'stack':'Additive ridge stack','anchor_no_kernel':'Ridge without kernel','anchor_no_factor':'Ridge without factor',
                'anchor_sl':'Ridge: spectral/local','spectral':'Directional spectral mean','als':'Residual ALS'})
KEYS=['full','anchor','stack','mlp','boost','als','autorec','aemc','biasmf','svdpp','bmc','no_kernel','no_factor','fixed_radii','decoder','unaligned','nested','one_member','no_proposal','fixed_gate','clip','sigmoid','linear','seed29',
      'anchor_no_kernel','anchor_no_factor','anchor_sl','spectral']
def endpoint(b,d,cfg,variant):
    t=time.perf_counter()
    if variant=='spectral':
        pred={k:.5*(v[:,0]+v[:,1]) for k,v in b['role_views'].items()}
        return pred,{'fit_sec':0.,'parameters':0}
    elif variant=='stack':
        # Ordinary additive ridge on all forecast deviations; no interactions.
        def design(x):
            p=x[:,:2].mean(1)
            X=torch.cat([torch.ones_like(p)[:,None],(x[:,1]-x[:,0])[:,None],x[:,2:]],1)
            return p,X
        p,X=design(b['oof'].double()); z=d.train_ratings_raw.double()-p
        w=torch.linalg.solve(X.T@X+len(X)*cfg.innovation_anchor_ridge*torch.eye(X.shape[1]),X.T@z)
        pred={}
        for k,v in b['role_views'].items():
            p,X=design(v.double());pred[k]=(p+X@w).clamp(1.00004,4.99996).float()
        return pred,{'fit_sec':time.perf_counter()-t,'parameters':len(w)}
    else:
        flags={'anchor_no_kernel':(False,True),'anchor_no_factor':(True,False),'anchor_sl':(False,False)}
        kernel,factor=flags[variant]
        cols=list(range(4))+(list(range(4,6)) if kernel else [])+([6] if factor else [])+[7,8]
        r=SpectralInnovation(learned=False,kernel=kernel,factor=factor,anchor_ridge=cfg.innovation_anchor_ridge,support_interactions=True)
        r.fit_anchor(b['oof'][:,cols],d.train_ratings_raw,width=4.,midpoint=3.)
        pred={k:r.anchor_point(v[:,cols],4.,3.).clamp(1.00004,4.99996) for k,v in b['role_views'].items()}
        return pred,{'fit_sec':time.perf_counter()-t,'parameters':r.anchor_weights.numel()}
def diff_rmse(a,b,u):
    _,iv=np.unique(u,return_inverse=True);count=np.bincount(iv);A=np.bincount(iv,weights=a*a);B=np.bincount(iv,weights=b*b)
    rng=np.random.default_rng(3181);r=rng.integers(0,len(count),(1500,len(count)))
    diff=np.sqrt(A[r].sum(1)/count[r].sum(1))-np.sqrt(B[r].sum(1)/count[r].sum(1))
    return np.sqrt(np.mean(a*a))-np.sqrt(np.mean(b*b)),*np.quantile(diff,[.025,.975])
def summarize(path,output):
    ds,seed,phase=path.parts[-3:];seed=int(seed)
    cached=WORK/'cache'/ds/f'{seed}_{phase}.pt'
    if not cached.exists() or not (path/'full.pt').exists():return
    print('COLLECT',ds,seed,phase,flush=True)
    b=torch.load(cached,map_location='cpu',weights_only=True)
    d,y,src=make_data(ds,seed,phase);roles=slices(d);cfg=cfg_for(ds)
    all_p={};reports={};digest={}
    for name in KEYS:
        f=path/(name+'.pt')
        if not f.exists():continue
        try:
            pk=torch.load(f,map_location='cpu',weights_only=False)
            all_p[name]=pk['pred'];reports[name]=pk['report'];digest[name]=hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
        except (EOFError,RuntimeError):continue
    for name in ['stack','anchor_no_kernel','anchor_no_factor','anchor_sl','spectral']:
        if name not in all_p:
            all_p[name],reports[name]=endpoint(b,d,cfg,name);reports[name]['selection']=scores(all_p[name]['val'],roles['val'][2])[0]
    ridge=train_ridge(b,d,cfg)
    fits={'base':{name:x['test'] for name,x in all_p.items()},
          'clip':{name:x['test'].clamp(1.,5.) for name,x in all_p.items()}}
    response=[]
    for mode in ['shared','bank_shared']:
        p,detail=shared_views(d,b,roles,all_p,ridge,mode);fits[mode]=p
        for method,r in detail.items():response.append({'dataset':ds,'split':seed,'phase':phase,'code':method,'mode':mode,**{k:v for k,v in r.items() if np.isscalar(v) or v is None}})
    unit=d.test_users.numpy();truth=y.numpy().astype(float);hist=make_history(d)
    sc=[];diff=[];strata=[];fits_out={}
    for mode,collection in fits.items():
        for name,p in collection.items():
            er=p.numpy().astype(float)-truth
            tag={'dataset':ds,'split':seed,'phase':phase,'method':ALIASES[name],'code':name,'mode':mode}
            report=reports[name]
            sc.append({**tag,'RMSE':np.sqrt(np.mean(er**2)),'MAE':np.mean(abs(er)),'bias':er.mean(),'P95AE':np.quantile(abs(er),.95),
                       'OOB':np.mean((p.numpy()<1)|(p.numpy()>5)),'selection_RMSE':report.get('selection'),
                       'fit_sec':report.get('fit_sec'),'search_sec':report.get('search_sec'),'bank_sec':b['bank_sec'],
                       'bank_buffer_bytes':b['bank_buffer_bytes'],'parameters':report.get('parameters'),
                       'selected_epoch':report.get('selected_epoch'),'epoch_cap':report.get('epoch_cap',report.get('max_epochs')),
                       'test_pairs':len(truth)})
            fits_out[mode+'_'+name]=p.numpy().astype(np.float32)
            if name=='full':continue
            if 'full' in collection:
                ef=collection['full'].numpy().astype(float)-truth
                for metric,stat in [('RMSE',diff_rmse(ef,er,unit)),('MAE',paired(abs(ef),abs(er),unit))]:
                    diff.append({**tag,'metric':metric,'difference':stat[0],'lo':stat[1],'hi':stat[2]})
            if name in ['anchor','mlp','aemc','autorec'] and mode=='base':
                for support,groups in [('rating',[(str(v),truth==v) for v in range(1,6)]),
                  ('user support',[(f'{l}-{h}',(hist.user_counts[d.test_users].numpy()>=l)&(hist.user_counts[d.test_users].numpy()<h)) for l,h in [(0,20),(20,50),(50,100),(100,10000)]]),
                  ('item support',[(f'{l}-{h}',(hist.item_counts[d.test_items].numpy()>=l)&(hist.item_counts[d.test_items].numpy()<h)) for l,h in [(0,20),(20,50),(50,100),(100,10000)]])]:
                    ef=collection['full'].numpy().astype(float)-truth
                    for label,j in groups:
                        if j.any():
                            strata.append({**tag,'stratum':support,'group':label,'n':int(j.sum()),'RMSE_comp':np.sqrt(np.mean(er[j]**2)),'RMSE_full':np.sqrt(np.mean(ef[j]**2)),
                              'MAE_comp':abs(er[j]).mean(),'MAE_full':abs(ef[j]).mean(),'bias_comp':er[j].mean(),'bias_full':ef[j].mean()})
    out=output/ds/str(seed)/phase;out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(sc).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(diff).to_csv(out/'paired.csv',index=False)
    pd.DataFrame(strata).to_csv(out/'strata.csv',index=False)
    pd.DataFrame(response).to_csv(out/'response.csv',index=False)
    np.savez_compressed(out/'predictions.npz',truth=truth.astype(np.float32),pair=(d.test_users*d.num_items+d.test_items).numpy(),user=unit,**fits_out)
    ff={k:torch.cat([hist.user_features[u],hist.item_features[i]],1).numpy() for k,(u,i,y0) in roles.items()}
    np.savez_compressed(out/'ordinal_features.npz',**{k+'_features':v for k,v in ff.items()},fit_y=roles['fit'][2].numpy(),hold_y=roles['hold'][2].numpy(),test_y=y.numpy(),test_user=unit)
    reports['anchor']['fit_sec_with_ridge_setup']=float(reports['anchor'].get('fit_sec',0))
    (out/'report.json').write_text(json.dumps(reports,indent=2,default=str)+'\n')
    (out/'frozen_prediction_hashes.json').write_text(json.dumps(digest,indent=2)+'\n')
    # Probability fitting can start while independent point controls are running.
    if not (path/'ordinal_features.npz').exists():
        import shutil;shutil.copyfile(out/'ordinal_features.npz',path/'ordinal_features.npz')
    gc.collect()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',default='all');p.add_argument('--split',type=int);p.add_argument('--phase');p.add_argument('--threads',type=int,default=1);p.add_argument('--output',type=Path,default=WORK/'collected')
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    for path in sorted((WORK/'runs').glob('*/*/*')):
        ds,seed,phase=path.parts[-3:]
        if a.dataset!='all' and a.dataset!=ds:continue
        if a.split and a.split!=int(seed):continue
        if a.phase and a.phase!=phase:continue
        summarize(path,a.output)
