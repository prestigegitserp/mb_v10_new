"""Audit frozen point, risk, ordinal and role-matched results; no retraining."""
from pathlib import Path
import argparse,json,hashlib,math
import numpy as np,pandas as pd
from round2_prob import tilt
from study_paths import WORK
DEFAULT=WORK/'round2_runs'
EPS=4e-5
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(root, datasets=None):
    results={'cohorts':0,'point_rows':0,'ordinal_rows':0,'max_point_metric_abs_difference':0.,'max_probability_metric_abs_difference':0.,
             'max_exact_mean_error':0.,'max_segment_violation':0.,'risk_hold_checks':0,'role_preserving_refits':[],'probability_reconstructed':0,'max_pmf_reconstruction_difference':0.,'seed_rows':0,'local_ordinal_baseline_rows':0}
    for path in sorted(root.glob('*/*/*')):
        if not (path/'LOCK.json').is_file():continue
        dataset,split,phase=path.parts[-3:]
        if datasets and dataset not in datasets: continue
        L=10 if dataset=='bookcrossing_case' else 5;scale=2.25 if L==10 else 1.
        record=json.load(open(path/'LOCK.json'));source=path/'responses.npz'
        assert record['responses_sha256']==digest(source),(path,'frozen predictions changed')
        z=np.load(source);y=z['test_y'].astype(float)
        assert len(np.unique(np.column_stack([z['test_users'],z['test_items']]),axis=0))==len(y)
        rows=pd.read_csv(path/'round2_metrics.csv')
        allmetrics=0.
        for r in rows.itertuples():
            p=z[f'{r.mode}__{r.code}__test'].astype(float);assert np.isfinite(p).all() and len(p)==len(y)
            e=p-y;ae=abs(e);rm=np.sqrt(np.mean(e**2));ma=ae.mean()
            check=[r.RMSE-rm,r.MAE-ma,r.P95AE-np.quantile(ae,.95),r.ES95-np.sort(ae)[-max(1,math.ceil(.05*len(ae))):].mean(),r.native_RMSE-scale*rm,r.native_MAE-scale*ma]
            allmetrics=max(allmetrics,max(map(abs,check)))
            assert max(map(abs,check))<1e-6,(path,r.code,r.mode,check)
        results['max_point_metric_abs_difference']=max(results['max_point_metric_abs_difference'],allmetrics)
        results['point_rows']+=len(rows)
        risk=json.load(open(path/'risk.json'))
        rec=risk['candidates'][risk['selected']];assert rec['admissible']
        for role in ['fit','hold','test']:
            A=z[f'base__anchor__{role}'].astype(float);Q=z[f'{role}_proposal'].astype(float);p=z[f'policy__risk__{role}'].astype(float)
            lo=np.minimum(A,Q);hi=np.maximum(A,Q)
            violation=max(float(np.maximum(lo-p,0).max()),float(np.maximum(p-hi,0).max()))
            assert violation<2e-5,(path,role,violation)
            results['max_segment_violation']=max(results['max_segment_violation'],violation)
        yh=z['hold_y'].astype(float);a=z['base__anchor__hold'].astype(float);p=z['policy__risk__hold'].astype(float)
        tau=risk['tail_threshold'];rd=np.mean((p-yh)**2)-np.mean((a-yh)**2);td=np.maximum(abs(p-yh)-tau,0).mean()-np.maximum(abs(a-yh)-tau,0).mean()
        assert rd<=1e-6 and td<=1e-6,(path,rd,td)
        assert abs(np.mean((p-yh)**2)-rec['hold_MSE'])<1e-6
        results['risk_hold_checks']+=1;results['cohorts']+=1
        if (path/'ordinal_round2_metrics.csv').exists():
            metrics=pd.read_csv(path/'ordinal_round2_metrics.csv');params=json.load(open(path/'ordinal_round2_parameters.json'))
            rlev=np.linspace(1,5,L);yidx=np.rint((y-1)*(L-1)/4).astype(int)
            praw=np.load(path/'ordinal_round2_probs.npz') if (path/'ordinal_round2_probs.npz').exists() else None
            lock=json.load(open(path/'ordinal_round2_lock.json'))
            assert lock['responses_sha256']==record['responses_sha256'],(path,'stale probability fit')
            if praw is not None:assert digest(path/'ordinal_round2_probs.npz')==lock['probabilities_sha256']
            for r in metrics.itertuples():
                key=f'{r.mode}__{r.code}__{r.head}';raw=z[f'{r.mode}__{r.code}__test'].astype(float);mean=raw.clip(1+EPS,5-EPS)
                pm=params[key];features=np.column_stack([z['test_features'].astype(float),(mean-3)/4])
                if r.head=='hard_linear':
                    X=np.column_stack([np.ones(len(mean)),(features-np.array(pm['feature_mean']))/np.array(pm['feature_std'])])
                    l=X@np.array(pm['w'])
                else:l=np.zeros((len(mean),L))
                p=tilt(l,mean,rlev);mu=p@rlev;cdf=p.cumsum(1);med=rlev[(cdf>=.5).argmax(1)]
                drift=float(np.max(abs(mu-mean)));assert drift<1e-6
                results['max_exact_mean_error']=max(results['max_exact_mean_error'],drift)
                if praw is not None:
                    d0=float(np.max(abs(p-praw[key])));assert d0<1e-6
                    results['max_pmf_reconstruction_difference']=max(results['max_pmf_reconstruction_difference'],d0)
                nll=-np.log(p[np.arange(len(y)),yidx].clip(1e-30,None)).mean()
                rps=((cdf[:,:-1]-(yidx[:,None]<=np.arange(L-1)))**2).sum(1).mean()
                rm=lambda x:np.sqrt(np.mean(((x-y)*scale)**2))
                ma=lambda x:np.mean(abs((x-y)*scale))
                diff=max(abs(nll-r.NLL),abs(rps-r.RPS),abs(rm(mu)-r.mean_RMSE),abs(ma(mu)-r.mean_MAE),abs(rm(med)-r.median_RMSE),abs(ma(med)-r.median_MAE))
                if hasattr(r, "normalized_RPS"):
                    diff = max(diff, abs(rps / (L - 1) - r.normalized_RPS))
                assert diff<1e-6,(path,key,diff)
                results['max_probability_metric_abs_difference']=max(results['max_probability_metric_abs_difference'],diff)
                results['probability_reconstructed']+=1
            results['ordinal_rows']+=len(metrics)
            if praw is not None:praw.close()
        for code in ['nade','nade_wide']:
            fp=path/(code+'_metrics.csv')
            if not fp.exists():continue
            a=pd.read_csv(fp).iloc[0]
            if (path/(code+'_probabilities.npz')).exists():pp=np.load(path/(code+'_probabilities.npz'))['test'].astype(float)
            elif (path/(code+'.pt')).exists():
                import torch
                pp=torch.load(path/(code+'.pt'),map_location='cpu',weights_only=False)['probabilities']['test'].numpy().astype(float)
            else:raise FileNotFoundError(path/(code+'_probabilities.npz'))
            pp/=pp.sum(1,keepdims=True);lev=np.linspace(1,5,L)
            mu=pp@lev;ii=np.rint((y-1)*(L-1)/4).astype(int);cdf=pp.cumsum(1)
            nll=-np.log(pp[np.arange(len(y)),ii].clip(1e-30,None)).mean()
            rps=((cdf[:,:-1]-(ii[:,None]<=np.arange(L-1)))**2).sum(1).mean()
            assert max(abs(a.RMSE-np.sqrt(np.mean(((mu-y)*scale)**2))),abs(a.MAE-np.mean(abs((mu-y)*scale))),abs(a.NLL-nll),abs(a.RPS-rps))<1e-6
            results['local_ordinal_baseline_rows']+=1
        if phase=='refit':
            a=json.load(open(path.parent/'primary'/'cohort.json'));b=json.load(open(path/'cohort.json'))
            aa,bb=a['roles']['data_signature'],b['roles']['data_signature']
            checks={'dataset':dataset,'split':int(split),'test_identical':a['test_digest']==b['test_digest'],
                    'fit_identical':aa['calibration_fit_sha256']==bb['calibration_fit_sha256'],
                    'hold_identical':aa['calibration_hold_sha256']==bb['calibration_hold_sha256']}
            assert all(checks[k] for k in ['test_identical','fit_identical','hold_identical'])
            results['role_preserving_refits'].append(checks)
        z.close()
    for path in sorted((root.parent/'seed_extension').glob('*/*')):
        if not (path/'seed_metrics.csv').exists() or (datasets and path.parent.name not in datasets):continue
        z=np.load(path/'seed_predictions.npz');y=z['truth'].astype(float)
        for r in pd.read_csv(path/'seed_metrics.csv').itertuples():
            p=z[f'{r.mode}__{r.seed}'].astype(float);e=p-y
            assert max(abs(r.RMSE-np.sqrt(np.mean(e**2))),abs(r.MAE-np.mean(abs(e))))<1e-7
            results['seed_rows']+=1
        z.close()
    return results
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=DEFAULT);a.add_argument('--output',type=Path);q=a.parse_args()
    r=verify(q.root)
    if not r['cohorts']: raise SystemExit(f'No locked cohorts in {q.root}')
    print(json.dumps(r,indent=2))
    if q.output:q.output.write_text(json.dumps(r,indent=2)+'\n')
