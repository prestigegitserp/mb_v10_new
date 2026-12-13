"""Repeat the locked compact estimator at model seed 29 for every movie split.
No seed is chosen by test outcomes. This augments the original two seed checks.
"""
from pathlib import Path
import argparse,json,time
import numpy as np,pandas as pd,torch
from run_fresh import ROOT,WORK,make_data,slices,cfg_for,train_ridge,shared_views,scores
from lean_round2 import R2,lean_train
def run(ds,split):
    src=R2/ds/str(split)/'primary';out=WORK/'seed_extension'/ds/str(split);out.mkdir(parents=True,exist_ok=True)
    if (out/'seed_metrics.csv').exists():return
    d,y,_=make_data(ds,split,'primary');roles=slices(d);cfg=cfg_for(ds)
    b=torch.load(WORK/'cache'/ds/f'{split}_primary.pt',weights_only=True,map_location='cpu');ridge=train_ridge(b,d,cfg)
    p11=torch.load(src/'lean.pt',weights_only=True,map_location='cpu')
    target=src/'lean29.pt' if (src/'lean29.pt').exists() else out/'lean29.pt'
    p29=lean_train(b,d,roles,ridge,target,29)
    models={'seed11':p11['pred'],'seed29':p29['pred']};base={k:p['test'] for k,p in models.items()}
    predictions={'base':base}
    for mode in ['shared','bank_shared']:
        predictions[mode],_=shared_views(d,b,roles,models,ridge,mode)
    rows=[];arr={}
    for mode,pack in predictions.items():
        for name,p in pack.items():
            s=11 if name=='seed11' else 29;rep=p11['report'] if s==11 else p29['report']
            a,c=scores(p,y)
            rows.append(dict(dataset=ds,split=split,seed=s,mode=mode,RMSE=a,MAE=c,epoch=rep['selected_epoch'],head_sec=rep['fit_sec']))
            arr[f'{mode}__{s}']=p.numpy()
    pd.DataFrame(rows).to_csv(out/'seed_metrics.csv',index=False)
    np.savez_compressed(out/'seed_predictions.npz',**arr,truth=y.numpy(),pair=(d.test_users*d.num_items+d.test_items).numpy())
    print('SEED COMPLETE',ds,split,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--dataset',default='all');a.add_argument('--threads',type=int,default=3);q=a.parse_args()
    torch.set_num_threads(q.threads);torch.set_num_interop_threads(1)
    for ds in ['ml-100k','ml-1m']:
        if q.dataset!='all' and ds!=q.dataset:continue
        for split in range(9101,9106):run(ds,split)
