"""Extra AutoRec width audit on the locked ML-100K validation cohort.
The registered repeated-split baseline remains unchanged; no test winner selection.
"""
from pathlib import Path
import argparse,json,time,os
import torch,pandas as pd
from run_fresh import ROOT,WORK,make_data,slices,baseline_train
from lean_round2 import save
def run(ds,split):
    out=WORK/'width_audit'/ds/str(split);out.mkdir(parents=True,exist_ok=True)
    d,y,src=make_data(ds,split,'primary');rs=slices(d);rows=[]
    f=WORK/'runs'/ds/str(split)/'primary/autorec.pt'
    orig=torch.load(f,map_location='cpu',weights_only=False)['report']
    rows.append(dict(dataset=ds,split=split,width=500,selection_RMSE=orig['selection'],selected_epoch=orig['selected_epoch'],fit_sec=orig['fit_sec'],parameters=orig['parameters']))
    for width in [250,750]:
        dest=out/(f'w{width}.pt')
        if dest.exists():r=torch.load(dest,map_location='cpu',weights_only=False)['report']
        else:
            os.environ['BHE_BASELINE_RECOVERY_DIR']=str(out/f'w{width}_recovery')
            pr,r=baseline_train(ds,d,rs,'autorec',11,overrides={'hidden_dim':width})
            save({'pred':pr,'report':r},dest)
        rows.append(dict(dataset=ds,split=split,width=width,selection_RMSE=r['selection'],selected_epoch=r['selected_epoch'],fit_sec=r['fit_sec'],parameters=r['parameters']))
        print('WIDTH',rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(out/'width_validation.csv',index=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--dataset',default='ml-100k');a.add_argument('--split',type=int,default=9101);a.add_argument('--threads',type=int,default=1);q=a.parse_args()
    torch.set_num_threads(q.threads);torch.set_num_interop_threads(1);run(q.dataset,q.split)
