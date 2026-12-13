"""Separate hold-triggered 240-epoch diagnostic; original 80-cap results retained."""
import json,sys,torch,pandas as pd,numpy as np
from prob_compare import WORK,member_head,stable_tilt,score_prob,paired,R
def run():
    torch.set_num_threads(1)
    path=WORK/'runs/ml-1m/9101/primary';pack=torch.load(path/'full.pt',weights_only=False,map_location='cpu');z=np.load(path/'ordinal_features.npz')
    rows=[];details={}
    for h,single in [('member_shape',False),('single_shape',True)]:
        heads,means,fs,meta=member_head(pack,z,single,cap=240)
        with torch.no_grad():
            ps=np.stack([stable_tilt(head(fs['test'][j]).numpy(),means['test'][j].numpy()) for j,head in enumerate(heads)]).mean(0)
        r,*_=score_prob(ps,pack['pred']['test'].numpy(),z['test_y'].astype(int),z['test_user'],
                         {'dataset':'ml-1m','split':9101,'phase':'primary','base':'full','head':h})
        rows.append({**r,**meta});details[h]=meta;print(h,meta,r['NLL'],r['RPS'],flush=True)
    pd.DataFrame(rows).to_csv(path/'shape_budget.csv',index=False)
if __name__=='__main__':run()
