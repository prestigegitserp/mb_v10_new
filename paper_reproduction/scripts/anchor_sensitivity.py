"""Validation-only ridge sensitivity; never select a new architecture from TEST."""
import torch,numpy as np,pandas as pd,json,sys
from run_fresh import WORK,make_data,slices,cfg_for
from bhe.innovation import SpectralInnovation
def run():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);out=[]
    for ds in ['ml-100k','ml-1m']:
        for f in sorted((WORK/'cache'/ds).glob('*_primary.pt')):
            seed=int(f.name.split('_')[0]);path=WORK/'runs'/ds/str(seed)/'primary'
            if not (path/'full.pt').exists():continue
            b=torch.load(f,map_location='cpu',weights_only=True);d,y,src=make_data(ds,seed,'primary');roles=slices(d);c=cfg_for(ds)
            for lam in [0.00002,0.00005,0.0002,0.001,0.005,0.02]:
                a=SpectralInnovation(learned=False,kernel=True,factor=True,support_interactions=True,anchor_ridge=lam)
                a.fit_anchor(b['oof'],d.train_ratings_raw,width=4.,midpoint=3.)
                p=a.anchor_point(b['role_views']['val'],4.,3.).clamp(1.00004,4.99996);y=roles['val'][2]
                out.append({'dataset':ds,'split':seed,'penalty':lam,'fixed_default':lam==c.innovation_anchor_ridge,
                    'selection_RMSE':float((p.double()-y.double()).square().mean().sqrt()),
                    'selection_MAE':float((p-y).abs().mean())})
    pd.DataFrame(out).to_csv(WORK/'anchor_sensitivity.csv',index=False)
if __name__=='__main__':run()
