"""Post-fit decision diagnostic: continuous mean, round-to-nearest level, median.
This isolates simple discretization from using the distribution's quantile.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd,json
from round2_prob import tilt
from study_paths import WORK
R=WORK/'round2_runs'
def run(path):
    if not (path/'ordinal_round2_metrics.csv').exists() or not (path/'ordinal_round2_lock.json').exists():return
    p=np.load(path/'ordinal_round2_probs.npz');z=np.load(path/'responses.npz')
    L=p['levels'];y=z['test_y'].astype(float);s=2.25 if len(L)==10 else 1.
    fs=pd.read_csv(path/'ordinal_round2_metrics.csv');rows=[]
    for r in fs.itertuples():
        if r.head!='hard_linear':continue
        key=f'{r.mode}__{r.code}__{r.head}';q=p[key].astype(float);q/=q.sum(1,keepdims=True)
        mu=q@L;med=L[(q.cumsum(1)>=.5).argmax(1)]
        near=L[np.clip(np.floor((mu-L[0])/(L[1]-L[0])+.5).astype(int),0,len(L)-1)]
        def err(x):
            e=(x-y)*s;return float(np.sqrt(np.mean(e*e))),float(np.mean(abs(e)))
        rr,ra=err(near);mr,ma=err(med);cr,ca=err(mu)
        rows.append(dict(dataset=r.dataset,split=r.split,phase=r.phase,mode=r.mode,code=r.code,
                         continuous_RMSE=cr,continuous_MAE=ca,nearest_RMSE=rr,nearest_MAE=ra,median_RMSE=mr,median_MAE=ma,
                         median_minus_nearest_MAE=ma-ra,action_disagreement=float(np.mean(med!=near)),test_pairs=len(y)))
    pd.DataFrame(rows).to_csv(path/'ordinal_rounding_actions.csv',index=False);p.close();z.close()
if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset")
    parser.add_argument("--split", type=int)
    parser.add_argument("--phase")
    args = parser.parse_args()
    for path in sorted(R.glob("*/*/*")):
        dataset, split, phase = path.parts[-3:]
        if args.dataset and args.dataset != dataset:
            continue
        if args.split is not None and str(args.split) != split:
            continue
        if args.phase and args.phase != phase:
            continue
        run(path)
