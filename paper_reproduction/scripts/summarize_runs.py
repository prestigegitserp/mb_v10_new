"""Numerical exports for any completed study profile (not rounded or imputed)."""
from pathlib import Path
import pandas as pd
from study_paths import WORK, NUMERICAL
R=WORK/'round2_runs';O=NUMERICAL;O.mkdir(parents=True,exist_ok=True)
for name in ['round2_metrics.csv','ordinal_round2_metrics.csv','round2_pairs.csv','gate_strata.csv','nade_metrics.csv','nade_wide_metrics.csv']:
    fs=sorted(R.glob('**/'+name))
    if fs:
        f=pd.concat([pd.read_csv(p) for p in fs],ignore_index=True);f.to_csv(O/name,index=False)
        print(name,len(f),'rows')
