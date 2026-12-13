"""Explicit rating-only 5-core, locked before prediction experiments."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from study_paths import DATA
D=DATA/'bookcrossing_case';raw=D/'ratings_raw.tsv'
b=raw.read_bytes()
gitsha=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
assert gitsha=='5a6be31beef00c0bd75da6de3dded9109da7cd0e'
f=pd.read_csv(raw,sep='\t')
assert f.shape==(62656,3) and f.user.nunique()==1295 and f.item.nunique()==14684
assert not f.duplicated(['user','item']).any() and f.rating.between(1,10).all()
assert np.all(f.rating==np.round(f.rating))
g=f.copy();steps=[]
while True:
 u=g.user.value_counts();i=g.item.value_counts()
 h=g[g.user.isin(u[u>=5].index)&g.item.isin(i[i>=5].index)]
 steps.append([len(g),g.user.nunique(),g.item.nunique()])
 if len(h)==len(g):break
 g=h
# Keep every retained rating, without looking at its value during core filtering.
h=g.rename(columns={'user':'u','item':'i'}).copy()
h['rating']=1+4*(h['rating']-1)/9
h.to_csv(D/'ratings.tsv',sep='\t',index=False,header=False,float_format='%.9f')
meta=dict(source='Processed explicit BookCrossing (CaseRec data description); public research mirror',
  mirror='https://github.com/rnaster/Matrix-factorization-techniques-for-recommender-systems/blob/7ef19febb284ccfa64812d569148697ed6525d06/data/book_ratings.dat',
  source_description='https://github.com/caserec/Datasets-for-Recommender-Systems/blob/master/Processed%20Datasets/BookCrossing/README.md',
  source_blob_sha1=gitsha,source_sha256=hashlib.sha256(b).hexdigest(),
  normalized_sha256=hashlib.sha256((D/'ratings.tsv').read_bytes()).hexdigest(),
  reported_source_rows_in_readme=62657,actual_source_data_rows=len(f),source_users=f.user.nunique(),source_items=f.item.nunique(),
  filtering='iterative bipartite explicit 5-core, incidence only, preserve row order',
  core_iterations=steps,ratings=len(h),users=h.u.nunique(),items=h.i.nunique(),
  density=len(h)/(h.u.nunique()*h.i.nunique()),native_min=1,native_max=10,native_step=1,
  native_from_normalized='1+(x-1)*9/4',timestamps=False)
(D/'provenance.json').write_text(json.dumps(meta,indent=2,default=int)+'\n');print(json.dumps(meta,indent=2,default=int))
