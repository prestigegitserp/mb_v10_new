"""Create publication-facing numerical tables and vector/raster figures.
No development identifiers enter documents. All aggregate cells are derived
from actual frozen, cohort-matched scores; no empty scores are imputed.
"""
from pathlib import Path
import numpy as np,pandas as pd,json,zipfile,io,glob,math,re
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from study_paths import ARTIFACT as ROOT, WORK as W, PUBLICATION as P, NUMERICAL as DATA, HISTORICAL as OLD
FIG=P/'figures';TAB=P/'tables'
for f in [DATA,FIG,TAB]:f.mkdir(parents=True,exist_ok=True)
def load(pattern,root):
    paths=sorted(root.glob(pattern));return pd.concat([pd.read_csv(p) for p in paths],ignore_index=True) if paths else pd.DataFrame()
m=load('**/metrics.csv',W/'collected')
pairs=load('**/paired.csv',W/'collected')
strata=load('**/strata.csv',W/'collected')
resp=load('**/response.csv',W/'collected')
prob=load('**/prob_metrics.csv',W/'runs')
cov=load('**/prob_coverage.csv',W/'runs')
rel=load('**/prob_reliability.csv',W/'runs')
spread=load('**/prob_spread.csv',W/'runs')
ppair=load('**/prob_pairs.csv',W/'runs')
ordrec=load('**/ordrec_metrics.csv',W/'runs')
ordcov=load('**/ordrec_coverage.csv',W/'runs')
if not ordrec.empty:ordrec.to_csv(DATA/'ordrec_local_metrics.csv',index=False);ordcov.to_csv(DATA/'ordrec_local_coverage.csv',index=False)
for n,t in [('point_metrics',m),('paired_user_intervals',pairs),('stratified_errors',strata),('response_checks',resp),('ordinal_metrics',prob),('ordinal_coverage',cov),('ordinal_reliability',rel),('ordinal_variance_bins',spread),('ordinal_paired_intervals',ppair)]:
    t.to_csv(DATA/(n+'.csv'),index=False)
DSS=['ml-100k','ml-1m']; DS={'ml-100k':'ML-100K','ml-1m':'ML-1M'}
LABEL={'full':'BHE-CF','anchor':'Ridge anchor','stack':'Additive ridge stack','mlp':'Bank MLP','boost':'Bank boosting','als':'Residual ALS','autorec':'AutoRec','aemc':'AEMC-NE',
       'biasmf':'BiasMF','svdpp':'SVD++','bmc':'BMC-ADMM','no_kernel':'Without kernel','no_factor':'Without factor','fixed_radii':'Fixed radii','decoder':'Decoder-only proposal','unaligned':'Unaligned contexts','nested':'Nested anchor fit',
       'one_member':'Single member','no_proposal':'No proposal supervision','fixed_gate':'Fixed innovation gate','clip':'Symmetric clipping','sigmoid':'Sigmoid proposal','linear':'Linear innovation','seed29':'BHE-CF (seed 29)',
       'anchor_no_kernel':'Ridge without kernel','anchor_no_factor':'Ridge without factor','anchor_sl':'Ridge: spectral/local','spectral':'Directional spectral mean'}
HEAD={'max_entropy':'Maximum entropy','member_shape':'Member shape','single_shape':'Pooled shape','hard_linear':'Hard linear logits','soft_mean':'Soft mean penalty','free_softmax':'Free softmax','proportional_odds':'Proportional odds'}
MODES=['base','clip','shared','bank_shared'];MODE={'base':'Base','clip':'Clip','shared':'Shared-SL','bank_shared':'Shared-Full'}
CORE=['full','anchor','stack','mlp','boost','als']
BASE=['autorec','aemc'];MORE=['biasmf','svdpp','bmc'];ABL=['no_kernel','no_factor','decoder','fixed_radii','unaligned','nested','one_member','no_proposal','fixed_gate','clip','sigmoid','linear','seed29']
PS=[9101,9102,9103,9104,9105]
def esc(s):
    return str(s).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#').replace('±',r'$\pm$')
def num(v,n=5):return '--' if v is None or not np.isfinite(float(v)) else f'{float(v):.{n}f}'
def pm(x,n=5):
    if len(x)==1:return num(x.iloc[0],n)
    return num(x.mean(),n)+r'$\pm$'+num(x.std(ddof=1),n)
def sign(v,n=5):return f'{v:+.{n}f}'
def write(n,s):(TAB/(n+'.tex')).write_text(s+'\n')
def table(caption,label,headers,rows,fmt=None,size='small',placement='!htbp',foot=None):
    fmt=fmt or ('l'+'r'*(len(headers)-1));count=len(headers)
    t=[rf'\begin{{table}}[{placement}]',r'\centering',rf'\caption{{{caption}}}',rf'\label{{{label}}}',rf'\{size}',r'\setlength{\tabcolsep}{3.5pt}',rf'\begin{{tabular}}{{@{{}}{fmt}@{{}}}}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
    for r in rows:
        if isinstance(r,str):t.append(r)
        else:t.append(' & '.join(map(str,r))+r' \\')
    t.extend([r'\bottomrule',r'\end{tabular}'])
    if foot:t.append(r'\par\smallskip\parbox{.98\linewidth}{\footnotesize '+foot+'}')
    t.append(r'\end{table}')
    return '\n'.join(t)
def sub(ds,code=None,mode='base',phase='primary',seeds=None):
    q=m[(m.dataset==ds)&(m.phase==phase)&(m['mode']==mode)]
    if code is not None:q=q[q.code==code]
    if seeds is not None:q=q[q.split.isin(seeds)]
    return q.sort_values('split')
def seeds(ds,code,phase='primary'):return set(sub(ds,code,phase=phase).split.tolist())
def intersection(ds,keys,phase='primary'):
    sets=[seeds(ds,k,phase) for k in keys];return sorted(set.intersection(*sets)) if sets else []
def mean(ds,k,metric='RMSE',mode='base',ss=None,phase='primary'):return sub(ds,k,mode,phase,ss)[metric].mean()
def diff(ds,k,metric,mode='base',ss=None,phase='primary'):
    a=sub(ds,'full',mode,phase,ss).set_index('split')[metric];b=sub(ds,k,mode,phase,ss).set_index('split')[metric]
    return (a-b).dropna()
def bolder(x,flag):return r'\textbf{'+x+'}' if flag else x
def primary_blocks(ds):
    # Preserve a common cohort inside every comparison block.
    c=intersection(ds,['full','anchor','stack','mlp','als'])
    groups=[]
    if c:
        methods=['full','anchor','stack','mlp','als']
        if set(c)<=seeds(ds,'boost'):methods.insert(4,'boost')
        b=intersection(ds,['full','autorec','aemc'])
        if set(c)<=set(b):
            methods+=BASE;groups.append((f'Matched primary partitions ($n={len(c)}$)',methods,c));return groups
        groups.append((f'Common-evidence partitions ($n={len(c)}$)',methods,c))
    bs=intersection(ds,['full','anchor','autorec','aemc'])
    if bs:
        ks=['full','anchor','stack','mlp']+(['boost'] if set(bs)<=seeds(ds,'boost') else [])+BASE
        groups.append((f'Independent-reconstruction comparison ($n={len(bs)}$)',ks,bs))
    else:
        bs=intersection(ds,['full','anchor','autorec'])
        if bs:
            ks=['full','anchor','stack','mlp']+(['boost'] if set(bs)<=seeds(ds,'boost') else [])+['autorec']
            groups.append((f'AutoRec comparison ($n={len(bs)}$)',ks,bs))
    return groups
def primary_table(ds):
    rr=[]
    for title,ks,ss in primary_blocks(ds):
        rr.append(r'\multicolumn{7}{l}{\textit{'+title+r'}}\\')
        mins={(m0,j):min(mean(ds,k,j,m0,ss) for k in ks) for m0 in ['base','shared','bank_shared'] for j in ['RMSE','MAE']}
        for k in ks:
            row=[esc(LABEL[k])]
            for mode in ['base','shared','bank_shared']:
                d=sub(ds,k,mode,seeds=ss)
                for j in ['RMSE','MAE']:
                    value=pm(d[j]) if mode=='base' else num(d[j].mean())
                    row.append(bolder(value,np.isclose(d[j].mean(),mins[mode,j],atol=1e-10,rtol=0)))
            rr.append(row)
        rr.append(r'\addlinespace[2pt]')
    return table(f'{DS[ds]} Primary results under matched response treatments. Base shows mean $\\pm$ sample SD; Shared columns show means. Minima within each matched block are bold.','tab:'+ds,
                 [r'Predictor',r'Base RMSE',r'Base MAE',r'SL RMSE',r'SL MAE',r'Full RMSE',r'Full MAE'],rr,size='scriptsize',
                 foot='SL: Shared-SL; Full: Shared-Full. The blocks compare only identical split IDs; a value on one block is not compared directly to a value on another. Boldface marks numerical minima, not a significance test.')
for ds in DSS:write(ds.replace('-','_'),primary_table(ds))

# Role counts and matching audit
role=[];ra=[]
for ds in DSS:
    for phase in ['primary','refit']:
        f=W/'runs'/ds/'9101'/phase/'cohort.json'
        if not f.exists():continue
        p=json.load(open(f));role.append([DS[ds],phase.capitalize(),f"{p['train']:,}",f"{p['select']:,}",f"{p['fit']:,}",f"{p['hold']:,}",f"{p['test']:,}"])
    a=W/'runs'/ds/'9101/primary/cohort.json';b=W/'runs'/ds/'9101/refit/cohort.json'
    if a.exists() and b.exists():
        ar=json.load(open(a));br=json.load(open(b));x=ar['roles']['data_signature'];z=br['roles']['data_signature']
        ra.append([DS[ds],'Yes' if ar['test_digest']==br['test_digest'] else 'No','Yes' if x['calibration_fit_sha256']==z['calibration_fit_sha256'] else 'No','Yes' if x['calibration_hold_sha256']==z['calibration_hold_sha256'] else 'No',f"{br['train']-ar['train']:,}"])
write('roles',table('Outer partition and validation roles for the paired Refit experiment. The Primary counts also apply to the other split seeds.','tab:roles',['Dataset','Condition','Train','Selection','Fit','Hold','Test'],role))
write('role_audit',table('Exact ID-and-label hash audit for paired roles (split 9101).','tab:audit',['Dataset','Same test','Same fit','Same hold','Added TRAIN'],ra))

# Refits, only methods with both endpoints
rr=[]
for ds in DSS:
    ks=['full','anchor','autorec','aemc','als']
    for code in ks:
        a=sub(ds,code,'base','primary',[9101]);b=sub(ds,code,'base','refit',[9101])
        if len(a)!=1 or len(b)!=1:continue
        tp=sub(ds,code,'bank_shared','primary',[9101]);tr=sub(ds,code,'bank_shared','refit',[9101])
        rr.append([DS[ds],LABEL[code],num(a.RMSE.iloc[0]),num(b.RMSE.iloc[0]),sign(b.RMSE.iloc[0]-a.RMSE.iloc[0]),num(a.MAE.iloc[0]),num(b.MAE.iloc[0]),num(tp.RMSE.iloc[0]),num(tr.RMSE.iloc[0])])
write('refit',table('Role-matched Primary to Refit comparison on split 9101. Fit and hold labels are identical across phases.','tab:refit',
       ['Data','Predictor','P RMSE','R RMSE',r'$\Delta$ RMSE','P MAE','R MAE','P Full','R Full'],rr,size='scriptsize',
       foot='P = Primary, R = Refit. Full columns are Shared-Full RMSE. The rows refer to paired fitting conditions for the named predictors; negative changes favor Refit. Epochs for iterative models are fixed to their Primary selections.'))
# Mechanism table
rr=[];r0=sub('ml-100k','full',seeds=[9101]).iloc[0]
for k in ['full','anchor','mlp','boost','stack']+ABL:
    q=sub('ml-100k',k,seeds=[9101])
    if not len(q):continue
    r=q.iloc[0];rr.append([LABEL[k],num(r.RMSE),num(r.MAE),sign(r.RMSE-r0.RMSE),sign(r.MAE-r0.MAE),num(r.fit_sec,1) if k not in ['anchor','stack'] else num(r.fit_sec,3)])
write('ablation',table('Evidence-matched and retrained model controls on ML-100K, split 9101 (Base).','tab:ablation',
       ['Point estimator','RMSE','MAE',r'$\Delta$ RMSE',r'$\Delta$ MAE','Head s'],rr,size='small',
       foot='Deltas are variant minus complete BHE-CF. All neural rows are independently optimized; seed 29 assesses initialization. Head times exclude common bank construction and nested extra banks; they include held-out prediction generation and are indicative CPU wall times.'))
# Probability same-point matched tables
def prob_sets(ds,base='full'):
    p=prob[(prob.dataset==ds)&(prob.phase=='primary')&(prob.base==base)]
    return sorted(set(p.split[p['head']==('member_shape' if base=='full' else 'hard_linear')]))
def prob_block(ds,ss,base='full'):
    return prob[(prob.dataset==ds)&(prob.phase=='primary')&(prob.base==base)&(prob.split.isin(ss))]
rr=[]
for ds in DSS:
    ss=prob_sets(ds);q=prob_block(ds,ss)
    if not len(q):continue
    rr.append(r'\multicolumn{8}{l}{\textit{'+DS[ds]+f', {len(ss)} matched partitions'+r'}}\\')
    for h in ['max_entropy','member_shape','single_shape','hard_linear','soft_mean','free_softmax','proportional_odds']:
        d=q[q['head']==h]
        if not len(d):continue
        c=cov[(cov.dataset==ds)&(cov.phase=='primary')&(cov.base=='full')&(cov['head']==h)&(cov.nominal==.9)&(cov.split.isin(ss))]
        rr.append([HEAD[h],num(d.NLL.mean()),num(d.RPS.mean()),num(d.ECE.mean()),num(d.RMSE.mean()),num(d.mean_abs_drift.mean()),num(c.coverage.mean(),3),num(c.interval_levels.mean(),3)])
write('probability',table('Ordinal forecasts on the identical frozen BHE-CF means. All cells average the matched Primary partitions.','tab:prob',
 ['Head','NLL','RPS','ECE','RMSE','Mean drift','90\\% cov.','Levels'],rr,size='scriptsize',foot='Mean drift is mean absolute difference from the original point prediction; Levels is the average number of rating levels in the 90\\% central interval. Only hard-mean heads guarantee zero drift. Smaller NLL, RPS and ECE are preferable; coverage and width must be interpreted jointly.'))

# Cross-model, same portable head, matched split sets
rr=[]
for ds in DSS:
    for k in ['full','anchor','autorec','aemc']:
        ss=sorted(set(prob_sets(ds,k) if k!='full' else prob_sets(ds)))
        q=prob_block(ds,ss,k);q0=q[q['head']=='max_entropy'];q1=q[q['head']=='hard_linear']
        if q0.empty or q1.empty:continue
        rr.append([DS[ds],LABEL[k],str(len(ss)),num(q0.NLL.mean()),num(q1.NLL.mean()),num(q0.RPS.mean()),num(q1.RPS.mean()),num(q1.ECE.mean()),num(q1.mean_abs_drift.mean(),6)])
write('portable',table('Maximum-entropy versus the same portable hard-mean linear head across point predictors.','tab:portable',['Data','Frozen mean','$n$','MaxEnt NLL','Hard NLL','MaxEnt RPS','Hard RPS','Hard ECE','Drift'],rr,size='scriptsize',
  foot='Each pair of heads shares its point predictor and split IDs. Nonzero baseline drift includes the interior projection needed for out-of-range Base forecasts. Rows with differing numbers of partitions are not directly ranked.'))

rr=[]
if not ordrec.empty:
    ss=sorted(set(ordrec[ordrec.dataset=='ml-100k'].split)&set(prob_sets('ml-100k')))
    q=prob_block('ml-100k',ss)
    for k in ['member_shape','single_shape','hard_linear','proportional_odds']:
        t=q[q['head']==k];rr.append(['BHE-CF / '+HEAD[k],len(t),num(t.NLL.mean()),num(t.RPS.mean()),num(t.ECE.mean()),num(t.RMSE.mean()),num(t.MAE.mean())])
    t=ordrec[(ordrec.dataset=='ml-100k')&ordrec.split.isin(ss)]
    rr.append(['OrdRec-SVD++ (local)',len(t),num(t.NLL.mean()),num(t.RPS.mean()),num(t.ECE.mean()),num(t.RMSE.mean()),num(t.MAE.mean())])
    write('ordrec',table('Matched 100K end-to-end ordinal comparison. The local OrdRec estimator learns personalized thresholds and a latent utility on TRAIN.','tab:ordrec',['Forecast','$n$','NLL','RPS','ECE','RMSE','MAE'],rr,size='small',foot='The comparisons use identical TEST pairs on the indicated partitions. OrdRec selects its configuration by selection NLL rather than RMSE; the portable and learned fixed-mean BHE-CF heads retain the frozen point forecast. This is a local structural reproduction, not the original published score. The rank and regularization grid is disclosed in the supplement.'))
else:write('ordrec','')
# Actual point/shape settings
settings=[
('Latent / wide dimensions','20 / 128','20 / 128'),('Members; mixture weight','3; 0.78','3; 0.78'),
('Hash-weight temperature; dropout','0.60; 0.30','0.60; 0.30'),
('History signal','Gated raw/centered','Centered residual'),
('Count support; context strength','10; 0.35','10; 0.35'),
('Readout weight; reliability prior','0.25; 0.001','0.25; 0.001'),
('AdamW lr / bias lr / direction lr','0.001 / 0.003 / 0.002','0.001 / 0.003 / 0.002'),
('Bias / direction / code priors','0 / 2.5e-5 / 1e-4','0.001 / 1e-4 / 1e-4'),
('Collaborative L2; decay budget','100; 0.20','100; 0.05'),
('Decay reference / horizon (epochs)','70 / 80','85 / 80'),
('Epoch cap; checks; patience','110; 5; 12','85; 5; 12'),
('Spectral rank','64','192'),
('Spectral exposure / curvature','0.75 / 0.50','0.50 / 0'),
('Spectral ridge / degree exponent','1.25 / 0.25','1.0 / 0'),
('Kernel ridge / exposure / landmarks','0.35 / 2.0 / 384','0.075 / 1.4 / 192'),
('Residual factor rank / ridge / sweeps','20 / 6 / 10','36 / 4 / 10'),
('Anchor ridge; offset strength','0.0002; 0.035','0.00005; 0.060'),
('Proposal strength; supervised loss','0.8; 0.19','0.8; 0.12'),
('Complementary folds; full-history loss','5; 0','5; 0'),
('Ordinal heads; RPS weight','28--32--5; 0.05','28--32--5; 0.05'),
('AutoRec width; L2','500; 100','500; 300'),
('AutoRec optimizer; lr','Adam; 0.001','Rprop; 0.01'),
('AEMC main / element width','500 / 200','900 / 200'),
('AEMC main / element L2','100 / 500','200 / 200'),
('AEMC Adam lr; element lr scale','0.001; 0.1','0.001; 0.1'),
('Baseline maximum epochs; checks','1000; 10','1000; 10'),
('AutoRec / AEMC patience (checks)','12 / 16','12 / 16')]
write('configuration',table('Fixed fitting configuration of the complete model and independent reconstruction controls.','tab:configuration',['Setting','ML-100K','ML-1M'],[[esc(a),esc(b),esc(c)] for a,b,c in settings],size='small'))
# Baseline search logs, DEVELOPMENT comparisons
if (OLD / 'baseline_development_search.csv').is_file():
    hs = pd.read_csv(OLD / 'baseline_development_search.csv')
    hs.to_csv(DATA / 'baseline_development_search.csv', index=False)
    rr=[]
    for name in ['AutoRec','AEMC-NE']:
        rr.append(r'\multicolumn{5}{l}{\textit{'+name+r'}}\\')
        for k in hs[hs.model==name].candidate.unique():
            row=[esc(k)]
            for ds in DSS:
                q=hs[(hs.dataset==ds)&(hs.model==name)&(hs.candidate==k)].iloc[0];mn=hs[(hs.dataset==ds)&(hs.model==name)].validation_RMSE.min()
                row +=[bolder(num(q.validation_RMSE),np.isclose(q.validation_RMSE,mn,atol=1e-10,rtol=0)),str(int(q.epoch))]
            rr.append(row)
    write('hpo',table('Development-only regularization/optimizer scans used to set reconstruction baseline configurations.','tab:hpo',['Candidate','100K val. RMSE','Epoch','1M val. RMSE','Epoch'],rr,size='small',foot='AutoRec candidates have width 500. AEMC-NE entries compare main and element penalties. These scores arise from the earlier development validation partition, not from the repeated test sets. Finite grids do not establish a global HPO optimum.'))
# Independent controls on single 100K cohort
rr=[]
for k in ['full','anchor','autorec','aemc']+MORE:
    q=sub('ml-100k',k,seeds=[9101])
    if q.empty:continue
    r=q.iloc[0];s=sub('ml-100k',k,'bank_shared',seeds=[9101]).iloc[0]
    rr.append([LABEL[k],num(r.RMSE),num(r.MAE),num(s.RMSE),num(s.MAE),num(r.selection_RMSE)])
write('extra_controls',table('Additional independent 100K local comparisons, matched to split 9101.','tab:controls',['Method','Base RMSE','Base MAE','Full RMSE','Full MAE','Selection RMSE'],rr,size='small',foot='These single-cohort BiasMF, SVD++ and BMC-ADMM results are not counted as five-split comparative estimates.'))
# Leverage audit
rr=[]
for ds in DSS:
    values=[]
    for f in sorted((W/'collected'/ds).glob('*/primary/report.json')):
        r=json.load(open(f))['anchor'];values.append(r)
    if values:
        rr.append([DS[ds],len(values),num(np.mean([r['leverage_mean'] for r in values]),7),num(np.mean([r['leverage_p95'] for r in values]),7),
                   num(max(r['leverage_max'] for r in values),6),num(np.mean([r['effective_df'] for r in values]),3)])
write('leverage',table('Conditional direct ridge leverage on the fold-excluded training design.','tab:lev',['Data','Splits','Mean $h_j$','Mean 95th pct.','Maximum $h_j$','Mean effective df'],rr,size='small',
       foot='Mean and 95th percentile are averaged over split designs; Maximum is the largest observed value over included split designs. This is not a bound on indirect history dependence.'))
# Reduced neural proposal - fully matched 20-split study with both datasets.
if (OLD / 'historical_summary.csv').is_file():
    old=pd.read_csv(OLD/'historical_summary.csv');old=old[old.version.astype(str)=='10.0.0'].copy()
    old['method']=old.method.replace({'Method7':'Neural proposal'})
    rr=[]
    for k in ['Neural proposal','AEMC-NE','AutoRec','BiasMF','MF','MBMF-F','MBMF-C','MBMF-N']:
        row=[k]
        for ds in DSS:
            for phase in ['primary','refit']:
                q=old[(old.dataset==ds)&(old.phase==phase)&(old.method==k)].iloc[0]
                row.append(num(q.test_RMSE_mean)+r'$\pm$'+num(q.test_RMSE_sd))
                row.append(num(q.test_MAE_mean))
        rr.append(row)
    # Separate tables to preserve font size
    rt=[]
    for ds in DSS:
        rows=[]
        for k in ['Neural proposal','AEMC-NE','AutoRec','BiasMF','MF','MBMF-F','MBMF-C','MBMF-N']:
            r=[k]
            for phase in ['primary','refit']:
                q=old[(old.dataset==ds)&(old.phase==phase)&(old.method==k)].iloc[0]
                r +=[num(q.test_RMSE_mean)+r'$\pm$'+num(q.test_RMSE_sd),num(q.test_MAE_mean)+r'$\pm$'+num(q.test_MAE_sd)]
            rows.append(r)
        rt.append(table(f'{DS[ds]} standalone neural-proposal/control study, 20 repeated native-response splits per condition.','tab:reduced_'+ds,['Predictor','Primary RMSE','Primary MAE','Refit RMSE','Refit MAE'],rows,size='small'))
    old.drop(columns=['version']).to_csv(DATA/'reduced_proposal_20split_summary.csv',index=False)
    ha=pd.read_csv(OLD/'historical_ablations.csv');ha=ha[ha.version.astype(str)=='10.0.0'].copy()
    rr=[]
    for _,x in ha.iterrows():
        name=x.ablation.split('__')[-1].replace('_',' ').capitalize()
        rr.append([DS[x.dataset],esc(name),num(x.test_RMSE),num(x.test_MAE),num(x.val_RMSE),str(int(x.best_epoch))])
    rt.append(table('Retrained component controls of the standalone neural proposal, split 4101.','tab:reduced_abl',['Dataset','Variant','RMSE','MAE','Selection RMSE','Epoch'],rr,size='small'))
    rt.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=.94\linewidth]{reduced_sensitivity.pdf}\caption{Development validation scans of objective weights and the standalone neural proposal. The labeled color bar encodes validation RMSE; smaller numerical values are preferable. These scans are not sensitivity analyses of the integrated predictor.}\label{fig:reduced_sens}\end{figure}')
    write('reduced_tables','\n'.join(rt))
# Development-cohort point comparison and frozen interventions
if (OLD / 'matched_metrics.csv').is_file():
    pilot=pd.read_csv(OLD/'matched_metrics.csv')
    pilot.model=pilot.model.replace({'BHE-CF+':'BHE-CF','BHE-CF':'Neural proposal'})
    # Pandas replacement applies simultaneously.
    pout=[]
    for ds in DSS:
        rr=[]
        for name in ['BHE-CF','AEMC-NE','AutoRec','Neural proposal','BiasMF-ALS','BiasMF-Adam','MBMF-F','MBMF-C','MBMF-N','Spectral-only']:
            row=[name]
            for phase in ['primary','refit']:
                q=pilot[(pilot.dataset==ds)&(pilot.phase==phase)&(pilot.model==name)]
                for mode in ['base','shared']:
                    for j in ['RMSE','MAE']:
                        row.append(num(q.iloc[0][mode+'_'+j]) if len(q) else '--')
            if len(row)==9:rr.append(row)
        pout.append(table(f'{DS[ds]} exploratory development-cohort point error. P and R represent Primary and the earlier smaller-monitor Refit.','tab:pilot_'+ds,['Model','P Base R','P Base M','P Shared R','P Shared M','R Base R','R Base M','R Shared R','R Shared M'],rr,size='scriptsize',
                  foot='R and M within metric labels denote RMSE and MAE. A dash indicates no compatible prediction in that condition. This common response design and Refit monitor schedule differ from the fresh study.'))
    pi=pd.read_csv(OLD/'augmented_interventions.csv')
    for ds in DSS:
        rr=[]
        for variant,label in [('full','Full predictor'),('anchor_only','Anchor only'),('zero_factor_delta','Zero factor deviation'),('zero_kernel_deltas','Zero kernel deviations'),('zero_factor_and_kernel','Zero factor + kernel')]:
            row=[label]
            for phase in ['primary','refit']:
                q=pi[(pi.dataset==ds)&(pi.phase==phase)&(pi.variant==variant)].iloc[0]
                row +=[num(q.RMSE),num(q.MAE)]
            rr.append(row)
        pout.append(table(f'{DS[ds]} frozen input perturbations on the development cohort (not retrained).','tab:pilot_int_'+ds,['Variant','Primary RMSE','Primary MAE','Refit RMSE','Refit MAE'],rr,size='small'))
    p=pd.read_csv(OLD/'probability_metrics.csv')
    rr=[]
    for ds in DSS:
        for k,l in [('max_entropy','Max entropy'),('full_nll','Learned shape / NLL'),('full_nll_rps','Learned shape / NLL+RPS'),('restricted_nll_rps','Restricted shape / NLL+RPS')]:
            q=p[(p.dataset==ds)&(p.model==k)].iloc[0]
            rr.append([DS[ds],l,num(q.NLL),num(q.RPS),num(q.mean_threshold_ECE),num(q.coverage_90,4),num(q.avg_interval_levels,3)])
    pout.append(table('Frozen-mean ordinal shape diagnostics on the development cohort.','tab:pilot_prob',['Dataset','Shape head','NLL','RPS','ECE','90\\% cov.','Levels'],rr,size='small'))
    write('pilot_tables','\n'.join(pout))
# Comprehensive comparison scope
scope=[
('BiasMF / SVD++','ratings, factors / exposure','Independent 100K controls'),
('MBMF-F/C/N','bounded magnitude factors','Standalone-proposal comparison'),
('BMC-ADMM','box-constrained completion','100K local reference'),
('AutoRec / AEMC-NE','profile / element reconstruction','Repeated point comparisons'),
('ReDa / DRPRA','ratings, dual representation','Literature; matched implementation absent'),
('HCRDa / SAPR','ratings with auxiliary attributes','Literature; information differs'),
('FSTDMF','feature transfer across domains','Literature; information differs'),
('TGEKBS','temporal graph and drift','Literature; prediction setting differs'),
('HCF-MFGB','factor, boosting, attributes','Literature; information differs'),
('Deep MMMF','nonlinear ordinal thresholds','Literature; output/metrics differ'),
('OrdRec-SVD++','personalized ordinal thresholds','Local 100K distribution reference'),
('CF-NADE-S','autoregressive ordinal distributions','Local factored item-direction structural control; reduced budget'),
('GC-MC','bipartite graph convolution','Literature; matched implementation absent'),
('Ridge / MLP / boosting','same spectral/kernel/factor bank','Repeated or matched controls'),
('BHE-CF','aligned bank, neural proposal, ordinal law','Repeated complete model')]
write('comparison_scope',table('Information and implementation scope of the literature and experiment comparisons.','tab:scope',['Approach','Representation / information','Evidence'],[[esc(a),esc(b),esc(c)] for a,b,c in scope],fmt='p{3.0cm}p{5.2cm}p{6.0cm}',size='small'))

# Additional numerical tables and plots in supplement.
supp=[]
for ds in DSS:
    ks=[k for k in ['full','anchor','stack','mlp','boost','als','autorec','aemc','anchor_no_kernel','anchor_no_factor','anchor_sl','spectral'] if len(sub(ds,k))]
    rr=[]
    for k in ks:
        q=sub(ds,k);row=[LABEL[k],len(q)]
        for mode in MODES:
            q0=sub(ds,k,mode);row +=[num(q0.RMSE.mean()),num(q0.MAE.mean())]
        rr.append(row)
    supp.append(table(f'{DS[ds]} complete Primary response-mode summary, including clip-only and reduced-bank controls.','tab:all_'+ds,['Method','$n$','Base R','Base M','Clip R','Clip M','SL R','SL M','Full R','Full M'],rr,size='scriptsize',
      foot='R = RMSE, M = MAE. Modes for each row use identical split IDs. Comparison blocks in the article use identical split sets, including the smaller independent-reconstruction subset on 1M.'))
# Complete per-mode Refit cells (same response population).
for ds in DSS:
    rr=[]
    for k in ['full','anchor','stack','als','autorec','aemc']:
        q=sub(ds,k,phase='refit',seeds=[9101])
        if q.empty:continue
        row=[LABEL[k]]
        for mo in MODES:
            t=sub(ds,k,mo,'refit',[9101])
            row.extend([num(t.RMSE.iloc[0]),num(t.MAE.iloc[0])])
        rr.append(row)
    if rr:supp.append(table(f'{DS[ds]} role-matched Refit: complete response-mode results (split 9101).','tab:refit_all_'+ds,['Method','Base R','Base M','Clip R','Clip M','SL R','SL M','Full R','Full M'],rr,size='scriptsize'))
# Paired change values for the role-matched refit figure.
refit_change_rows=[]
for ds in DSS:
    for k in ['full','anchor','autorec','aemc','als']:
        for mo in ['base','shared','bank_shared']:
            p0=sub(ds,k,mo,'primary',[9101]);p1=sub(ds,k,mo,'refit',[9101])
            if p0.empty or p1.empty:continue
            for metric in ['RMSE','MAE']:
                x=float(p0.iloc[0][metric]);y=float(p1.iloc[0][metric])
                refit_change_rows.append(dict(dataset=ds,split=9101,estimator=LABEL[k],code=k,mode=MODE[mo],metric=metric,primary=x,refit=y,change=y-x))
refit_changes=pd.DataFrame(refit_change_rows)
refit_changes.to_csv(DATA/'refit_differences.csv',index=False)
supp.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=.96\linewidth]{refit_changes.pdf}\caption{Paired Refit minus Primary error on split 9101. Negative entries indicate error reduction; positive entries indicate deterioration. The test, response-fit and response-hold populations are identical across phases. Values are in thousandths of a rating unit, and identical color scaling is used for both datasets.}\label{fig:refit_changes}\end{figure}')
# Per-split exact values principal methods.
for ds in DSS:
    rows=[]
    for s in sorted(seeds(ds,'full')):
        for k in ['full','anchor','stack','mlp','boost','autorec','aemc']:
            d=sub(ds,k,seeds=[s])
            if len(d):r=d.iloc[0];rows.append([s,LABEL[k],num(r.RMSE),num(r.MAE),num(r.selection_RMSE),num(r.P95AE,4),num(r.selected_epoch,0)])
    supp.append(table(f'{DS[ds]} exact Primary Base results for the principal point estimators.','tab:split_'+ds,['Split','Method','RMSE','MAE','Selection RMSE','95th pct. AE','Epoch'],rows,size='scriptsize'))
# Probability proper scores conditional bootstrap on split 9101 (not repeated variance)
rr=[]
for ds in DSS:
    q=ppair[(ppair.dataset==ds)&(ppair.phase=='primary')&(ppair.split==9101)&(ppair.base=='full')]
    for k in ['max_entropy','hard_linear','single_shape','soft_mean','proportional_odds','free_softmax']:
        vals=[q[(q.other==k)&(q.metric==v)] for v in ['NLL','RPS']]
        if any(z.empty for z in vals):continue
        row=[DS[ds],HEAD[k]]
        for z in vals:
            r=z.iloc[0];row.append(f"{sign(r.difference)} [{sign(r.lo)}, {sign(r.hi)}]")
        rr.append(row)
supp.append(table('User-cluster conditional 95\\% intervals, member shape minus comparator on split 9101.','tab:prob_pair',['Data','Comparator',r'$\Delta$NLL [95\% interval]',r'$\Delta$RPS [95\% interval]'],rr,size='scriptsize'))
rows=[]
for ds in DSS:
    sp=prob_sets(ds);q=prob_block(ds,sp)
    for h in ['max_entropy','hard_linear','soft_mean','free_softmax','proportional_odds','single_shape','member_shape']:
        t=q[q['head']==h]
        if not t.empty:rows.append([DS[ds],HEAD[h],len(t),num(t.parameters.mean(),0),num(t.fit_sec.mean(),2),num(t.max_constraint_error.max(),8)])
supp.append(table('Portable and neural distribution-head cost and mean discrepancies.','tab:head_cost',['Data','Head','$n$','Parameters','Fit/eval s','Max mean gap'],rows,size='small',foot='The maximum gap is measured against the prescribed interior mean. Hard heads constrain it; unconstrained heads may move it. Time includes generation of test laws and is indicative under concurrent CPU workloads.'))
# Runtime head counts and approximate model size
rr=[]
for ds in DSS:
    for k in ['full','anchor','stack','mlp','boost','autorec','aemc']:
        q=sub(ds,k)
        if q.empty:continue
        r=[DS[ds],LABEL[k],len(q),num(q.fit_sec.mean(),2),num(q.bank_sec.mean(),1) if k in CORE else '0',
           num(q.parameters.mean(),0) if k!='boost' else 'trees',num(q.bank_buffer_bytes.mean()/2**20,2) if k in CORE else '0']
        rr.append(r)
supp.append(table('Indicative CPU wall time and parameter/buffer accounting.','tab:cost',['Data','Method','$n$','Head s','Bank s','Head parameters','Bank MiB'],rr,size='small',
    foot='Bank time is a common setup cost for all bank-based predictors; raw independent autoencoders do not use it. Head time excludes common bank setup (and the small ridge setup for anchor and bank-MLP). Bank MiB counts persistent tensor buffers, not temporary SVD, dense kernels or cache peak memory. Concurrent jobs affect elapsed time. Gradient boosting is described by its tree configuration, not neural parameter count.'))
# Shape metrics / selected epochs and budget checks
rr=[]
for ds in DSS:
    for k in ['full','autorec','aemc']:
        q=sub(ds,k)
        if q.empty:continue
        rr.append([DS[ds],LABEL[k],len(q),num(q.selected_epoch.min(),0),num(q.selected_epoch.max(),0),num(q.epoch_cap.max(),0),
                   int((q.selected_epoch==q.epoch_cap).sum())])
supp.append(table('Point checkpoint selection audit.','tab:epoch',['Data','Method','$n$','Min epoch','Max epoch','Cap','At cap'],rr,size='small'))
# Paired split descriptive contrasts, no i.i.d. split inference.
rows=[]
for ds in DSS:
    for k in ['anchor','stack','mlp','boost','autorec','aemc']:
        dr=diff(ds,k,'RMSE');dm=diff(ds,k,'MAE')
        if dr.empty:continue
        rows.append([DS[ds],LABEL[k],len(dr),sign(dr.mean())+(r'$\pm$'+num(dr.std()) if len(dr)>1 else ''),int((dr<0).sum()),sign(dm.mean())+(r'$\pm$'+num(dm.std()) if len(dm)>1 else ''),int((dm<0).sum())])
supp.append(table('Paired differences over common Primary partitions (BHE-CF minus control).','tab:split_deltas',['Data','Comparator','$n$',r'$\Delta$RMSE (mean $\pm$ SD)','Wins',r'$\Delta$MAE (mean $\pm$ SD)','Wins'],rows,size='scriptsize',foot='A win means negative paired difference. Repeated partitions overlap on one corpus, so SD describes split and fitting variation; no independent-sample significance test is implied.'))
rows=[]
for ds in DSS:
    for k in ['full','anchor','mlp','boost','autorec','aemc']:
        q=resp[(resp.dataset==ds)&(resp.phase=='primary')&(resp.code==k)]
        if q.empty:continue
        row=[DS[ds],LABEL[k]]
        for mode in ['shared','bank_shared']:
            t=q[q['mode']==mode]
            n=len(t);accepted=int(t.status.astype(str).str.contains('ACCEPTED').sum())
            row.extend([f'{accepted}/{n}',num(t.hold_candidate_RMSE.mean()-t.hold_raw_RMSE.mean())])
        rows.append(row)
supp.append(table('Independent response acceptance and mean candidate hold RMSE change.','tab:acceptance',['Data','Predictor','SL accepted','SL hold change','Full accepted','Full hold change'],rows,size='small',foot='Counts refer to the Primary comparison subset for each estimator. A response can be refused even when a candidate fit exists. The hold differences compare the candidate before acceptance with the frozen forecast.'))
inf=[]
for f in sorted((W/'inference').glob('*.json')):
    o=json.load(open(f));inf.append(o)
if not inf and (OLD/'inference_cpu.csv').is_file():
    inf=pd.read_csv(OLD/'inference_cpu.csv').to_dict('records')
if inf:
    inf=pd.DataFrame(inf);inf.to_csv(DATA/'inference_cpu.csv',index=False)
    rows=[]
    for _,r in inf.iterrows():
        rows.append([DS[r.dataset],LABEL[r.code],f'{int(r.pairs):,}',num(r.cold_sec,3),num(r.warm_sec,3),num(r.process_peak_rss_MiB,1),num(r.increase_over_preinference_highwater_MiB,1)])
    supp.append(table('Cold and repeated point-inference audit on the fixed development cohort. One Torch/BLAS thread per process.','tab:infer',['Data','Method','Pairs','Cold s','Warm s','Peak RSS MiB','Highwater rise'],rows,size='scriptsize',foot='The cold pass includes lazy history/kernel and inference caches; warm seconds are the median of two repeated passes. Checkpoint loading and training are excluded. RSS is process highwater including dependencies/data; highwater rise is the increase after model loading. Background jobs shared the CPU, so these measurements are indicative, not an isolated hardware benchmark.'))
sb=load('**/shape_budget.csv',W/'runs')
if not sb.empty:
    sb.to_csv(DATA/'shape_budget_sensitivity.csv',index=False)
    rows=[]
    for _,r in sb.iterrows():
        old=prob[(prob.dataset==r.dataset)&(prob.split==r.split)&(prob.phase=='primary')&(prob.base=='full')&(prob['head']==r['head'])].iloc[0]
        rows.append([HEAD[r['head']],num(old.NLL),num(r.NLL),num(old.RPS),num(r.RPS),str(int(r.selected_epoch)),num(r.hold_objective)])
    supp.append(table('Hold-motivated shape-training budget diagnostic on 1M, split 9101.','tab:shape_budget',['Head','80-cap NLL','240-cap NLL','80-cap RPS','240-cap RPS','Epoch','Hold loss'],rows,size='small',foot='Both principal neural shape heads reached the 80-epoch cap on this split. The separate extension to 240 keeps the means and objective unchanged, selects epochs on hold, and retains the original 80-cap findings. This single-cohort budget diagnostic is exploratory.'))

supp.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=.96\linewidth]{shared_comparison.pdf}\caption{Mean paired BHE-CF minus reconstruction-control differences for identical splits under Base, Shared-SL and Shared-Full. The stronger shared treatment can reverse an intrinsic ranking.}\label{fig:shared_cmp}\end{figure}')
if (W/'anchor_sensitivity.csv').exists():
    sens0=pd.read_csv(W/'anchor_sensitivity.csv');sens0.to_csv(DATA/'anchor_validation_sensitivity.csv',index=False)
    supp.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=.94\linewidth]{anchor_sensitivity.pdf}\caption{Validation-only response of the ridge anchor to its training regularization, with the fixed study penalty marked. No alternative is selected by TEST. Mean and sample SD across the available partitions are shown.}\label{fig:anchor_hpo}\end{figure}')
supp.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=.94\linewidth]{training_curves.pdf}\caption{Selection RMSE trajectories of independent point fits. The selected checkpoint, not the final budget boundary, defines the frozen forecast.}\label{fig:training}\end{figure}')
supp.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=.96\linewidth]{reliability.pdf}\caption{Threshold reliability for ordinal laws derived from BHE-CF. Bin estimates are pooled descriptively within dataset; marker area is proportional to the number of predictions.}\label{fig:reliability}\end{figure}')
supp.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=.94\linewidth]{variance_calibration.pdf}\caption{Squared-error and predicted-variance summaries of member-shape forecasts. Bins share a scale but do not identify distinct sources of uncertainty.}\label{fig:variance}\end{figure}')
write('supp_fresh_tables','\n'.join(supp))

# Polished figures with accessible palette, vector PDFs & 300 dpi PNGs.
mpl.rcParams.update({'font.size':9.1,'axes.titlesize':10.6,'axes.labelsize':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.22,'grid.linewidth':.55,
 'legend.frameon':False,'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':.08,'figure.facecolor':'white','axes.facecolor':'white'})
C={'full':'#236B91','anchor':'#7D8994','mlp':'#45A19C','boost':'#D18744','stack':'#7E65A8','autorec':'#D95F59','aemc':'#B38C38',
   'member_shape':'#236B91','single_shape':'#45A19C','hard_linear':'#7E65A8','max_entropy':'#A5A9B0','soft_mean':'#D18744','free_softmax':'#D95F59','proportional_odds':'#809B41'}
def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'));fig.savefig(FIG/(name+'.png'),dpi=300);plt.close(fig)
# Accuracy difference per-partition (no fake standard errors)
fig,axs=plt.subplots(2,2,figsize=(10.4,5.6),sharex='col',layout='constrained')
for c,ds in enumerate(DSS):
    for r,metric in enumerate(['RMSE','MAE']):
        ax=axs[r,c];ax.axhline(0,color='#69737E',lw=.85)
        for k in ['anchor','mlp','boost','autorec','aemc']:
            z=diff(ds,k,metric);
            if len(z):ax.plot(z.index,z.values*1000,'o-',lw=1.2,ms=4.2,color=C[k],label=LABEL[k])
        ax.set_title(DS[ds]+' | '+metric,loc='left',weight='bold');ax.set_ylabel(r'$10^3\,(\mathrm{BHE\!\!-!\!CF}-\mathrm{control})$')
        ax.set_xticks(sorted(seeds(ds,'full')));ax.set_xticklabels(sorted(seeds(ds,'full')))
        if r==1:ax.set_xlabel('Split seed (matched pairs)')
h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,ncol=5,loc='outside lower center',fontsize=9)
save(fig,'paired_splits')
# Common-response reversal: mean matched paired gaps.
fig,axs=plt.subplots(2,2,figsize=(9.9,5.35),layout='constrained',sharex=True)
for c,ds in enumerate(DSS):
    for r,metric in enumerate(['RMSE','MAE']):
        ax=axs[r,c];ax.axhline(0,c='#69737E',lw=.85)
        for j,k in enumerate(['autorec','aemc']):
            vals=[diff(ds,k,metric,mode) for mode in ['base','shared','bank_shared']]
            if all(len(z) for z in vals):
                pos=np.arange(3)+(j-.5)*.17
                ax.plot(pos,[1000*z.mean() for z in vals],marker='o',ms=4.5,lw=1.4,color=C[k],label=f'{LABEL[k]} (n={len(vals[0])})')
                for x,z in zip(pos,vals):ax.scatter([x]*len(z),1000*z.values,s=12,alpha=.32,color=C[k])
        ax.set_title(DS[ds]+' | '+metric,loc='left',weight='bold');ax.set_ylabel('BHE-CF − control (× 1,000)');ax.set_xticks(range(3),['Base','Shared-SL','Shared-Full']);ax.legend(fontsize=8.4)
save(fig,'shared_comparison')
if (W/'anchor_sensitivity.csv').exists():
    ss0=pd.read_csv(W/'anchor_sensitivity.csv')
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.3),layout='constrained')
    for ax,ds in zip(axs,DSS):
        q=ss0[ss0.dataset==ds];z=q.groupby('penalty').selection_RMSE.agg(['mean','std'])
        ax.errorbar(z.index,z['mean'],yerr=z['std'].fillna(0),fmt='o-',lw=1.3,c=C['anchor'],capsize=2.7)
        d=q[q.fixed_default].penalty.iloc[0];ax.axvline(d,c=C['full'],ls='--',label='Fixed study penalty');ax.set_xscale('log')
        ax.set_title(DS[ds],loc='left',weight='bold');ax.set_xlabel('Ridge penalty');ax.set_ylabel('Selection RMSE');ax.legend(fontsize=8)
    save(fig,'anchor_sensitivity')
# Refit paired changes: annotated common-scale heatmap.
from matplotlib.colors import TwoSlopeNorm
keys=['full','anchor','autorec','aemc','als']
cols=[(mode,metric) for metric in ['RMSE','MAE'] for mode in ['Base','Shared-SL','Shared-Full']]
lim=max(.5,1000*float(refit_changes.change.abs().max()))
norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
fig,axs=plt.subplots(1,2,figsize=(10.7,3.85),layout='constrained',sharey=True)
for ax,ds in zip(axs,DSS):
    z=np.full((len(keys),len(cols)),np.nan)
    q=refit_changes[refit_changes.dataset==ds]
    for i,k in enumerate(keys):
        for j,(mode,metric) in enumerate(cols):
            r=q[(q.code==k)&(q['mode']==mode)&(q.metric==metric)]
            if not r.empty:z[i,j]=1000*r.change.iloc[0]
    im=ax.imshow(z,aspect='auto',cmap='RdBu_r',norm=norm)
    ax.set_xticks(range(len(cols)),['Base\nRMSE','SL\nRMSE','Full\nRMSE','Base\nMAE','SL\nMAE','Full\nMAE'])
    ax.set_yticks(range(len(keys)),[LABEL[k] for k in keys])
    ax.set_title(DS[ds]+' | Refit − Primary',loc='left',weight='bold')
    ax.axvline(2.5,c='white',lw=2)
    for i in range(len(keys)):
        for j in range(len(cols)):
            if np.isfinite(z[i,j]):ax.text(j,i,f'{z[i,j]:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(z[i,j])>lim*.62 else '#1c2936')
    ax.grid(False)
fig.colorbar(im,ax=axs,label='Error change × 1,000',shrink=.86,pad=.035)
save(fig,'refit_changes')
# Paired forest on split 9101
fig,axs=plt.subplots(2,2,figsize=(10.4,5.5),layout='constrained')
for c,ds in enumerate(DSS):
    for r,metric in enumerate(['RMSE','MAE']):
        ax=axs[r,c];ax.axvline(0,color='#738091',lw=.8);q=pairs[(pairs.dataset==ds)&(pairs.split==9101)&(pairs.phase=='primary')&(pairs['mode']=='base')&(pairs.metric==metric)]
        ks=[k for k in ['anchor','mlp','boost','autorec','aemc'] if k in q.code.values]
        for j,k in enumerate(ks):
            t=q[q.code==k].iloc[0];ax.errorbar(t.difference*1000,j,xerr=[[max(0,(t.difference-t.lo)*1000)],[max(0,(t.hi-t.difference)*1000)]],fmt='o',color=C[k],capsize=3,lw=1.35,ms=4.5)
        ax.set_yticks(range(len(ks)),[LABEL[k] for k in ks]);ax.invert_yaxis();ax.set_title(DS[ds]+' | '+metric,loc='left',weight='bold');ax.set_xlabel('Difference × 1,000 (95% user-cluster interval)')
save(fig,'conditional_intervals')
# Mechanistic controls paired delta on 100k
q=sub('ml-100k',seeds=[9101]);keys=[k for k in ['anchor','mlp','boost']+ABL if k in q.code.values]
fig,axs=plt.subplots(1,2,figsize=(10.4,5.7),layout='constrained',sharey=True)
for ax,met in zip(axs,['RMSE','MAE']):
    vals=np.array([float(q[q.code==k][met].iloc[0]-r0[met])*1000 for k in keys]);ax.barh(np.arange(len(keys)),vals,color=np.where(vals>0,'#C67461','#418E92'),height=.66);ax.axvline(0,c='#5A6570',lw=.9);ax.set_title(met+' difference',loc='left',weight='bold');ax.set_xlabel('Variant − BHE-CF (× 1,000)');ax.set_yticks(np.arange(len(keys)),[LABEL[k] for k in keys])
axs[0].invert_yaxis();save(fig,'retrained_ablation')
# Bank contribution and cost; no axis exaggeration for absolute errors
fig,axs=plt.subplots(2,2,figsize=(10.4,5.7),layout='constrained')
for c,ds in enumerate(DSS):
    ss=intersection(ds,['full','anchor','stack','mlp','als']);k0=['anchor_sl','anchor_no_kernel','anchor_no_factor','anchor','full']
    arr=[mean(ds,k,'RMSE',ss=ss) for k in k0];ax=axs[0,c];ax.barh(np.arange(len(k0)),np.array(arr)*1000,color=['#A9B6C2','#7E9DAA','#7E9DAA','#7D8994','#236B91']);ax.set_yticks(range(len(k0)),[LABEL[k] for k in k0]);ax.invert_yaxis();ax.set_xlim(min(arr)*1000-7,max(arr)*1000+8);ax.set_xlabel('RMSE × 1,000 (truncated axis)');ax.set_title(DS[ds]+' | Ridge evidence',loc='left',weight='bold')
    for j,v in enumerate(arr):ax.text(v*1000+.7,j,f'{v:.5f}',va='center',fontsize=8.5)
    ax=axs[1,c]
    for k in ['full','anchor','stack','mlp','boost','autorec','aemc']:
        q0=sub(ds,k,seeds=ss if set(ss)<=seeds(ds,k) else None)
        if q0.empty:continue
        t=q0.fit_sec.mean();r=q0.RMSE.mean()
        ax.scatter(max(.005,t),r,s=40,color=C.get(k,'#909AAA'),label=LABEL[k],zorder=3)

    ax.set_xscale('log');ax.set_xlabel('Incremental head seconds (log)');ax.set_ylabel('RMSE');ax.set_title(DS[ds]+' | Accuracy / head cost',loc='left',weight='bold')
h,l=axs[1,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=4,fontsize=8.5)
save(fig,'evidence_cost')
# Distributional coverage vs interval size
fig,axs=plt.subplots(2,2,figsize=(10.4,5.4),layout='constrained')
for c,ds in enumerate(DSS):
    q=cov[(cov.dataset==ds)&(cov.phase=='primary')&(cov.base=='full')]
    for r,metric in enumerate(['coverage','interval_levels']):
        ax=axs[r,c]
        for k in ['max_entropy','member_shape','single_shape','hard_linear','soft_mean','free_softmax','proportional_odds']:
            d=q[q['head']==k].groupby('nominal')[metric].mean()
            if len(d):ax.plot(d.index*100,d.values*(100 if r==0 else 1),'o-',ms=3.8,lw=1.25,color=C[k],label=HEAD[k])
        if r==0:ax.plot([50,95],[50,95],'--',color='#A0A0A0',lw=.9)
        ax.set_title(DS[ds]+' | '+('Coverage' if r==0 else 'Interval width'),loc='left',weight='bold');ax.set_ylabel('Coverage (%)' if r==0 else 'Included rating levels');ax.set_xlabel('Nominal central interval (%)');ax.set_xticks([50,80,90,95])
h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,ncol=4,loc='outside lower center',fontsize=8.4)
save(fig,'coverage')
# Reliability threshold curves: select three heads, weighted pooled counts.
fig,axs=plt.subplots(2,4,figsize=(11.0,5.3),layout='constrained',sharex=True,sharey=True)
for r,ds in enumerate(DSS):
    q=rel[(rel.dataset==ds)&(rel.phase=='primary')&(rel.base=='full')]
    for col,thr in enumerate(range(1,5)):
        ax=axs[r,col];ax.plot([0,1],[0,1],'--',c='#9AA5AE',lw=.75)
        for k in ['max_entropy','member_shape','hard_linear']:
            df=q[(q['head']==k)&(q.threshold==thr)].copy()
            if df.empty:continue
            df['f']=df.forecast*df.n;df['o']=df.observed*df.n;df=df.groupby('bin')[['f','o','n']].sum()
            ax.plot(df.f/df.n,df.o/df.n,color=C[k],lw=1);ax.scatter(df.f/df.n,df.o/df.n,s=8+38*df.n/df.n.max(),color=C[k],label=HEAD[k])
        ax.set_title(DS[ds]+f' | $Y\\leq {thr}$',fontsize=9.7,loc='left');ax.set_xlim(-.015,1.015);ax.set_ylim(-.015,1.015);ax.set_aspect('equal',adjustable='box')
        if r==1:ax.set_xlabel('Predicted CDF')
        if col==0:ax.set_ylabel('Observed frequency')
h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=3,fontsize=9)
save(fig,'reliability')
fig,axs=plt.subplots(1,2,figsize=(9.5,3.35),layout='constrained')
for ax,ds in zip(axs,DSS):
    q=spread[(spread.dataset==ds)&(spread.phase=='primary')&(spread.base=='full')&(spread['head']=='member_shape')].copy()
    q['v']=q.mean_variance*q.pairs;q['e']=q.MSE*q.pairs;q=q.groupby('low')[['v','e','pairs']].sum()
    ax.scatter(q.v/q.pairs,q.e/q.pairs,s=14+110*q.pairs/q.pairs.max(),c=C['full'],alpha=.85)
    ax.plot(q.v/q.pairs,q.e/q.pairs,c=C['full'],lw=1)
    limit=max(2.2,float(np.max([q.v/q.pairs,q.e/q.pairs]))*1.06);ax.plot([0,limit],[0,limit],'--',c='#8A959F');ax.set_xlim(0,limit);ax.set_ylim(0,limit);ax.set_title(DS[ds],loc='left',weight='bold');ax.set_xlabel('Predictive variance');ax.set_ylabel('Observed squared error')
save(fig,'variance_calibration')
# Rating and support contrasts
fig,axs=plt.subplots(2,3,figsize=(11,5.5),layout='constrained')
for r,ds in enumerate(DSS):
    for c,stype in enumerate(['rating','user support','item support']):
        ax=axs[r,c];q=strata[(strata.dataset==ds)&(strata.phase=='primary')&(strata.code=='anchor')&(strata.stratum==stype)].copy();q['delta']=q.MAE_full-q.MAE_comp
        labs=['1','2','3','4','5'] if stype=='rating' else ['0-20','20-50','50-100','100-10000']
        d=q.groupby('group').delta.mean().reindex(labs)
        ax.bar(range(len(d)),d.values*1000,color=np.where(d.values<0,'#418E92','#C67461'));ax.axhline(0,lw=.8,c='#69737E');ax.set_xticks(range(len(d)),labs if stype=='rating' else ['<20','20–49','50–99','≥100']);ax.set_title(DS[ds]+' | '+stype,loc='left',weight='bold');ax.set_ylabel('Δ MAE × 1,000')
save(fig,'support_and_bias')
# Selection training curves
fig,axs=plt.subplots(1,2,figsize=(10.0,3.5),layout='constrained')
for ax,ds in zip(axs,DSS):
    for path in sorted((W/'collected'/ds).glob('*/primary/report.json')):
        s=int(path.parts[-3]);r=json.load(open(path))['full'];h=pd.DataFrame(r['history'])
        key=next((k for k in ['val_RMSE','val_rmse','selection_RMSE','RMSE'] if k in h.columns),None)
        if key is None:continue
        z=h[h[key].notna()];ax.plot(z.epoch,z[key],lw=1.1,alpha=.8,label=str(s));ax.scatter([r['selected_epoch']],[r['selection']],s=21)
    ax.set_title(DS[ds],loc='left',weight='bold');ax.set_xlabel('Epoch');ax.set_ylabel('Selection RMSE');ax.legend(title='Split',fontsize=8,ncol=2)
save(fig,'training_curves')
# Reduced model objective scan
if (OLD / 'historical_loss_validation.csv').is_file():
    lc=pd.read_csv(OLD/'historical_loss_validation.csv');lc=lc[lc.version.astype(str)=='10.0.0']
    fig,axs=plt.subplots(1,2,figsize=(10.2,3.7),layout='constrained')
    for ax,ds in zip(axs,DSS):
        q=lc[lc.dataset==ds].copy()
        if q.empty:ax.set_axis_off();continue
        # Separate alpha/beta sweeps; color by score, all observed candidates.
        sc=ax.scatter(q.alpha,q.beta,c=q.val_RMSE,cmap='viridis_r',s=65,edgecolor='white',linewidth=.4);fig.colorbar(sc,ax=ax,label='Validation RMSE',shrink=.84)
        ax.set_xlabel('Prediction loss weight');ax.set_ylabel('Auxiliary loss weight');ax.set_title(DS[ds],loc='left',weight='bold')
    save(fig,'reduced_sensitivity')
# Article's findings as publication prose, with actual data.
n100=len(seeds('ml-100k','full'));n1=len(seeds('ml-1m','full'))
S100=sorted(seeds('ml-100k','full'));S1=sorted(seeds('ml-1m','full'))
ns=f"{n100} on 100K and {n1} on 1M"
rep=(f"{n100} partitions per dataset" if n100==n1 else f"{n100} partitions on 100K and {n1} on 1M")
A100=diff('ml-100k','anchor','RMSE');M100=diff('ml-100k','anchor','MAE')
A1=diff('ml-1m','anchor','RMSE');M1=diff('ml-1m','anchor','MAE')
n1ss=intersection('ml-1m',['full','anchor','autorec','aemc'])
nprob1=len(prob_sets('ml-1m'));nprob0=len(prob_sets('ml-100k'))
fullR100=num(mean('ml-100k','full'));fullM100=num(mean('ml-100k','full','MAE'))
fullR1=num(mean('ml-1m','full'));fullM1=num(mean('ml-1m','full','MAE'))
p0=prob_block('ml-100k',prob_sets('ml-100k'));p1=prob_block('ml-1m',prob_sets('ml-1m'))
def Pm(q,k,met):return q[q['head']==k][met].mean()
abs_text=(f"Across {rep}, the complete point estimator obtains mean Base RMSE/MAE of {fullR100}/{fullM100} and {fullR1}/{fullM1}, respectively. "
          f"On 100K the ridge anchor is stronger in RMSE, while the ensemble reduces absolute error by {abs(M100.mean()):.5f}; on 1M the mean difference from the anchor is {sign(A1.mean())} RMSE and {sign(M1.mean())} MAE. "
          "Learned fixed-mean distributions improve substantially on maximum entropy without moving the point forecast; simpler constrained heads remain competitive.")
write('study_numbers',r'\newcommand{\AbstractResults}{'+abs_text+'}')
res=r"""\section{Results}
\label{sec:results}
\subsection{Primary performance under equal information}
"""
res+=f"The complete-model Primary study uses {rep}, with matched comparison blocks in Tables~\\ref{{tab:ml-100k}} and \\ref{{tab:ml-1m}}. The 100K seeds are {', '.join(map(str,S100))}; the 1M seeds are {', '.join(map(str,S1))}. Given different fitting costs, each independently trained reconstruction comparison uses its designated matched subset; the evidence-matched point controls use the full primary comparison set. Results are not pooled across unlike splits. The reduced neural-proposal study and the development cohort are reported only in the supplement."
res+=r"\input{tables/ml_100k}\input{tables/ml_1m}"+"\n"
res+=f"On 100K, the complete model reduces Base RMSE relative to AutoRec by {abs(diff('ml-100k','autorec','RMSE').mean()):.5f} and AEMC-NE by {abs(diff('ml-100k','aemc','RMSE').mean()):.5f}, with lower MAE in every matched split. However, the ridge itself attains mean RMSE {num(mean('ml-100k','anchor'))}, and the MLP and boosted regressor achieve {num(mean('ml-100k','mlp'))} and {num(mean('ml-100k','boost'))}. The full model has higher RMSE than the anchor in {int((A100>0).sum())}/{len(A100)} partitions, while its MAE is lower in {int((M100<0).sum())}/{len(M100)}. The full predictor must therefore not be credited with the entire gain over the independent reconstruction models. Much of the RMSE advantage is supplied by the evidence bank and its low-dimensional regression."
sfull=mean('ml-100k','full','RMSE','bank_shared');sb=mean('ml-100k','aemc','RMSE','bank_shared');sa=mean('ml-100k','autorec','RMSE','bank_shared')
res+=f" With the full shared response bank, the average RMSEs of BHE-CF, AutoRec and AEMC-NE narrow to {sfull:.5f}, {sa:.5f} and {sb:.5f}. This is practically a tie at the aggregate scale of the shared-treatment study, not evidence of a large architecture-specific advantage. MAE remains lower for BHE-CF on average. "
res+=f"On 1M, the mean RMSE of BHE-CF is {fullR1}; the matched ridge difference is {sign(A1.mean())}, and the matched MAE difference is {sign(M1.mean())}. In {int((A1<0).sum())} of {len(A1)} matched partitions, the full point model reduces RMSE relative to the anchor. The effect on MAE is directionally favorable in {int((M1<0).sum())} of {len(M1)} partitions."
if len(intersection('ml-1m',['full','boost'])):
    ss=intersection('ml-1m',['full','boost']);r=diff('ml-1m','boost','RMSE',ss=ss);a=diff('ml-1m','boost','MAE',ss=ss)
    res+=f" The evidence-matched boosting control attains {num(mean('ml-1m','boost',ss=ss))} RMSE and {num(mean('ml-1m','boost','MAE',ss=ss))} MAE. The average BHE-CF differences are {sign(r.mean())} and {sign(a.mean())}, respectively, reinforcing the distinction between point objectives."
if n1ss:
    res+=f" In the {len(n1ss)}-split independent-reconstruction block, Base RMSEs of BHE-CF, AutoRec and AEMC-NE are {num(mean('ml-1m','full',ss=n1ss))}, {num(mean('ml-1m','autorec',ss=n1ss))} and {num(mean('ml-1m','aemc',ss=n1ss))}; under Shared-Full they are {num(mean('ml-1m','full',mode='bank_shared',ss=n1ss))}, {num(mean('ml-1m','autorec',mode='bank_shared',ss=n1ss))} and {num(mean('ml-1m','aemc',mode='bank_shared',ss=n1ss))}. This comparison indicates how much of the remaining difference survives identical access to the bank."
    r=diff('ml-1m','aemc','RMSE','bank_shared',n1ss);a=diff('ml-1m','aemc','MAE','bank_shared',n1ss)
    if r.mean()>0:res+=f" In particular, Shared-Full AEMC-NE has lower mean RMSE (BHE-CF minus AEMC-NE {sign(r.mean())})"+(f" and lower mean MAE ({sign(a.mean())})" if a.mean()>0 else "")+". Equal access to the rich evidence can therefore reverse the native ranking. The full architecture is not a dominant predictor under this shared response treatment."
if not n1ss:
    ss=intersection('ml-1m',['full','autorec'])
    if ss:
        res+=f" In the {len(ss)}-split AutoRec comparison, Base RMSE is {num(mean('ml-1m','full',ss=ss))} for BHE-CF and {num(mean('ml-1m','autorec',ss=ss))} for AutoRec. AEMC-NE is included in the separate development comparisons when a corresponding complete fresh fit is not available."
res+=r"""
\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{paired_splits.pdf}
\caption{Matched Base error differences, BHE-CF minus each control, over the Primary partitions. Below zero favors BHE-CF. Each point is an actual held-out split outcome; lines aid visual tracking and imply no time trend.}
\label{fig:split}
\end{figure}
\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{conditional_intervals.pdf}
\caption{Paired user-cluster bootstrap intervals on split 9101. These 95\% intervals condition on the fitted predictions and do not measure training-seed variability.}
\label{fig:conditional}
\end{figure}
Figure~\ref{fig:split} retains each split contrast rather than averaging away changes in rank. Figure~\ref{fig:conditional} illustrates the conditional paired uncertainty. The two forms of evidence answer different questions: a small interval within a fixed test cohort does not establish a stable ranking of freshly trained neural models. The complete per-split numbers, range-only projection and response acceptance records are provided in the companion results.
\FloatBarrier
\subsection{Which components matter?}
\input{tables/ablation}
"""
def delta_abl(k,j='RMSE'):return float(sub('ml-100k',k,seeds=[9101]).iloc[0][j]-r0[j])
res+=f"Table~\\ref{{tab:ablation}} and Fig.~\\ref{{fig:abl}} isolate the complete architecture on the same 100K split. Removing the kernel and refitting increases RMSE by {delta_abl('no_kernel'):.5f} and MAE by {delta_abl('no_kernel','MAE'):.5f}. Removing the factor channel changes RMSE by {sign(delta_abl('no_factor'))}; thus its marginal contribution in this cohort is not established by this single retrained comparison. Across the repeated 100K partitions, the reduced ridge without kernels has mean RMSE {num(mean('ml-100k','anchor_no_kernel'))} versus {num(mean('ml-100k','anchor'))} for the complete ridge. This separate controlled result corroborates the importance of the kernel evidence without relying on neural changes."
res+=f" The decoder-only and fixed-radii variants have RMSE changes {sign(delta_abl('decoder'))} and {sign(delta_abl('fixed_radii'))}, respectively. Neither supports a claim that adaptive geometry is necessary for low RMSE on 100K. A single member changes MAE by {sign(delta_abl('one_member','MAE'))}, whereas omitting proposal supervision changes RMSE by {sign(delta_abl('no_proposal'))}. Tanh innovation is favored over the linear innovation in this cohort (RMSE change {sign(delta_abl('linear'))} for the linear control). The fixed gate, clipping, sigmoid and unaligned alternatives can be competitive. These results bound, rather than exaggerate, the architectural contribution."
res+=f" The unaligned variant changes RMSE by {sign(delta_abl('unaligned'))}; alignment is an information-scope design principle in this study, not an empirical guarantee of lower RMSE. The nested meta-fit changes RMSE by {sign(delta_abl('nested'))} and MAE by {sign(delta_abl('nested','MAE'))}. The direct leverage calculations (supplement) show the conditional influence of the ridge labels; nested fitting provides a check that avoids their outer-fold use in the meta-regression. The control also alters the size of its inner feature contexts. The alternate model seed changes RMSE by {sign(delta_abl('seed29'))}, indicating why the single-split ablation differences should not be interpreted as sharp population rankings."
res+=r"""
\begin{figure}[!htbp]\centering\includegraphics[width=.95\linewidth]{retrained_ablation.pdf}
\caption{Independent retraining and matched-evidence controls on 100K. Negative values favor the variant relative to full BHE-CF; positive values favor the complete predictor.}
\label{fig:abl}
\end{figure}
\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{evidence_cost.pdf}
\caption{Top: repeated-split ridge performance with particular evidence channels omitted and refitted. Bottom: incremental point-head cost versus RMSE. Bank construction is a shared setup cost and is omitted from the horizontal axis. The top bar axes are truncated to show the small error differences.}
\label{fig:bank}
\end{figure}
The component comparisons distinguish the roles of the evidence and neural paths. The evidence views contribute complementary information, while the innovation permits a flexible trade-off between absolute and squared point error. The architecture's range guarantees still hold when its measured advantage is small.
\FloatBarrier
\subsection{Heterogeneity and Refit}
"""
# Extremes diagnostic actual
z=strata[(strata.dataset=='ml-100k')&(strata.phase=='primary')&(strata.code=='anchor')&(strata.stratum=='rating')].copy()
z['d']=z.MAE_full-z.MAE_comp;z=z.groupby('group').d.mean()
res+=f"Conditioning on the observed rating clarifies the apparent tension between RMSE and MAE (Fig.~\\ref{{fig:strata}}). Relative to the ridge anchor on 100K, the complete mean reduces average absolute error for one-star and five-star observations by {abs(z.loc['1']):.4f} and {abs(z.loc['5']):.4f}, respectively. Its three-star and four-star mean absolute errors change by {sign(z.loc['3'],4)} and {sign(z.loc['4'],4)}. The innovation thus partly counters compression toward the center but increases error on several middle-rating groups. This is a conditional association on held-out ratings, not a change in the underlying distribution of user preferences. Smaller support strata have heterogeneous results; no uniform sparse-user superiority is inferred."
res+=r"""
\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{support_and_bias.pdf}
\caption{Rating- and support-conditioned mean absolute error differences of BHE-CF minus the ridge anchor. Negative differences favor the full point predictor.}
\label{fig:strata}
\end{figure}
"""
res+=r"\input{tables/refit}"+"\n"
for ds in DSS:
    q=sub(ds,'full',phase='refit',seeds=[9101]);a=sub(ds,'full',seeds=[9101])
    if len(q):
        r=q.iloc[0];ar=a.iloc[0];res+=f" In the role-matched {DS[ds]} Refit, the full model's Base RMSE changes from {ar.RMSE:.5f} to {r.RMSE:.5f}, and MAE from {ar.MAE:.5f} to {r.MAE:.5f}. "
q=sub('ml-1m','aemc','bank_shared','refit',[9101]);b=sub('ml-1m','full','bank_shared','refit',[9101])
if not q.empty and not b.empty:
    x=q.iloc[0];z=b.iloc[0]
    res+=f"Under the stronger shared response, AEMC-NE remains competitive after Refit (RMSE {x.RMSE:.5f}, MAE {x.MAE:.5f}), compared with {z.RMSE:.5f} and {z.MAE:.5f} for the complete estimator. This reversal relative to the intrinsic Base comparison reinforces that access to, and use of, the response evidence must be distinguished from the intrinsic point model. "
res+=r"Table~\ref{tab:refit} retains adverse as well as favorable refit changes. Because fit/hold and test populations and the point training schedule are fixed, this is a cleaner treatment of the added-data question than changing the response sample size at the same time. A single paired refit per dataset, however, does not establish an average treatment effect over all splits."
res+=r"""
\subsection{Ordinal forecast quality and mean preservation}
\input{tables/probability}
\input{tables/portable}\input{tables/ordrec}
"""
for ds,q,n in [('ml-100k',p0,nprob0),('ml-1m',p1,nprob1)]:
    if q.empty:continue
    res+=f"On {DS[ds]} ({n} partitions), learning member-specific shape reduces NLL from {Pm(q,'max_entropy','NLL'):.5f} to {Pm(q,'member_shape','NLL'):.5f} and threshold ECE from {Pm(q,'max_entropy','ECE'):.5f} to {Pm(q,'member_shape','ECE'):.5f}, with maximum constrained-mean deviation {q[q['head']=='member_shape'].max_constraint_error.max():.2e}. The hard linear head obtains NLL {Pm(q,'hard_linear','NLL'):.5f}, RPS {Pm(q,'hard_linear','RPS'):.5f}; the soft head attains {Pm(q,'soft_mean','NLL'):.5f} NLL and mean drift {Pm(q,'soft_mean','mean_abs_drift'):.5f}. "
res+="The free head and proportional-odds model may improve or degrade a particular probability score but can move the expected rating. The constrained family prevents this trade-off from arising silently. On 100K the pooled nonlinear shape and the member shape are nearly indistinguishable in NLL/RPS; on 1M the simple hard linear head is particularly strong. The multiple-member shape is not necessary for accurate distributional prediction; the fit/hold objective and the optimization budget, not the number of point members alone, should guide this choice. The 1M nonlinear shape fits frequently reach their 80-epoch boundary, so the supplement also separates shape estimation capacity from the permitted optimization effort."
if not ordrec.empty:
    q=ordrec[ordrec.dataset=='ml-100k'];ss=sorted(set(q.split)&set(prob_sets('ml-100k')))
    qs=prob_block('ml-100k',ss);q=q[q.split.isin(ss)]
    z=q.NLL.mean();r=q.RPS.mean();mn=qs[qs['head']=='member_shape'].NLL.mean()
    res+=f" The independent OrdRec-SVD++ reference (Table~\\ref{{tab:ordrec}}) obtains NLL {z:.5f} and RPS {r:.5f} on {len(ss)} matched 100K partitions, versus member-shape NLL {mn:.5f}. Its personalized thresholds are optimized jointly with the latent utility on TRAIN, so it tests the end-to-end distributional prediction problem rather than frozen-mean shape improvement. "+("Its slightly lower average log score and the full model's smaller RPS and point errors show that different scoring criteria favor different predictors." if z<mn else "This result supports the learned ordinal head under the specified local comparison.")+" Neither the local OrdRec fit nor the global-threshold comparator constrains an independently selected mean."
res+=r"""
\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{coverage.pdf}
\caption{Coverage and average discrete interval width at four nominal levels. Maximum entropy often produces unnecessarily wide intervals. Coverage above the diagonal partly reflects finite rating levels and equal-tail inclusion.}
\label{fig:coverage}
\end{figure}
Table~\ref{tab:portable} applies the same hard linear head to other mean predictors. The benefits of fixed-mean learning are not unique to BHE-CF: a well-estimated ridge anchor can also support a competitive ordinal law. Conditional paired NLL/RPS intervals, threshold reliability and variance-bin summaries are provided in the supplement. We do not claim that an exact prescribed mean entails calibrated probabilities. A high-coverage maximum-entropy distribution can be uninformative; the observed learned shapes occupy narrower intervals at similar or lower coverage (Fig.~\ref{fig:coverage}). Finite support imposes a nonzero minimum variance at a noninteger mean, so comparisons with conditional squared error should be interpreted with the variance bounds in mind.
\FloatBarrier
"""
write('results_text',res)
dis=r"""\subsection{What the evidence supports}
The most defensible interpretation is a hierarchy of complementary mechanisms. The spectral/local, kernel and residual-factor bank first transforms sparse histories into usable collaborative evidence. The simple ridge is a strong end point in its own right; an incremental MLP or boosted predictor provides matched alternatives. The nonlinear ensemble should earn its additional cost by the metric and deployment requirements, not by being compared only with models lacking the bank. On 100K the full point predictor does not dominate the ridge/MLP/boosting family in squared error; the increased flexibility is associated with lower absolute error particularly at extreme ratings. On 1M the neural innovation produces a small favorable average squared-error contrast in the bank-matched comparisons. In both settings Shared-Full is important because a competitive intrinsic representation may benefit from a common residual fit. The independent reconstruction block on 1M and the paired Refits have fewer replications than the common-evidence Primary study; these provide matched comparisons rather than high-precision estimates of population-level performance.

These findings also qualify the role of geometry. The parameterization gives feasibility, interpretable directional slack and a straightforward sensitivity bound. Fixed radii, simpler response maps and the decoder-only alternative can attain comparable errors, so those structural guarantees should not be presented as empirical proof of the necessity of geometry. Likewise, cross-fitting aligns information in the masked context, but the anchor's ridge fit learns from its training targets. Direct leverage and a nested control clarify this distinction; there is no inference that tiny leverage eliminates all indirect dependence.

The distributional contribution is a coherent separation of point selection and shape estimation. It makes the expected rating invariant to a second fitting stage. The fixed-mean information projection, its rank and variance bounds are not unique to recommender systems, but they specify the behavior of the composed estimator exactly. Empirically the hard linear and pooled shape heads are important because they demonstrate that the useful property can be attained with small additional capacity. If a deployment's principal goal is squared error under a tight compute budget, a bank-based ridge is a credible alternative. If absolute error at the extreme categories and a richer history-conditioned ensemble are priorities, the full point predictor warrants consideration. For distributional use, the held-out shape score and width/coverage trade-off are appropriate selection criteria. There is no universal ranking without specifying this decision objective.
"""
write('discussion_text',dis)
write('conclusion_text',r"""We have presented a bounded, anchor-centred collaborative predictor and a mean-preserving ordinal law that keeps point and distributional estimation distinct. Its algebraic guarantees survive arbitrary finite learned weights; its empirical benefits must be assessed against a strong common-evidence reference. Repeated MovieLens predictions, retrained controls and role-matched response/refit experiments show that the evidence bank is central, nonlinear innovation changes the squared-versus-absolute-error balance, and distributional shape can be learned without modifying the selected mean. The complete estimator is therefore best understood as a controlled composition, not as a universally superior replacement for simpler stacking. Extending the matched comparisons to heterogeneous domains and large-scale settings, and choosing simpler shape or point heads when validation supports them, are natural consequences of the results.""")
# Summary used by reviewer-response report, preserving exact counts and comparison scopes.
stats={'complete_primary':{ds:sorted(seeds(ds,'full')) for ds in DSS},
       'matched_independent':{ds:intersection(ds,['full','autorec','aemc']) for ds in DSS},
       'matched_bank':{ds:intersection(ds,['full','anchor','stack','mlp','als']) for ds in DSS},
       'matched_probability':{ds:prob_sets(ds) for ds in DSS},
       'refit':{ds:intersection(ds,['full','anchor'],'refit') for ds in DSS},
       'point_rows':len(m),'ordinal_rows':len(prob),'paired_rows':len(pairs),'completed_ablations':len([k for k in ABL if len(sub('ml-100k',k,seeds=[9101]))]),'local_ordrec_partitions':sorted(ordrec.split.unique().tolist()) if not ordrec.empty else []}
(DATA/'study_summary.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))
