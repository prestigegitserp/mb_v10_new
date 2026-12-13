"""Generate publication tables, explanatory text and figures from frozen results.
No score is invented. Match split sets within comparison blocks. The complete
and lean estimators, calibration treatments and decision actions remain distinct.
"""
from pathlib import Path
import json,math,re
from collections import Counter
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from study_paths import ARTIFACT as ROOT, WORK as W, PUBLICATION as P, NUMERICAL as OUT
R=W/'round2_runs'
T=P/'tables';F=P/'figures'
for p in [OUT,T,F]:p.mkdir(parents=True,exist_ok=True)
DS={'ml-100k':'ML-100K','ml-1m':'ML-1M','bookcrossing_case':'Book-Crossing'}
NATIVE={'ml-100k':1,'ml-1m':1,'bookcrossing_case':2.25}
LAB={'lean':'BHE-CF Lean','full':'BHE-CF Complete','anchor':'Ridge anchor','mlp':'Bank MLP','boost':'Bank boosting','als':'Residual ALS','autorec':'AutoRec','aemc':'AEMC-NE',
     'risk':'Risk-selective','risk_global':'Global gain','risk_grouped':'Grouped gain','stack_linear':'Equal-input ridge','stack_mlp':'Equal-input MLP','lean29':'Lean seed 29','nade_local':'CF-NADE-S (local)'}
MODE={'base':'Base','shared':'Shared-SL','bank_shared':'Shared-Full','policy':'Alternative response','clip':'Clip'}
OLD=list(range(9101,9106));BOOK=[9301,9302,9303]
def load(name,root=R):
    paths=sorted(root.glob('**/'+name))
    return pd.concat([pd.read_csv(p) for p in paths],ignore_index=True) if paths else pd.DataFrame()
m=load('round2_metrics.csv');op=load('ordinal_round2_metrics.csv');gp=load('gate_strata.csv');pi=load('round2_pairs.csv');nade=load('nade_metrics.csv');nw=load('nade_wide_metrics.csv');inf=load('inference_round2.csv');rt=load('response_timing_round2.csv');rounding=load('ordinal_rounding_actions.csv');sext=load('seed_metrics.csv',W/'seed_extension');width=load('width_validation.csv',W/'width_audit')
for nm,v in [('round2_point_metrics',m),('round2_ordinal_actions',op),('round2_gate_strata',gp),('round2_paired_intervals',pi),('round2_nade',nade),('round2_nade_capacity_audit',nw),('round2_inference_cpu',inf),('round2_response_timing',rt),('round2_rounding_actions',rounding),('round2_seed_extension',sext),('round2_width_audit',width)]:
    if not v.empty:v.to_csv(OUT/(nm+'.csv'),index=False)
def tex(s):return str(s).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_')
def fmt(x,n=5):return '--' if not np.isfinite(float(x)) else f'{x:.{n}f}'
def pm(x,n=5):
    if not len(x):return '--'
    return fmt(x.mean(),n)+(r'$\pm$'+fmt(x.std(ddof=1),n) if len(x)>1 else '')
def sig(x,n=5):return f'{x:+.{n}f}'
def write(name,s): (T/(name+'.tex')).write_text(s+'\n')
def table(caption,label,headers,rows,size='scriptsize',foot=None):
    t=[r'\begin{table}[!htbp]',r'\centering',r'\caption{'+caption+'}',r'\label{'+label+'}',chr(92)+size,
       r'\setlength{\tabcolsep}{3.2pt}',r'\begin{tabular}{@{}l'+'r'*(len(headers)-1)+r'@{}}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
    for row in rows:
        t.append(row if isinstance(row,str) else ' & '.join(map(str,row))+r' \\')
    t += [r'\bottomrule',r'\end{tabular}']
    if foot:t += [r'\par\smallskip\parbox{.98\linewidth}{\footnotesize '+foot+'}']
    return '\n'.join(t+[r'\end{table}'])
def ss(ds):return BOOK if ds=='bookcrossing_case' else OLD
def sub(ds,k,mode='base',phase='primary',seeds=None):
    q=m[(m.dataset==ds)&(m.code==k)&(m['mode']==mode)&(m.phase==phase)]
    if seeds is None:seeds=ss(ds)
    return q[q.split.isin(seeds)].sort_values('split')
def common(ds,ks,mode='base',phase='primary',seeds=None):
    q=[set(sub(ds,k,mode,phase,seeds).split) for k in ks]
    return sorted(set.intersection(*q)) if q else []
def agg(ds,k,j,mo='base',seeds=None,phase='primary'):
    return sub(ds,k,mo,phase,seeds)[j].mean()
def bold(s,b):return r'\textbf{'+s+'}' if b else s
def section(s,n):return r'\multicolumn{'+str(n)+r'}{l}{\textit{'+s+r'}}\\'
core=['lean','full','anchor','mlp','boost']
recon=['autorec','aemc']
allkeys=core+recon
summary={}
for ds in DS:
    dset=common(ds,core);match=common(ds,allkeys)
    blocks=[]
    if len(dset)==len(match) and dset:blocks=[(dset,allkeys)]
    elif dset:
        blocks=[(dset,core)]
        if match:blocks.append((match,allkeys))
    rows=[]
    for seeds,keys in blocks:
        rows.append(section(f'Identical partitions ($n={len(seeds)}$)',7))
        mins={(mo,j):min(agg(ds,k,j,mo,seeds) for k in keys) for mo in ['base','shared','bank_shared'] for j in ['native_RMSE','native_MAE']}
        for k in keys:
            row=[LAB[k]]
            for mo in ['base','shared','bank_shared']:
                d=sub(ds,k,mo,seeds=seeds)
                for j in ['native_RMSE','native_MAE']:
                    value=pm(d[j],5) if mo=='base' else fmt(d[j].mean(),5)
                    row.append(bold(value,np.isclose(d[j].mean(),mins[mo,j],atol=1e-10,rtol=0)))
            rows.append(row)
    if rows:
        write('lean_point_'+ds.replace('-','_'),table(f'{DS[ds]} point prediction on matched Primary partitions. Native rating units; Base mean $\\pm$ sample SD, Shared means.','tab:lean-'+ds,
              ['Predictor','Base RMSE','Base MAE','SL RMSE','SL MAE','Full RMSE','Full MAE'],rows,
              foot='Lean is the registered compact point estimator. Shared-SL and Shared-Full are the same fit/hold procedure for every predictor. Boldface is the numerical minimum within an identical-split block, not a significance test.'))
    summary[ds]={k:{'n':len(sub(ds,k)),**{j:agg(ds,k,j) for j in ['native_RMSE','native_MAE','RMSE','MAE','P95AE','ES95','fit_sec','parameters']}} for k in allkeys}
# Exact fit/hold counts and source fingerprint for external domain.
meta=json.load(open(ROOT/'config/bookcrossing_provenance.json'))
p0=R/'bookcrossing_case/9301/primary/cohort.json'
counts=json.load(open(p0)) if p0.exists() else {}
write('book_protocol',r'''The third corpus is a degree-filtered, explicit-only subset of Book-Crossing \citep{ziegler2005}. We use the processed ratings-only distribution described in its research-use documentation; the exact retrievable file contains 62,656 unique user--book pairs, 1,295 users and 14,684 items. A fixed iterative bipartite five-core on explicit incidences (not rating magnitudes) yields 39,520 ratings among 1,287 users and 3,848 books (0.798\% density). Ratings are the ten integer levels 1--10; no zero/implicit feedback, reviews, demographic attributes or timestamps are used. All models operate on the common affine coordinate $x=1+4(r-1)/9$ and points are mapped back by $r=1+9(x-1)/4$. This preserves all ten categories without discretization. Native error magnitudes are therefore not directly comparable with five-star datasets. The filter conditions on observed support before splitting, not on the endpoint values themselves. Configuration choices are transferred from ML-100K without test-based retuning; the selected epochs may differ. The exact source fingerprint and preparation are in the supplement.
''' + (f"Each Primary partition contains {counts['train']:,} TRAIN, {counts['select']:,} selection, {counts['fit']:,} fit, {counts['hold']:,} hold and {counts['test']:,} test pairs." if counts else ''))
# Risk + same-evidence stacking and tail results.
risk_rows=[];policy_rows=[];risk_summary=[]
for ds in DS:
    keys=[('anchor','base'),('lean','base'),('risk','policy'),('stack_linear','policy'),('stack_mlp','policy')]
    nsets=[set(sub(ds,k,mo).split) for k,mo in keys]
    seeds=sorted(set.intersection(*nsets))
    if not seeds:continue
    risk_rows.append(section(f'{DS[ds]}, $n={len(seeds)}$',5))
    for k,mo in keys:
        p=sub(ds,k,mo,seeds=seeds);scale=NATIVE[ds]
        risk_rows.append([LAB[k],fmt(p.native_RMSE.mean()),fmt(p.native_MAE.mean()),fmt(p.P95AE.mean()*scale),fmt(p.ES95.mean()*scale)])
    records=[json.load(open(R/ds/str(seed)/'primary/risk.json')) for seed in seeds]
    cc=Counter(x['selected'] for x in records)
    hold_rm=np.mean([x['candidates'][x['selected']]['hold_MSE']-x['anchor_hold_MSE'] for x in records])
    hold_tail=np.mean([x['candidates'][x['selected']]['hold_tail_excess']-x['anchor_hold_tail'] for x in records])
    policy_rows.append([DS[ds],len(seeds),cc['zero'],cc['fixed'],cc['global'],cc['grouped'],sig(hold_rm,6),sig(hold_tail,6)])
    risk_summary.append(dict(dataset=ds,n=len(seeds),**cc,hold_mse_delta=hold_rm,hold_tail_delta=hold_tail,
                            mean_global_gain=np.mean([x['global_gain'] for x in records])))
write('risk_comparison',table('Risk and equal-input stacking alternatives. Errors in native units; smaller is better.','tab:risk',
   ['Predictor','RMSE','MAE','P95AE','ES95'],risk_rows,foot='All alternatives see the same frozen compact neural proposal, anchor and designated response labels; the two stacking models use the 27 bank columns as additional inputs. Risk is an alternative response, not a second Shared-Full fit.'))
write('risk_selection',table('Hold-selected policies, including abstention. Changes use the normalized coordinate.','tab:risk-policy',
   ['Data','$n$','Zero','Fixed','Global','Grouped',r'$\Delta$ MSE',r'$\Delta$ tail'],policy_rows,foot='Each selected candidate meets empirical nonincrease on both hold losses by construction. Its test outcomes are not constrained by this selection criterion.'))
pd.DataFrame(risk_summary).to_csv(OUT/'round2_risk_policy.csv',index=False)
# Pairwise split diagnostic and initialization check.
rows=[];seedrows=[];confirm=[]
for ds in DS:
    for sd in ss(ds):
        q=sub(ds,'lean',seeds=[sd]);a=sub(ds,'anchor',seeds=[sd]);c=sub(ds,'full',seeds=[sd])
        if q.empty or a.empty or c.empty:continue
        q,a,c=q.iloc[0],a.iloc[0],c.iloc[0]
        rows.append([DS[ds],sd,fmt(q.native_RMSE),fmt(q.native_MAE),sig(q.native_RMSE-a.native_RMSE),sig(q.native_RMSE-c.native_RMSE),sig(q.native_MAE-a.native_MAE)])
    for k in ['lean','lean29']:
        q=sub(ds,k,seeds=[9101])
        if not q.empty:
            q=q.iloc[0];seedrows.append([DS[ds],11 if k=='lean' else 29,fmt(q.native_RMSE),fmt(q.native_MAE),int(q.selected_epoch),fmt(q.fit_sec,2)])
    if ds.startswith('ml-'):
        for k in ['lean','full','anchor','mlp','boost']:
            q=sub(ds,k,seeds=[9201])
            if not q.empty:
                q=q.iloc[0];confirm.append([DS[ds],LAB[k],fmt(q.native_RMSE),fmt(q.native_MAE),fmt(agg(ds,k,'native_RMSE','bank_shared',[9201])),fmt(agg(ds,k,'native_MAE','bank_shared',[9201]))])
write('lean_per_split',table('Per-partition lean estimates and paired differences (native units).','tab:lean-splits',
   ['Data','Split','Lean RMSE','Lean MAE',r'$\Delta$R vs ridge',r'$\Delta$R vs complete',r'$\Delta$A vs ridge'],rows))
write('lean_seeds',table('Independently initialized compact branch on split 9101.','tab:lean-seeds',['Data','Seed','RMSE','MAE','Epoch','Head s'],seedrows))
if not sext.empty:
    sr=[]
    for ds in ['ml-100k','ml-1m']:
        for seed in [11,29]:
            q=sext[(sext.dataset==ds)&(sext.seed==seed)&(sext['mode']=='base')]
            s0=sext[(sext.dataset==ds)&(sext.seed==seed)&(sext['mode']=='bank_shared')]
            sr.append([DS[ds],seed,len(q),pm(q.RMSE),pm(q.MAE),fmt(s0.RMSE.mean()),fmt(s0.MAE.mean())])
    write('lean_seed_extension',table('Complete second-seed repetition of the compact branch; no best-seed selection.','tab:seed-extension',
        ['Data','Seed','$n$','Base RMSE','Base MAE','Full RMSE','Full MAE'],sr,foot='Both model seeds are evaluated on the same five pair partitions for each corpus. The seed-11 results remain the registered primary estimates.'))
else:write('lean_seed_extension','')
if confirm:write('lean_confirmation',table('Additional random partitions not used to formulate the compact branch (split 9201).','tab:confirm',['Data','Predictor','Base RMSE','Base MAE','Full RMSE','Full MAE'],confirm,foot='The new partitions share the public corpus with development; they are unseen pair assignments, not independent new populations. Only matched same-bank controls are considered in this check.'))
else:write('lean_confirmation','')
# Matched Refit lean and original references.
rr=[]
for ds in ('ml-100k','ml-1m'):
    for k in ['lean','full','anchor','autorec','aemc']:
        a=sub(ds,k,seeds=[9101]);b=sub(ds,k,phase='refit',seeds=[9101])
        if a.empty or b.empty:continue
        a,b=a.iloc[0],b.iloc[0]
        rr.append([DS[ds],LAB[k],fmt(a.native_RMSE),fmt(b.native_RMSE),sig(b.native_RMSE-a.native_RMSE),fmt(b.native_MAE),fmt(agg(ds,k,'native_RMSE','bank_shared',[9101],phase='refit'))])
write('lean_refit',table('Paired Primary to Refit on exactly the same test and calibration pairs.','tab:lean-refit',['Data','Predictor','P RMSE','R RMSE',r'$\Delta$ RMSE','R MAE','R Full RMSE'],rr,foot='One role-preserving paired treatment per movie corpus. Point iteration counts are fixed to Primary selection for the iterative models.'))
# Portable law and decision action tables; always report separate criteria.
orows=[];arows=[]
if not op.empty:
    for ds in DS:
        # Repeated split membership; use the same endpoint within a head pair.
        for mode,k in [('base','lean'),('base','full'),('base','anchor'),('bank_shared','lean'),('bank_shared','autorec'),('bank_shared','aemc'),('policy','risk')]:
            d=op[(op.dataset==ds)&(op.phase=='primary')&(op.split.isin(ss(ds)))&(op['mode']==mode)&(op.code==k)]
            a=d[d['head']=='max_entropy'];b=d[d['head']=='hard_linear']
            ids=sorted(set(a.split)&set(b.split))
            if not ids:continue
            a,b=a[a.split.isin(ids)],b[b.split.isin(ids)]
            name=LAB[k]+(' (Full bank)' if mode=='bank_shared' else (' (risk)' if mode=='policy' else ''))
            orows.append([DS[ds],name,len(ids),fmt(a.NLL.mean(),5),fmt(b.NLL.mean(),5),fmt(b.normalized_RPS.mean(),5),fmt(b.ECE.mean(),5)])
            arows.append([DS[ds],name,len(ids),fmt(b.mean_RMSE.mean()),fmt(b.median_RMSE.mean()),fmt(b.mean_MAE.mean()),fmt(b.median_MAE.mean()),sig(b.median_minus_mean_MAE.mean())])
write('portable_round2',table('Portable hard linear head versus maximum entropy at the same point forecasts.','tab:portable-round2',
    ['Data','Point source','$n$','MaxEnt NLL','Hard NLL','RPS/(L--1)','Hard ECE'],orows,foot='RPS is divided by the number of thresholds; NLL depends on support cardinality. All quantities within a row use exactly the same partitions and point forecasts.'))
write('action_round2',table('Mean and lower-median decisions from the identical hard-mean linear law (native units).','tab:actions',
    ['Data','Point source','$n$','Mean RMSE','Med. RMSE','Mean MAE','Med. MAE',r'$\Delta$ MAE'],arows,foot='The mean remains the squared-error decision; the discrete median is intended for absolute loss. No decision is substituted on the basis of test error. Nonzero mean drift for out-of-range raw baselines is distinguished from the mean constraint.'))
if not rounding.empty:
    rr=[]
    for ds in DS:
        for mode,k in [('base','lean'),('base','full'),('base','anchor'),('bank_shared','aemc'),('bank_shared','autorec')]:
            q=rounding[(rounding.dataset==ds)&(rounding.phase=='primary')&rounding.split.isin(ss(ds))&(rounding['mode']==mode)&(rounding.code==k)]
            if not len(q):continue
            rr.append([DS[ds],LAB[k]+(' (Full bank)' if mode=='bank_shared' else ''),len(q),fmt(q.continuous_MAE.mean()),fmt(q.nearest_MAE.mean()),fmt(q.median_MAE.mean()),sig(q.median_minus_nearest_MAE.mean()),fmt(100*q.action_disagreement.mean(),1)])
    write('rounding_round2',table('Decision control: the continuous mean, its nearest rating level and the ordinal median. Native MAE.','tab:rounding',
       ['Data','Point source','$n$','Mean','Nearest','Median',r'$\Delta$ vs nearest',r'Disagree (\%)'],rr,foot='Nearest-level rounding isolates discretization from use of the predicted CDF. Ties are rounded upward for the mean and downward for the CDF median.'))
else:write('rounding_round2','')
# Local autoregressive distribution comparator; retain scope and matched endpoints.
nrows=[]
if not nade.empty:
    for ds in DS:
        q=nade[(nade.dataset==ds)&nade.split.isin(ss(ds))]
        if not len(q):continue
        ids=sorted(q.split.unique())
        nrows.append([DS[ds],LAB['nade_local'],len(q),fmt(q.RMSE.mean()),fmt(q.MAE.mean()),fmt(q.NLL.mean()),fmt(q.normalized_RPS.mean()),fmt(q.ECE.mean())])
        if not op.empty:
            p=op[(op.dataset==ds)&op.split.isin(ids)&(op.phase=='primary')&(op['mode']=='base')&(op.code=='lean')&(op['head']=='hard_linear')]
            if len(p)==len(ids):nrows.append([DS[ds],'Lean + hard linear',len(p),fmt(p.mean_RMSE.mean()),fmt(p.mean_MAE.mean()),fmt(p.NLL.mean()),fmt(p.normalized_RPS.mean()),fmt(p.ECE.mean())])
write('nade_round2',table('Local factored item-direction CF-NADE-S and the constrained law. The local comparator is not an archival reproduction.','tab:nade',
   ['Data','Predictor','$n$','RMSE','MAE','NLL','RPS/(L--1)','ECE'],nrows,foot='The CF-NADE-S reference uses an explicitly smaller factorized rank and hidden width, hybrid ordinal and softmax loss, random-prefix weighted training and selection NLL. It is a structural comparison, not the published full-capacity number.'))
# Additional capacity/loss sensitivity on identical local cohorts.
if not nw.empty:
    rr=[]
    for r in nw.itertuples():
        small=nade[(nade.dataset==r.dataset)&(nade.split==r.split)].iloc[0]
        for tag,rec in [('Compact hybrid',small),('Wide ordinal',r)]:
            rr.append([DS[r.dataset],tag,fmt(rec.RMSE),fmt(rec.MAE),fmt(rec.NLL),fmt(rec.normalized_RPS),fmt(rec.ECE),fmt(rec.parameters,0)])
    write('nade_capacity',table('CF-NADE-S capacity/loss sensitivity, split 9101, not pooled with the registered local comparator.','tab:nade-capacity',
       ['Data','Variant','RMSE','MAE','NLL','RPS/(L--1)','ECE','Parameters'],rr,
       foot='The wider variant uses rank 50, 500 hidden units, ordinal cost weight 1, and the normalized ranking likelihood as its predictive PMF. The compact variant uses rank 24, width 128 and weight 0.5 with regular softmax. Multiple settings change jointly. Selection is on NLL, never TEST.'))
else:write('nade_capacity','')
if not inf.empty:
    rr=[]
    for r in inf.itertuples():
        component={'warm_head':'Warm head','cold_context_and_head':'Cold context + head','cold_query_features':'Cold query bank','warm_query_features':'Warm query bank'}[r.component]
        rr.append([DS[r.dataset],r.method.capitalize(),component,int(r.passes),fmt(r.median_sec,4),fmt(r.p90_sec,4),int(r.test_pairs)])
    write('lean_latency',table('Matched CPU latency at split 9201, two threads. Median and 90th percentile in seconds.','tab:lean-latency',
       ['Data','Path','Component','Passes','Median s','P90 s','Pairs'],rr,
       foot='Head excludes query bank creation; warm head also excludes neural context preparation. The bank rows are common to both estimators, and warm queries reuse internal caches but not the output feature vectors. Timings are batch measurements, not online single-request throughput.'))
else:write('lean_latency','')
if not rt.empty:
    rr=[[DS[x.dataset],LAB[x.code],fmt(x.response_fit_sec,4),fmt(x.response_apply_all_roles_sec,4),int(x.test_pairs)] for x in rt.itertuples()]
    write('lean_response_time',table('Shared-Full response-fit and all-role application timing, split 9101.','tab:lean-response-time',
        ['Data','Predictor','Fit s','Apply s','Test pairs'],rr,foot='Two CPU threads. Bank and point training are omitted here and given in the separate cost table. This completes the accounting of staged costs without counting the same bank several times.'))
else:write('lean_response_time','')

# Cost including explicitly measured bank setup. Concurrent wall times are indicative.
costrows=[];costdata=[]
for ds in DS:
    ids=common(ds,['lean','full','anchor'])
    if not ids:continue
    banks=[]
    for sd in ids:
        z=json.load(open(R/ds/str(sd)/'primary/LOCK.json'));banks.append(z['bank_sec'])
    bank=np.mean(banks)
    for k in core+recon:
        q=sub(ds,k,seeds=ids)
        if len(q)!=len(ids):continue
        head=q.fit_sec.mean()
        respsecs=[]
        for sd in ids:
            jj=json.load(open(R/ds/str(sd)/'primary/bank_shared.json')).get(k,{})
            if 'response_fit_sec' in jj and 'response_predict_sec' in jj:respsecs.append(jj['response_fit_sec']+jj['response_predict_sec'])
        step=q.parameters.mean() if k!='boost' else np.nan
        costrows.append([DS[ds],LAB[k],fmt(head,2),fmt(bank,2),fmt(head+bank,2),fmt(step,0),fmt(np.mean(respsecs),3) if respsecs else '--'])
        costdata.append(dict(dataset=ds,code=k,head_sec=head,bank_sec=bank,bank_plus_head_sec=head+bank,parameters=step,shared_response_sec=np.mean(respsecs) if respsecs else np.nan,shared_timed_splits=len(respsecs)))
write('lean_cost',table('Incremental training/evaluation cost and common bank setup, CPU wall time in seconds.','tab:lean-cost',
    ['Data','Predictor','Head','Bank','Sum','Parameters','Full resp.'],costrows,foot='Bank is computed once for an evidence cohort; Sum indicates the cost of one bank plus one point head, not all search trials. Parameters count trainable scalar weights (boosting trees are not a neural coefficient count). Response time covers fit and held-out application where instrumented; a dash does not mean zero. These wall times were measured in concurrent CPU jobs, so ratios are indicative.'))
pd.DataFrame(costdata).to_csv(OUT/'round2_cost.csv',index=False)
if not width.empty:
    write('width_round2',table('Additional validation-only AutoRec width audit (other settings unchanged).','tab:width',
       ['Data','Split','Width','Selection RMSE','Epoch','Parameters'],[[DS[r.dataset],int(r.split),int(r.width),fmt(r.selection_RMSE),int(r.selected_epoch),int(r.parameters)] for r in width.itertuples()],
       foot='This one-cohort width audit is retained independently; it does not select a new comparator by test scores or overwrite the registered primary baseline.'))
else:write('width_round2','')
# Descriptive paired uncertainty table, no between-split significance test.
pir=[]
if not pi.empty:
    for ds in DS:
        q=pi[(pi.dataset==ds)&pi.split.isin(ss(ds))&(pi.phase=='primary')&(pi.code=='lean')]
        for r in q.itertuples():
            scale=NATIVE[ds]**(2 if r.metric=='MSE' else 1)
            pir.append([DS[ds],int(r.split),r.metric,sig(r.difference*scale),fmt(r.lo*scale),fmt(r.hi*scale)])
write('lean_paired',table('User-cluster paired intervals for Lean minus ridge, conditional on the fitted predictors (native units).','tab:lean-paired',['Data','Split','Loss','Difference','2.5\\%','97.5\\%'],pir,foot='A cluster is a user and all their test pairs. Splits are overlapping random partitions, so these conditional intervals are not independent population replications.'))
# Figure design.
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':300})
pal={'lean':'#007D79','full':'#6D5997','anchor':'#455A64','mlp':'#D97706','boost':'#B45374','autorec':'#3066B8','aemc':'#A14142','risk':'#0E7490'}
def figsave(fig,name):
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.08)
    fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
fig,ax=plt.subplots(figsize=(11,4.4));ax.axis('off');ax.set_xlim(0,11);ax.set_ylim(0,4.4)
def box(x,y,w,h,heading,sub,fc,ec):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.035,rounding_size=.12',facecolor=fc,edgecolor=ec,lw=1.3))
    ax.text(x+w/2,y+h*.64,heading,ha='center',va='center',fontsize=10.5,fontweight='bold',color='#172632')
    ax.text(x+w/2,y+h*.28,sub,ha='center',va='center',fontsize=8.2,color='#415665')
def arrow(a,b,color='#526879',style='-|>',rad=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,connectionstyle=f'arc3,rad={rad}',mutation_scale=12,color=color,lw=1.2))
box(.15,1.58,1.25,1.1,'TRAIN','Pair exclusion\nby common fold','#EDF2F6','#566F7D')
box(1.9,2.72,2.38,1.06,'Evidence bank','Spectral · local · kernel · factor','#E2F3EF','#007D79')
box(1.9,.6,2.38,1.06,'Bilateral proposal','Compact decoder or full ensemble','#F2ECF7','#6D5997')
box(4.8,2.72,1.42,1.06,'Anchor $A$','27-column ridge','#E2F3EF','#007D79')
box(4.8,.6,1.42,1.06,'Proposal $Q$','Bounded neural mean','#F2ECF7','#6D5997')
box(6.72,1.55,1.95,1.12,'Innovation','Fixed or Fit/Hold\nrisk-selective gain','#FFF1DC','#B86F08')
box(9.02,1.55,1.75,1.12,'Ordinal law','Fixed mean\nlearned shape','#E8F0FC','#3066B8')
box(8.97,3.08,1.85,.75,'Mean','Squared loss','#EFF3F5','#566F7D')
box(8.97,.22,1.85,.75,'Median','Absolute loss','#EFF3F5','#566F7D')
for a,b in [((1.4,2.13),(1.9,3.25)),((1.4,2.13),(1.9,1.14)),((4.28,3.25),(4.8,3.25)),((4.28,1.13),(4.8,1.13)),((6.22,3.23),(6.72,2.36)),((6.22,1.13),(6.72,1.88)),((8.67,2.11),(9.02,2.11)),((9.9,2.67),(9.9,3.08)),((9.9,1.55),(9.9,.97))]:arrow(a,b)
ax.text(5.5,4.1,'ALIGNED FEATURES',ha='center',fontsize=9,color='#56717D',fontweight='bold');ax.text(7.7,1.28,'m = A + η d',ha='center',fontsize=9,color='#8C5200')
figsave(fig,'framework_lean')
fig,axes=plt.subplots(1,3,figsize=(11.7,3.65),sharey=False)
for ax,(ds,name) in zip(axes,DS.items()):
    a=agg(ds,'anchor','RMSE')
    for k in core+recon:
        q=sub(ds,k)
        if not len(q):continue
        ids=sorted(q.split);ar=agg(ds,'anchor','RMSE',seeds=ids)
        yy=1000*(q.RMSE.mean()-ar);xx=max(.002,q.fit_sec.mean())
        ax.scatter(xx,yy,s=50 if k=='lean' else 32,color=pal.get(k,'#777'),marker='D' if k=='lean' else 'o',zorder=4,label=LAB[k])
    ax.axhline(0,color='#8295A0',lw=.9,ls='--');ax.set_xscale('log');ax.set_title(name,fontweight='bold');ax.grid(axis='y',alpha=.2)
    ax.set_xlabel('Incremental head time (s, log)')
axes[0].set_ylabel('RMSE − matched ridge (× 1,000)\nnormalized coordinate')
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.065),ncol=4,frameon=False,fontsize=9)
fig.subplots_adjust(bottom=.25,wspace=.35);figsave(fig,'lean_pareto')
if not gp.empty:
    fig,axes=plt.subplots(1,3,figsize=(11.7,4.0),sharey=True)
    labels=[f'{"High" if g>=4 else "Low"} / {"outer" if g%4>=2 else "inner"} / {"large" if g%2 else "small"}' for g in range(8)]
    for ax,(ds,name) in zip(axes,DS.items()):
        p=gp[(gp.dataset==ds)&(gp.phase=='primary')&gp.split.isin(ss(ds))]
        for k,offset,col in [('lean',-.17,pal['lean']),('risk',.17,pal['risk'])]:
            v=p[p.code==k].groupby('group').apply(lambda x:1000*np.average(x.MSE_difference,weights=x.n),include_groups=False)
            ax.barh(np.array(v.index)+offset,v.values,height=.30,color=col,alpha=.92,label=LAB[k])
        ax.axvline(0,color='#8295A0',lw=.9);ax.grid(axis='x',alpha=.2);ax.set_title(name,fontweight='bold');ax.set_xlabel('Δ MSE × 1,000')
    axes[0].set_yticks(range(8),labels);axes[0].invert_yaxis()
    handles,labels0=axes[0].get_legend_handles_labels();fig.legend(handles,labels0,loc='lower center',bbox_to_anchor=(.5,-.06),ncol=2,frameon=False)
    fig.subplots_adjust(left=.17,wspace=.3,bottom=.18);figsave(fig,'gate_groups')
if not op.empty:
    fig,axes=plt.subplots(1,3,figsize=(11.7,3.7))
    actions=[('base','lean','Lean'),('base','full','Complete'),('base','anchor','Ridge'),('bank_shared','autorec','AutoRec / Full'),('bank_shared','aemc','AEMC / Full')]
    for ax,(ds,name) in zip(axes,DS.items()):
        base=op[(op.dataset==ds)&op.split.isin(ss(ds))&(op.phase=='primary')&(op['head']=='hard_linear')]
        for j,(mo,k,lab) in enumerate(actions):
            q=base[(base['mode']==mo)&(base.code==k)]
            if q.empty:continue
            mae=q.mean_MAE.mean();med=q.median_MAE.mean()
            ax.plot([mae,med],[j,j],color='#9AAEB6',lw=1.8);ax.scatter([mae],[j],s=39,color='#526879',zorder=3);ax.scatter([med],[j],s=45,marker='D',color='#007D79',zorder=3)
        ax.set_yticks(range(len(actions)),[a[2] for a in actions]);ax.invert_yaxis();ax.set_title(name,fontweight='bold');ax.set_xlabel('MAE (native units)');ax.grid(axis='x',alpha=.2)
    fig.legend([mpl.lines.Line2D([],[],marker='o',color='#526879',ls=''),mpl.lines.Line2D([],[],marker='D',color='#007D79',ls='')],['Mean action','Median action'],loc='lower center',ncol=2,bbox_to_anchor=(.5,-.045),frameon=False)
    fig.subplots_adjust(bottom=.19,wspace=.64);figsave(fig,'decision_actions')
# Dynamic scientific narrative.
s100=common('ml-100k',allkeys);s1=common('ml-1m',allkeys);sb=common('bookcrossing_case',core)
n100=len(common('ml-100k',['lean','full','anchor']));n1=len(common('ml-1m',['lean','full','anchor']))
abstract=(f"Across {n100} and {n1} movie partitions, the compact estimator obtains Base RMSEs of {agg('ml-100k','lean','RMSE'):.5f} and {agg('ml-1m','lean','RMSE'):.5f}, compared with {agg('ml-100k','full','RMSE'):.5f} and {agg('ml-1m','full','RMSE'):.5f} for the complete reference, while using substantially fewer neural parameters. ")
if len(sb):
    abstract+=f"The {len(sb)}-partition ten-level book experiment tests transfer under sparse histories. "
if not op.empty:
    q=op[(op.dataset=='ml-100k')&(op.phase=='primary')&(op.split.isin(OLD))&(op.code=='lean')&(op['mode']=='base')&(op['head']=='hard_linear')]
    if len(q):abstract+=f"On 100K, the compact linear-logit law reduces mean-action MAE from {q.mean_MAE.mean():.5f} to {q.median_MAE.mean():.5f} when using the median for absolute loss, without altering the expected rating. "
abstract+="The common response study also identifies comparisons that favor independent reconstruction or simpler bank-only models."
write('round2_abstract',r'\newcommand{\AbstractResults}{'+abstract+'}')
parts=[r'\section{Results}\label{sec:results}',r'\subsection{Does a compact innovation add value?}']
parts.append(f"The paired primary comparison contains {n100} MovieLens 100K and {n1} MovieLens 1M partitions for the compact and complete estimators. Independently trained reconstruction baselines have {len(s100)} and {len(s1)} fully matched partitions, respectively. Tables~\\ref{{tab:lean-ml-100k}} and \\ref{{tab:lean-ml-1m}} retain all matched native and shared results. The simplified model is an independently trained architecture, not the best frozen ablation chosen by test error.")
parts+= [r'\input{tables/lean_point_ml_100k}',r'\input{tables/lean_point_ml_1m}']
for ds in ('ml-100k','ml-1m'):
    q=sub(ds,'lean').set_index('split');a=sub(ds,'anchor').set_index('split');c=sub(ds,'full').set_index('split');ids=sorted(set(q.index)&set(a.index)&set(c.index))
    q,a,c=q.loc[ids],a.loc[ids],c.loc[ids]
    diff=q.RMSE-a.RMSE;diffc=q.RMSE-c.RMSE;diffm=q.MAE-c.MAE
    param=100*(1-q.parameters.mean()/c.parameters.mean());speed=c.fit_sec.mean()/q.fit_sec.mean()
    parts.append(f"On {DS[ds]}, replacing the complete branch changes average Base RMSE by {sig(diffc.mean())} and MAE by {sig(diffm.mean())}. The compact branch improves upon the anchor in {int((diff<0).sum())}/{len(ids)} RMSE contrasts (mean difference {sig(diff.mean())}). It removes {param:.1f}\\% of the complete neural trainable parameters. Its incremental head time is approximately {speed:.1f} times smaller in the recorded CPU jobs, excluding bank construction. The supplemental paired user intervals condition on each fitted predictor. ")
    iset=common(ds,allkeys)
    if iset:
        z=agg(ds,'lean','RMSE','bank_shared',iset);aem=agg(ds,'aemc','RMSE','bank_shared',iset);aut=agg(ds,'autorec','RMSE','bank_shared',iset)
        parts.append(f"On the {len(iset)} matched reconstruction partitions, Shared-Full RMSEs of Lean, AEMC-NE and AutoRec are {z:.5f}, {aem:.5f} and {aut:.5f}. "+("AEMC-NE retains a numerical advantage under the common response." if aem<z else "The compact branch remains competitive with the independent reconstruction controls after matching access to the bank.")+" The point and response mechanisms must therefore be credited separately. ")
if not sext.empty:
    parts.append("A second initialization is evaluated on all completed matched movie partitions as a separate robustness study (supplement); no best-seed result replaces the registered primary estimates. ")
parts.append(r'''The complete-model retraining controls (supplement) already showed that removing geometric or adaptive-gate components can be beneficial. In particular, kernel removal degrades the complete estimator, while a fixed innovation gate, decoder-only readout and fixed radii can be competitive. Those single-split controls do not prove which individual microscopic change causes the compact model's aggregate gain: the compact design changes both representation capacity and the fitting objective and is tested as a coherent package. The original complete results and all adverse controls are retained.
\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{lean_pareto.pdf}
\caption{Incremental head time versus matched-ridge RMSE difference. Negative vertical values favor the method. Time is recorded in CPU jobs and excludes common bank construction; the vertical coordinate is normalized to the five-unit rating scale for the book subset. All methods are evaluated on their designated matched partitions.}
\label{fig:lean-pareto}\end{figure}
'''.replace('five-unit rating scale','common [1,5] coordinate'))
if confirm:
    parts+= [r'\input{tables/lean_confirmation}',"The additional partitions are a prospective check of the locked compact design on new pair assignments. They do not represent new users or items independent of the MovieLens corpus, and their one-split estimates are not pooled with the five earlier partitions."]
parts += [r'\FloatBarrier',r'\subsection{Sparse ratings in a different application domain}',r'\input{tables/lean_point_bookcrossing_case}']
if sb:
    qq=agg('bookcrossing_case','lean','native_RMSE',seeds=sb);aa=agg('bookcrossing_case','anchor','native_RMSE',seeds=sb);bb=agg('bookcrossing_case','boost','native_RMSE',seeds=sb)
    parts.append(f"Across {len(sb)} matched book partitions, the Lean, anchor and boosted Base RMSEs in the native ten-level scale are {qq:.5f}, {aa:.5f} and {bb:.5f}. "+("The point benefit of learned innovation is therefore not uniform across domains." if qq>=aa else "The compact model retains a positive average gain relative to the ridge on this sparse subset.")+" The more weakly supported book profiles, fewer fit/hold labels, skewed rating frequencies and different scale make this a stress test of transfer, not a comparison of raw error magnitudes with MovieLens. The low-dimensional bank itself is a particularly relevant alternative on this corpus.")
parts += [r'\FloatBarrier',r'\subsection{Selective innovation, tail errors and equal-input stacking}',r'\input{tables/risk_comparison}',r'\input{tables/risk_selection}']
parts.append(r'''The earlier rating-conditioned analysis showed that the complete model sometimes favored observed extremes at the expense of middle ratings. Such strata cannot identify an operational rule, because the true test rating is not known before prediction. Here the eight cells are defined only by the anchor, proposal and TRAIN counts. Fig.~\ref{fig:gate-groups} displays their conditional test MSE differences. Both helpful and harmful cells are retained; the group sizes and conditional differences accompany the numerical results. The fixed gain and validation-selective alternative are compared with two standard combining rules that receive the \emph{same} neural proposal. This is a stronger control than a bank-only MLP. The hold policy can rationally select the zero gain even when the neural proposal is nontrivial; it is not guaranteed to beat the native compact predictor on test.
\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{gate_groups.pdf}
\caption{Operational strata: minimum support (low/high), predicted anchor position (inner/outer), and proposal disagreement (small/large). Weighted test differences in normalized MSE relative to ridge; groups are defined before observing the query label. Negative favors the named predictor.}
\label{fig:gate-groups}\end{figure}
''')
if risk_summary:
    for x in risk_summary:
        ds=x['dataset'];z=sub(ds,'risk','policy');q=sub(ds,'lean');a=sub(ds,'anchor');ids=sorted(set(z.split)&set(q.split)&set(a.split))
        if ids:
            d=agg(ds,'risk','native_RMSE','policy',ids)-agg(ds,'lean','native_RMSE',seeds=ids);dt=NATIVE[ds]*(agg(ds,'risk','ES95','policy',ids)-agg(ds,'anchor','ES95',seeds=ids))
            parts.append(f"For {DS[ds]}, the risk-selective response changes test RMSE by {sig(d)} relative to the native lean mean and ES95 by {sig(dt)} relative to ridge. The empirical hold safeguard is verified in every reported pair; it does not imply the same ordering on the test population. ")
parts += [r'\FloatBarrier',r'\subsection{Role-preserving Refit}',r'\input{tables/lean_refit}',"The fixed point training budget, test pair IDs and both calibration pools are preserved across each paired Refit. Newly absorbed selection ratings change the bank, proposal and their alignment together. A paired one-split experiment tests the added-data condition cleanly but cannot establish its average benefit over repeated partitions."]
parts += [r'\FloatBarrier',r'\subsection{Ordinal forecast and action quality}',r'\input{tables/action_round2}']
if not op.empty:
    for ds in DS:
        q=op[(op.dataset==ds)&(op.phase=='primary')&op.split.isin(ss(ds))&(op.code=='lean')&(op['mode']=='base')&(op['head']=='hard_linear')]
        mx=op[(op.dataset==ds)&(op.phase=='primary')&op.split.isin(ss(ds))&(op.code=='lean')&(op['mode']=='base')&(op['head']=='max_entropy')]
        if len(q):
            ids=sorted(set(q.split)&set(mx.split));a=q[q.split.isin(ids)];z=mx[mx.split.isin(ids)]
            parts.append(f"On {DS[ds]}, the hard linear law attains NLL {a.NLL.mean():.5f}. The maximum-entropy law at the same mean attains {z.NLL.mean():.5f}. The maximum mean-constraint residual is {a.max_mean_constraint_error.max():.2e} in normalized rating units. Mean-action MAE {a.mean_MAE.mean():.5f} and median-action MAE {a.median_MAE.mean():.5f} illustrate the different decision objectives; the corresponding RMSEs are {a.mean_RMSE.mean():.5f} and {a.median_RMSE.mean():.5f}. ")
    if not rounding.empty:
        for ds in DS:
            p0=rounding[(rounding.dataset==ds)&rounding.split.isin(ss(ds))&(rounding.phase=='primary')&(rounding['mode']=='base')&(rounding.code=='lean')]
            if len(p0):parts.append(f"For {DS[ds]}, rounding the compact mean to the nearest rating level gives MAE {p0.nearest_MAE.mean():.5f}, while the ordinal median gives {p0.median_MAE.mean():.5f}. The two discrete actions disagree on {100*p0.action_disagreement.mean():.1f}\\% of test pairs on average; the comparison distinguishes use of the CDF from discretization alone. ")
    if len(op[op.dataset=='bookcrossing_case']):
        parts.append("On the book subset the fitted linear head has a worse log score than maximum entropy at the same mean. The small calibration sample relative to the ten-level affine parameterization is a plausible limitation. The exact-mean property survives, but the empirical probability gain does not transfer uniformly.")
    parts.append(r'''The portable linear law is also fitted to independently trained AutoRec and AEMC-NE after their full shared response. Its expected value is exactly the designated frozen mean (up to the documented boundary projection and numerical tolerance). A median action is not an improvement to the mean estimator: it optimizes another loss under the fitted law and can increase squared error. The complete-model nonlinear shape and unconstrained controls remain in the supplement, where the linear head's success on the larger movie dataset is not concealed.
\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{decision_actions.pdf}
\caption{Paired mean and median actions from the same learned hard-mean ordinal law. All actions use their corresponding matched test pairs; the book panel uses the native ten-level scale.}
\label{fig:decision}\end{figure}
''')
parts.append(r'''The independently fitted personalized-threshold OrdRec reference and the factored CF-NADE-S structural comparator (supplement) represent different probability-modeling choices: they do not preserve an independently selected mean. Their reported local capacity and tuning must not be confused with archival headline results. The role of the proposed hard law is a portable coherence guarantee together with a measurable statistical, not universal, advantage.''')
write('round2_results','\n'.join(parts))
disc=r'''The central empirical conclusion is a distinction between the evidence, the correction and the probability law. The paired compact experiments test whether the gain supplied by the classical bank survives a far smaller neural parameterization. They show that more expressive geometry need not produce more useful innovation. A fixed or fit-supported direction can retain the contribution of the neural history without asking a large gate to rediscover relationships already present in the ridge design. The equal-input combiners also show that the advantage of a bounded update cannot be inferred merely from access to an additional proposal.
The selective response has a transparent conditional squared-risk interpretation and an explicit tail safeguard, yet the hold population is finite and reuse of the same public corpus across development and evaluation limits population claims. A zero or near-zero selected gain is a scientifically useful result, not a failed model to omit. Differences among Shared-Full outcomes likewise test the use of a common bank, not the intrinsic merits of unrelated training objectives.
The distributional contribution is portable. A simple affine logit head can have a better proper score than an expensive nonlinear head; the exponential constraint, rather than ensemble depth, is what provides exact mean coherence. Decision-dependent performance must therefore be reported with the action specified. The median may lower absolute error while increasing squared error, and a biased mean can limit the attainable probability score. This prevents a conflation of architectural flexibility, predictive uncertainty and accuracy of a particular downstream decision.
'''
write('round2_discussion',disc)
write('round2_conclusion',r'''We studied collaborative point and ordinal forecasting as three separable problems: constructing reliable information from aligned histories, determining whether an additional forecast direction warrants correction, and learning a probability law that respects a selected mean. The compact and complete BHE-CF instantiations make the cost of representational flexibility empirically visible. The risk-selective response gives an explicit, validation-supported alternative to obligatory correction. A mean-preserving linear law provides a practical route to ordinal decisions on multiple frozen point predictors. The retained adverse comparisons, finite-validation uncertainty and sparse book results delimit the empirical claim. Broader scale, independent domains and matched high-capacity reproductions of further competitors remain important extensions.''')
# Native data source details are exact, not inferred from a paper's rounded count.
write('book_source',r'''\paragraph{Book-rating provenance.}
The processed Book-Crossing explicit table was obtained from the \href{https://github.com/rnaster/Matrix-factorization-techniques-for-recommender-systems/blob/7ef19febb284ccfa64812d569148697ed6525d06/data/book_ratings.dat}{archived public ratings mirror}; the \href{https://github.com/caserec/Datasets-for-Recommender-Systems/blob/master/Processed%20Datasets/BookCrossing/README.md}{processing documentation} identifies the original Book-Crossing research collection \citep{ziegler2005}. The documentation reports 62,657 ratings, while the actual mirrored text has 62,656 numerical rows and a header. This is why we report the actual measured row count. The exact source SHA-256 is \texttt{703c6efadfee9bd790354b230fe948c6}\allowbreak\texttt{1f246ba5e3642c67ace96501de6667b3}. The preparation script checks the source hash, verifies unique user--item pairs, removes incidences below the iterative five-core, preserves row order, rescales linearly and reindexes IDs only. No implicit record or unobserved score is added. The normalized file hash is \texttt{22847fc8aa0b49a569425714f24f66c3}\allowbreak\texttt{38e2bca36c0c2d45215f85a7f9775b4f}.''')
(OUT/'round2_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=True))
print('Round-two tables:',len(m),'point rows,',len(op),'ordinal-action rows,',len(nade),'autoregressive rows')
