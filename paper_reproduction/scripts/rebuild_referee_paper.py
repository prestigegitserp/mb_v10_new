"""Rebuild the referee revision tables and figures from complete numerical CSVs."""
import argparse
import hashlib
import json
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

DS = ("ml-100k", "ml-1m", "bookcrossing_case")
LABEL = dict(zip(DS, ("ML-100K", "ML-1M", "Book-Crossing"), strict=True))
SEEDS = {d: list(range(9101,9106)) if d.startswith("ml") else [9301,9302,9303] for d in DS}
NTRAIN = dict(zip(DS,(85500,855179,33790),strict=True))
NTEST = dict(zip(DS,(10000,100021,3952),strict=True))
NHOLD = dict(zip(DS,(900,9003,357),strict=True))
FACTOR = {DS[0]: 1., DS[1]: 1., DS[2]: 2.25}
MODE={"base":"Base","shared":"Shared-SL","bank_shared":"Shared-Full","policy":"Hold-selected"}
METHOD = {"lean":r"\textbf{Lean}","full":"Complete","anchor":"Ridge anchor","mlp":"Bank MLP","boost":"Bank boosting",
          "als":"Residual ALS","autorec":"AutoRec","aemc":"AEMC-NE","risk":"Risk-selective","risk_global":"Global gain",
          "risk_grouped":"Grouped gain","stack_linear":"Equal-input ridge","stack_mlp":"Equal-input MLP","nested":"Nested anchor fit",
          "clip":"Clipped readout","sigmoid":"Sigmoid readout","bmc":"BMC-ADMM (local)",
          "no_kernel":"No kernel","decoder":"Decoder only","fixed_gate":"Fixed gate","linear":"Linear Complete update",
          "fixed_radii":"Fixed radii"}
HEAD = {"max_entropy":"Maximum entropy", "hard_linear":"Hard linear", "free_softmax":"Free softmax",
        "soft_mean":"Soft mean", "proportional_odds":"Proportional odds", "member_shape":"Member shape", "single_shape":"Pooled shape"}
BASE = ("lean", "full", "anchor", "mlp", "boost", "autorec", "aemc")
def cond(d,ds,code=None,mode=None,phase="primary",seeds=None):
    a=d[(d.dataset==ds)&(d.phase==phase)&d.split.isin(SEEDS[ds] if seeds is None else seeds)]
    if code is not None:a=a[a.code==code]
    if mode is not None:a=a[a["mode"]==mode]
    return a.sort_values("split")

def num(v,n=5):
    if v is None or not np.isfinite(v): return "---"
    return f"{v:.{n}f}"

def signed(x,n=5):return f"{x:+.{n}f}"

def table(label,caption,headers,rows,footer="",fmt=None,size="small"):
    fmt=fmt or "l"+"r"*(len(headers)-1)
    tokens=[r"\begin{table}[!htbp]",r"\centering",r"\caption{"+caption+"}",r"\label{"+label+"}",f"\\{size}",
            r"\setlength{\tabcolsep}{4.3pt}",r"\begin{tabular}{@{}"+fmt+r"@{}}",r"\toprule",
            " & ".join(headers)+r" \\",r"\midrule"]
    for row in rows:
        tokens.append(row if isinstance(row,str) else " & ".join(map(str,row))+r" \\")
    tokens+= [r"\bottomrule",r"\end{tabular}"]
    if footer:tokens.append(r"\par\smallskip\parbox{.98\linewidth}{\footnotesize "+footer+"}")
    return "\n".join(tokens+[r"\end{table}"])

def block(title,n):return r"\addlinespace\multicolumn{"+str(n)+r"}{l}{\itshape "+title+r"}\\"
def rebuild(numerical, output):
    T = output / "publication" / "tables"
    F = output / "publication" / "figures"
    output_data = output / "numerical_data"
    for folder in (T, F, output_data):
        folder.mkdir(parents=True, exist_ok=True)

    def read(name):
        return pd.read_csv(numerical / (name + ".csv"))

    def write(name, body):
        (T / (name + ".tex")).write_text(body.rstrip() + "\n", encoding="utf-8")

    def reference_audit(name):
        source = numerical / f"referee_{name}.csv"
        if source.is_file():
            frame = pd.read_csv(source)
            return frame[frame.study == "reference"]
        return pd.DataFrame()

    m=read("round2_point_metrics")
    old=read("point_metrics")
    prob=read("round2_ordinal_actions")
    rounded=read("round2_rounding_actions")
    strata=read("round2_gate_strata")
    pairs=read("round2_paired_intervals")
    status=read("response_checks")
    risk=read("round2_risk_policy").fillna(0)
    cost=read("round2_cost")
    old_prob=read("ordinal_metrics")
    old_cov=read("ordinal_coverage")
    ordrec=read("ordrec_local_metrics")
    ordrec_cov=read("ordrec_local_coverage")
    nade=read("round2_nade")
    accepted_reference = reference_audit("shared_acceptance")
    coverage_reference = reference_audit("ordinal_coverage")

    def coverage(dataset, code, head, splits):
        if coverage_reference.empty or not splits:
            return np.nan, np.nan
        selected = cond(coverage_reference, dataset, code, "base", seeds=splits)
        selected = selected[selected["head"] == head]
        if selected.split.tolist() != splits:
            return np.nan, np.nan
        return selected.coverage_90.mean(), selected.interval_levels.mean()

    def data_get(ds,k,mode="base",phase="primary",seeds=None):
        a=cond(m,ds,k,mode,phase,seeds)
        expected=SEEDS[ds] if seeds is None else seeds
        assert list(a.split)==list(expected),(ds,k,mode,phase,list(a.split),expected)
        return a
    def mean(ds,k,q="native_RMSE",mode="base",phase="primary",seeds=None):
        return data_get(ds,k,mode,phase,seeds)[q].mean()
    def save_csv(name,rows):pd.DataFrame(rows).to_csv(output_data / (name+".csv"),index=False)

    # Point errors on identical cohorts. All baselines and three reporting conditions remain in the paper.
    rows=[]
    for ds in DS:
        rows.append(block(f"{LABEL[ds]} ({len(SEEDS[ds])} splits)",7))
        best={(m0,q):min(mean(ds,c,q,m0) for c in BASE) for m0 in ("base","shared","bank_shared") for q in ("native_RMSE","native_MAE")}
        for c in BASE:
            item=[METHOD[c]]
            for mo in ("base","shared","bank_shared"):
                for met in ("native_RMSE","native_MAE"):
                    value=mean(ds,c,met,mo)
                    item.append((r"\textbf{"+num(value)+"}") if np.isclose(value,best[mo,met],rtol=0,atol=1e-10) else num(value))
            rows.append(item)
    write("rev_point",table("tab:rev-point","Point prediction on matched, development-informed MovieLens partitions and the book case study.",
        ["Predictor","Base RMSE","Base MAE","SL RMSE","SL MAE","Full RMSE","Full MAE"],rows,
        "Errors are in each dataset's native rating units. SL and Full denote Shared-SL and Shared-Full. Bold marks the smallest displayed estimate within each dataset and condition. The held-out split and Refit results are shown separately.",size="small"))

    # Paired uncertainty. Pair IDs are aligned by known, repeated split label, no cross-split bootstrap.
    paired=[];rows=[]
    for ds in DS:
        rows.append(block(LABEL[ds],6))
        for name,mode in (("anchor","base"),("mlp","base"),("boost","base"),("aemc","bank_shared")):
            a=data_get(ds,"lean",mode);b=data_get(ds,name,mode)
            assert np.array_equal(a.split.to_numpy(),b.split.to_numpy())
            x=(a.native_RMSE.to_numpy()-b.native_RMSE.to_numpy())
            mu=float(np.mean(x));sd=float(np.std(x,ddof=1));n=len(x)
            se=sd*math.sqrt(1/n+NTEST[ds]/NTRAIN[ds]);width=float(t.ppf(.975,n-1))*se
            paired.append(dict(dataset=ds,mode=mode,against=name,n=n,mean=mu,paired_sd=sd,corrected_se=se,
                               corrected_low=mu-width,corrected_high=mu+width,wins=int((x<0).sum())))
            rows.append([METHOD[name],MODE[mode],signed(mu),num(sd),f"[{signed(mu-width)}, {signed(mu+width)}]",f"{(x<0).sum()}/{n}"])
    write("rev_paired",table("tab:rev-paired","Paired RMSE differences, Lean minus the named control.",
        ["Control","Condition","Mean","Paired SD",r"Approx. 95\% interval","Wins"],rows,
        r"Estimated from per-split discrepancies in native units, with the Nadeau--Bengio variance approximation. Intervals are descriptive given overlapping splits, use of earlier MovieLens evidence during design, and the small number of partitions. Negative favors Lean."))
    save_csv("revision_paired_rmse",paired)

    split_rows=[];split_data=[]
    for ds in DS:
        rows=cond(m,ds,"lean","base")
        anchor=data_get(ds,"anchor").set_index("split")
        boosting=data_get(ds,"boost").set_index("split")
        for row in rows.itertuples():
            dsx=dict(dataset=ds,split=row.split,lean_RMSE=row.native_RMSE,lean_MAE=row.native_MAE,
                     delta_vs_anchor=row.native_RMSE-anchor.loc[row.split,"native_RMSE"],
                     delta_vs_boost=row.native_RMSE-boosting.loc[row.split,"native_RMSE"])
            split_data.append(dsx)
            split_rows.append([LABEL[ds],row.split,num(row.native_RMSE),num(row.native_MAE),signed(dsx["delta_vs_anchor"]),signed(dsx["delta_vs_boost"])])
    write("rev_individual_splits",table("tab:rev-split-values","Individual Primary partitions for Lean and its paired RMSE contrasts.",
        ["Data","Split","Lean RMSE","Lean MAE",r"$\Delta$ anchor",r"$\Delta$ boosting"],split_rows,
        "Native rating units. The MovieLens partition assignments informed development and the estimates are reported as descriptive."))
    save_csv("revision_point_per_split",split_data)

    rows=[]
    for ds in DS:
        sd=SEEDS[ds][0]
        small=cond(pairs,ds,"lean","base",seeds=[sd]).set_index("metric")
        assert set(small.index)=={"MSE","MAE"}
        row=[LABEL[ds],sd]
        for met in ("MSE","MAE"):
            v=small.loc[met];sc=FACTOR[ds]**(2 if met=="MSE" else 1)
            row.extend([signed(v.difference*sc),f"[{signed(v.lo*sc)}, {signed(v.hi*sc)}]"])
        rows.append(row)
    write("rev_cluster",table("tab:rev-cluster","User-cluster differences on the first listed Primary split, Lean minus the anchor.",
        ["Data","Split",r"$\Delta$ MSE",r"95\% interval",r"$\Delta$ MAE",r"95\% interval"],rows,
        "Paired bootstrap of users within a fixed test set and fixed fits. The endpoints describe conditional loss differences in native rating units. The supplement contains the intervals for every split."))

    # Hold selection versus genuinely held-out test change. Compute mean MSE over split-level MSE, not square of mean RMSE.
    rows=[];audit=[];risks=[]
    for ds in DS:
        a=data_get(ds,"anchor");r=data_get(ds,"risk","policy")
        v=risk[risk.dataset==ds].iloc[0]
        test_delta=float(np.mean(r.RMSE.to_numpy()**2-a.RMSE.to_numpy()**2))
        bound=math.sqrt(2*math.log(8/.05)/NHOLD[ds])
        risks.append(dict(dataset=ds,hold_n=NHOLD[ds],hold_mse_delta=v.hold_mse_delta,
            test_mse_delta=test_delta,hold_tail_excess_delta=v.hold_tail_delta,
            original_mse_margin=16*bound,tightened_mse_margin=8*bound,tail_margin=bound))
        rows.append([LABEL[ds],"/".join(str(int(v[k])) for k in ("zero","fixed","global","grouped")),
              signed(v.hold_mse_delta,6),signed(test_delta,6),signed(v.hold_tail_delta,6),
              signed(float((r.P95AE.mean()-a.P95AE.mean())*FACTOR[ds])),signed(float((r.ES95.mean()-a.ES95.mean())*FACTOR[ds]))])
        for c,mo in (("anchor","base"),("lean","base"),("risk","policy"),("stack_linear","policy"),("stack_mlp","policy")):
            x=data_get(ds,c,mo)
            audit.append(dict(dataset=ds,code=c,mode=mo,rmse=x.native_RMSE.mean(),mae=x.native_MAE.mean(),
                              p95=x.P95AE.mean()*FACTOR[ds],es95=x.ES95.mean()*FACTOR[ds]))
    write("rev_risk",table("tab:rev-risk","Hold-selected corrections versus the ridge anchor on Hold and Test.",
        ["Data","Z/F/G/C",r"Hold $\Delta$MSE",r"Test $\Delta$MSE",r"Hold $\Delta$tail",r"Test $\Delta$P95",r"Test $\Delta$ES95"],rows,
        "Z/F/G/C counts zero, fixed, global and cell-specific gains. Hold tail is excess above the Fit-defined threshold. All MSE and Hold-tail columns use the common [1,5] coordinate. The two Test tail summaries use native units. Test MSE is the mean of within-split squared RMSE differences for the selected rule and anchor.",size="footnotesize"))
    save_csv("revision_hold_test_risk",risks)
    rows=[]
    for ds in DS:
        rows.append(block(LABEL[ds],5))
        for a in audit:
            if a["dataset"]==ds:
                rows.append([METHOD[a["code"]],*[num(a[k]) for k in ("rmse","mae","p95","es95")]])
    write("rev_stacks",table("tab:rev-stacks","Fixed gain, Hold-selected gain and equal-input regression controls.",
        ["Predictor","RMSE","MAE","P95AE","ES95"],rows,"Mean across matched Primary splits. Errors are in native rating units. Ridge/MLP stacks use identical proposal, anchor and classical features.",size="small"))

    # Logged response acceptance and an observed-change audit for rows without fit logs.
    rows=[];response=[]
    for ds in DS:
        rows.append(block(LABEL[ds],5))
        for c in BASE:
            vals=[]
            for mo in ("shared","bank_shared"):
                original=data_get(ds,c).set_index("split")
                re=data_get(ds,c,mo).set_index("split")
                changed=int((~np.isclose(original.native_RMSE,re.native_RMSE,rtol=0,atol=1e-12) |
                             ~np.isclose(original.native_MAE,re.native_MAE,rtol=0,atol=1e-12)).sum())
                audited = cond(accepted_reference, ds, c, mo) if not accepted_reference.empty else pd.DataFrame()
                if list(audited.get("split", [])) == SEEDS[ds]:
                    detail = audited
                else:
                    detail = cond(status, ds, c, mo)
                known=len(detail)==len(SEEDS[ds]) and detail.split.nunique()==len(SEEDS[ds])
                if known and detail is not audited:
                    o=cond(old,ds,c,mo).set_index("split").loc[re.index]
                    assert np.allclose(o.RMSE,re.RMSE,rtol=0,atol=1e-6),(ds,c,mo)
                accepted=int(detail.status.eq("HOLD_ACCEPTED").sum()) if known else None
                response.append(dict(dataset=ds,code=c,mode=mo,logged_accepted=accepted,changed_test_metrics=changed,n=len(re),logged=known))
                vals.extend((f"{accepted}/{len(re)}" if known else "---", f"{changed}/{len(re)}"))
            rows.append([METHOD[c],*vals])
    write("rev_acceptance",table("tab:rev-acceptance","Shared-response fit acceptance and changes in recorded test scores.",
        ["Predictor","SL accepted","SL changed","Full accepted","Full changed"],rows,
        "Acceptance comes from the matching Fit/Hold status records. Changed means RMSE or MAE differs from Base at export precision. Dashes indicate unavailable status records.",size="footnotesize"))
    save_csv("revision_shared_response_counts",response)

    # Ordinal actions for every exported point/scenario combination, with maximum entropy as an explicit control.
    action_rows=[];action_items=[]
    for ds in DS:
        keys=[("base",k) for k in ("lean","anchor","full","autorec","aemc")]+[("bank_shared",k) for k in ("lean","anchor","full","autorec","aemc")]+[("policy","risk")]
        action_rows.append(block(LABEL[ds],7))
        for mo,c in keys:
            r=cond(rounded,ds,c,mo)
            q=cond(prob,ds,c,mo)
            mx=q[q["head"]=="max_entropy"]
            hard=q[q["head"]=="hard_linear"]
            assert list(r.split)==list(mx.split)==list(hard.split)==SEEDS[ds],(ds,c,mo)
            a=dict(dataset=ds,mode=mo,code=c,n=len(r),mean_mae=r.continuous_MAE.mean(),nearest_mae=r.nearest_MAE.mean(),
                   maxent_median_mae=mx.median_MAE.mean(),learned_median_mae=hard.median_MAE.mean(),
                   difference=hard.median_MAE.mean()-r.nearest_MAE.mean())
            action_items.append(a)
            action_rows.append([METHOD[c],MODE[mo],num(a["mean_mae"]),num(a["nearest_mae"]),num(a["maxent_median_mae"]),
                                num(a["learned_median_mae"]),signed(a["difference"])])
    write("rev_all_actions",table("tab:rev-actions","Absolute error of the mean, nearest rating, and two ordinal medians.",
        ["Predictor","Condition","Mean","Nearest","MaxEnt med.","Linear med.",r"Linear $-$ nearest"],action_rows,
        "Native rating units. Each row uses a single frozen point forecast in its designated condition. Both ordinal heads preserve its interior-projected mean. Point-only controls lack archived distributional predictions and are omitted here.",size="footnotesize"))
    save_csv("revision_decision_comparison",action_items)

    # Proper scores. Older distributions store RPS as the sum, portable exports additionally store the normalized field.
    proper=[];rows=[]
    for ds in DS:
        rows.append(block(LABEL[ds],7))
        for h in ("max_entropy","hard_linear"):
            q=cond(prob,ds,"lean","base");q=q[q["head"]==h]
            cover, width = coverage(ds, "lean", h, q.split.tolist())
            x=dict(dataset=ds,predictor="Lean",head=h,n=len(q),NLL=q.NLL.mean(),RPS_norm=q.normalized_RPS.mean(),
                   ECE=q.ECE.mean(),coverage90=cover,levels90=width,source="round2_ordinal_actions")
            proper.append(x)
            rows.append([f"Lean / {HEAD[h]}",len(q),num(x["NLL"]),num(x["RPS_norm"]),num(x["ECE"]),num(cover,3),num(width,3)])
        if ds.startswith("ml"):
            for h in ("max_entropy","hard_linear","member_shape","single_shape","soft_mean","free_softmax","proportional_odds"):
                a=cond(old_prob,ds);q=a[(a.base=="full")&(a["head"]==h)]
                cv=cond(old_cov,ds);cv=cv[(cv.base=="full")&(cv["head"]==h)&np.isclose(cv.nominal,.90)]
                assert len(q)==len(cv)==5 and list(q.split)==list(cv.split),(ds,h)
                x=dict(dataset=ds,predictor="Complete",head=h,n=len(q),NLL=q.NLL.mean(),RPS_norm=q.RPS.mean()/4,
                       ECE=q.ECE.mean(),coverage90=cv.coverage.mean(),levels90=cv.interval_levels.mean(),source="ordinal_metrics")
                proper.append(x)
                rows.append([f"Complete / {HEAD[h]}",len(q),num(x["NLL"]),num(x["RPS_norm"]),num(x["ECE"]),num(x["coverage90"],3),num(x["levels90"],3)])
        if ds=="ml-100k":
            q=cond(ordrec,ds);cv=cond(ordrec_cov,ds);cv=cv[np.isclose(cv.nominal,.90)]
            assert len(q)==len(cv)==5
            x=dict(dataset=ds,predictor="OrdRec-SVD++",head="local",n=len(q),NLL=q.NLL.mean(),RPS_norm=q.RPS.mean()/4,
                   ECE=q.ECE.mean(),coverage90=cv.coverage.mean(),levels90=cv.interval_levels.mean(),source="ordrec_local")
            proper.append(x)
            rows.append(["OrdRec-SVD++ (local)",len(q),num(x["NLL"]),num(x["RPS_norm"]),num(x["ECE"]),num(x["coverage90"],3),num(x["levels90"],3)])
        q=cond(nade,ds)
        cover, width = coverage(ds, "nade", "local_end_to_end", q.split.tolist())
        x=dict(dataset=ds,predictor="CF-NADE-S",head="local",n=len(q),NLL=q.NLL.mean(),RPS_norm=q.normalized_RPS.mean(),
               ECE=q.ECE.mean(),coverage90=cover,levels90=width,source="round2_nade")
        proper.append(x)
        rows.append(["CF-NADE-S (local)",len(q),num(x["NLL"]),num(x["RPS_norm"]),num(x["ECE"]),num(cover,3),num(width,3)])
    write("rev_proper",table("tab:rev-proper","Ordinal forecasts on Primary partitions. Smaller NLL, normalized RPS and ECE are preferable.",
        ["Predictor / probability head","Splits","NLL",r"RPS$_{\rm norm}$","ECE",r"90\% cov.","Levels"],rows,
        "Each dataset is on its own rating scale. Complete shape ablations and OrdRec use the five aligned movie test partitions. CF-NADE-S on 1M uses only two, so its aggregate is not ranked with five-split estimates. Coverage and mean interval width are shown where archived; dashes indicate no retained interval summary. The matched subset comparison is given in the supplement.",size="footnotesize"))
    save_csv("revision_probability_scores",proper)
    subsets=[]
    for ds in DS:
        keys=cond(nade,ds).split.tolist()
        for h in ("max_entropy","hard_linear"):
            q=cond(prob,ds,"lean","base",seeds=keys)
            q=q[q["head"]==h]
            subsets.append([LABEL[ds],f"Lean / {HEAD[h]}",len(q),num(q.NLL.mean()),num(q.normalized_RPS.mean()),num(q.ECE.mean())])
        q=cond(nade,ds,seeds=keys)
        subsets.append([LABEL[ds],"CF-NADE-S (local)",len(q),num(q.NLL.mean()),num(q.normalized_RPS.mean()),num(q.ECE.mean())])
    write("rev_probability_matched",table("tab:rev-prob-matched","Matched intersections for the local autoregressive ordinal comparator.",
        ["Data","Predictor","Splits","NLL",r"RPS$_{\rm norm}$","ECE"],subsets,
        "The 1M intersection is splits 9101 and 9102. Every row uses its recorded point or ordinal fit. No scores from the larger-capacity external study enter these aggregates."))

    # Retrained controls and external bounded baseline on the one matched split.
    rows=[]
    for code in ("full","nested","no_kernel","fixed_radii","fixed_gate","decoder","clip","sigmoid","linear","bmc","anchor"):
        d=cond(old,DS[0],code,"base",seeds=[9101])
        assert len(d)==1,(code,len(d))
        x=d.iloc[0]
        rows.append([METHOD[code],num(x.RMSE),num(x.MAE)])
    write("rev_controls",table("tab:rev-controls","Retrained readout controls and local BMC-ADMM on ML-100K, split 9101.",
        ["Predictor","Base RMSE","Base MAE"],rows,
        "Readout and nested-anchor variants alter Complete only. The sigmoid control shifts a centered decoder logit, with interior truncation. All of these controls are matched within this split. Additional controls and historical MBMF fits are in the supplement."))

    # Summaries of costs without imputing a TRAIN bank to independent Base controls.
    rows=[];cost_rows=[]
    for ds in DS:
        rows.append(block(LABEL[ds],6))
        for code in ("lean","full","anchor","mlp","boost","autorec","aemc"):
            v=cost[(cost.dataset==ds)&(cost.code==code)].iloc[0]
            independent=code in ("aemc","autorec")
            base=v.head_sec if independent else v.bank_plus_head_sec
            bank=0. if independent else v.bank_sec
            cost_rows.append(dict(dataset=ds,code=code,head=v.head_sec,bank_for_base=bank,base_fit_plus_required_bank=base,parameters=v.parameters))
            rows.append([METHOD[code],num(v.head_sec,2),num(bank,2),num(base,2),
                f"{int(v.parameters):,}" if np.isfinite(v.parameters) else "---",
                num(v.shared_response_sec,3)])
    write("rev_cost",table("tab:rev-cost","Recorded CPU fit costs. An independent reconstruction fit does not build the bank for Base.",
        ["Predictor","Fit (s)","Bank (s)","Base total (s)","Parameters","Full response (s)"],rows,
        "The bank column counts five complementary fits and the full training fit. The Base total excludes distribution fitting. The response column is an additional timing where retained, from a smaller set of cohorts. Shared-Full for independent reconstructions also requires the common bank. Timings came from concurrent CPU jobs.",size="footnotesize"))
    save_csv("revision_base_cost",cost_rows)

    # Fold-wise empirical risk bars. Both groups below were defined from TRAIN support and predictions.
    plt.rcParams.update({"font.size":10, "pdf.fonttype":42, "font.family":"DejaVu Sans"})
    palette={"lean":"#007b84","risk":"#9b452a","nearest":"#6b7180","mean":"#314a72","maxent":"#693c81"}
    def plot_save(fig,name):
        for extension in ("pdf","png"):
            fig.savefig(F/(name+"."+extension),dpi=300,bbox_inches="tight")
        plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(10.6,3.35),layout="constrained",sharey=True)
    groups=["Low / inner / small","Low / inner / large","Low / outer / small","Low / outer / large",
            "High / inner / small","High / inner / large","High / outer / small","High / outer / large"]
    for ds,ax in zip(DS,axs,strict=True):
        d=cond(strata,ds)
        ax.axvline(0,color="0.26",lw=.8)
        for code,off,hatch,label in (("lean",-.17,"","Fixed gain"),("risk",.17,"///","Hold-selected")):
            v=d[d.code==code].copy()
            # Weight each group's contribution by all tested pairs, then average splits.
            denom=v.groupby("split").n.sum()
            v["weighted"]=v.MSE_difference*v.n/v.split.map(denom)
            u=v.pivot(index="split",columns="group",values="weighted").reindex(index=SEEDS[ds],columns=range(8)).fillna(0).mean()
            ax.barh(np.arange(8)+off,1e3*u,.31,color=palette[code],edgecolor="0.15",linewidth=.45,hatch=hatch,label=label)
        ax.set_title(LABEL[ds],fontweight="bold",loc="left")
        ax.set_xlabel(r"Weighted change in MSE ($\times 10^3$)")
        ax.grid(axis="x",alpha=.19)
        ax.spines[["top","right"]].set_visible(False)
    axs[0].set_yticks(range(8),groups);axs[0].invert_yaxis()
    axs[2].legend(frameon=False,loc="best",fontsize=8)
    plot_save(fig,"gate_groups_revision")

    # A zero-based axis for point decisions and distinct keys for grayscale.
    fig,axs=plt.subplots(1,3,figsize=(10.1,3.55),layout="constrained")
    for ds,ax in zip(DS,axs,strict=True):
        a=next(v for v in action_items if v["dataset"]==ds and v["mode"]=="base" and v["code"]=="lean")
        vals=[a["mean_mae"],a["nearest_mae"],a["maxent_median_mae"],a["learned_median_mae"]]
        bars=ax.bar(range(4),vals,color=[palette[k] for k in ("mean","nearest","maxent","lean")],
                    edgecolor="0.17",linewidth=.55)
        for b,h in zip(bars,("","//","..","xx"),strict=True):b.set_hatch(h)
        ax.bar_label(bars,labels=[num(v,4) for v in vals],padding=3,fontsize=7.5)
        ax.set_xticks(range(4),("Mean","Nearest","MaxEnt\nmedian","Linear\nmedian"),fontsize=8)
        ax.set_ylim(0,max(vals)*1.22)
        ax.set_title(LABEL[ds],loc="left",fontweight="bold")
        ax.set_ylabel("Mean absolute error")
        ax.spines[["top","right"]].set_visible(False)
    plot_save(fig,"decision_actions_revision")

    fig,axs=plt.subplots(1,3,figsize=(10.8,3.45),layout="constrained")
    for ds,ax in zip(DS,axs,strict=True):
        ax.axhline(0,color="0.30",lw=.8)
        anchor=mean(ds,"anchor")
        c0={v["code"]:v for v in cost_rows if v["dataset"]==ds}
        for i,code in enumerate(("lean","full","anchor","mlp","boost","autorec","aemc")):
            x=c0[code]["base_fit_plus_required_bank"]
            y=1e3*(mean(ds,code)-anchor)
            col=palette["lean"] if code=="lean" else "#3f4654" if code in ("autorec","aemc") else "#99634d"
            ax.scatter(x,y,c=col,s=36,marker=("D" if code=="lean" else "s" if code in ("autoenc","aemc","autorec") else "o"),edgecolors="white",linewidths=.4)
            ax.annotate(("Lean","Complete","Ridge","MLP","Boost","AutoRec","AEMC")[i],(x,y),xytext=(4,4+i%3*6),textcoords="offset points",fontsize=7)
        ax.set_xscale("log");ax.set_xlabel("Base fit + required bank (s)")
        ax.set_ylabel(r"RMSE minus anchor ($\times 10^3$)")
        ax.set_title(LABEL[ds],loc="left",fontweight="bold")
        ax.grid(alpha=.20)
        ax.spines[["top","right"]].set_visible(False)
    plot_save(fig,"point_cost_revision")

    figures = ("gate_groups_revision", "decision_actions_revision", "point_cost_revision")
    files = [F / f"{name}.{ext}" for name in figures for ext in ("pdf", "png")]
    manifest = {"figures": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (output / "PAPER_REVISED_FIGURES.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Exported the three referee-revised figures and the associated tables.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numerical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    q = parser.parse_args()
    rebuild(q.numerical, q.output)
