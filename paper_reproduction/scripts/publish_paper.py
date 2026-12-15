"""Export reproducible figures and numerical tables from frozen study outputs."""
import argparse
import hashlib
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from round2_prob import tilt
from study_paths import ARTIFACT, HISTORICAL, NUMERICAL, OUTPUT, PUBLICATION, WORK
from verify_round2 import verify

LABELS = {"ml-100k":"ML-100K", "ml-1m":"ML-1M", "bookcrossing_case":"Book-Crossing"}
FIG = PUBLICATION / "figures"
SOURCES = {
    "point_per_split":"round2_runs/*/*/*/round2_metrics.csv",
    "ordinal_per_split":"round2_runs/*/*/*/ordinal_round2_metrics.csv",
    "paired_user_intervals":"round2_runs/*/*/*/round2_pairs.csv",
    "decision_per_split":"round2_runs/*/*/*/ordinal_rounding_actions.csv",
    "risk_groups":"round2_runs/*/*/*/gate_strata.csv",
    "inference":"round2_runs/*/*/*/inference_round2.csv",
    "response_timing":"round2_runs/*/*/*/response_timing_round2.csv",
    "model_seeds":"seed_extension/*/*/seed_metrics.csv",
    "cf_nade_local":"round2_runs/*/*/*/nade_metrics.csv",
    "cf_nade_capacity":"round2_runs/*/*/*/nade_wide_metrics.csv",
    "autorec_width":"width_audit/*/*/width_validation.csv",
    "shape_budget":"runs/*/*/*/shape_budget.csv",
    "anchor_sensitivity":"anchor_sensitivity.csv",
}
PLOTS = set("""anchor_sensitivity architecture conditional_intervals coverage decision_actions evidence_cost
framework_lean gate_groups lean_pareto mean_fibre paired_splits reduced_sensitivity refit_changes reliability
retrained_ablation shared_comparison support_and_bias training_curves variance_calibration""".split())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path, obj):
    tmp=path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


def collect(pattern,datasets):
    values=[]
    for p in sorted(WORK.glob(pattern)):
        a=pd.read_csv(p)
        if "dataset" in a:
            a=a[a.dataset.isin(datasets)]
        if len(a):
            values.append(a)
    return pd.concat(values,ignore_index=True) if values else pd.DataFrame()


def coverage(datasets,full,pilot):
    rows=[]
    for ds in datasets:
        seeds=(9301,9302,9303) if ds=="bookcrossing_case" else (9101,9102,9103,9104,9105)
        panels=[(s,"primary") for s in (seeds[:1] if pilot else seeds)]
        if ds!="bookcrossing_case" and not pilot:
            panels.append((9101,"refit"))
            if full:
                panels.append((9201,"primary"))
        for split,phase in panels:
            path=WORK/"round2_runs"/ds/str(split)/phase
            required=["LOCK.json","cohort.json","responses.npz","round2_metrics.csv","ordinal_round2_metrics.csv",
                      "ordinal_round2_parameters.json","ordinal_round2_lock.json","ordinal_rounding_actions.csv"]
            files=[n for n in required if not (path/n).is_file()]
            keys={"lean","anchor","als"}
            if phase=="primary":
                keys|={"mlp","boost"}
            if full:
                keys.add("full")
                if split!=9201:
                    keys|={"autorec","aemc"}
            active=set(json.loads((path/"LOCK.json").read_text())["frozen_base"]) if not files else set()
            rows.append(dict(dataset=ds,split=split,phase=phase,available=not files and keys<=active,
                             missing_files=" ".join(files),missing_controls=" ".join(sorted(keys-active))))
    frame=pd.DataFrame(rows)
    frame.to_csv(NUMERICAL/"study_coverage.csv",index=False)
    if not frame.available.all():
        raise SystemExit("Incomplete paper cohorts:\n"+frame[~frame.available].to_string(index=False))
    return rows


def save(fig,name):
    for ext in ("pdf","png"):
        fig.savefig(FIG/f"{name}.{ext}",bbox_inches="tight",dpi=300)
    plt.close(fig)


def diagram():
    fig, ax=plt.subplots(figsize=(10,3.5),layout="constrained")
    ax.set(xlim=(0,10),ylim=(0,4));ax.axis("off")
    nodes=[(1,2,"TRAIN folds"),(3,3,"Evidence bank"),(3,1,"Bilateral history"),
           (5,3,"Ridge anchor"),(5,1,"Member proposals"),(7,2,"Bounded innovation"),(9,2,"Ordinal law")]
    for a,b in ((0,1),(0,2),(1,3),(2,4),(3,5),(4,5),(5,6)):
        ax.annotate("",nodes[b][:2],nodes[a][:2],arrowprops=dict(arrowstyle="-|>",color="#52687a",shrinkA=41,shrinkB=41))
    for x,y,t in nodes:
        ax.text(x,y,t,ha="center",va="center",bbox=dict(boxstyle="round,pad=.55",fc="#e4f0ef",ec="#829baa"))
    ax.set_title("Complete reference estimator",loc="left",fontweight="bold")
    save(fig,"architecture")
    lv=np.arange(1.,6.);m=3.4
    logits=np.stack([np.zeros(5),-1.35*(lv-m)**2,.73*(lv-3.5)**2])
    prob=tilt(logits,np.full(3,m),lv)
    fig,ax=plt.subplots(figsize=(7.5,3.4),layout="constrained")
    for j,(name,color) in enumerate(zip(("Maximum entropy","Concentrated shape","Dispersed shape"),("#9eafb8","#087e83","#62528a"),strict=True)):
        ax.bar(lv+.22*(j-1),prob[j],.21,label=name,color=color)
    ax.axvline(m,ls="--",color="#243b53",label="Common expectation")
    ax.set(xlabel="Rating category",ylabel="Probability",xticks=lv);ax.legend(frameon=False)
    save(fig,"mean_fibre")


def checkpoint_audit(datasets):
    import torch
    traces=[];main=[]
    models = [*(WORK/"round2_runs").glob("*/*/*/lean*.pt"),*(WORK/"seed_extension").glob("*/*/lean29.pt")]
    sidecars = [*(WORK/"round2_runs").glob("*/*/*/lean*_selection.json"),
                *(WORK/"seed_extension").glob("*/*/lean29_selection.json")]
    paths = {*models, *(p.with_name(p.name.removesuffix("_selection.json") + ".pt") for p in sidecars)}
    for path in sorted(paths):
        if "resume" in path.name:
            continue
        ds,split,phase=(*path.parts[-3:-1],"primary") if "seed_extension" in path.parts else path.parts[-4:-1]
        if ds not in datasets:
            continue
        record_path = path.with_name(path.stem + "_selection.json")
        if path.is_file():
            saved = torch.load(path, weights_only=True, map_location="cpu")["report"]
            report = {"sha256": digest(path), **saved}
            if WORK.is_relative_to(OUTPUT):
                write(record_path, report)
        else:
            report = json.loads(record_path.read_text(encoding="utf-8"))
        hist=report["history"];e=report["selected_epoch"];cap=report["epoch_cap"]
        chosen=next(z["selection_RMSE"] for z in hist if z["epoch"]==e)
        if report.get("fixed_epoch") is None and abs(chosen-min(row["selection_RMSE"] for row in hist))>1e-7:
            raise ValueError(f"Lean selection mismatch: {path}")
        tag=dict(dataset=ds,split=int(split),phase=phase,seed=report["seed"])
        main.append(dict(**tag,selection_RMSE=chosen,best_epoch=e,epoch_cap=cap,last_epoch=hist[-1]["epoch"],
                         best_at_cap=e==cap,sha256=report["sha256"]))
        traces.extend(dict(**tag,**r) for r in hist)
    if main:
        pd.DataFrame(main).to_csv(NUMERICAL/"lean_checkpoint_audit.csv",index=False)
        pd.DataFrame(traces).to_csv(NUMERICAL/"lean_selection_history.csv",index=False)


def lean_plots(datasets):
    r=collect(SOURCES["decision_per_split"],datasets)
    r=r[(r.code=="lean")&(r["mode"]=="base")&(r.phase=="primary")&(r.split!=9201)]
    actions=r.groupby("dataset")[["continuous_MAE","nearest_MAE","median_MAE"]].mean()
    actions["gain_beyond_rounding"]=actions.nearest_MAE-actions.median_MAE
    actions["gain_beyond_rounding_pct"]=100*actions.gain_beyond_rounding/actions.nearest_MAE
    actions.to_csv(NUMERICAL/"median_vs_rounding_summary.csv")
    fig,axs=plt.subplots(1,len(datasets),figsize=(3.7*len(datasets),3.3),squeeze=False,layout="constrained")
    for ds,ax in zip(datasets,axs[0],strict=True):
        a=actions.loc[ds,["continuous_MAE","nearest_MAE","median_MAE"]]
        bar=ax.bar(["Mean","Nearest","Median"],a,color=["#9eafb8","#c36647","#087e83"])
        ax.bar_label(bar,fmt="%.4f",padding=3,fontsize=8)
        ax.set(title=LABELS[ds],ylabel="MAE (native units)",ylim=(0,1.18*a.max()))
    save(fig,"mean_nearest_median")
    reliability=[];coverage_rows=[]
    for path in sorted((WORK/"round2_runs").glob("*/*/*/ordinal_round2_parameters.json")):
        ds,split,phase=path.parts[-4:-1]
        if ds not in datasets:
            continue
        params=json.loads(path.read_text())
        with np.load(path.with_name("responses.npz"),allow_pickle=False) as z:
            lv=np.linspace(1,5,10 if ds=="bookcrossing_case" else 5)
            y=np.rint((z["test_y"]-1)*(len(lv)-1)/4).astype(int)
            for mode in ("base","bank_shared"):
                m=z[f"{mode}__lean__test"].astype(float).clip(1.00004,4.99996)
                x=np.column_stack([z["test_features"].astype(float),(m-3)/4])
                for h in ("max_entropy","hard_linear"):
                    q=params[f"{mode}__lean__{h}"]
                    l=np.zeros((len(m),len(lv))) if q["w"] is None else (np.column_stack([np.ones(len(m)),(x-q["feature_mean"])/q["feature_std"]])@q["w"])
                    cdf=tilt(l,m,lv).cumsum(1)
                    key=dict(dataset=ds,split=int(split),phase=phase,mode=mode,head=h)
                    for j in range(len(lv)-1):
                        p=cdf[:,j];bins=(p*10).astype(int).clip(0,9)
                        for b in np.unique(bins):
                            mask=bins==b
                            reliability.append(dict(**key,threshold=j+1,bin=int(b),n=int(mask.sum()),predicted=p[mask].mean(),observed=(y[mask]<=j).mean()))
                    for nominal in (.50,.8,.9,.95):
                        lo=(cdf>=(1-nominal)/2).argmax(1);hi=(cdf>=(1+nominal)/2).argmax(1)
                        coverage_rows.append(dict(**key,nominal=nominal,empirical=((y>=lo)&(y<=hi)).mean(),mean_levels=(hi-lo+1).mean()))
    for name,rows,x,y in (("lean_reliability",reliability,"predicted","observed"),("lean_coverage",coverage_rows,"nominal","empirical")):
        df=pd.DataFrame(rows);df.to_csv(NUMERICAL/f"{name}.csv",index=False)
        fig,axs=plt.subplots(1,len(datasets),figsize=(3.7*len(datasets),3.3),squeeze=False,layout="constrained")
        for ds,ax in zip(datasets,axs[0],strict=True):
            q=df[(df.dataset==ds)&(df["mode"]=="base")&(df.phase=="primary")&(df.split!=9201)]
            ax.plot([0,1],[0,1],":",color="#9eafb8")
            for head,color in (("max_entropy","#9eafb8"),("hard_linear","#087e83")):
                z=q[q["head"]==head]
                if name=="lean_reliability":
                    u=z.assign(px=z[x]*z.n,py=z[y]*z.n).groupby("bin")[["px","py","n"]].sum()
                    ax.plot(u.px/u.n,u.py/u.n,"o-",label=head,color=color)
                else:
                    u=z.groupby(x)[y].mean()
                    ax.plot(u.index,u,"o-",label=head,color=color)
            ax.set(title=LABELS[ds],xlabel=x.capitalize(),ylabel=y.capitalize())
        axs[0,0].legend(frameon=False,fontsize=8)
        save(fig,name)


def workbook():
    with pd.ExcelWriter(OUTPUT/"paper_results.xlsx",engine="xlsxwriter",
                        engine_kwargs={"options":{"strings_to_formulas":False,"strings_to_urls":False}}) as pkg:
        index=[]
        for i,path in enumerate(sorted(NUMERICAL.glob("*.csv")),1):
            f=pd.read_csv(path)
            if len(f)>=1048576:
                index.append(dict(sheet="",csv=path.name,rows=len(f)))
                continue
            sheet=f"{i:02d}_{path.stem}"[:31]
            f.to_excel(pkg,sheet_name=sheet,index=False,freeze_panes=(1,0))
            index.append(dict(sheet=sheet,csv=path.name,rows=len(f)))
        pd.DataFrame(index).to_excel(pkg,sheet_name="Index",index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=("lean","paper"),required=True)
    p.add_argument("--datasets",required=True);p.add_argument("--first-split",action="store_true")
    args=p.parse_args();datasets=args.datasets.split(",")
    for folder in (FIG,PUBLICATION/"tables",NUMERICAL):folder.mkdir(parents=True,exist_ok=True)
    expected=coverage(datasets,args.profile=="paper",args.first_split)
    from nade_control import restore_probability_exports
    if WORK.is_relative_to(OUTPUT):
        for folder in (WORK / "round2_runs").glob("*/*/*"):
            if folder.parts[-3] in datasets:
                restore_probability_exports(folder)
    audit=verify(WORK/"round2_runs",set(datasets))
    if not all(audit[k] for k in ("cohorts","point_rows","ordinal_rows")):
        raise ValueError("No verified point and ordinal outputs")
    write(OUTPUT/"paper_integrity.json",audit)
    for name,pattern in SOURCES.items():
        df=collect(pattern,datasets)
        if not df.empty:df.to_csv(NUMERICAL/f"{name}.csv",index=False)
    for path in sorted((WORK/"review").glob("*.csv")):
        df=collect(str(path.relative_to(WORK)),datasets)
        if not df.empty:df.to_csv(NUMERICAL/path.name,index=False)
    checkpoint_audit(datasets)
    full=args.profile=="paper" and not args.first_split and set(datasets)==set(LABELS)
    historical=(HISTORICAL/"historical_loss_validation.csv").is_file()
    if full:
        for script in ("build_complete_paper.py","build_round2_paper.py"):
            subprocess.run([sys.executable,str(ARTIFACT/"scripts"/script)],check=True)
        diagram()
        missing=[f"{n}{e}" for n in sorted(PLOTS-({"reduced_sensitivity"} if not historical else set()))
                 for e in (".pdf",".png") if not (FIG/f"{n}{e}").is_file()]
        if missing:raise FileNotFoundError(f"Missing fresh publication figures: {missing}")
    lean_plots(datasets)
    subprocess.run([sys.executable, str(ARTIFACT / "scripts/referee_exports.py"),
                    "--datasets", args.datasets], check=True)
    if full:
        subprocess.run([sys.executable, str(ARTIFACT / "scripts/rebuild_referee_paper.py"),
                        "--numerical", str(NUMERICAL), "--output", str(OUTPUT)], check=True)
    write(NUMERICAL/"analytical_checks.json",json.loads(subprocess.check_output(
        [sys.executable,str(ARTIFACT/"scripts/theory_checks.py")],text=True)))
    workbook()
    files=sorted(p for p in [*PUBLICATION.rglob("*"),*NUMERICAL.glob("*"),OUTPUT/"paper_results.xlsx",
                             OUTPUT/"paper_integrity.json"] if p.is_file())
    write(OUTPUT/"PAPER_REPRODUCTION_MANIFEST.json",dict(schema=1,profile=args.profile,datasets=datasets,
          cohorts=expected,first_split=args.first_split,
          historical_evidence={p.name:digest(p) for p in HISTORICAL.glob("*.csv")} if full else {},
          missing_historical_figures=["reduced_sensitivity"] if full and not historical else [],
          files=[dict(path=p.relative_to(OUTPUT).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in files]))
    print(f"Exported {len(files)} outputs across {audit['cohorts']} verified cohorts.",flush=True)


if __name__=="__main__":
    main()
