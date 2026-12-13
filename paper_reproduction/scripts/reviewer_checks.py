"""Run the reviewer's fixed-cohort budget, innovation and probability controls."""
import argparse
import json
import math

import numpy as np
import pandas as pd
import torch

from lean_round2 import ETA, R2, lean_train
from round2_prob import encode, fit_hard, score, tilt
from run_fresh import ROOT, WORK, bank_cache, cfg_for, jsonw, make_data, slices, train_ridge

PLAN=json.loads((ROOT/"config/reviewer_checks.json").read_text())
ROLES=("fit","hold","test")


def validation_checkpoint(report,cap):
    history=[r for r in report["history"] if r["epoch"]<=cap]
    best=history[0]
    for row in history[1:]:
        if row["selection_RMSE"] < best["selection_RMSE"]-1e-8:
            best=row
    return {**best,"epoch_cap":cap,"last_epoch":history[-1]["epoch"],"best_at_cap":best["epoch"]==cap}


def point_controls(ds,split,source,folder,tag):
    data,_,_=make_data(ds,split,"primary")
    roles=slices(data)
    cfg=cfg_for(ds)
    bank=bank_cache(data,cfg,roles,WORK/"cache"/ds/f"{split}_primary.pt")
    ridge=train_ridge(bank,data,cfg)
    only={"val":roles["val"]}
    original=torch.load(source/"lean.pt",weights_only=True,map_location="cpu")["report"]
    extended=lean_train(bank,data,only,ridge,folder/"tanh_200.pt",11,epoch_cap=200)["report"]
    linear=lean_train(bank,data,only,ridge,folder/"linear_65.pt",11,epoch_cap=65,innovation="linear")["report"]
    budget=[{**tag,**validation_checkpoint(original if c==65 else extended,c)} for c in PLAN["lean_epochs"]]
    control=[{**tag,**validation_checkpoint(report,65),"innovation":kind}
             for kind,report in (("tanh",original),("linear",linear))]
    trace=[{**tag,**r,"variant":k} for k,fit in (("tanh_65",original),("tanh_200",extended),("linear_65",linear))
           for r in fit["history"]]
    return budget,control,trace


def risks(z,tag):
    keys=("fit","hold")
    A={k:z[f"base__anchor__{k}"].astype(float) for k in keys}
    Q={k:z[f"{k}_proposal"].astype(float) for k in keys}
    D={k:np.tanh(Q[k]-A[k]) for k in keys}
    supports={k:np.rint(np.expm1(10*np.min(z[f"{k}_features"][:,[0,13]],axis=1))) for k in keys}
    r=z["fit_y"]-A["fit"];yh=z["hold_y"];d=D["fit"]
    eta=float(np.clip((r@d)/(d@d+1e-12),0,1))
    tau=np.quantile(abs(r),.95)
    orig=A["hold"]-yh
    mse0=np.mean(orig**2);tail0=np.maximum(abs(orig)-tau,0).mean()
    default=dict(support=20,disagreement=.35,shrinkage=40,lower=2.5,upper=4.)
    trials=[("reference",default)]
    for name,key in (("support","support_thresholds"),("disagreement","disagreement_thresholds"),("shrinkage","shrinkage")):
        trials.extend((f"{name}={x}",{**default,name:x}) for x in PLAN[key] if x!=default[name])
    trials.extend((f"anchor={lo},{hi}",{**default,"lower":lo,"upper":hi}) for lo,hi in PLAN["anchor_thresholds"]
                  if (lo,hi)!=(2.5,4.))
    rows=[]
    for name,opts in trials:
        group={k:4*(supports[k]>=opts["support"])+2*((A[k]<opts["lower"])|(A[k]>=opts["upper"]))+
                 (abs(Q[k]-A[k])>=opts["disagreement"]) for k in keys}
        pseudo=opts["shrinkage"]*max(float(np.mean(d**2)),1e-8)
        estimates=np.full(8,eta)
        for j in range(8):
            ix=group["fit"]==j
            if ix.sum()>=20:
                delta=d[ix]
                estimates[j]=np.clip((r[ix]@delta+pseudo*eta)/(delta@delta+pseudo),0,1)
        result=[]
        for label,gain in (("zero",0.),("fixed",ETA),("global",eta),("grouped",estimates[group["hold"]])):
            e=A["hold"]+gain*D["hold"]-yh
            mse=np.mean(e**2);tail=np.maximum(abs(e)-tau,0).mean()
            result.append(dict(**tag,trial=name,**opts,policy=label,hold_MSE=mse,hold_tail_excess=tail,delta_MSE=mse-mse0,
                               delta_tail=tail-tail0,admissible=mse<=mse0+1e-12 and tail<=tail0+1e-12))
        winner=min((row for row in result if row["admissible"]),key=lambda row:round(row["hold_MSE"],10))["policy"]
        rows.extend(dict(**row,selected_within_trial=row["policy"]==winner) for row in result)
    return rows


def ordinal(z,tag,folder):
    levels=np.linspace(1,5,10 if tag["dataset"]=="bookcrossing_case" else 5)
    m={k:z[f"base__lean__{k}"].astype(float).clip(1.00004,4.99996) for k in ROLES}
    y={k:np.rint((z[f"{k}_y"]-1)*(len(levels)-1)/4).astype(int) for k in ("fit","hold")}
    candidates={"max_entropy":(None,None)}
    params={}
    for timestamp in (True,False):
        cols=[j for j in range(26) if timestamp or j not in PLAN["time_columns"]]
        x,mu,sd=encode(m,{k:z[f"{k}_features"][:,cols].astype(float) for k in ROLES})
        for lam in PLAN["ordinal_l2"]:
            w,meta=fit_hard(x["fit"],m["fit"],y["fit"],levels,regularization=lam)
            name=f"{'with_time' if timestamp else 'without_time'}_{lam:g}"
            params[name]=dict(**meta,weights=w.tolist(),columns=cols,mean=mu.tolist(),sd=sd.tolist())
            candidates[name]=(w,x)
    def law(name,role):
        w,x=candidates[name]
        logits=np.zeros((len(m[role]),len(levels))) if w is None else x[role]@w
        return tilt(logits,m[role],levels)
    rows=[]
    for name in candidates:
        q=law(name,"hold")
        nll=-np.log(q[np.arange(len(q)),y["hold"]].clip(1e-30)).mean()
        rows.append(dict(**tag,variant=name,hold_NLL=float(nll),hold_pairs=len(q)))
    winner=min(rows,key=lambda row:row["hold_NLL"])["variant"]
    jsonw(folder/"ORDINAL_REVIEW_LOCK.json",dict(selected=winner,selection="Hold NLL",hold=rows,heads=params))
    truth=z["test_y"].astype(float)
    result=score(law(winner,"test"),m["test"],truth,levels,z["test_users"],z["base__lean__test"],2.25 if len(levels)==10 else 1.)
    return rows,{**tag,**result,"variant":winner}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets",required=True);p.add_argument("--threads",type=int,default=4);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    out=WORK/"review";out.mkdir(parents=True,exist_ok=True)
    names=("lean_epoch_cap","lean_linear_vs_tanh","lean_review_history","risk_sensitivity",
           "ordinal_regularization","ordinal_hold_selected","risk_tightened_bounds")
    results={name:[] for name in names}
    for ds in a.datasets.split(","):
        split=PLAN["book_split"] if ds=="bookcrossing_case" else PLAN["movie_split"]
        source=R2/ds/str(split)/"primary"
        if not (source/"LOCK.json").is_file():
            raise FileNotFoundError(source/"LOCK.json")
        folder=out/ds/str(split);folder.mkdir(parents=True,exist_ok=True)
        tag=dict(dataset=ds,split=split,phase="primary")
        for key,rows in zip(names[:3],point_controls(ds,split,source,folder,tag),strict=True):
            results[key].extend(rows)
        with np.load(source/"responses.npz",allow_pickle=False) as z:
            results["risk_sensitivity"].extend(risks(z,tag))
            validation,test=ordinal(z,tag,folder)
            results["ordinal_regularization"].extend(validation)
            results["ordinal_hold_selected"].append(test)
            n=len(z["hold_y"])
            radius=math.sqrt(2*math.log(8/PLAN["risk_family_alpha"])/n)
            results["risk_tightened_bounds"].append(dict(**tag,hold_pairs=n,policies=4,mse_bound=8.,tail_bound=1.,
                                                       mse_radius=8*radius,tail_radius=radius))
    for key,rows in results.items():pd.DataFrame(rows).to_csv(out/f"{key}.csv",index=False)
    print("Reviewer controls exported:",out,flush=True)


if __name__=="__main__":
    main()
