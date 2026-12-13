"""Apply manuscript post-processing to each locked predictor of a legacy run."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from bhe.history import make_history
from bhe.protocol import digest_tensors
from prob_compare import paired
from round2_prob import encode, fit_hard, score, tilt
from run_fresh import bank_cache, cfg_for, jsonw, shared_views, train_ridge
from v10.frozen_response import DATASET_SHAPES, _disjoint, _match, _verified_metric, read_role
from v10.paired_response import PHASE_TABLES, _check_refit_roles, _locked_rows

LEVELS=np.arange(1.,6.)


def load_fit_roles(methods,nu,ni):
    table={};base={};test_ids=None
    for name,record in methods.items():
        if not {"response_fit","response_hold"}<=record.keys():
            raise ValueError("Use a legacy run with --paired-response and independent Fit/Hold archives.")
        base[name]={}
        for role,key in (("train","train"),("val","val"),("fit","response_fit"),("hold","response_hold")):
            values=read_role(record[key],nu*ni,use_prediction=role!="train",expected_role=record.get(key+"_signature"))
            table.setdefault(role,values)
            _match(table[role],values,role)
            if role!="train":base[name][role]=values["prediction"].float()
        _verified_metric(base[name]["val"],table["val"]["truth"],record["validation_metrics"],"Base selection")
        with np.load(record["test"],allow_pickle=False) as z:
            ids=torch.from_numpy(z["pair_id"].astype(np.int64))
            prediction=z["prediction"].astype(np.float32)
        if ids.ndim!=1 or not len(ids) or ids.min()<0 or ids.max()>=nu*ni or len(torch.unique(ids))!=len(ids):
            raise ValueError(f"Invalid TEST pairs for {name}")
        if digest_tensors(ids//ni,ids%ni)!=record["signature"][1] or prediction.shape!=ids.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid TEST prediction archive: {record['test']}")
        order=ids.argsort(stable=True)
        current=ids[order]
        if test_ids is not None and not torch.equal(test_ids,current):
            raise ValueError(f"Unmatched TEST pairs for {name}")
        test_ids=current
        base[name]["test"]=torch.from_numpy(prediction)[order]
    for (a,x),(b,y) in combinations({**table,"test":{"pairs":test_ids}}.items(),2):
        _disjoint(x,y,f"{a} and {b}")
    return table,base,test_ids


def load_test_truth(methods,nu,ni):
    truth=None;native={}
    for name,record in methods.items():
        test=read_role(record["test"],nu*ni,expected_test=record["signature"])
        own=read_role(record["native"],nu*ni,expected_test=record["signature"])
        _match(test,own,"native TEST")
        if truth is not None and not torch.equal(truth,test["truth"]):
            raise ValueError("Unmatched TEST labels")
        truth=test["truth"]
        _verified_metric(test["prediction"],truth,record["base_metrics"],"Base TEST")
        _verified_metric(own["prediction"],truth,record["native_metrics"],"Native TEST")
        native[name]={"test":own["prediction"]}
    return truth.numpy().astype(float),native


def group(dataset,phase,key,methods,out):
    split,seed=key;nu,ni=DATASET_SHAPES[dataset]
    table,base,test=load_fit_roles(methods,nu,ni)
    train=table["train"]["pairs"]
    identity=digest_tensors(*[table[r][k] for r in ("train","val","fit","hold") for k in ("pairs","truth")],test)
    data=SimpleNamespace(num_users=nu,num_items=ni,rating_min=1.,rating_max=5.,rating_step=1.,train_users=train//ni,
                         train_items=train%ni,train_ratings_raw=table["train"]["truth"].float(),
                         study_protocol={"data_signature":{"train_sha256":identity}})
    roles={k:(v["pairs"]//ni,v["pairs"]%ni,v["truth"].float()) for k,v in table.items() if k!="train"}
    roles["test"]=(test//ni,test%ni,torch.zeros(len(test)))
    cfg=cfg_for(dataset)
    bank=bank_cache(data,cfg,roles,out/"cache"/dataset/phase/f"{split}_{identity[:16]}.pt")
    ridge=train_ridge(bank,data,cfg)
    forecasts={"Base":base};response={}
    for title,mode in (("Shared-SL","shared"),("Shared-Full","bank_shared")):
        forecasts[title],response[title]=shared_views(data,bank,roles,base,ridge,mode,all_roles=True)
    hist=make_history(data)
    features={k:torch.cat([hist.user_features[u],hist.item_features[i]],1).numpy().astype(float)
              for k,(u,i,_) in roles.items() if k!="val"}
    fit_y=np.rint(table["fit"]["truth"].numpy()-1).astype(int)
    laws,coefficients={},{}
    for mode,points in forecasts.items():
        for name,p in points.items():
            m={k:p[k].numpy().astype(float).clip(1.00004,4.99996) for k in features}
            x,mu,sd=encode(m,features)
            w,meta=fit_hard(x["fit"],m["fit"],fit_y,LEVELS)
            laws[mode,name]=(m["test"],{"max_entropy":tilt(np.zeros((len(test),5)),m["test"],LEVELS),
                                       "hard_linear":tilt(x["test"]@w,m["test"],LEVELS)})
            coefficients[f"{mode}::{name}"]={**meta,"weights":w.tolist(),"feature_mean":mu.tolist(),"feature_std":sd.tolist()}
    folder=out/"cohorts"/dataset/phase/str(split)/str(seed)
    jsonw(folder/"FIT_LOCK.json",dict(dataset=dataset,phase=phase,split=split,seed=seed,pair_role_hash=identity,
           point_retraining=False,timestamp_features=False,fit_rows=len(roles["fit"][0]),hold_rows=len(roles["hold"][0]),
           response=response,ordinal=coefficients))
    # Labels are accessed for scoring only after all response and PMF fits are frozen.
    y,native=load_test_truth(methods,nu,ni);forecasts["Native"]=native
    u=(test//ni).numpy()
    point,ordinal,intervals,calibration=[],[],[],[]
    arrays={"pair_id":test.numpy(),"truth":y.astype(np.float32),"levels":LEVELS}
    for mode,values in forecasts.items():
        preds={k:v["test"].numpy().astype(float) for k,v in values.items()}
        for name,p in preds.items():
            tag=dict(dataset=dataset,phase=phase,split_seed=split,model_seed=seed,method=name,mode=mode,
                     role_hash=identity,test_pairs=len(y))
            e=p-y;ae=abs(e);n=max(1,int(np.ceil(.05*len(y))))
            point.append(dict(**tag,RMSE=np.sqrt((e*e).mean()),MAE=ae.mean(),P95AE=np.quantile(ae,.95),ES95=np.partition(ae,-n)[-n:].mean()))
            arrays[f"{mode}::{name}::point"]=p.astype(np.float32)
            for ref in ("AutoRec","AEMC-NE"):
                if ref not in preds or ref==name:continue
                r=preds[ref]-y
                for metric,a,b in (("MSE",e*e,r*r),("MAE",ae,abs(r))):
                    diff,lo,hi=paired(a,b,u)
                    intervals.append(dict(**tag,opponent=ref,metric=metric,difference=diff,lo=lo,hi=hi))
            if (mode,name) not in laws:continue
            mean,heads=laws[mode,name]
            nearest=LEVELS[np.floor(mean-.5).astype(int).clip(0,4)]
            nearest_mae=float(abs(nearest-y).mean())
            for head,pmf in heads.items():
                stat=score(pmf,mean,y,LEVELS,u,p,1.)
                ordinal.append({**tag,**stat,"head":head,"nearest_MAE":nearest_mae,
                                "median_minus_nearest_MAE":stat["median_MAE"]-nearest_mae})
                cdf=pmf.cumsum(1)
                for q in (.50,.8,.9,.95):
                    lo=(cdf>=(1-q)/2).argmax(1)+1;hi=(cdf>=(1+q)/2).argmax(1)+1
                    calibration.append(dict(**tag,head=head,nominal=q,coverage=((y>=lo)&(y<=hi)).mean(),mean_levels=(hi-lo+1).mean()))
                arrays[f"{mode}::{name}::{head}"]=pmf.astype(np.float32)
    temp=folder/"locked_predictions.tmp.npz"
    np.savez_compressed(temp,**arrays)
    temp.replace(folder/"locked_predictions.npz")
    print("Legacy extension",dataset,phase,split,seed,len(methods),"models",flush=True)
    return point,ordinal,intervals,calibration


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    dirs=[a.run] if a.run.name in DATASET_SHAPES else [a.run/k for k in DATASET_SHAPES]
    frames=[[],[],[],[]];sources=[];align=[]
    for folder in dirs:
        if not (folder/PHASE_TABLES["primary"]).is_file():continue
        ds=folder.name
        recipe=folder.parent/"V10_RECIPE.json"
        if recipe.is_file():
            protocol=json.loads(recipe.read_text(encoding="utf8"))["settings"]["protocol"]
        else:
            first=next(folder.glob("final/*/*/V8_PROTOCOL_*.json"))
            protocol=json.loads(first.read_text(encoding="utf8"))["protocol"]
        frame,primary=_locked_rows(folder,ds,"primary",protocol)
        phases={"primary":primary}
        if (folder/PHASE_TABLES["refit"]).is_file():
            _,refit=_locked_rows(folder,ds,"refit",protocol)
            _check_refit_roles(primary,refit,ds)
            for key,methods in refit.items():
                for name,p in methods.items():
                    old=primary[key][name]
                    if p["signature"]!=old["signature"]:
                        raise ValueError(f"Refit test mismatch for {ds} {key} {name}")
                    fit_same=p["response_fit_signature"]==old["response_fit_signature"]
                    hold_same=p["response_hold_signature"]==old["response_hold_signature"]
                    align.append(dict(dataset=ds,split=key[0],seed=key[1],method=name,test_identical=True,
                                      fit_identical=fit_same,hold_identical=hold_same))
            phases["refit"]=refit
        sources.append(dict(dataset=ds,protocol=protocol,methods=sorted(frame.method.unique()),phases={k:len(v) for k,v in phases.items()}))
        for phase,groups in phases.items():
            for key,items in sorted(groups.items()):
                for result,rows in zip(frames,group(ds,phase,key,items,a.output),strict=True):result.extend(rows)
    if not sources:
        raise SystemExit(f"No MovieLens locked study found at {a.run}.")
    target=a.output/"tables";target.mkdir(parents=True,exist_ok=True)
    labels=("point","ordinal","paired_user_intervals","ordinal_coverage")
    for name,rows in zip(labels,frames,strict=True):pd.DataFrame(rows).to_csv(target/f"{name}.csv",index=False)
    if align:pd.DataFrame(align).to_csv(target/"refit_role_alignment.csv",index=False)
    keys=["dataset","phase","method","mode"]
    fields=["RMSE","MAE","P95AE","ES95"]
    averaged=pd.DataFrame(frames[0]).groupby([*keys,"split_seed"],as_index=False)[fields].mean()
    summary=averaged.groupby(keys)[fields].agg(["mean","std","count"])
    summary.columns=["_".join(k) for k in summary.columns]
    summary.reset_index().to_csv(target/"matched_summary.csv",index=False)
    jsonw(a.output/"LEGACY_EXTENSION_MANIFEST.json",dict(schema=1,sources=sources,
           rows={k:len(v) for k,v in zip(labels,frames,strict=True)}))


if __name__=="__main__":
    main()
