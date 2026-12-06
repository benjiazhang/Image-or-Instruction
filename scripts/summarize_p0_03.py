#!/usr/bin/env python3
"""Rebuild a fixed text-model agreement panel from saved masks; no inference."""
from pathlib import Path
import argparse, itertools
import numpy as np
import pandas as pd
from PIL import Image

DEFAULT_MODELS=("biomedparse","medsam3","unibiomed","medplib")
DATASETS=("busi","kvasir","cvc","dmid")
LABEL={"biomedparse":"BiomedParse v1","medsam3":"Medical SAM3","unibiomed":"UniBiomed","medplib":"MedPLIB"}
TRUE={"correct","para1","para2"}

def paths(root,ds,m):
    if m=="biomedparse":
        base=root/"results"/f"{ds}_text"
        return base/"analysis"/m/"per_prediction.csv",base/m/"masks"
    base=root/"results"/"results"/f"{ds}_text"/m
    return root/"results"/f"{ds}_text"/"analysis"/"medplib-medsam3-unibiomed"/"per_prediction.csv",base/"masks"

def dice(a,b):
    z=(a.sum()+b.sum())
    return 1. if z==0 else float(2*(a&b).sum()/z)

def mask(folder,prompt):
    p=folder/f"{prompt}.png"
    if not p.exists(): raise FileNotFoundError(p)
    return np.asarray(Image.open(p).convert("L"))>0

def rank_auc(score,pos):
    if not pos.any() or pos.all(): return np.nan
    ranks=pd.Series(score).rank().to_numpy(); n=pos.sum(); q=len(pos)-n
    return float((ranks[pos].sum()-n*(n+1)/2)/(n*q))

def main(root,out,models):
    rows=[]
    for ds in DATASETS:
        tables=[]; folders={}
        for m in models:
            p,folders[m]=paths(root,ds,m); x=pd.read_csv(p); tables.append(x[x.model==m])
        df=pd.concat(tables)
        for pid,g in df.groupby("prompt_id"):
            if set(g.model)!=set(models): continue
            g=g.set_index("model").loc[list(models)]
            empty=g.is_empty.astype(bool).to_numpy(); nempty=empty.sum()
            typ="all_empty" if nempty==len(models) else ("all_drew" if nempty==0 else "mixed")
            pair_values = {} if typ != "all_drew" else {
                f"dice_{a}_{b}": dice(mask(folders[a], pid), mask(folders[b], pid))
                for a, b in itertools.combinations(models, 2)
            }
            pairs = list(pair_values.values())
            mn=float(min(pairs)) if pairs else 0.; mean=float(np.mean(pairs)) if pairs else 0.
            d={"dataset":ds,"sample_id":g.sample_id.iloc[0],"prompt_id":pid,"condition":g.condition.iloc[0],
               "has_lesion":bool(g.has_lesion.iloc[0]),"outcome_type":typ,"min_pair_dice":mn,"mean_pair_dice":mean,
               "consensus":bool(typ=="all_drew" and mn>=.7), **pair_values}
            for m in models: d[f"fail_{m}"]=bool(g.loc[m,"fail"])
            d["any_failure"]=any(d[f"fail_{m}"] for m in models)
            d["all_failure"]=all(d[f"fail_{m}"] for m in models)
            rows.append(d)
    unit=pd.DataFrame(rows)
    unit["prompt_family"]=np.where(unit.condition.isin(TRUE),"correct_or_paraphrase",
                             np.where(unit.condition=="wrong","wrong_label","open"))
    summ=[]
    for k,g in unit.groupby(["dataset","prompt_family","has_lesion","outcome_type"]):
        summ.append({"dataset":k[0],"prompt_family":k[1],"has_lesion":k[2],"outcome_type":k[3],"n":len(g),
                     "rate":len(g)/len(unit[(unit.dataset==k[0]) & (unit.prompt_family==k[1]) & (unit.has_lesion==k[2])])})
    for k,g in unit.groupby(["dataset","prompt_family","has_lesion"]):
        c=g[g.consensus]
        summ.append({"dataset":k[0],"prompt_family":k[1],"has_lesion":k[2],"outcome_type":"consensus",
                     "n":len(c),"rate":len(c)/len(g),"any_model_error_rate":c.any_failure.mean() if len(c) else np.nan,
                     "all_model_error_rate":c.all_failure.mean() if len(c) else np.nan})
    risk=[]
    for (ds,fam),g in unit[unit.has_lesion].groupby(["dataset","prompt_family"]):
        for anchor in models:
            fail=g[f"fail_{anchor}"].to_numpy()
            for cov in (.25,.5,.75):
                keep=max(1,int(np.ceil(len(g)*cov))); kept=g.nlargest(keep,"mean_pair_dice")
                risk.append({"dataset":ds,"prompt_family":fam,"anchor":anchor,"anchor_label":LABEL[anchor],
                             "coverage":cov,"kept_n":keep,"risk":kept[f"fail_{anchor}"].mean(),
                             "overall_anchor_error":fail.mean(),"agreement_auroc":rank_auc(g.mean_pair_dice.to_numpy(),~fail)})
    out.mkdir(parents=True,exist_ok=True)
    unit.to_csv(out/"agreement_units.csv",index=False)
    pd.DataFrame(summ).to_csv(out/"agreement_summary.csv",index=False)
    pd.DataFrame(risk).to_csv(out/"risk_coverage_all_anchors.csv",index=False)
    print(f"P0.03 tables -> {out}; {len(unit)} matched {len(models)}-model prompt units")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]); ap.add_argument("--out",type=Path)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help="comma-separated fixed panel, e.g. biomedparse,medsam3,unibiomed")
    a=ap.parse_args(); models=tuple(a.models.split(","))
    if len(models) < 2 or len(set(models)) != len(models):
        ap.error("--models must name at least two distinct models")
    main(a.root.resolve(),(a.out or a.root.resolve()/"results"/"p0_03_agreement"),models)
