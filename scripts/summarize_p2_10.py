#!/usr/bin/env python3
"""Summarize fixed P2.10 perturbations against saved original predictions."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATASETS=("busi","dmid")


def paired_mean_ci(values: pd.Series, seed: int = 20261205, draws: int = 2000):
    """Fixed-seed percentile interval for a paired mean change."""
    x = values.dropna().to_numpy(dtype=float)
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))

def original_box(ds):
    folder="dmid" if ds=="dmid" else ds
    return ROOT/f"results/{folder}/analysis/medsam/per_prediction.csv"

def main():
    out=ROOT/"results/p2_10_summary"; out.mkdir(parents=True,exist_ok=True)
    rows=[]; consensus=[]
    for ds in DATASETS:
        text_aug=ROOT/f"results/p2_10/{ds}/text/analysis/primary_text/per_prediction.csv"
        box_aug=ROOT/f"results/p2_10/{ds}/box/analysis/medsam/per_prediction.csv"
        text_orig=ROOT/f"results/{ds}_text/analysis/medplib-medsam3-unibiomed/per_prediction.csv"
        box_orig=original_box(ds)
        if not all(p.exists() for p in (text_aug,box_aug,text_orig,box_orig)):
            print(f"Skipping {ds}: missing P2.10 analyses"); continue
        for label,aug_path,orig_path in (("text",text_aug,text_orig),("box",box_aug,box_orig)):
            a=pd.read_csv(aug_path); o=pd.read_csv(orig_path)
            if label=="text":
                a=a[a.condition.isin(["correct","wrong"]) & a.model.isin(["medsam3","unibiomed","medplib"])]
                o=o[o.condition.isin(["correct","wrong"]) & o.model.isin(["medsam3","unibiomed","medplib"])]
            else:
                a=a[(a.model=="medsam")&(a.condition=="box_correct")]
                o=o[(o.model=="medsam")&(o.condition=="box_correct")]
            merged=a.merge(o[["model","sample_id","condition","dice","fail"]],
                           left_on=["model","source_sample_id","condition"],right_on=["model","sample_id","condition"],
                           suffixes=("_aug","_orig"),validate="many_to_one")
            # `has_lesion` exists only in the augmented table (it is not part
            # of the compact baseline selection above), so pandas leaves its
            # name unsuffixed after the merge.
            for key,g in merged.groupby(["model","augmentation","condition","has_lesion"]):
                dice_mean, dice_lo, dice_hi = paired_mean_ci(g.dice_aug-g.dice_orig)
                fail_mean, fail_lo, fail_hi = paired_mean_ci(g.fail_aug.astype(float)-g.fail_orig.astype(float))
                rows.append({"dataset":ds,"panel":label,"model":key[0],"augmentation":key[1],"condition":key[2],
                             "has_lesion":key[3],"n_pairs":len(g),
                             "mean_dice_delta":dice_mean,"dice_delta_ci95_lo":dice_lo,"dice_delta_ci95_hi":dice_hi,
                             "failure_rate_delta":fail_mean,"failure_delta_ci95_lo":fail_lo,"failure_delta_ci95_hi":fail_hi})
        # Primary 3-model consensus: compare exactly the selected source IDs and conditions.
        aug_ag=pd.read_csv(ROOT/f"results/p2_10/{ds}/text/analysis/primary_text/agreement.csv")
        orig_ag=pd.read_csv(ROOT/f"results/{ds}_text/analysis/medplib-medsam3-unibiomed/agreement.csv")
        selected=set(pd.read_csv(ROOT/f"results/p2_10_{ds}_selection.csv").source_sample_id)
        # P2.10 gives lesion cases correct *and* wrong text, but gives normal
        # controls only the correct prompt.  Match that protocol in the saved
        # baseline rather than accidentally importing historical wrong-normal
        # rows that have no augmented counterpart.
        orig_ag=orig_ag[
            orig_ag.sample_id.isin(selected)
            & orig_ag.condition.isin(["correct","wrong"])
            & ((orig_ag.has_lesion.astype(bool)) | (orig_ag.condition == "correct"))
        ]
        for label,g in (("original",orig_ag),("augmented",aug_ag)):
            for key,q in g.groupby(["condition","has_lesion"]):
                c=q[q.consensus]
                consensus.append({"dataset":ds,"version":label,"condition":key[0],"has_lesion":key[1],"n":len(q),
                                  "consensus_n":len(c),"coverage":c.shape[0]/len(q),
                                  "all_model_error_rate":c.panel_wrong.mean() if len(c) else float("nan")})
    if not rows: raise SystemExit("No complete P2.10 analyses found.")
    pd.DataFrame(rows).to_csv(out/"paired_perturbation_summary.csv",index=False)
    pd.DataFrame(consensus).to_csv(out/"primary_panel_consensus_summary.csv",index=False)
    print(f"P2.10 summaries -> {out}")

if __name__=="__main__": main()
