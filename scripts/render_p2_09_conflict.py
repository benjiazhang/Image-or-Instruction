#!/usr/bin/env python3
"""Render one deterministic box--text conflict example per P2.09 dataset."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.io import load_mask, load_rgb, read_jsonl, read_manifest  # noqa: E402

DATASETS=("busi","kvasir","cvc","dmid")
GT, PRED, BOX=(0,220,70),(235,0,95),"#ffd60a"

def resolve_mask(path):
    if not path: return None
    p=Path(path)
    for q in (ROOT/p, ROOT/"results"/p):
        if q.exists(): return q
    return None

def over(image,mask,color):
    out=image.astype(float).copy(); out[mask]=.55*out[mask]+.45*np.array(color); return out.astype(np.uint8)

def manifest(ds):
    name={"busi":"busi_single_lesion.csv","kvasir":"kvasir.csv","cvc":"cvc_single_lesion.csv","dmid":"dmid_single_lesion.csv"}[ds]
    return {r["sample_id"]:r for r in read_manifest(ROOT/"data/manifests"/name)}

def index(path): return {r["prompt_id"]:r for r in read_jsonl(path)}

def main():
    pairs=pd.read_csv(ROOT/"results/p2_09_conflict/paired_conflict.csv")
    decoy=pairs[pairs.comparison.str.startswith("decoy_box")].copy()
    # Fixed selection rule: largest absolute change in decoy BFR, breaking ties by lesion recovery change.
    decoy["selection_score"]=decoy.bfr_delta_wrong_minus_correct.abs()+decoy.lesion_found_delta_wrong_minus_correct.abs()
    selected=decoy.sort_values(["dataset","selection_score","sample_id"],ascending=[True,False,True]).groupby("dataset",as_index=False).head(1)
    fig,axes=plt.subplots(len(DATASETS),5,figsize=(13,10),squeeze=False)
    selection=[]
    for i,ds in enumerate(DATASETS):
        row=selected[selected.dataset==ds].iloc[0]; sid=row.sample_id; idx=f"{int(row.decoy_index):02d}"
        meta=manifest(ds)[sid]; image=load_rgb(meta["image_path"]); gt=load_mask(meta["mask_path"],image.shape[:2])
        old=index(ROOT/f"results/results/{ds}_text_box/medsam3/predictions.jsonl")
        new=index(ROOT/f"results/{ds}_conflict/medsam3/predictions.jsonl")
        prompt={p["prompt_id"]:p for p in read_jsonl(ROOT/f"prompts/{ds}_text_v2.jsonl")}[f"{sid}__joint_box_decoy_{idx}"]
        records=[("Reference",None), ("Tight + correct",old[f"{sid}__joint_box_correct"]),
                 ("Tight + wrong",new[f"{sid}__joint_tight_wrong"]),
                 ("Decoy + correct",old[f"{sid}__joint_box_decoy_{idx}"]),
                 ("Decoy + wrong",new[f"{sid}__joint_decoy_wrong_{idx}"])]
        for ax,(title,record) in zip(axes[i],records):
            if record is None: rendered=over(image,gt,GT); note="ground truth"
            else:
                p=resolve_mask(record.get("mask_path")); mask=load_mask(p,image.shape[:2]) if p else np.zeros(image.shape[:2],bool)
                rendered=over(image,mask,PRED)
                note=f"Dice {float(row.dice_correct if title.endswith('correct') and title.startswith('Decoy') else row.dice_wrong if title.endswith('wrong') and title.startswith('Decoy') else 0):.2f}" if title.startswith("Decoy") else f"mask {mask.mean():.1%}"
            ax.imshow(rendered)
            if title.startswith("Decoy") or title=="Reference":
                x0,y0,x1,y1=prompt["box"]; ax.add_patch(patches.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=BOX,linestyle="--",linewidth=1.3))
            if i==0: ax.set_title(title,fontsize=9)
            ax.set_ylabel(ds.upper() if title=="Reference" else "",fontsize=10)
            ax.set_xlabel(note,fontsize=7); ax.set_xticks([]); ax.set_yticks([])
        selection.append({"dataset":ds,"sample_id":sid,"decoy_index":idx,"selection_score":row.selection_score})
    fig.suptitle("Medical SAM3: box--text conflict examples (GT green, prediction pink, decoy box yellow)",fontsize=12)
    fig.tight_layout()
    out=ROOT/"results/p2_09_conflict"; fig.savefig(out/"p2_09_conflict_examples.png",dpi=180,bbox_inches="tight"); plt.close(fig)
    pd.DataFrame(selection).to_csv(out/"p2_09_conflict_example_selection.csv",index=False)
    print(f"P2.09 figure -> {out/'p2_09_conflict_examples.png'}")

if __name__=="__main__": main()
