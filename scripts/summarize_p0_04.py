#!/usr/bin/env python3
"""P0.04: shared clean-prompt failures, size-stratified and CPU-only."""
from pathlib import Path
import argparse, numpy as np, pandas as pd

TEXT=("biomedparse","medsam3","unibiomed","medplib"); DATA=("busi","kvasir","cvc","dmid")
MAN={"busi":"busi_single_lesion.csv","kvasir":"kvasir.csv","cvc":"cvc_single_lesion.csv","dmid":"dmid_single_lesion.csv"}
def phi(a,b):
    return np.nan if a.std()==0 or b.std()==0 else float(np.corrcoef(a,b)[0,1])
def text_path(root,ds,m):
    n="biomedparse" if m=="biomedparse" else "medplib-medsam3-unibiomed"
    return root/"results"/f"{ds}_text"/"analysis"/n/"per_prediction.csv"
def med_path(root,ds):
    base="cvc_medsam" if ds=="cvc" else ds
    return root/"results"/base/"analysis"/"medsam"/"per_prediction.csv"
def main(root,out):
  pairrows=[]; group=[]
  for ds in DATA:
    frames=[]
    for m in TEXT:
      x=pd.read_csv(text_path(root,ds,m)); x=x[(x.model==m)&(x.condition=="correct")&(x.has_lesion==1)]
      frames.append(x[["sample_id","size_stratum","fail"]].rename(columns={"fail":m}))
    z=frames[0]
    for x in frames[1:]: z=z.merge(x.drop(columns="size_stratum"),on="sample_id")
    y=pd.read_csv(med_path(root,ds)); y=y[(y.condition=="box_correct")&(y.has_lesion==1)]
    z=z.merge(y[["sample_id","fail"]].rename(columns={"fail":"medsam"}),on="sample_id")
    models=(*TEXT,"medsam")
    for i,a in enumerate(models):
      for b in models[i+1:]:
        chunks=[]
        for _,q in z.groupby("size_stratum"):
          aa=q[a].astype(float).to_numpy(); bb=q[b].astype(float).to_numpy()
          chunks.append((len(q),phi(aa,bb),aa.mean(),bb.mean(),(aa*bb).mean()))
        valid=[q for q in chunks if not np.isnan(q[1])]
        w=np.array([q[0] for q in valid]); p=float(np.average([q[1] for q in valid],weights=w)) if len(valid) else np.nan
        pa=np.mean([q[2]*q[0] for q in chunks])/len(z); pb=np.mean([q[3]*q[0] for q in chunks])/len(z); pab=np.mean([q[4]*q[0] for q in chunks])/len(z)
        kind="text_text" if a in TEXT and b in TEXT else "text_medsam"
        pairrows.append({"dataset":ds,"model_a":a,"model_b":b,"pair_type":kind,"n":len(z),"phi_size_adjusted":p,"lift":pab/(pa*pb) if pa*pb else np.nan,"p_fail_a":pa,"p_fail_b":pb,"p_both":pab})
    p=pd.DataFrame([r for r in pairrows if r["dataset"]==ds])
    for typ in ("text_text","text_medsam"):
      q=p[p.pair_type==typ]; group.append({"dataset":ds,"pair_type":typ,"pairs":len(q),"mean_phi":q.phi_size_adjusted.mean(),"mean_lift":q.lift.mean()})
  pairs=pd.DataFrame(pairrows); groups=pd.DataFrame(group)
  wide=groups.pivot(index="dataset",columns="pair_type",values="mean_phi").reset_index()
  wide["phi_difference_text_text_minus_text_medsam"]=wide.text_text-wide.text_medsam
  out.mkdir(parents=True,exist_ok=True); pairs.to_csv(out/"pairwise_shared_failures.csv",index=False); groups.to_csv(out/"shared_failure_group_summary.csv",index=False); wide.to_csv(out/"h3_comparison.csv",index=False)
  print(f"P0.04 tables -> {out}")
if __name__=="__main__":
 ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]); ap.add_argument("--out",type=Path); a=ap.parse_args()
 main(a.root.resolve(),a.out or a.root.resolve()/"results"/"p0_04_shared_failures")
