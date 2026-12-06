#!/usr/bin/env python3
"""P1.07 held-out dependence-aware agreement."""
from pathlib import Path
import argparse, hashlib, itertools, numpy as np, pandas as pd
M=("biomedparse","medsam3","unibiomed","medplib"); P=list(itertools.combinations(M,2))
def sp(s): return int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%10 < 6
def ph(a,b): return 0. if a.std()==0 or b.std()==0 else max(0.,float(np.corrcoef(a,b)[0,1]))
def au(s,y):
 if y.all() or (~y).all(): return np.nan
 r=pd.Series(s).rank().to_numpy(); n=y.sum(); return float((r[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))
def main(root,out):
 d=pd.read_csv(root/"results/p0_03_agreement/agreement_units.csv"); d=d[d.has_lesion].copy(); d["cal"]=d.sample_id.map(sp); rows=[]; ww=[]
 for ds,g in d.groupby("dataset"):
  c=g[g.cal & g.prompt_family.eq("correct_or_paraphrase")]; w={}
  for a,b in P:
   x=ph(c[f"fail_{a}"].astype(float).to_numpy(),c[f"fail_{b}"].astype(float).to_numpy()); w[a,b]=1/(1+x); ww.append({"dataset":ds,"pair":f"{a}__{b}","phi":x,"weight":w[a,b]})
  t=g[~g.cal].copy(); cols=[f"dice_{a}_{b}" for a,b in P]; t[cols]=t[cols].fillna(0); t["plain"]=t[cols].mean(axis=1); t["weighted"]=sum(t[f"dice_{a}_{b}"]*w[a,b] for a,b in P)/sum(w.values())
  for fam,q in t.groupby("prompt_family"):
   for anchor in M:
    y=~q[f"fail_{anchor}"].astype(bool).to_numpy()
    for score in ("plain","weighted"):
     for cov in (.25,.5,.75):
      z=q.nlargest(max(1,int(np.ceil(len(q)*cov))),score); rows.append({"dataset":ds,"prompt_family":fam,"anchor":anchor,"score":score,"coverage":cov,"n_test":len(q),"risk":z[f"fail_{anchor}"].mean(),"auroc":au(q[score].to_numpy(),y)})
 out.mkdir(parents=True,exist_ok=True); pd.DataFrame(ww).to_csv(out/"calibration_pair_weights.csv",index=False); pd.DataFrame(rows).to_csv(out/"heldout_risk_coverage.csv",index=False); print(f"P1.07 tables -> {out}")
if __name__=="__main__":
 ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]); ap.add_argument("--out",type=Path); a=ap.parse_args(); main(a.root.resolve(),a.out or a.root.resolve()/"results/p1_07_dependence_aware")
