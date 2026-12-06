#!/usr/bin/env python3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/p1_08_qualitative"

def pick(df, n, category):
    """Select reproducible, distinct cases, round-robin across datasets."""
    candidates = (
        df.sort_values(["dataset", "sample_id", "prompt_id"])
        .drop_duplicates(["dataset", "sample_id"], keep="first")
    )
    # Taking the first N rows would make the entire qualitative audit BUSI.
    # A round-robin draw gives every dataset with eligible cases representation.
    groups = {name: g.reset_index(drop=True) for name, g in candidates.groupby("dataset", sort=True)}
    chosen = []
    rank = 0
    while len(chosen) < n:
        added = False
        for dataset in sorted(groups):
            group = groups[dataset]
            if rank < len(group):
                chosen.append(group.iloc[[rank]])
                added = True
                if len(chosen) == n:
                    break
        if not added:
            break
        rank += 1
    return pd.concat(chosen, ignore_index=True).assign(category=category)

u = pd.read_csv(ROOT / "results/p0_03_agreement/agreement_units.csv")
d = pd.read_csv(ROOT / "results/p1_06_joint_rescue/paired_decoy_box_vs_joint.csv")

parts = [
    # Use the canonical correct prompt here.  Paraphrases belong in the
    # quantitative sensitivity analysis, not as duplicate qualitative cases.
    pick(u[(u.condition == "correct") & u.has_lesion & u.consensus & ~u.all_failure], 8, "correct_high_agreement_correct"),
    pick(u[(u.prompt_family == "wrong_label") & u.has_lesion & u.consensus & u.all_failure], 8, "wrong_label_high_agreement_wrong"),
    pick(u[(u.condition == "correct") & ~u.has_lesion & (u.outcome_type == "all_drew")], 4, "normal_all_drew"),
    pick(u[(u.condition == "correct") & ~u.has_lesion & (u.outcome_type == "mixed")], 4, "normal_mixed"),
    pick(d[d.filled_delta < 0][["dataset", "sample_id", "pair_condition"]].rename(columns={"pair_condition": "prompt_id"}), 4, "joint_text_reduces_decoy_fill"),
    pick(d[d.lesion_recovery_delta > 0][["dataset", "sample_id", "pair_condition"]].rename(columns={"pair_condition": "prompt_id"}), 4, "joint_text_recovers_lesion"),
]
OUT.mkdir(parents=True, exist_ok=True)
result = pd.concat(parts, ignore_index=True)
result.to_csv(OUT / "audit_selection.csv", index=False)
print(f"P1.08 selection -> {OUT / 'audit_selection.csv'} ({len(result)} rows)")
