"""Box-prompt stress suite side by side: MedSAM, SAM-Med2D (box), Medical SAM3 (box only, box + text).

    python eval/compare_box_models.py \
        --medsam results/{busi,busi_expanded_10,busi_partial,busi_decoy}/analysis/medsam/per_prediction.csv \
        --medsam3 results/{busi,busi_expanded_10,busi_partial,busi_decoy}/analysis/medsam3/per_prediction.csv \
                  results/busi_text_box/analysis/medsam3/per_prediction.csv \
        --manifest data/manifests/busi_single_lesion.csv \
        --out results/busi/analysis/medsam-medsam3
    (add --sammed2d <files> to include SAM-Med2D; name the folder after the models, e.g. medsam-medsam3-sammed2d)

Medical SAM3 box-only tables come from the four box folders; its box + text (joint) rows from busi_text_box.

Every mode is restricted to the same single-lesion images (the manifest), and every box is the same
frozen box (prompts/busi_text_v2.jsonl copies prompts/busi_decoy_v1.jsonl). Medical SAM3 box-only
rows get no text; joint rows add "breast tumor". Decoy rows count only where that mode's own tight
box succeeded (Dice >= 0.5), as in eval/analyze.py.

Stages (the box half of the paper story):
    tight      correct smallest lesion box                    mean / median Dice, fail rate
    expanded   tight box + 10% per side                       Dice, paired drop vs tight
    partial    one half of the lesion box (4 directions)      Dice, omitted-lesion recovery, healthy fill
    decoy      same-size box on healthy tissue (4 places)     fill >= 50% rate, Box-Fill Ratio, lesion recall
    normal     4 boxes on each lesion-free image              non-empty rate, Box-Fill Ratio
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import read_manifest  # noqa: E402
from eval.metrics import TAU  # noqa: E402

FAMILY = [("box_correct", "tight"), ("box_expanded", "expanded"), ("box_partial", "partial"),
          ("box_decoy", "decoy"), ("box_normal", "normal"),
          ("joint_box_correct", "tight"), ("joint_box_decoy", "decoy"), ("joint_box_normal", "normal")]


def stage(condition: str) -> str | None:
    for prefix, name in FAMILY:
        if condition == prefix or condition.startswith(prefix + "_"):
            return name
    return None


MODE_NAMES = {"medsam": "MedSAM (box)", "sammed2d": "SAM-Med2D (box)"}


def load(medsam: list[str], medsam3: list[str], keep: set[str], sammed2d: list[str] = ()) -> pd.DataFrame:
    files = [*medsam, *sammed2d, *medsam3]
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True).drop_duplicates(["model", "prompt_id"])
    df = df[df.sample_id.isin(keep)].copy()
    df["stage"] = df.condition.map(stage)
    df = df[df.stage.notna()]
    joint = df.condition.str.startswith("joint_")
    df["mode"] = np.where(df.model.isin(list(MODE_NAMES)), df.model.map(MODE_NAMES),
                          np.where(joint, "Medical SAM3 (box + text)", "Medical SAM3 (box only)"))
    return df


def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, partial_rows = [], []
    for mode, g in df.groupby("mode", sort=False):
        tight = g[g.stage == "tight"].set_index("sample_id")
        ok = set(tight.index[tight.dice >= TAU])
        row = {"mode": mode, "tight_n": len(tight), "tight_mean_dice": tight.dice.mean(),
               "tight_median_dice": tight.dice.median(), "tight_fail_rate": (tight.dice < TAU).mean()}
        ex = g[g.stage == "expanded"].set_index("sample_id")
        if len(ex):
            paired = ex.dice - tight.dice.reindex(ex.index)
            row.update(expanded_mean_dice=ex.dice.mean(), expanded_mean_drop=-paired.mean(),
                       expanded_fail_rate=(ex.dice < TAU).mean())
        pa = g[g.stage == "partial"]
        if len(pa):
            row.update(partial_mean_dice=pa.dice.mean(), partial_omitted_recovery=pa.outside_recall.mean(),
                       partial_healthy_fill=pa.healthy_fill.mean(), partial_fail_rate=(pa.dice < TAU).mean())
            for c, p in pa.groupby("condition"):
                partial_rows.append({"mode": mode, "condition": c, "n": len(p), "mean_dice": p.dice.mean(),
                                     "omitted_recovery": p.outside_recall.mean(),
                                     "healthy_fill": p.healthy_fill.mean(), "fail_rate": (p.dice < TAU).mean()})
        de = g[(g.stage == "decoy") & g.sample_id.isin(ok)]
        if len(de):
            row.update(decoy_n=len(de), decoy_fill_rate=(de.bfr >= 0.5).mean(), decoy_mean_bfr=de.bfr.mean(),
                       decoy_lesion_recall=de.outside_recall.mean(), decoy_empty_rate=de.is_empty.mean())
        no = g[g.stage == "normal"]
        if len(no):
            row.update(normal_n=len(no), normal_nonempty_rate=(~no.is_empty.astype(bool)).mean(),
                       normal_hallucination_rate=no.fail.astype(bool).mean(), normal_mean_bfr=no.bfr.mean())
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(partial_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medsam", nargs="*", default=[], help="MedSAM per_prediction files (optional)")
    ap.add_argument("--sammed2d", nargs="*", default=[], help="SAM-Med2D per_prediction files (optional)")
    ap.add_argument("--medsam3", nargs="+", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    keep = {r["sample_id"] for r in read_manifest(args.manifest)}
    df = load(args.medsam, args.medsam3, keep, args.sammed2d)
    args.out.mkdir(parents=True, exist_ok=True)
    summary, partial = summarize(df)
    summary.to_csv(args.out / "box_modes_summary.csv", index=False)
    partial.to_csv(args.out / "partial_by_direction.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.precision", 3):
        print(summary.set_index("mode").T)
        print(partial)


if __name__ == "__main__":
    main()
