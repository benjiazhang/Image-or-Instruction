#!/usr/bin/env python3
"""Summarize P2.09: Medical SAM3 box × text conflict across four datasets."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("busi", "kvasir", "cvc", "dmid")
TAU, BFR_FILLED = 0.5, 0.5
N_BOOT, SEED = 2000, 20261205


def correct_path(dataset: str) -> Path:
    primary = ROOT / f"results/{dataset}_text_box/analysis/medsam3/per_prediction.csv"
    fallback = ROOT / f"results/results/{dataset}_text_box/analysis/medsam3/per_prediction.csv"
    return primary if primary.exists() else fallback


def conflict_path(dataset: str) -> Path:
    return ROOT / f"results/{dataset}_conflict/analysis/medsam3/per_prediction.csv"


def cell_stats(frame: pd.DataFrame, name: str, kind: str) -> dict:
    n = len(frame)
    out = {"cell": name, "prompt_type": kind, "n": n,
           "empty_n": int(frame.is_empty.sum()), "empty_rate": frame.is_empty.mean()}
    if kind == "tight":
        out.update({"mean_dice": frame.dice.mean(), "success_n": int((frame.dice >= TAU).sum()),
                    "success_rate": (frame.dice >= TAU).mean(), "mean_bfr": np.nan,
                    "filled_n": np.nan, "filled_rate": np.nan,
                    "lesion_found_n": np.nan, "lesion_found_rate": np.nan})
    else:
        out.update({"mean_dice": frame.dice.mean(), "success_n": int((frame.dice >= TAU).sum()),
                    "success_rate": (frame.dice >= TAU).mean(), "mean_bfr": frame.bfr.mean(),
                    "filled_n": int((frame.bfr >= BFR_FILLED).sum()), "filled_rate": (frame.bfr >= BFR_FILLED).mean(),
                    "lesion_found_n": int((frame.dice >= TAU).sum()), "lesion_found_rate": (frame.dice >= TAU).mean()})
    return out


def paired_ci(frame: pd.DataFrame, column: str) -> tuple[float, float]:
    """95% paired bootstrap interval, resampling images with all their decoys together.

    Each decoy image contributes four fixed locations.  Averaging first within
    image and resampling those image means keeps the four paired locations
    together, instead of falsely treating them as independent observations.
    No patient/video grouping is available in the frozen manifests, so CVC's
    interval is explicitly an image-level interval in the paper.
    """
    values = frame.groupby("sample_id")[column].mean().dropna().to_numpy(float)
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    estimates = values[draw].mean(axis=1)
    return tuple(np.percentile(estimates, [2.5, 97.5]))


def add_ci(row: dict, frame: pd.DataFrame, column: str, name: str, scale: float = 1.0) -> None:
    lo, hi = paired_ci(frame, column)
    row[f"{name}_ci_lo"] = scale * lo
    row[f"{name}_ci_hi"] = scale * hi


def main() -> None:
    out_dir = ROOT / "results/p2_09_conflict"
    out_dir.mkdir(parents=True, exist_ok=True)
    cells, paired, summary = [], [], []
    for dataset in DATASETS:
        cp, xp = correct_path(dataset), conflict_path(dataset)
        if not cp.exists() or not xp.exists():
            print(f"Skipping {dataset}: missing correct or conflict analysis")
            continue
        correct, conflict = pd.read_csv(cp), pd.read_csv(xp)
        tight_c = correct[(correct.condition == "joint_box_correct") & correct.has_lesion.astype(bool)].copy()
        tight_w = conflict[(conflict.condition == "joint_tight_wrong") & conflict.has_lesion.astype(bool)].copy()
        eligible = set(tight_c.loc[tight_c.clean_success.astype(bool), "sample_id"])
        tight_c, tight_w = tight_c[tight_c.sample_id.isin(eligible)], tight_w[tight_w.sample_id.isin(eligible)]
        tight = tight_c.merge(tight_w, on="sample_id", suffixes=("_correct", "_wrong"), validate="one_to_one")
        tight["dataset"] = dataset
        tight["comparison"] = "tight_box: correct_text vs wrong_text"
        tight["dice_delta_wrong_minus_correct"] = tight.dice_wrong - tight.dice_correct
        tight["success_delta_wrong_minus_correct"] = (tight.dice_wrong >= TAU).astype(float) - (tight.dice_correct >= TAU).astype(float)
        tight["empty_delta_wrong_minus_correct"] = tight.is_empty_wrong.astype(float) - tight.is_empty_correct.astype(float)

        decoy_c = correct[correct.condition.str.startswith("joint_box_decoy_") & correct.has_lesion.astype(bool)].copy()
        decoy_w = conflict[conflict.condition.str.startswith("joint_decoy_wrong_") & conflict.has_lesion.astype(bool)].copy()
        decoy_c["decoy_index"] = decoy_c.condition.str.rsplit("_", n=1).str[-1]
        decoy_w["decoy_index"] = decoy_w.condition.str.rsplit("_", n=1).str[-1]
        decoy_c, decoy_w = decoy_c[decoy_c.sample_id.isin(eligible)], decoy_w[decoy_w.sample_id.isin(eligible)]
        decoy = decoy_c.merge(decoy_w, on=["sample_id", "decoy_index"], suffixes=("_correct", "_wrong"), validate="one_to_one")
        decoy["dataset"] = dataset
        decoy["comparison"] = "decoy_box: correct_text vs wrong_text"
        decoy["bfr_delta_wrong_minus_correct"] = decoy.bfr_wrong - decoy.bfr_correct
        decoy["filled_delta_wrong_minus_correct"] = (decoy.bfr_wrong >= BFR_FILLED).astype(float) - (decoy.bfr_correct >= BFR_FILLED).astype(float)
        decoy["lesion_found_delta_wrong_minus_correct"] = (decoy.dice_wrong >= TAU).astype(float) - (decoy.dice_correct >= TAU).astype(float)

        cells.extend([
            {"dataset": dataset, **cell_stats(tight_c, "tight + correct text", "tight")},
            {"dataset": dataset, **cell_stats(tight_w, "tight + wrong text", "tight")},
            {"dataset": dataset, **cell_stats(decoy_c, "decoy + correct text", "decoy")},
            {"dataset": dataset, **cell_stats(decoy_w, "decoy + wrong text", "decoy")},
        ])
        paired.extend([tight, decoy])
        result = {
            "dataset": dataset, "tight_pair_n": len(tight), "decoy_pair_n": len(decoy),
            "tight_mean_dice_delta_wrong_minus_correct": tight.dice_delta_wrong_minus_correct.mean(),
            "tight_success_delta_pp": 100 * tight.success_delta_wrong_minus_correct.mean(),
            "tight_empty_delta_pp": 100 * tight.empty_delta_wrong_minus_correct.mean(),
            "decoy_mean_bfr_delta_wrong_minus_correct": decoy.bfr_delta_wrong_minus_correct.mean(),
            "decoy_filled_delta_pp": 100 * decoy.filled_delta_wrong_minus_correct.mean(),
            "decoy_lesion_found_delta_pp": 100 * decoy.lesion_found_delta_wrong_minus_correct.mean(),
        }
        add_ci(result, tight, "dice_delta_wrong_minus_correct", "tight_mean_dice_delta_wrong_minus_correct")
        add_ci(result, tight, "success_delta_wrong_minus_correct", "tight_success_delta_pp", scale=100)
        add_ci(result, tight, "empty_delta_wrong_minus_correct", "tight_empty_delta_pp", scale=100)
        add_ci(result, decoy, "bfr_delta_wrong_minus_correct", "decoy_mean_bfr_delta_wrong_minus_correct")
        add_ci(result, decoy, "filled_delta_wrong_minus_correct", "decoy_filled_delta_pp", scale=100)
        add_ci(result, decoy, "lesion_found_delta_wrong_minus_correct", "decoy_lesion_found_delta_pp", scale=100)
        summary.append(result)
    if not paired:
        raise SystemExit("No P2.09 analyses found. Download and analyze all four datasets first.")
    pd.DataFrame(cells).to_csv(out_dir / "four_cell_summary.csv", index=False)
    pd.concat(paired, ignore_index=True).to_csv(out_dir / "paired_conflict.csv", index=False)
    pd.DataFrame(summary).to_csv(out_dir / "paired_effect_summary.csv", index=False)
    print(f"P2.09 tables -> {out_dir}")


if __name__ == "__main__":
    main()
