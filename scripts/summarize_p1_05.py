#!/usr/bin/env python3
"""CPU-only threshold robustness sweep for P0 findings."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def main(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    # P0.03 consensus-threshold sweep: 0.5 / 0.7 / 0.9
    units = pd.read_csv(root / "results/p0_03_agreement/agreement_units.csv")
    consensus_rows = []

    for threshold in (0.5, 0.7, 0.9):
        for keys, group in units.groupby(
            ["dataset", "prompt_family", "has_lesion"]
        ):
            dataset, family, has_lesion = keys
            consensus = group[
                (group["outcome_type"] == "all_drew")
                & (group["min_pair_dice"] >= threshold)
            ]

            consensus_rows.append(
                {
                    "threshold": threshold,
                    "dataset": dataset,
                    "prompt_family": family,
                    "has_lesion": has_lesion,
                    "eligible_n": len(group),
                    "consensus_n": len(consensus),
                    "coverage": len(consensus) / len(group),
                    "all_model_error_rate": (
                        consensus["all_failure"].mean()
                        if len(consensus)
                        else np.nan
                    ),
                    "any_model_error_rate": (
                        consensus["any_failure"].mean()
                        if len(consensus)
                        else np.nan
                    ),
                }
            )

    pd.DataFrame(consensus_rows).to_csv(
        out / "consensus_threshold_sweep.csv", index=False
    )

    # P0.02b / P0.02c area-threshold sweep.
    frames = []
    for dataset in ("busi", "kvasir", "cvc", "dmid"):
        frames.append(
            pd.read_csv(
                root
                / f"results/{dataset}_text/analysis/biomedparse/per_prediction.csv"
            )
        )
        frames.append(
            pd.read_csv(
                root
                / f"results/{dataset}_text/analysis/"
                / "medplib-medsam3-unibiomed/per_prediction.csv"
            )
        )

    predictions = pd.concat(frames, ignore_index=True)
    predictions = predictions[
        predictions["model"].isin(
            ["biomedparse", "medsam3", "unibiomed", "medplib"]
        )
        & predictions["condition"].isin(
            ["correct", "para1", "para2", "wrong", "open"]
        )
    ]

    mask_rows = []
    for threshold in (0.0, 0.001, 0.005, 0.01):
        for keys, group in predictions.groupby(
            ["dataset", "model", "condition", "has_lesion"]
        ):
            dataset, model, condition, has_lesion = keys
            mask_rows.append(
                {
                    "area_threshold": threshold,
                    "dataset": dataset,
                    "model": model,
                    "condition": condition,
                    "has_lesion": has_lesion,
                    "n": len(group),
                    "substantial_mask_rate": (
                        group["area_frac"] > threshold
                    ).mean(),
                }
            )

    pd.DataFrame(mask_rows).to_csv(
        out / "mask_area_threshold_sweep.csv", index=False
    )

    print(f"P1.05 tables -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    root = args.root.resolve()
    out = args.out or root / "results/p1_05_thresholds"
    main(root, out)