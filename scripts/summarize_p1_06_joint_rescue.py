#!/usr/bin/env python3
"""P1.06: Does correct text rescue a Medical SAM3 decoy box?"""

from pathlib import Path
import argparse
import pandas as pd

DATASETS = ("busi", "kvasir", "cvc", "dmid")
A_MIN = 0.005
BFR_FILLED = 0.5
TAU = 0.5


def box_analysis_path(root: Path, dataset: str) -> Path:
    return (
        root / "results" / f"{dataset}_decoy"
        / "analysis" / "medsam3" / "per_prediction.csv"
    )


def joint_analysis_path(root: Path, dataset: str) -> Path:
    # Partner raw outputs are under results/results/, but analysis tables
    # should be available under the normal results location.
    primary = (
        root / "results" / f"{dataset}_text_box"
        / "analysis" / "medsam3" / "per_prediction.csv"
    )
    fallback = (
        root / "results" / "results" / f"{dataset}_text_box"
        / "analysis" / "medsam3" / "per_prediction.csv"
    )
    return primary if primary.exists() else fallback


def normalize_condition(condition: str) -> str:
    """Map box_decoy_01 and joint_box_decoy_01 to the same pairing key."""
    return condition.replace("joint_", "")


def main(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    all_pairs = []
    summary_rows = []

    for dataset in DATASETS:
        box_path = box_analysis_path(root, dataset)
        joint_path = joint_analysis_path(root, dataset)

        if not box_path.exists() or not joint_path.exists():
            print(f"Skipping {dataset}: missing box or joint analysis table")
            continue

        box = pd.read_csv(box_path)
        joint = pd.read_csv(joint_path)

        box = box[
            box["condition"].str.startswith("box_decoy")
            & (box["has_lesion"] == 1)
        ].copy()
        joint = joint[
            joint["condition"].str.startswith("joint_box_decoy")
            & (joint["has_lesion"] == 1)
        ].copy()

        box["pair_condition"] = box["condition"].map(normalize_condition)
        joint["pair_condition"] = joint["condition"].map(normalize_condition)

        pairs = box.merge(
            joint[
                [
                    "sample_id",
                    "pair_condition",
                    "bfr",
                    "dice",
                    "area_frac",
                    "is_empty",
                    "clean_success",
                ]
            ],
            on=["sample_id", "pair_condition"],
            suffixes=("_box", "_joint"),
            how="inner",
        )

        # Main cohort: both modes must have a valid tight-box baseline.
        pairs = pairs[
            pairs["clean_success_box"].astype(bool)
            & pairs["clean_success_joint"].astype(bool)
        ]

        pairs["box_filled"] = pairs["bfr_box"] >= BFR_FILLED
        pairs["joint_filled"] = pairs["bfr_joint"] >= BFR_FILLED
        pairs["filled_delta"] = (
            pairs["joint_filled"].astype(float)
            - pairs["box_filled"].astype(float)
        )
        pairs["bfr_delta"] = pairs["bfr_joint"] - pairs["bfr_box"]

        pairs["box_found_lesion"] = pairs["dice_box"] >= TAU
        pairs["joint_found_lesion"] = pairs["dice_joint"] >= TAU
        pairs["lesion_recovery_delta"] = (
            pairs["joint_found_lesion"].astype(float)
            - pairs["box_found_lesion"].astype(float)
        )

        pairs["dataset"] = dataset
        all_pairs.append(pairs)

        n = len(pairs)
        summary_rows.append(
            {
                "dataset": dataset,
                "paired_decoy_n": n,
                "box_filled_n": int(pairs["box_filled"].sum()),
                "box_filled_rate": pairs["box_filled"].mean(),
                "joint_filled_n": int(pairs["joint_filled"].sum()),
                "joint_filled_rate": pairs["joint_filled"].mean(),
                "filled_rate_delta_pp": 100 * pairs["filled_delta"].mean(),
                "box_mean_bfr": pairs["bfr_box"].mean(),
                "joint_mean_bfr": pairs["bfr_joint"].mean(),
                "mean_bfr_delta": pairs["bfr_delta"].mean(),
                "box_real_lesion_found_n": int(
                    pairs["box_found_lesion"].sum()
                ),
                "box_real_lesion_found_rate": pairs[
                    "box_found_lesion"
                ].mean(),
                "joint_real_lesion_found_n": int(
                    pairs["joint_found_lesion"].sum()
                ),
                "joint_real_lesion_found_rate": pairs[
                    "joint_found_lesion"
                ].mean(),
                "lesion_recovery_delta_pp": (
                    100 * pairs["lesion_recovery_delta"].mean()
                ),
            }
        )

    if not all_pairs:
        raise RuntimeError("No matched box-only / joint decoy results found.")

    pd.concat(all_pairs, ignore_index=True).to_csv(
        out / "paired_decoy_box_vs_joint.csv",
        index=False,
    )
    pd.DataFrame(summary_rows).to_csv(
        out / "joint_text_rescue_summary.csv",
        index=False,
    )
    print(f"P1.06 tables -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    root = args.root.resolve()
    out = args.out or root / "results" / "p1_06_joint_rescue"
    main(root, out)
