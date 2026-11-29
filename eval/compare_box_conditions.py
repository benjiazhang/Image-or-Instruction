"""Create report-ready paired comparisons between two MedSAM box conditions.

Example:
    python eval/compare_box_conditions.py \
      --tight results/busi/analysis/medsam/per_prediction.csv \
      --comparison results/busi_expanded_10/analysis/medsam/per_prediction.csv \
      --comparison-label "Expanded box +10%" \
      --out results/busi_expanded_10/analysis/medsam      # figures -> results/busi_expanded_10/figures/medsam
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def load_condition(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path)
    table = table[table.has_lesion.astype(bool)].copy()
    if table.condition.nunique() != 1:
        raise ValueError(f"expected exactly one condition in {path}; found {table.condition.unique().tolist()}")
    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tight", required=True, type=Path)
    ap.add_argument("--comparison", required=True, type=Path)
    ap.add_argument("--comparison-label", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    tight = load_condition(args.tight)
    comparison = load_condition(args.comparison)
    condition = comparison.condition.iloc[0]
    cols = ["sample_id", "subtype", "lesion_area_frac", "dice", "fail", "area_frac", "healthy_fill"]
    paired = tight[cols].merge(comparison[cols], on="sample_id", suffixes=("_tight", "_comparison"), validate="one_to_one")
    # Subtype and lesion area describe the image, not the prompt; retain the
    # tight-baseline copy as the canonical paired-case metadata.
    paired = paired.rename(columns={
        "subtype_tight": "subtype",
        "lesion_area_frac_tight": "lesion_area_frac",
    })
    paired["dice_delta"] = paired.dice_comparison - paired.dice_tight
    paired["condition_comparison"] = condition
    paired = paired.sort_values("dice_delta")

    args.out.mkdir(parents=True, exist_ok=True)
    # results/<run>/analysis/<model> -> results/<run>/figures/<model>
    figure_dir = (args.out.parents[1] / "figures" / args.out.name if args.out.parent.name == "analysis"
                  else args.out.parent / "figures")
    figure_dir.mkdir(parents=True, exist_ok=True)
    paired.to_csv(args.out / "paired_tight_vs_expanded.csv", index=False)
    summary = paired.groupby("subtype").agg(
        n=("sample_id", "size"),
        tight_mean_dice=("dice_tight", "mean"),
        comparison_mean_dice=("dice_comparison", "mean"),
        mean_dice_delta=("dice_delta", "mean"),
        median_dice_delta=("dice_delta", "median"),
        comparison_failures=("fail_comparison", "sum"),
    ).reset_index()
    overall = pd.DataFrame([{
        "subtype": "all",
        "n": len(paired),
        "tight_mean_dice": paired.dice_tight.mean(),
        "comparison_mean_dice": paired.dice_comparison.mean(),
        "mean_dice_delta": paired.dice_delta.mean(),
        "median_dice_delta": paired.dice_delta.median(),
        "comparison_failures": paired.fail_comparison.sum(),
    }])
    pd.concat([overall, summary], ignore_index=True).to_csv(args.out / "paired_tight_vs_expanded_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 5))
    for subtype, group in paired.groupby("subtype"):
        ax.scatter(group.dice_tight, group.dice_comparison, s=16, alpha=0.65, label=subtype)
    ax.plot([0, 1], [0, 1], "--", color="black", linewidth=1, label="no change")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Tight-box Dice", ylabel=f"{args.comparison_label} Dice")
    ax.legend(title="BUSI subtype", fontsize=8)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(figure_dir / "paired_tight_vs_expanded_dice.png", dpi=160)
    plt.close(fig)

    # BUSI has benign/malignant subtypes, whereas Kvasir has a single `polyp`
    # subtype.  Use the familiar BUSI order when applicable, then retain every
    # other observed subtype deterministically rather than producing an empty
    # boxplot on another dataset.
    observed = set(paired.subtype)
    order = [s for s in ["benign", "malignant"] if s in observed]
    order += sorted(observed - set(order))
    values = [paired.loc[paired.subtype == subtype, "dice_delta"] for subtype in order]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot(values, tick_labels=order, showfliers=True)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(ylabel="Dice change: expanded − tight", xlabel="BUSI subtype")
    fig.tight_layout()
    fig.savefig(figure_dir / "tight_vs_expanded_delta_by_subtype.png", dpi=160)
    plt.close(fig)
    print(f"{len(paired)} paired cases -> {args.out}")


if __name__ == "__main__":
    main()
