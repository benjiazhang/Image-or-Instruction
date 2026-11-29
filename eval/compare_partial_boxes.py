"""Pair each directional partial-box prediction with the tight-box baseline.

This reports whether MedSAM recovered lesion pixels that the incomplete prompt
omitted, rather than treating the four boxes per image as independent patients.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


DISPLAY = {
    "box_partial_left": "Left half",
    "box_partial_right": "Right half",
    "box_partial_top": "Upper half",
    "box_partial_bottom": "Lower half",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tight", required=True, type=Path)
    ap.add_argument("--partial", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    tight = pd.read_csv(args.tight)
    tight = tight[(tight.has_lesion.astype(bool)) & (tight.condition == "box_correct")].copy()
    partial = pd.read_csv(args.partial)
    partial = partial[partial.condition.str.startswith("box_partial_")].copy()
    if tight.sample_id.duplicated().any() or partial.empty:
        raise ValueError("expected one tight-box row and one or more directional partial rows per lesion")

    cols = ["sample_id", "subtype", "lesion_area_frac", "dice", "fail"]
    paired = partial.merge(tight[cols], on="sample_id", suffixes=("_partial", "_tight"), validate="many_to_one")
    paired = paired.rename(columns={"subtype_tight": "subtype", "lesion_area_frac_tight": "lesion_area_frac"})
    paired["dice_delta"] = paired.dice_partial - paired.dice_tight
    paired["direction"] = paired.condition.map(DISPLAY).fillna(paired.condition)
    args.out.mkdir(parents=True, exist_ok=True)
    paired.sort_values(["condition", "sample_id"]).to_csv(args.out / "paired_tight_vs_partial.csv", index=False)

    def report_row(condition: str, direction: str, subtype: str, group: pd.DataFrame) -> dict:
        return {
            "condition": condition, "partial_box": direction, "subtype": subtype, "n": len(group),
            "tight_mean_dice": group.dice_tight.mean(), "partial_mean_dice": group.dice_partial.mean(),
            "mean_dice_delta": group.dice_delta.mean(), "median_dice_delta": group.dice_delta.median(),
            "partial_failure_rate": group.fail_partial.mean(),
            "mean_outside_box_recall": group.outside_recall.mean(),
            "mean_healthy_fill": group.healthy_fill.mean(),
        }

    rows = []
    for keys, group in paired.groupby(["condition", "direction", "subtype"], sort=False):
        rows.append(report_row(keys[0], keys[1], keys[2], group))
    by_subtype = pd.DataFrame(rows)
    overall = pd.DataFrame([
        report_row(condition, direction, "all", group)
        for (condition, direction), group in paired.groupby(["condition", "direction"], sort=False)
    ])
    pd.concat([overall, by_subtype], ignore_index=True).to_csv(args.out / "paired_tight_vs_partial_summary.csv", index=False)

    # results/<run>/analysis/<model> -> results/<run>/figures/<model>
    figures = (args.out.parents[1] / "figures" / args.out.name if args.out.parent.name == "analysis"
               else args.out.parent / "figures")
    figures.mkdir(parents=True, exist_ok=True)
    order = [condition for condition in DISPLAY if condition in set(paired.condition)]
    labels = [DISPLAY[condition] for condition in order]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([paired.loc[paired.condition == condition, "dice_delta"] for condition in order], tick_labels=labels)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(xlabel="Visible lesion half in prompt box", ylabel="Dice change: partial − tight")
    fig.tight_layout()
    fig.savefig(figures / "tight_vs_partial_delta_by_direction.png", dpi=160)
    plt.close(fig)

    values = [paired.loc[paired.condition == condition, "outside_recall"] for condition in order]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(values, tick_labels=labels)
    ax.set(ylim=(0, 1), xlabel="Omitted lesion half", ylabel="Recall of lesion outside prompt box")
    fig.tight_layout()
    fig.savefig(figures / "partial_outside_box_recall_by_direction.png", dpi=160)
    plt.close(fig)
    print(f"{len(paired)} paired partial-box predictions -> {args.out}")


if __name__ == "__main__":
    main()
