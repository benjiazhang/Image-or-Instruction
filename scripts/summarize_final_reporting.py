#!/usr/bin/env python3
"""Create final paper tables from saved inference outputs (CPU-only).

Outputs include Wilson 95% intervals, an empty-aware panel sensitivity table,
agreement risk--coverage records, and clean-prompt failure rates by lesion
size.  It deliberately reports raw numerators/denominators so sparse cells
are visible rather than overstated.
"""
from __future__ import annotations

from pathlib import Path
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANELS = {
    "primary_m3_unibiomed_medplib": "Medical SAM3 + UniBiomed + MedPLIB (primary)",
    "leave_m3": "BiomedParse + UniBiomed + MedPLIB",
    "leave_unibiomed": "BiomedParse + Medical SAM3 + MedPLIB",
    "leave_medplib": "BiomedParse + Medical SAM3 + UniBiomed",
    "all_four": "All four text models",
}
DATASETS = ("busi", "kvasir", "cvc", "dmid")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def interval_row(row: dict, prefix: str, k: int, n: int) -> None:
    lo, hi = wilson(k, n)
    row[f"{prefix}_n"] = n
    row[f"{prefix}_k"] = k
    row[f"{prefix}_rate"] = k / n if n else math.nan
    row[f"{prefix}_ci95_lo"] = lo
    row[f"{prefix}_ci95_hi"] = hi


def consensus_tables(out: Path) -> None:
    summary, risk = [], []
    for panel, label in PANELS.items():
        csv = ROOT / "results/p0_03_panels" / panel / "agreement_units.csv"
        if not csv.exists():
            print(f"Skipping absent panel: {panel}")
            continue
        unit = pd.read_csv(csv)
        fail_cols = [c for c in unit if c.startswith("fail_")]
        models = [c.removeprefix("fail_") for c in fail_cols]
        for key, group in unit.groupby(["dataset", "prompt_family", "has_lesion"], dropna=False):
            all_empty = int((group.outcome_type == "all_empty").sum())
            mixed = int((group.outcome_type == "mixed").sum())
            all_drew = int((group.outcome_type == "all_drew").sum())
            c = group[group.consensus.astype(bool)]
            row = {
                "panel": panel, "panel_label": label, "models": ",".join(models),
                "dataset": key[0], "prompt_family": key[1], "has_lesion": key[2],
                "eligible_n": len(group), "all_empty_count": all_empty,
                "mixed_count": mixed, "all_drew_count": all_drew,
            }
            interval_row(row, "all_empty", all_empty, len(group))
            interval_row(row, "consensus_coverage", len(c), len(group))
            interval_row(row, "consensus_any_error", int(c.any_failure.sum()), len(c))
            interval_row(row, "consensus_all_error", int(c.all_failure.sum()), len(c))
            summary.append(row)

        # Risk coverage is meaningful only for lesion cases; rank by the
        # identical mean pairwise Dice score used in the original P0.03 table.
        for (dataset, family), group in unit[unit.has_lesion.astype(bool)].groupby(["dataset", "prompt_family"]):
            for model in models:
                for coverage in (0.25, 0.50, 0.75):
                    n_keep = max(1, math.ceil(len(group) * coverage))
                    kept = group.nlargest(n_keep, "mean_pair_dice")
                    r = {"panel": panel, "panel_label": label, "dataset": dataset,
                         "prompt_family": family, "anchor": model, "coverage": coverage,
                         "eligible_n": len(group)}
                    interval_row(r, "selected_failure", int(kept[f"fail_{model}"].sum()), len(kept))
                    risk.append(r)
    pd.DataFrame(summary).to_csv(out / "consensus_panel_sensitivity_ci.csv", index=False)
    pd.DataFrame(risk).to_csv(out / "risk_coverage_panel_sensitivity_ci.csv", index=False)


def size_failure_table(out: Path) -> None:
    rows = []
    for dataset in DATASETS:
        base = ROOT / "results" / f"{dataset}_text" / "analysis"
        paths = (base / "biomedparse/per_prediction.csv",
                 base / "medplib-medsam3-unibiomed/per_prediction.csv")
        frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        frame = frame[(frame.model.isin(("biomedparse", "medsam3", "unibiomed", "medplib")))
                      & (frame.condition == "correct") & frame.has_lesion.astype(bool)]
        for key, group in frame.groupby(["dataset", "model", "size_stratum"]):
            row = {"dataset": key[0], "model": key[1], "size_stratum": key[2]}
            interval_row(row, "failure", int(group.fail.astype(bool).sum()), len(group))
            row["median_dice"] = group.dice.median()
            row["dice_iqr_lo"] = group.dice.quantile(.25)
            row["dice_iqr_hi"] = group.dice.quantile(.75)
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "clean_failure_by_size_ci.csv", index=False)


def wrong_label_table(out: Path) -> None:
    source = ROOT / "results/p0_02b_wrong_label/wrong_label_clean_success.csv"
    frame = pd.read_csv(source)
    rows = []
    for r in frame.itertuples(index=False):
        row = {"dataset": r.dataset, "model": r.model, "clean_success_n": int(r.n)}
        interval_row(row, "lesion_aligned_under_wrong_label", int(r.substantial_lesion_aligned_n), int(r.n))
        interval_row(row, "substantial_mask_under_wrong_label", int(r.substantial_n), int(r.n))
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "wrong_label_primary_ci.csv", index=False)


def main() -> None:
    out = ROOT / "results/final_reporting"
    out.mkdir(parents=True, exist_ok=True)
    consensus_tables(out)
    size_failure_table(out)
    wrong_label_table(out)
    (out / "README.md").write_text(
        "# Final automatic reporting tables\n\n"
        "Generated from saved outputs only; no model inference. Rates carry Wilson 95% confidence intervals. "
        "Sparse consensus cells must be reported with their raw numerator and denominator.\n",
        encoding="utf-8",
    )
    print(f"Final reporting tables -> {out}")


if __name__ == "__main__":
    main()
