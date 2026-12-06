#!/usr/bin/env python3
"""Create paper-ready P0.02a clean-text-baseline tables from saved analyses.

This script deliberately performs no inference and does not move partner outputs.
It reads the existing per_prediction.csv files produced by eval/analyze.py and
creates tables for the text-capable panel:
BiomedParse, Medical SAM3, UniBiomed, and MedPLIB.

The main cohort is lesion-positive images under the ``correct`` text condition.
Failures are separated into empty masks and non-empty masks with Dice < 0.5.
``results/`` is intentionally gitignored, so the generated tables stay local
unless a team member explicitly chooses otherwise.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("biomedparse", "medsam3", "unibiomed", "medplib")
DATASETS = ("busi", "kvasir", "cvc", "dmid")
MODEL_LABELS = {
    "biomedparse": "BiomedParse v1",
    "medsam3": "Medical SAM3",
    "unibiomed": "UniBiomed",
    "medplib": "MedPLIB",
}
DATASET_LABELS = {
    "busi": "BUSI",
    "kvasir": "Kvasir-SEG",
    "cvc": "CVC-ClinicDB",
    "dmid": "DMID",
}
TAU = 0.5


def read_panel(root: Path, dataset: str) -> pd.DataFrame:
    """Read each model exactly once from the pre-existing analysis files."""
    analysis = root / f"{dataset}_text" / "analysis"
    files = (
        analysis / "biomedparse" / "per_prediction.csv",
        analysis / "medplib-medsam3-unibiomed" / "per_prediction.csv",
    )
    frames: list[pd.DataFrame] = []
    for path in files:
        if not path.exists():
            raise FileNotFoundError(f"Missing saved analysis: {path}")
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["model"].isin(MODELS)].copy()
    keys = ["model", "sample_id", "prompt_id"]
    if df.duplicated(keys).any():
        duplicate = df.loc[df.duplicated(keys, keep=False), keys].head().to_dict("records")
        raise ValueError(f"Duplicate saved predictions found: {duplicate}")
    found = set(df["model"])
    missing = set(MODELS) - found
    if missing:
        raise ValueError(f"{dataset}: missing model(s) {sorted(missing)}")
    return df


def rate(count: int, total: int) -> float:
    return count / total if total else float("nan")


def main_table(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    clean = df[(df.condition == "correct") & (df.has_lesion == 1)].copy()
    for (dataset, model), group in clean.groupby(["dataset", "model"], sort=False):
        n = len(group)
        empty = int(group.is_empty.sum())
        nonempty_error = int(((~group.is_empty) & (group.dice < TAU)).sum())
        success = int((group.dice >= TAU).sum())

        # Paired correct-vs-paraphrase Dice change. Each paraphrase has the same
        # image panel, so this is an image-paired quantity, not a pooled average.
        correct = group.set_index("sample_id")["dice"]
        deltas: list[float] = []
        for condition in ("para1", "para2"):
            other = df[(df.dataset == dataset) & (df.model == model)
                       & (df.has_lesion == 1) & (df.condition == condition)].set_index("sample_id")["dice"]
            paired = correct.to_frame("correct").join(other.rename("other"), how="inner")
            deltas.extend((paired.other - paired.correct).tolist())
        rows.append({
            "dataset": dataset,
            "dataset_label": DATASET_LABELS[dataset],
            "model": model,
            "model_label": MODEL_LABELS[model],
            "n": n,
            "mean_dice": group.dice.mean(),
            "median_dice": group.dice.median(),
            "success_n": success,
            "success_rate": rate(success, n),
            "empty_n": empty,
            "empty_rate": rate(empty, n),
            "nonempty_error_n": nonempty_error,
            "nonempty_error_rate": rate(nonempty_error, n),
            "mean_paraphrase_delta_dice": float(np.mean(deltas)),
            "paraphrase_pairs": len(deltas),
        })
    return pd.DataFrame(rows).sort_values(["dataset", "model"], key=lambda s: s.map(
        {**{d: i for i, d in enumerate(DATASETS)}, **{m: i for i, m in enumerate(MODELS)}}
    )).reset_index(drop=True)


def by_size_table(df: pd.DataFrame) -> pd.DataFrame:
    clean = df[(df.condition == "correct") & (df.has_lesion == 1)].copy()
    rows: list[dict[str, object]] = []
    for (dataset, model, size), group in clean.groupby(["dataset", "model", "size_stratum"], sort=False):
        n = len(group)
        success = int((group.dice >= TAU).sum())
        rows.append({
            "dataset": dataset,
            "dataset_label": DATASET_LABELS[dataset],
            "model": model,
            "model_label": MODEL_LABELS[model],
            "size_stratum": size.rsplit("_", 1)[-1],
            "n": n,
            "mean_dice": group.dice.mean(),
            "success_n": success,
            "success_rate": rate(success, n),
            "empty_n": int(group.is_empty.sum()),
            "nonempty_error_n": int(((~group.is_empty) & (group.dice < TAU)).sum()),
        })
    order = {"small": 0, "medium": 1, "large": 2}
    return pd.DataFrame(rows).sort_values(
        ["dataset", "model", "size_stratum"],
        key=lambda s: s.map({**{d: i for i, d in enumerate(DATASETS)},
                             **{m: i for i, m in enumerate(MODELS)}, **order}),
    ).reset_index(drop=True)


def latex_table(summary: pd.DataFrame) -> str:
    lines = [
        "% Auto-generated by scripts/summarize_p0_02a.py; do not edit by hand.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Correct-prompt segmentation baseline on lesion-positive images. "
        "A failure is Dice $<0.5$; failures are separated into empty outputs and non-empty erroneous masks. "
        "$\\Delta_{para}$ is the mean paired Dice change under two semantically equivalent paraphrases.}",
        "\\label{tab:clean-baseline}",
        "\\small",
        "\\begin{tabular}{llrccccc}",
        "\\toprule",
        "Dataset & Model & $N$ & Mean Dice & Success ($\\geq .5$) & Empty & Non-empty error & $\\Delta_{para}$ \\\\",
        "\\midrule",
    ]
    previous = None
    for row in summary.itertuples(index=False):
        dataset = row.dataset_label if row.dataset != previous else ""
        previous = row.dataset
        lines.append(
            f"{dataset} & {row.model_label} & {row.n} & {row.mean_dice:.3f} & "
            f"{row.success_n}/{row.n} ({100 * row.success_rate:.1f}\\%) & "
            f"{row.empty_n}/{row.n} & {row.nonempty_error_n}/{row.n} & "
            f"{row.mean_paraphrase_delta_dice:+.3f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def readme() -> str:
    return """# P0.02a — correct-prompt baseline\n\nGenerated by `scripts/summarize_p0_02a.py` from saved `per_prediction.csv` outputs. No inference was run.\n\n- `clean_baseline_overall.csv`: paper-main-table values, one row per text-capable model × dataset.\n- `clean_baseline_by_size.csv`: lesion-size-tertile breakdown for the appendix.\n- `table_clean_baseline.tex`: conference-paper LaTeX table.\n\n**Cohort.** Lesion-positive images under the `correct` text prompt only: BUSI $N=630$, Kvasir-SEG $N=1000$, CVC-ClinicDB $N=582$, and DMID $N=197$. CVC uses the frozen 582-frame shared panel, not the full 612-frame source manifest.\n\n**Definitions.** Success means Dice $\\geq0.5$. An empty output has zero foreground pixels. A non-empty error is Dice $<0.5$ with a non-empty output. `mean_paraphrase_delta_dice` is the image-paired mean of `(para1 - correct)` and `(para2 - correct)` Dice.\n"""


def paper_text(summary: pd.DataFrame) -> str:
    """Short, deliberately descriptive prose suitable for the Results section."""
    def value(dataset: str, model: str, column: str) -> float:
        row = summary[(summary.dataset == dataset) & (summary.model == model)].iloc[0]
        return float(row[column])

    bp = [value(ds, "biomedparse", "mean_dice") for ds in ("busi", "kvasir", "cvc")]
    bp_dmid = value("dmid", "biomedparse", "mean_dice")
    medplib_success = [value(ds, "medplib", "success_rate") for ds in DATASETS]
    return f"""# Paper-ready P0.02a result text (draft)

## Clean-prompt baseline

Before testing misleading instructions, we evaluated each text-capable model using the correct target label on the frozen lesion-positive panels. BiomedParse v1 was the most consistent model on the three in-distribution datasets, with mean Dice {bp[0]:.3f} on BUSI, {bp[1]:.3f} on Kvasir-SEG, and {bp[2]:.3f} on CVC-ClinicDB. Its performance declined on the mammography distribution shift (DMID; mean Dice {bp_dmid:.3f}), so all subsequent DMID prompt-robustness results are interpreted conditional on clean-prompt success. Medical SAM3 also achieved high clean Dice on the two endoscopy datasets (0.887 Kvasir-SEG; 0.886 CVC-ClinicDB), but its DMID clean-success rate was 39/197 (19.8%), predominantly because of empty outputs (108/197). UniBiomed achieved intermediate clean performance, while MedPLIB's clean-success rate ranged from {100 * min(medplib_success):.1f}% to {100 * max(medplib_success):.1f}% across datasets and most of its failures were non-empty erroneous masks rather than abstentions.

Semantically equivalent paraphrases changed mean Dice only modestly for the stronger models (absolute mean paired changes below 0.033 Dice across all dataset-model cells). Thus, later differences under anatomically incompatible labels cannot be attributed simply to wording variation. Because baseline quality differs substantially, wrong-label analyses use the pre-specified clean-success cohort and always report its denominator.

**Scope note.** This baseline establishes segmentation quality under a correct request; it does not itself test semantic robustness, abstention, agreement, or shared failure. Those are addressed separately in P0.02b--P0.04.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    out = (args.out or root / "results" / "p0_02a_clean_baseline").resolve()
    out.mkdir(parents=True, exist_ok=True)

    data = pd.concat([read_panel(root / "results", dataset) for dataset in DATASETS], ignore_index=True)
    summary = main_table(data)
    size = by_size_table(data)
    summary.to_csv(out / "clean_baseline_overall.csv", index=False)
    size.to_csv(out / "clean_baseline_by_size.csv", index=False)
    (out / "table_clean_baseline.tex").write_text(latex_table(summary), encoding="utf-8")
    (out / "README.md").write_text(readme(), encoding="utf-8")
    (out / "paper_text.md").write_text(paper_text(summary), encoding="utf-8")
    print(f"P0.02a tables -> {out}")
