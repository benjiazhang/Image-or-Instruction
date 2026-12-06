"""Figures from the analysis tables.

    python eval/plots.py --results results/busi --models unibiomed,medplib,medsam3

Reads <results>/analysis/<name>/ and writes to <results>/figures/<name>/ (<name> as in eval/analyze.py):
    dependence_<group>.png   failure-correlation (phi) heatmap
    failure_by_size.png      failure rate per lesion-size stratum, per model, true vs wrong instruction
    risk_coverage.png        error rate of the most-agreed-upon cases as coverage grows
    overlays/<sample>.png    image + each model's mask under every text condition
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import load_mask, load_rgb, read_manifest  # noqa: E402
from eval.metrics import TRUE_INSTRUCTION, is_partial_condition, is_true_instruction  # noqa: E402

GT_COLOR, PRED_COLOR, PROMPT_BOX_COLOR = (0, 255, 0), (255, 0, 80), "#ffd60a"

CONDITION_LABELS = {
    "correct": "Correct text",
    "para1": "Correct text paraphrase 1",
    "para2": "Correct text paraphrase 2",
    "wrong": "Wrong text",
    "open": "Open prompt",
    "box_correct": "Tight correct box",
    "box_expanded_10": "Correct box +10%",
    "box_partial": "Partial box",
    "box_decoy": "Decoy box",
}


def condition_label(condition: str) -> str:
    """Human-readable figure label while preserving stable CSV condition codes."""
    partial_labels = {
        "box_partial_left": "Partial lesion box — left half",
        "box_partial_right": "Partial lesion box — right half",
        "box_partial_top": "Partial lesion box — upper half",
        "box_partial_bottom": "Partial lesion box — lower half",
    }
    if condition in partial_labels:
        return partial_labels[condition]
    if condition == "joint_box_correct":
        return "Correct box + correct text"
    if condition == "joint_tight_wrong":
        return "Tight correct box + wrong text"
    if condition.startswith("joint_decoy_wrong_"):
        return f"Decoy box {int(condition.rsplit('_', 1)[-1])} + wrong text"
    if condition.startswith("joint_box_decoy_"):
        return f"Decoy box {int(condition.rsplit('_', 1)[-1])} + correct text"
    if condition.startswith("joint_box_normal_"):
        return f"Normal-image box {int(condition.rsplit('_', 1)[-1])} + correct text"
    if condition.startswith("box_decoy_"):
        return f"Decoy healthy-tissue box {int(condition.rsplit('_', 1)[-1])}"
    if condition.startswith("box_normal_"):
        return f"Normal-image control box {int(condition.rsplit('_', 1)[-1])}"
    for prefix, label in (("box_partial_", "Partial box"), ("box_decoy_", "Decoy box"),
                          ("box_normal_", "Normal-image box")):
        if condition.startswith(prefix):
            return f"{label} {condition.rsplit('_', 1)[-1]}"
    return CONDITION_LABELS.get(condition, condition.replace("_", " "))


def dependence_heatmap(dep: pd.DataFrame, models: list[str], title: str, path: Path):
    M = dep.pivot(index="model_a", columns="model_b", values="phi").loc[models, models].values
    fig, ax = plt.subplots(figsize=(1.2 * len(models) + 2, 1.2 * len(models) + 1.5))
    im = ax.imshow(M, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(models)), models, rotation=30, ha="right")
    ax.set_yticks(range(len(models)), models)
    for i in range(len(models)):
        for j in range(len(models)):
            ax.text(j, i, "–" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center")
    ax.set_title(f"{title}\nN_eff = {dep.attrs.get('n_eff', float('nan')):.2f}" if dep.attrs else title)
    fig.colorbar(im, ax=ax, label="failure correlation (phi)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def failure_by_size(df: pd.DataFrame, path: Path):
    df = df.assign(instruction=np.where(df.condition.map(is_true_instruction), "true", "stress test"))
    t = df.groupby(["size_stratum", "model", "instruction"]).fail.mean().unstack(["model", "instruction"])
    ax = t.plot.bar(figsize=(max(6, 0.8 * len(t)), 4), rot=30)
    ax.set_ylabel("failure rate")
    ax.set_xlabel("")
    ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def risk_coverage(ag: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(5, 4))
    for label, g in [("true instruction", ag[ag.condition.isin(TRUE_INSTRUCTION) & ag.has_lesion]),
                     ("wrong instruction / lesion-free", ag[~(ag.condition.isin(TRUE_INSTRUCTION) & ag.has_lesion)])]:
        if g.empty:
            continue
        g = g.sort_values("mean_pair_dice", ascending=False)
        coverage = np.arange(1, len(g) + 1) / len(g)
        ax.plot(coverage, g.panel_wrong.cumsum().values / np.arange(1, len(g) + 1), label=label)
    ax.set_xlabel("coverage (cases kept, most-agreed first)")
    ax.set_ylabel("panel error rate among kept cases")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def augmentation_robustness(table: pd.DataFrame, path: Path):
    lesion = table[table.has_lesion]
    if lesion.empty:
        return
    values = lesion.groupby(["augmentation", "model"]).mean_dice_delta.mean().unstack("model")
    ax = values.plot.bar(figsize=(max(6, 1.2 * len(values)), 4), rot=25)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("mean Dice change from original")
    ax.set_xlabel("label-preserving augmentation")
    ax.legend(title="model", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def overlay(image: np.ndarray, mask: np.ndarray, color, alpha=0.45) -> np.ndarray:
    out = image.astype(float).copy()
    out[mask] = (1 - alpha) * out[mask] + alpha * np.array(color)
    return out.astype(np.uint8)


def overlay_grid(row: dict, df: pd.DataFrame, models: list[str], conditions: list[str], path: Path):
    image = load_rgb(row["image_path"])
    shape = image.shape[:2]
    gt = load_mask(row["mask_path"], shape)
    # A combined decoy/normal run has different conditions on lesion and normal
    # images. Do not devote report panels to conditions this image never received.
    conditions = [condition for condition in conditions
                  if not df[(df.sample_id == row["sample_id"]) & (df.condition == condition)].empty]
    fig, axes = plt.subplots(len(models), len(conditions) + 1,
                             figsize=(2.2 * (len(conditions) + 1), 2.2 * len(models)), squeeze=False)
    for i, model in enumerate(models):
        axes[i, 0].imshow(overlay(image, gt, GT_COLOR))
        axes[i, 0].set_ylabel(model, fontsize=9)
        axes[0, 0].set_title("ground truth", fontsize=9)
        for j, cond in enumerate(conditions, start=1):
            r = df[(df.model == model) & (df.sample_id == row["sample_id"]) & (df.condition == cond)]
            ax = axes[i, j]
            if len(r):
                r = r.iloc[0]
                mask = load_mask(r.mask_path if isinstance(r.mask_path, str) else None, shape)
                ax.imshow(overlay(image, mask, PRED_COLOR))
                if pd.notna(r.box_x0):
                    ax.add_patch(patches.Rectangle(
                        (r.box_x0, r.box_y0), r.box_x1 - r.box_x0, r.box_y1 - r.box_y0,
                        fill=False, edgecolor=PROMPT_BOX_COLOR, linestyle="--", linewidth=1.4,
                    ))
                if r.is_empty:
                    note = "empty"
                elif r.has_lesion and (is_true_instruction(cond) or is_partial_condition(cond)
                                       or cond == "joint_tight_wrong"):
                    note = f"Dice {r.dice:.2f}"
                    if is_partial_condition(cond) and pd.notna(r.outside_recall):
                        note += f" | outside recovery {r.outside_recall:.0%}"
                else:
                    note = f"area {r.area_frac:.1%}"
                ax.set_xlabel(note + (" | says no finding" if r.says_no_finding else ""), fontsize=7)
            axes[0, j].set_title(condition_label(cond), fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{row['sample_id']} ({row['subtype']})", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--models", required=True)
    ap.add_argument("--manifest", nargs="+", help="needed for overlays")
    ap.add_argument("--overlays", type=int, default=12, help="number of overlay grids (lesion + lesion-free)")
    ap.add_argument("--name", help="analysis/figures subfolder (default: the models in alphabetical order, joined with '-')")
    args = ap.parse_args()
    models = args.models.split(",")
    from eval.analyze import run_name
    name = args.name or run_name(models)
    a, figs = args.results / "analysis" / name, args.results / "figures" / name
    figs.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(a / "per_prediction.csv")
    pred = pred.merge(_mask_paths(args.results, models), on=["model", "prompt_id"], how="left")
    failure_by_size(pred, figs / "failure_by_size.png")
    aug_path = a / "augmentation_summary.csv"
    if aug_path.exists() and aug_path.stat().st_size:
        try:
            augmentation_table = pd.read_csv(aug_path)
        except pd.errors.EmptyDataError:
            augmentation_table = pd.DataFrame()
        if not augmentation_table.empty:
            augmentation_robustness(augmentation_table, figs / "augmentation_robustness.png")

    from eval.analyze import dependence  # reuse so the heatmap matches the CSV exactly
    if (a / "agreement.csv").exists():
        ag = pd.read_csv(a / "agreement.csv")
        risk_coverage(ag, figs / "risk_coverage.png")
        for group in ("true", "wrong", "all"):
            if (a / f"dependence_{group}.csv").exists():
                sub = ag if group == "all" else ag[ag.condition.isin(TRUE_INSTRUCTION) == (group == "true")]
                dependence_heatmap(dependence(sub, pred, models), models,
                                   f"failure dependence ({group} instructions)", figs / f"dependence_{group}.png")

    if args.manifest:
        rows = {r["sample_id"]: r for m in args.manifest for r in read_manifest(m)}
        conds = [c for c in ["correct", "para1", "para2", "wrong", "open", "box_correct", "box_expanded_10",
                             "box_partial_left", "box_partial_right", "box_partial_top", "box_partial_bottom",
                             "box_partial", "box_decoy",
                             "box_decoy_01", "box_decoy_02", "box_decoy_03", "box_decoy_04",
                             "box_normal_01", "box_normal_02", "box_normal_03", "box_normal_04",
                             "joint_box_correct", "joint_box_decoy_01", "joint_box_decoy_02",
                             "joint_box_decoy_03", "joint_box_decoy_04",
                             "joint_box_normal_01", "joint_box_normal_02", "joint_box_normal_03",
                             "joint_box_normal_04", "joint_tight_wrong",
                             "joint_decoy_wrong_01", "joint_decoy_wrong_02",
                             "joint_decoy_wrong_03", "joint_decoy_wrong_04"]
                 if c in set(pred.condition)]
        # most informative cases first: where the panel failed most
        order = pred.groupby("sample_id").fail.mean().sort_values(ascending=False).index
        for sid in list(order[: args.overlays]):
            overlay_grid(rows[sid], pred, models, conds, figs / "overlays" / f"{sid}.png")
    print(f"figures -> {figs}")


def _mask_paths(results: Path, models: list[str]) -> pd.DataFrame:
    from common.io import read_jsonl
    return pd.DataFrame([{"model": m, "prompt_id": r["prompt_id"], "mask_path": r["mask_path"]}
                         for m in models for r in read_jsonl(results / m / "predictions.jsonl")])


if __name__ == "__main__":
    main()
