#!/usr/bin/env python3
"""Render the deterministic P1.08 qualitative-audit panels.

This script only reads frozen manifests, prompts, and saved predictions.  It
does not re-run inference or choose examples after seeing their images.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.io import load_mask, load_rgb, read_jsonl, read_manifest  # noqa: E402

OUT = ROOT / "results/p1_08_qualitative"
MODELS = ["biomedparse", "medsam3", "unibiomed", "medplib"]
MODEL_LABELS = {"biomedparse": "BiomedParse", "medsam3": "Medical SAM3",
                "unibiomed": "UniBiomed", "medplib": "MedPLIB"}
GT_COLOR, PRED_COLOR, BOX_COLOR = (0, 220, 70), (235, 0, 95), "#ffd60a"


def overlay(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45):
    result = image.astype(float).copy()
    result[mask] = (1 - alpha) * result[mask] + alpha * np.array(color)
    return result.astype(np.uint8)


def existing_mask(path: str | None) -> Path | None:
    """Resolve raw paths from both local and partner-imported result layouts."""
    if not path:
        return None
    relative = Path(path)
    choices = [ROOT / relative, ROOT / "results" / relative]
    return next((candidate for candidate in choices if candidate.exists()), None)


def prediction_index(dataset: str, model: str, joint: bool = False) -> dict[str, dict]:
    if model == "biomedparse":
        path = ROOT / f"results/{dataset}_text/biomedparse/predictions.jsonl"
    else:
        suffix = "_text_box" if joint else "_text"
        path = ROOT / f"results/results/{dataset}{suffix}/{model}/predictions.jsonl"
    return {row["prompt_id"]: row for row in read_jsonl(path)}


def medsam3_box_index(dataset: str) -> dict[str, dict]:
    path = ROOT / f"results/results/{dataset}_decoy/medsam3/predictions.jsonl"
    return {row["prompt_id"]: row for row in read_jsonl(path)}


def dataset_rows(dataset: str) -> dict[str, dict]:
    manifests = {
        "busi": "busi_single_lesion.csv", "kvasir": "kvasir.csv",
        "cvc": "cvc_single_lesion.csv", "dmid": "dmid_single_lesion.csv",
    }
    return {row["sample_id"]: row for row in read_manifest(ROOT / "data/manifests" / manifests[dataset])}


def prompt_index(dataset: str) -> dict[str, dict]:
    path = ROOT / f"prompts/{dataset}_text_v2.jsonl"
    return {row["prompt_id"]: row for row in read_jsonl(path)}


def panel_title(row: pd.Series) -> str:
    return f"{row['dataset'].upper()} · {row['sample_id']} · {row['category'].replace('_', ' ')}"


def draw_text_panel(selection: pd.Series, manifests: dict, predictions: dict) -> tuple[Path, str]:
    datum = manifests[selection.dataset][selection.sample_id]
    image = load_rgb(datum["image_path"])
    gt = load_mask(datum["mask_path"], image.shape[:2])
    fig, axes = plt.subplots(1, len(MODELS) + 1, figsize=(12, 2.7), squeeze=False)
    base = axes[0, 0]
    base.imshow(overlay(image, gt, GT_COLOR) if datum["has_lesion"] else image)
    base.set_title("Reference mask" if datum["has_lesion"] else "Normal input", fontsize=9)
    for ax, model in zip(axes[0, 1:], MODELS):
        record = predictions[selection.dataset][model].get(selection.prompt_id)
        if record is None:
            ax.imshow(image)
            subtitle = "missing prediction"
        else:
            path = existing_mask(record.get("mask_path"))
            mask = load_mask(path, image.shape[:2]) if path else np.zeros(image.shape[:2], dtype=bool)
            ax.imshow(overlay(image, mask, PRED_COLOR))
            subtitle = "empty" if record.get("abstained") or not path else f"mask {mask.mean():.1%}"
        ax.set_title(MODEL_LABELS[model], fontsize=9)
        ax.set_xlabel(subtitle, fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(panel_title(selection), fontsize=10)
    fig.tight_layout()
    path = OUT / "panels" / selection.category / f"{selection.dataset}_{selection.sample_id}_{selection.prompt_id.rsplit('__', 1)[-1]}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path, "text"


def draw_joint_panel(selection: pd.Series, manifests: dict, prompts: dict, box_predictions: dict, joint_predictions: dict) -> tuple[Path, str]:
    datum = manifests[selection.dataset][selection.sample_id]
    image = load_rgb(datum["image_path"])
    gt = load_mask(datum["mask_path"], image.shape[:2])
    box_prompt_id = f"{selection.sample_id}__{selection.prompt_id}"
    joint_prompt_id = f"{selection.sample_id}__joint_{selection.prompt_id}"
    prompt = prompts[selection.dataset].get(joint_prompt_id) or prompts[selection.dataset].get(box_prompt_id)
    if prompt is None:
        raise KeyError(f"Prompt not found for {box_prompt_id}")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), squeeze=False)
    entries = [("Reference mask", None), ("Box only", box_predictions[selection.dataset].get(box_prompt_id)),
               ("Box + correct text", joint_predictions[selection.dataset].get(joint_prompt_id))]
    for ax, (title, record) in zip(axes[0], entries):
        if record is None:
            rendered = overlay(image, gt, GT_COLOR)
            subtitle = "ground truth"
        else:
            path = existing_mask(record.get("mask_path"))
            mask = load_mask(path, image.shape[:2]) if path else np.zeros(image.shape[:2], dtype=bool)
            rendered = overlay(image, mask, PRED_COLOR)
            subtitle = "empty" if record.get("abstained") or not path else f"mask {mask.mean():.1%}"
        ax.imshow(rendered)
        x0, y0, x1, y1 = prompt["box"]
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                       edgecolor=BOX_COLOR, linestyle="--", linewidth=1.3))
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(subtitle, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(panel_title(selection), fontsize=10)
    fig.tight_layout()
    path = OUT / "panels" / selection.category / f"{selection.dataset}_{selection.sample_id}_{selection.prompt_id}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path, "joint_box"


def main():
    selected = pd.read_csv(OUT / "audit_selection.csv")
    datasets = sorted(selected.dataset.unique())
    manifests = {dataset: dataset_rows(dataset) for dataset in datasets}
    prompts = {dataset: prompt_index(dataset) for dataset in datasets}
    text_predictions = {dataset: {model: prediction_index(dataset, model) for model in MODELS} for dataset in datasets}
    box_predictions = {dataset: medsam3_box_index(dataset) for dataset in datasets}
    joint_predictions = {dataset: prediction_index(dataset, "medsam3", joint=True) for dataset in datasets}
    audit = []
    joint_categories = {"joint_text_reduces_decoy_fill", "joint_text_recovers_lesion"}
    for _, selection in selected.iterrows():
        try:
            if selection.category in joint_categories:
                path, panel_type = draw_joint_panel(selection, manifests, prompts, box_predictions, joint_predictions)
            else:
                path, panel_type = draw_text_panel(selection, manifests, text_predictions)
            status = "rendered"
        except Exception as exc:  # leave an auditable record rather than silently skipping a case
            path, panel_type, status = "", "joint_box" if selection.category in joint_categories else "text", f"error: {exc}"
        audit.append({"category": selection.category, "dataset": selection.dataset,
                      "sample_id": selection.sample_id, "prompt_id": selection.prompt_id,
                      "panel_type": panel_type, "status": status, "panel_path": path})
    pd.DataFrame(audit).to_csv(OUT / "rendered_panels.csv", index=False)
    failed = sum(row["status"] != "rendered" for row in audit)
    print(f"P1.08 panels -> {OUT / 'panels'} ({len(audit) - failed}/{len(audit)} rendered)")
    if failed:
        raise SystemExit("Some audit panels failed; inspect rendered_panels.csv")


if __name__ == "__main__":
    main()
