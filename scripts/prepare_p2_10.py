#!/usr/bin/env python3
"""Prepare the fixed P2.10 image-perturbation subset; no model inference.

P2.10 is deliberately limited to BUSI (reference modality) and DMID (modality
shift).  It uses 60 lesion images and up to 60 controls per dataset, with one
left-right flip and one mild brightness reduction.  Text prompts are cloned
from the frozen v2 suite; box prompts are transformed exactly for the flip.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.io import load_mask, read_jsonl, read_manifest, save_mask, write_jsonl, write_manifest  # noqa: E402

DATASETS = ("busi", "dmid")
N_LESIONS, N_CONTROLS = 60, 60
BRIGHTNESS = 0.75
TRANSFORMS = ("flip_lr", "brightness_075")


def stable_rank(sample_id: str) -> int:
    return int(hashlib.sha256(("p2_10_v1:" + sample_id).encode()).hexdigest()[:16], 16)


def manifest_path(dataset: str) -> Path:
    return ROOT / "data/manifests" / ("busi_single_lesion.csv" if dataset == "busi" else "dmid_single_lesion.csv")


def choose_rows(rows: list[dict]) -> list[dict]:
    lesions = [row for row in rows if row["has_lesion"]]
    controls = [row for row in rows if not row["has_lesion"]]
    # Split lesion selection evenly across the pre-existing per-dataset size tertiles.
    values = np.array([row["lesion_area_frac"] for row in lesions])
    edges = np.quantile(values, [1 / 3, 2 / 3])
    bins = [[], [], []]
    for row in lesions:
        index = 0 if row["lesion_area_frac"] <= edges[0] else (1 if row["lesion_area_frac"] <= edges[1] else 2)
        bins[index].append(row)
    selected = []
    for index, group in enumerate(bins):
        take = N_LESIONS // 3 + (1 if index < N_LESIONS % 3 else 0)
        selected.extend(sorted(group, key=lambda row: stable_rank(row["sample_id"]))[:take])
    selected.extend(sorted(controls, key=lambda row: stable_rank(row["sample_id"]))[:N_CONTROLS])
    return selected


def transform_image(image: Image.Image, transform: str) -> Image.Image:
    if transform == "flip_lr":
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if transform == "brightness_075":
        return ImageEnhance.Brightness(image).enhance(BRIGHTNESS)
    raise ValueError(transform)


def transformed_box(box: list[int], width: int, transform: str) -> list[int]:
    if transform == "flip_lr":
        x0, y0, x1, y1 = box
        return [width - x1, y0, width - x0, y1]
    return list(box)


def prepare(dataset: str) -> None:
    rows = choose_rows(read_manifest(manifest_path(dataset)))
    text_source = list(read_jsonl(ROOT / f"prompts/{dataset}_text_v2.jsonl"))
    text_by_key = {(row["sample_id"], row["condition"]): row for row in text_source if row["kind"] == "text"}
    box_by_sample = {row["sample_id"]: row for row in text_source if row["kind"] == "box" and row["condition"] == "box_correct"}
    out_rows, text_prompts, box_prompts, audit = [], [], [], []
    image_dir = ROOT / f"data/processed/p2_10/{dataset}/images"
    mask_dir = ROOT / f"data/processed/p2_10/{dataset}/masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    for source in rows:
        with Image.open(ROOT / source["image_path"]) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
            for transform in TRANSFORMS:
                sample_id = f"{source['sample_id']}__{transform}"
                image_path = image_dir / f"{sample_id}.png"
                transform_image(rgb, transform).save(image_path)
                if transform == "flip_lr":
                    mask_path = mask_dir / f"{sample_id}.png"
                    save_mask(np.fliplr(load_mask(source["mask_path"])), mask_path)
                    stored_mask = mask_path.relative_to(ROOT).as_posix()
                else:
                    stored_mask = source["mask_path"]
                row = dict(source)
                row.update({"sample_id": sample_id, "image_path": image_path.relative_to(ROOT).as_posix(),
                            "mask_path": stored_mask, "source_sample_id": source["sample_id"],
                            "augmentation": transform})
                out_rows.append(row)
                conditions = ("correct", "wrong") if source["has_lesion"] else ("correct",)
                for condition in conditions:
                    prompt = dict(text_by_key[(source["sample_id"], condition)])
                    prompt.update({"sample_id": sample_id, "prompt_id": f"{sample_id}__{condition}", "suite": "p2_10_v1"})
                    text_prompts.append(prompt)
                if source["has_lesion"]:
                    prompt = dict(box_by_sample[source["sample_id"]])
                    prompt.update({"sample_id": sample_id, "prompt_id": f"{sample_id}__box_correct",
                                   "box": transformed_box(prompt["box"], width, transform), "suite": "p2_10_v1"})
                    box_prompts.append(prompt)
                audit.append({"dataset": dataset, "source_sample_id": source["sample_id"], "has_lesion": source["has_lesion"],
                              "lesion_area_frac": source["lesion_area_frac"], "augmentation": transform, "sample_id": sample_id})
    write_manifest(out_rows, ROOT / f"data/manifests/p2_10_{dataset}.csv")
    write_jsonl(text_prompts, ROOT / f"prompts/p2_10_{dataset}_text.jsonl")
    write_jsonl(box_prompts, ROOT / f"prompts/p2_10_{dataset}_box.jsonl")
    import pandas as pd
    pd.DataFrame(audit).to_csv(ROOT / f"results/p2_10_{dataset}_selection.csv", index=False)
    print(f"{dataset}: {len(rows)} source images × {len(TRANSFORMS)} transforms -> {len(out_rows)} augmented images; "
          f"{len(text_prompts)} text prompts; {len(box_prompts)} box prompts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    args = ap.parse_args()
    prepare(args.dataset)


if __name__ == "__main__":
    main()
