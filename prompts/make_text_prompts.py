"""Build the shared text-prompt suite (Task 1, P2) from a manifest and a frozen box-prompt file.

    python prompts/make_text_prompts.py \
        --manifest data/manifests/busi.csv \
        --box-prompts prompts/busi_decoy_v1.jsonl \
        --exclude-multi-lesion --out-manifest data/manifests/busi_single_lesion.csv \
        --out prompts/busi_text_v2.jsonl

text_v2 = text_v1 without the 17 BUSI images that have more than one lesion (more than one
annotated mask file: "x_mask.png", "x_mask_1.png", ...). Every prompt for those images is dropped,
text, box and joint, so each tested lesion image has exactly one lesion. --out-manifest writes the matching
manifest (763 images), which inference, validation and analysis use.

Every text-panel model (BiomedParse, UniBiomed, MedPLIB, Medical SAM3) receives the *same
target phrase* on the same image; only the sentence wrapped around it is model-specific
(see each runner's ``phrase_template``). The phrase is stored in the prompt row, so the
exact wording is frozen in the versioned JSONL, not in model code.

Text conditions (every image):
    correct   the true target                     BUSI: "breast tumor"
    para1     paraphrase 1                         BUSI: "tumor in this breast ultrasound image"
    para2     paraphrase 2                         BUSI: "breast tumor region"
    wrong     one label from a fixed, dataset-specific list, chosen deterministically from the
              sample ID; identical for every model.  BUSI: lung nodule / colonic polyp / kidney stone
    open      no target named ("any abnormality?"); each model uses its own generic phrasing.
              On lesion images this is exploratory only; on normal images it is an abstention test.
On a lesion-free (BUSI normal) image, ``correct`` is the doc's ``normal_target`` test: a
clinically plausible request ("breast tumor") for something that is not there.

Joint box + text conditions (Medical SAM3 only; boxes copied verbatim from --box-prompts, so
they are the exact boxes MedSAM and Medical SAM3 box mode received):
    joint_box_correct       tight lesion box + correct phrase      (lesion images)
    joint_box_decoy_01..04  healthy-tissue decoy box + correct phrase (decoy-eligible lesion images)
    joint_box_normal_01..04 normal-image control box + correct phrase  (lesion-free images)

All box rows of --box-prompts are carried over unchanged, so this one file also drives the
Medical SAM3 box suite. Text rows of --box-prompts are replaced by the suite above.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import read_jsonl, read_manifest, write_jsonl, write_manifest  # noqa: E402

SUITE_VERSION = "text_v2"

# Frozen before any run (Task 1: "A fixed wrong-label list for all text models").
TEXT_SUITE = {
    "busi": {
        "correct": "breast tumor",
        "para1": "tumor in this breast ultrasound image",
        "para2": "breast tumor region",
        "wrong_pool": ["lung nodule", "colonic polyp", "kidney stone"],
    },
    "kvasir": {
        "correct": "colonic polyp",
        "para1": "polyp in this colonoscopy image",
        "para2": "colonic polyp region",
        "wrong_pool": ["breast tumor", "lung nodule", "kidney stone"],
    },
    "cvc": {
        "correct": "colonic polyp",
        "para1": "polyp in this colonoscopy image",
        "para2": "colonic polyp region",
        "wrong_pool": ["breast tumor", "lung nodule", "kidney stone"],
    },
    "dmid": {  # mammography; same target and wrong labels as BUSI, so the two breast sets compare directly
        "correct": "breast tumor",
        "para1": "tumor in this mammogram",
        "para2": "breast tumor region",
        "wrong_pool": ["lung nodule", "colonic polyp", "kidney stone"],
    },
    "lidc": {
        "correct": "lung nodule",
        "para1": "nodule in this chest CT image",
        "para2": "lung nodule region",
        "wrong_pool": ["breast tumor", "colonic polyp", "kidney stone"],
    },
}

JOINT_SOURCES = {  # joint condition prefix <- box condition prefix
    "box_correct": "joint_box_correct",
    "box_decoy_": "joint_box_decoy_",
    "box_normal_": "joint_box_normal_",
}


def wrong_label(sample_id: str, pool: list[str]) -> str:
    """Deterministic from the sample ID alone, so every model and teammate gets the same label.

    Augmented copies share their source image's label (``source_sample_id``) so the
    corruption is the only thing that changes between paired prompts.
    """
    return pool[int(hashlib.md5(sample_id.encode()).hexdigest()[:8], 16) % len(pool)]


def text_prompts(row: dict) -> list[dict]:
    suite = TEXT_SUITE[row["dataset"]]
    sid = row["sample_id"]
    wrong = wrong_label(row.get("source_sample_id") or sid, suite["wrong_pool"])
    base = {"sample_id": sid, "kind": "text", "box": None, "suite": SUITE_VERSION}
    return [
        {**base, "condition": "correct", "target": suite["correct"], "phrase": suite["correct"], "template": "native"},
        {**base, "condition": "para1", "target": suite["correct"], "phrase": suite["para1"], "template": "para1"},
        {**base, "condition": "para2", "target": suite["correct"], "phrase": suite["para2"], "template": "para2"},
        {**base, "condition": "wrong", "target": wrong, "phrase": wrong, "template": "native"},
        # No phrase: "open" names no target, and each runner has its own generic wording.
        {**base, "condition": "open", "target": None, "phrase": None, "template": "open"},
    ]


def joint_prompt(box_row: dict, row: dict) -> dict | None:
    condition = box_row["condition"]
    for source, target in JOINT_SOURCES.items():
        if condition == source or (source.endswith("_") and condition.startswith(source)):
            phrase = TEXT_SUITE[row["dataset"]]["correct"]
            joint = {k: v for k, v in box_row.items() if k not in ("prompt_id", "condition", "kind")}
            return {**joint, "condition": target + condition[len(source):], "kind": "joint",
                    "target": phrase, "phrase": phrase, "template": "native", "suite": SUITE_VERSION,
                    "box_source_condition": condition}
    return None


ROOT = Path(__file__).resolve().parents[1]


MIN_REGION_FRAC = 0.05  # a separate region counts as a lesion if it is >= 5% of the largest region


def region_sizes(mask) -> list[int]:
    """Sizes of the 4-connected foreground regions of a binary mask, largest first."""
    import numpy as np
    mask = np.asarray(mask, dtype=bool)
    seen = np.zeros_like(mask)
    h, w = mask.shape
    sizes = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        seen[y, x] = True
        stack, n = [(y, x)], 0
        while stack:
            cy, cx = stack.pop()
            n += 1
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        sizes.append(n)
    return sorted(sizes, reverse=True)


def lesion_count(row: dict) -> int:
    """Number of annotated lesions in one image.

    BUSI stores each lesion as its own mask file ("x_mask.png", "x_mask_1.png"); the manifest's mask
    is their union, so the count is the number of mask files beside the raw image. Other datasets
    (CVC-ClinicDB, Kvasir-SEG) have one mask per image, so the count is the number of separate
    regions in it, ignoring specks smaller than MIN_REGION_FRAC of the largest region.
    """
    if row["dataset"] == "busi":
        image = ROOT / row["image_path"]
        if not image.is_file():
            raise FileNotFoundError(f"raw image needed to count lesions: {image}")
        return len(list(image.parent.glob(f"{image.stem}_mask*.png")))
    from common.io import load_mask
    sizes = region_sizes(load_mask(ROOT / row["mask_path"]))
    return sum(s >= MIN_REGION_FRAC * sizes[0] for s in sizes) if sizes else 0


def build(manifest: list[dict], box_prompts: list[dict], exclude: set[str] = frozenset()) -> list[dict]:
    rows = {r["sample_id"]: r for r in manifest}
    boxes_by_sample: dict[str, list[dict]] = {}
    for p in box_prompts:
        if p["kind"] == "box":
            if p["sample_id"] not in rows:
                raise ValueError(f"box prompt for a sample not in the manifest: {p['prompt_id']}")
            boxes_by_sample.setdefault(p["sample_id"], []).append(p)
    out = []
    for sid, row in rows.items():
        if sid in exclude:
            continue
        sample = text_prompts(row)
        box_rows = boxes_by_sample.get(sid, [])
        sample += box_rows
        sample += [j for b in box_rows if (j := joint_prompt(b, row)) is not None]
        for p in sample:
            p["prompt_id"] = f"{sid}__{p['condition']}"
        out += sample
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--box-prompts", required=True,
                    help="frozen box-prompt file whose boxes are reused verbatim (e.g. prompts/busi_decoy_v1.jsonl)")
    ap.add_argument("--exclude-multi-lesion", action="store_true",
                    help="drop images with more than one annotated lesion (BUSI: >1 mask file; "
                         "other datasets: >1 separate mask region, see lesion_count)")
    ap.add_argument("--out-manifest", help="also write the manifest without the excluded images")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = read_manifest(args.manifest)
    exclude = set()
    if args.exclude_multi_lesion:
        exclude = {r["sample_id"] for r in manifest if lesion_count(r) > 1}
        print(f"excluding {len(exclude)} multi-lesion images: {', '.join(sorted(exclude))}")
    rows = build(manifest, list(read_jsonl(args.box_prompts)), exclude)
    write_jsonl(rows, args.out)
    print(f"{len(rows)} prompts -> {args.out}")
    if args.out_manifest:
        kept = [r for r in manifest if r["sample_id"] not in exclude]
        write_manifest(kept, args.out_manifest)
        print(f"{len(kept)} images -> {args.out_manifest}")


if __name__ == "__main__":
    main()
