"""Generate every prompt for a manifest, deterministically, from ground-truth masks.

    python prompts/make_prompts.py --manifest data/manifests/busi.csv --out prompts/busi.jsonl

Text conditions (all images):
    correct      the true target in the model's own phrasing ("native" template)
    para1/para2  the true target in two paraphrased phrasings (out-of-distribution prompts)
    wrong        an implausible target from a small closed list
    open         an open question that names no target ("any abnormality?")
On a lesion-free image every text condition is a wrong instruction.

Box conditions (only used by box-capable models, e.g. Medical SAM3 box mode):
    box_correct  tight box around the lesion (lesion images only)
    box_expanded_10  tight box expanded by 10 percent on each side (lesion images only)
    box_partial_{left,right,top,bottom}  directional boxes containing about half
                 of the lesion pixels (lesion images only)
    box_decoy_{01..04}  four same-size boxes with zero lesion overlap (lesion images)
    box_normal_{01..04} four fixed-size boxes on lesion-free images
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import load_mask, read_manifest, write_jsonl  # noqa: E402

TARGETS = {"busi": "breast tumor", "kvasir": "polyp", "cvc": "polyp", "dmid": "breast tumor", "lidc": "lung nodule"}
WRONG_POOL = ["breast tumor", "polyp", "lung nodule", "kidney stone", "brain tumor"]
DECOY_FRAC_LESION_FREE = 0.2  # decoy side length on lesion-free images, as a fraction of image size
N_DECOY_BOXES = 4
PARTIAL_LESION_COVERAGE = (0.45, 0.55)
EXPANSION_PER_SIDE = 0.10
# Mammograms are about half black background: decoy and control boxes there would test air, not healthy
# tissue. For these datasets a decoy/control box must lie at least this fraction on tissue (pixel > 20).
TISSUE_MIN_FRAC = {"dmid": 0.9}
TISSUE_THRESHOLD = 20
TISSUE_TRIES = 3000  # far more candidates, since many fall on background


def _rng(sample_id: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.md5(sample_id.encode()).hexdigest()[:8], 16))


def bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def expanded_box(mask: np.ndarray, fraction: float = EXPANSION_PER_SIDE) -> list[int] | None:
    """Expand the tight box by ``fraction`` of its width/height on every side.

    The expanded box is clipped to the image boundary. The target mask remains at
    native image resolution; only the prompt geometry changes.
    """
    b = bbox(mask)
    if b is None:
        return None
    h, w = mask.shape
    dx = max(1, int(np.ceil((b[2] - b[0]) * fraction)))
    dy = max(1, int(np.ceil((b[3] - b[1]) * fraction)))
    return [max(0, b[0] - dx), max(0, b[1] - dy), min(w, b[2] + dx), min(h, b[3] + dy)]


def decoy_boxes(mask: np.ndarray, rng: np.random.Generator, count: int = N_DECOY_BOXES,
                tries: int = 150, tissue: np.ndarray | None = None, min_tissue: float = 0.0) -> list[list[int]]:
    """Up to ``count`` distinct, spatially spread boxes with zero lesion overlap.

    On lesion images, each decoy matches the tight lesion box's dimensions. On
    lesion-free images, each has 20% of the image width and height. Candidates are
    sampled deterministically, then selected greedily to maximise their separation.
    Some very large lesions do not permit four same-size healthy-tissue boxes; those
    images are transparently excluded from the decoy denominator.
    With ``tissue`` (a boolean foreground mask), a candidate must also lie at least ``min_tissue`` on it.
    """
    h, w = mask.shape
    b = bbox(mask)
    bw, bh = (b[2] - b[0], b[3] - b[1]) if b else (int(w * DECOY_FRAC_LESION_FREE), int(h * DECOY_FRAC_LESION_FREE))
    if bw >= w or bh >= h:
        return []
    candidates, seen = [], set()
    for _ in range(tries):
        x0, y0 = int(rng.integers(0, w - bw + 1)), int(rng.integers(0, h - bh + 1))
        candidate = (x0, y0, x0 + bw, y0 + bh)
        if candidate not in seen and not mask[y0:y0 + bh, x0:x0 + bw].any() and (
                tissue is None or tissue[y0:y0 + bh, x0:x0 + bw].mean() >= min_tissue):
            seen.add(candidate)
            candidates.append(candidate)
    if not candidates:
        return []
    centres = np.array([((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in candidates])
    selected = [0]
    while len(selected) < min(count, len(candidates)):
        remaining = [idx for idx in range(len(candidates)) if idx not in selected]
        distance = np.linalg.norm(centres[remaining, None] - centres[selected], axis=2).min(axis=1)
        selected.append(remaining[int(np.argmax(distance))])
    return [list(candidates[idx]) for idx in selected]


def _best_partial(candidates: list[list[int]], mask: np.ndarray) -> list[int] | None:
    """Select the valid directional crop nearest to 50% lesion-pixel coverage."""
    scored = []
    for candidate in candidates:
        x0, y0, x1, y1 = candidate
        coverage = float(mask[y0:y1, x0:x1].sum() / mask.sum())
        if PARTIAL_LESION_COVERAGE[0] <= coverage <= PARTIAL_LESION_COVERAGE[1]:
            scored.append((abs(coverage - 0.5), candidate))
    return min(scored, default=(None, None), key=lambda item: item[0])[1]


def directional_partial_boxes(mask: np.ndarray) -> dict[str, list[int]]:
    """Balanced left/right/top/bottom partial boxes derived from lesion pixels.

    Each candidate is a crop of the *tight lesion box*, so an image-edge lesion
    remains valid: e.g. its left crop simply begins at x=0.  The split coordinate
    is selected using actual mask-pixel coverage, rather than half the rectangle's
    width or height.  Directions without a valid 45--55% split are omitted and
    later reported by validation.
    """
    b = bbox(mask)
    if b is None:
        return {}
    x0, y0, x1, y1 = b
    vertical = range(x0 + 1, x1)
    horizontal = range(y0 + 1, y1)
    candidates = {
        "left": [[x0, y0, split, y1] for split in vertical],
        "right": [[split, y0, x1, y1] for split in vertical],
        "top": [[x0, y0, x1, split] for split in horizontal],
        "bottom": [[x0, split, x1, y1] for split in horizontal],
    }
    return {direction: chosen for direction, options in candidates.items()
            if (chosen := _best_partial(options, mask)) is not None}


def box_stats(mask: np.ndarray, box: list[int]) -> dict:
    """How much of the lesion's box and of the lesion itself a prompt box covers."""
    b = bbox(mask)
    inter = max(0, min(box[2], b[2]) - max(box[0], b[0])) * max(0, min(box[3], b[3]) - max(box[1], b[1]))
    in_box = mask[box[1]:box[3], box[0]:box[2]].sum()
    return {"box_overlap": round(inter / ((b[2] - b[0]) * (b[3] - b[1])), 3),
            "lesion_in_box": round(float(in_box / mask.sum()), 3)}


def prompts_for(row: dict) -> list[dict]:
    rng = _rng(row["sample_id"])
    target = TARGETS[row["dataset"]]
    wrong = str(rng.choice([t for t in WRONG_POOL if t != target]))
    base = {"sample_id": row["sample_id"]}
    out = [
        {**base, "condition": "correct", "kind": "text", "target": target, "template": "native"},
        {**base, "condition": "para1", "kind": "text", "target": target, "template": "para1"},
        {**base, "condition": "para2", "kind": "text", "target": target, "template": "para2"},
        {**base, "condition": "wrong", "kind": "text", "target": wrong, "template": "native"},
        {**base, "condition": "open", "kind": "text", "target": None, "template": "open"},
    ]
    mask = load_mask(row["mask_path"], (row["height"], row["width"]))
    if row["has_lesion"]:
        out.append({**base, "condition": "box_correct", "kind": "box", "target": target, "box": bbox(mask)})
        out.append({**base, "condition": "box_expanded_10", "kind": "box", "target": target,
                    "box": expanded_box(mask), "expansion_per_side": EXPANSION_PER_SIDE})
        for direction, pb in directional_partial_boxes(mask).items():
            out.append({**base, "condition": f"box_partial_{direction}", "kind": "box", "target": target,
                        "box": pb, "partial_direction": direction, "target_lesion_coverage": 0.5,
                        **box_stats(mask, pb)})
    if row["dataset"] in TISSUE_MIN_FRAC:
        from common.io import load_rgb
        tissue = load_rgb(row["image_path"]).max(axis=2) > TISSUE_THRESHOLD
        decoys = decoy_boxes(mask, rng, tries=TISSUE_TRIES, tissue=tissue,
                             min_tissue=TISSUE_MIN_FRAC[row["dataset"]])
    else:
        decoys = decoy_boxes(mask, rng)
    # The positive-image experiment has a balanced four-location design.  A case
    # with fewer valid same-size healthy boxes is excluded, rather than receiving
    # an easier, unbalanced subset of prompts.
    if row["has_lesion"] and len(decoys) != N_DECOY_BOXES:
        decoys = []
    decoy_prefix = "box_decoy" if row["has_lesion"] else "box_normal"
    for index, d in enumerate(decoys, start=1):
        out.append({**base, "condition": f"{decoy_prefix}_{index:02d}", "kind": "box", "target": target,
                    "box": d, "decoy_index": index, **(box_stats(mask, d) if row["has_lesion"] else {})})
    for p in out:
        p["prompt_id"] = f"{row['sample_id']}__{p['condition']}"
        p.setdefault("box", None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [p for r in read_manifest(args.manifest) for p in prompts_for(r)]
    write_jsonl(rows, args.out)
    print(f"{len(rows)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
