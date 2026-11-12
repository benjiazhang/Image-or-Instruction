"""Draw the box prompts on a few images, to check them by eye.

    python prompts/preview_boxes.py --manifest data/manifests/busi.csv --prompts prompts/busi.jsonl \
        --out results/busi/box_examples.png busi_benign_001 busi_malignant_010 busi_normal_001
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import load_mask, load_rgb, read_jsonl, read_manifest  # noqa: E402

BOX_COLORS = {
    "box_correct": "lime", "box_expanded_10": "cyan", "box_decoy": "red",
    "box_partial_left": "orange", "box_partial_right": "gold",
    "box_partial_top": "magenta", "box_partial_bottom": "dodgerblue",
}


def box_label(condition: str) -> str:
    labels = {
        "box_correct": "Tight correct box",
        "box_expanded_10": "Correct box +10%",
        "box_decoy": "Decoy box",
        "box_partial_left": "Partial lesion box — left half",
        "box_partial_right": "Partial lesion box — right half",
        "box_partial_top": "Partial lesion box — upper half",
        "box_partial_bottom": "Partial lesion box — lower half",
    }
    return labels.get(condition, condition.replace("_", " "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--conditions", help="comma-separated box conditions to draw (default: all)")
    ap.add_argument("sample_ids", nargs="+")
    args = ap.parse_args()
    rows = {r["sample_id"]: r for r in read_manifest(args.manifest)}
    selected = set(args.conditions.split(",")) if args.conditions else None
    prompts = [p for p in read_jsonl(args.prompts)
               if p["kind"] == "box" and (selected is None or p["condition"] in selected)]

    fig, axes = plt.subplots(1, len(args.sample_ids), figsize=(5 * len(args.sample_ids), 5.4), squeeze=False)
    for ax, sid in zip(axes[0], args.sample_ids):
        row = rows[sid]
        image = load_rgb(row["image_path"])
        gt = load_mask(row["mask_path"], image.shape[:2])
        shown = image.astype(float) / 255
        shown[gt] = 0.6 * shown[gt] + 0.4 * np.array([0.2, 0.5, 1.0])  # lesion tinted blue
        ax.imshow(shown)
        for p in prompts:
            if p["sample_id"] != sid:
                continue
            x0, y0, x1, y1 = p["box"]
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=2,
                                           edgecolor=BOX_COLORS.get(p["condition"], "white")))
        ax.set_title(f"{sid}\nlesion {row['lesion_area_frac']:.1%} of image", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    visible = sorted({p["condition"] for p in prompts if p["condition"] in BOX_COLORS})
    handles = [patches.Patch(edgecolor=BOX_COLORS[c], fill=False, lw=2, label=box_label(c)) for c in visible]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False,
               columnspacing=1.8, handletextpad=0.6)
    # Reserve space for both two-line image titles and the descriptive legend.
    fig.tight_layout(rect=(0, 0.20, 1, 0.93))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
