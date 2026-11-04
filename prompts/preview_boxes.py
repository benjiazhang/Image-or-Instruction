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

BOX_COLORS = {"box_correct": "lime", "box_partial": "orange", "box_decoy": "red"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("sample_ids", nargs="+")
    args = ap.parse_args()
    rows = {r["sample_id"]: r for r in read_manifest(args.manifest)}
    prompts = [p for p in read_jsonl(args.prompts) if p["kind"] == "box"]

    fig, axes = plt.subplots(1, len(args.sample_ids), figsize=(4 * len(args.sample_ids), 4.4), squeeze=False)
    for ax, sid in zip(axes[0], args.sample_ids):
        row = rows[sid]
        image = load_rgb(row["image_path"])
        gt = load_mask(row["mask_path"], image.shape[:2])
        shown = image.astype(float) / 255
        shown[gt] = 0.6 * shown[gt] + 0.4 * np.array([0.2, 0.5, 1.0])  # lesion tinted blue
        ax.imshow(shown)
        notes = []
        for p in prompts:
            if p["sample_id"] != sid:
                continue
            x0, y0, x1, y1 = p["box"]
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=2,
                                           edgecolor=BOX_COLORS[p["condition"]]))
            if p["condition"] == "box_partial":
                notes.append(f"partial: {p['box_overlap']:.0%} of box, {p['lesion_in_box']:.0%} of lesion")
        ax.set_title(f"{sid}\nlesion {row['lesion_area_frac']:.1%} of image", fontsize=9)
        ax.set_xlabel("\n".join(notes), fontsize=8)
        ax.set_xticks([]), ax.set_yticks([])
    handles = [patches.Patch(edgecolor=c, fill=False, lw=2, label=k) for k, c in BOX_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
