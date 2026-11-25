"""Append fixed HyperKvasir cecum controls to the Kvasir-SEG positive manifest.

Kvasir-SEG supplies the 1,000 polyp-positive image/mask pairs.  The 133
fixed-seed HyperKvasir frames are *not* given a clinical normality label: their
source class is cecum and the public polyp class was excluded.  They therefore
support the narrow non-polyp-mask control, never Dice.

Usage:
    python data/build_kvasir_colonoscopy_manifest.py \
      --positives data/manifests/kvasir_seg_positives.csv \
      --controls data/manifests/hyperkvasir_cecum_review.csv \
      --out data/manifests/kvasir.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import load_rgb, read_manifest, save_mask, write_manifest  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positives", type=Path, required=True)
    ap.add_argument("--controls", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed/kvasir/masks")
    args = ap.parse_args()

    positives = read_manifest(args.positives)
    if len(positives) != 1000 or not all(row["dataset"] == "kvasir" and row["has_lesion"] for row in positives):
        raise ValueError("expected exactly 1,000 positive Kvasir-SEG rows")

    with args.controls.open(newline="", encoding="utf-8") as stream:
        controls = [row for row in csv.DictReader(stream) if row["role"] == "candidate"]
    if len(controls) != 133:
        raise ValueError(f"expected 133 fixed-seed cecum candidates, got {len(controls)}")

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    control_rows = []
    for item in controls:
        order = int(item["order"])
        image_path = ROOT / item["local_path"]
        if not image_path.is_file():
            raise FileNotFoundError(f"missing selected cecum image: {image_path}")
        h, w = load_rgb(image_path).shape[:2]
        sample_id = f"kvasir_cecum_control_{order:03d}"
        mask_path = args.processed_dir / f"{sample_id}.png"
        save_mask(np.zeros((h, w), dtype=bool), mask_path)
        control_rows.append({
            "sample_id": sample_id,
            "dataset": "kvasir",
            "image_path": item["local_path"],
            "mask_path": mask_path.relative_to(ROOT).as_posix(),
            "has_lesion": 0,
            "subtype": "cecum_nonpolyp_class",
            "lesion_area_frac": 0.0,
            "height": h,
            "width": w,
            "cluster": "",
        })

    write_manifest([*positives, *control_rows], args.out)
    print(f"Kvasir colonoscopy panel: {len(positives)} polyp-positive + {len(control_rows)} cecum controls -> {args.out}")


if __name__ == "__main__":
    main()
