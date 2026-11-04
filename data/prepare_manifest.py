"""Build a manifest CSV for one dataset from its downloaded folder.

    python data/prepare_manifest.py busi   --root data/raw/Dataset_BUSI_with_GT --out data/manifests/busi.csv
    python data/prepare_manifest.py kvasir --root data/raw/Kvasir-SEG           --out data/manifests/kvasir.csv
    python data/prepare_manifest.py cvc    --root data/raw/CVC-ClinicDB         --out data/manifests/cvc.csv

BUSI images can have several masks ("x_mask.png", "x_mask_1.png"); they are merged.
All masks are re-saved as binary PNGs under data/processed/<dataset>/masks so that
every downstream step reads one format.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import load_mask, load_rgb, portable, save_mask, write_manifest  # noqa: E402

PROCESSED = Path(__file__).resolve().parent / "processed"  # overridden by --processed-dir


def _row(dataset, sample_id, image_path, mask, subtype, cluster=""):
    out_mask = Path(PROCESSED) / dataset / "masks" / f"{sample_id}.png"
    save_mask(mask, out_mask)
    h, w = mask.shape
    return {
        "sample_id": sample_id,
        "dataset": dataset,
        "image_path": portable(image_path),
        "mask_path": portable(out_mask),
        "has_lesion": int(mask.any()),
        "subtype": subtype,
        "lesion_area_frac": round(float(mask.mean()), 6),
        "height": h,
        "width": w,
        "cluster": cluster,
    }


def busi(root: Path):
    for cls in ("benign", "malignant", "normal"):
        imgs = [p for p in (root / cls).glob("*.png") if "_mask" not in p.stem]
        for img in sorted(imgs, key=lambda p: int(re.search(r"\((\d+)\)", p.stem).group(1))):
            masks = sorted(img.parent.glob(f"{img.stem}_mask*.png"))
            if not masks:
                print(f"skip (no mask): {img}", file=sys.stderr)
                continue
            mask = np.zeros(load_rgb(img).shape[:2], dtype=bool)
            for m in masks:
                mask |= load_mask(m)
            num = re.search(r"\((\d+)\)", img.stem).group(1)
            yield _row("busi", f"busi_{cls}_{int(num):03d}", img, mask, cls)


def kvasir(root: Path):
    for img in sorted((root / "images").glob("*.jpg")):
        mask = load_mask(root / "masks" / img.name)
        yield _row("kvasir", f"kvasir_{img.stem}", img, mask, "polyp")


def cvc(root: Path):
    # Kaggle bundle layout: PNG/Original/<n>.png and PNG/Ground Truth/<n>.png
    img_dir = next(p for p in root.rglob("Original") if p.is_dir())
    gt_dir = next(p for p in root.rglob("Ground Truth") if p.is_dir())
    for img in sorted(img_dir.glob("*.png"), key=lambda p: int(p.stem)):
        mask = load_mask(gt_dir / img.name)
        # TODO: map frame numbers to the 31 source videos for cluster-level splits.
        yield _row("cvc", f"cvc_{int(img.stem):03d}", img, mask, "polyp")


BUILDERS = {"busi": busi, "kvasir": kvasir, "cvc": cvc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=BUILDERS)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED, help="where binary masks are written")
    args = ap.parse_args()
    globals()["PROCESSED"] = args.processed_dir

    rows = list(BUILDERS[args.dataset](args.root))
    write_manifest(rows, args.out)
    n_pos = sum(r["has_lesion"] for r in rows)
    print(f"{args.dataset}: {len(rows)} images ({n_pos} with lesion, {len(rows) - n_pos} lesion-free) -> {args.out}")


if __name__ == "__main__":
    main()
