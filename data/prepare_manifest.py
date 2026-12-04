"""Build a manifest CSV for one dataset from its downloaded folder.

    python data/prepare_manifest.py busi   --root data/raw/Dataset_BUSI_with_GT --out data/manifests/busi.csv
    python data/prepare_manifest.py busi_reconstructed --root data/BUSI-reconstructed --out data/manifests/busi.csv
    python data/prepare_manifest.py kvasir --root data/raw/Kvasir-SEG           --out data/manifests/kvasir.csv
    python data/prepare_manifest.py cvc    --root data/raw/CVC-ClinicDB         --out data/manifests/cvc.csv
    python data/prepare_manifest.py dmid   --root data/raw/DMID                 --out data/manifests/dmid.csv

BUSI images can have several masks ("x_mask.png", "x_mask_1.png"); they are merged.
All masks are re-saved as binary PNGs under data/processed/<dataset>/masks so that
every downstream step reads one format.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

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


def busi_reconstructed(root: Path):
    """Read the validated 780-case BUSI reconstruction created by convert_busi_parquet.py."""
    metadata = root / "metadata.csv"
    image_dir, mask_dir = root / "images", root / "labels"
    if not metadata.is_file() or not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            "expected metadata.csv plus images/ and labels/ under reconstructed BUSI root: "
            f"{root}"
        )
    with metadata.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))

    parsed = []
    pattern = re.compile(r"(benign|malignant|normal)_\((\d+)\)\.png$")
    for source in source_rows:
        filename, subtype = source.get("filename"), source.get("class_label")
        match = pattern.fullmatch(filename or "")
        if match is None or subtype != match.group(1):
            raise ValueError(f"unexpected BUSI metadata row: {source}")
        image, mask = image_dir / filename, mask_dir / filename
        if not image.is_file() or not mask.is_file():
            raise FileNotFoundError(f"missing reconstructed BUSI pair: image={image}, mask={mask}")
        parsed.append((subtype, int(match.group(2)), image, mask))

    order = {"benign": 0, "malignant": 1, "normal": 2}
    for subtype, number, image, mask_path in sorted(parsed, key=lambda item: (order[item[0]], item[1])):
        image_shape = load_rgb(image).shape[:2]
        mask = load_mask(mask_path, image_shape)
        yield _row("busi", f"busi_{subtype}_{number:03d}", image, mask, subtype)


def kvasir(root: Path):
    for img in sorted((root / "images").glob("*.jpg")):
        # Official Kvasir-SEG masks are JPEGs.  JPEG ringing creates tiny
        # nonzero values (1--7) around otherwise black pixels, so the generic
        # ``> 0`` loader would inflate the lesion.  The released masks encode
        # foreground near 255 and background near 0; threshold at 127.
        with Image.open(root / "masks" / img.name) as source:
            mask = np.asarray(source.convert("L"), dtype=np.uint8) > 127
        yield _row("kvasir", f"kvasir_{img.stem}", img, mask, "polyp")


def cvc(root: Path):
    # Kaggle bundle layout: PNG/Original/<n>.png and PNG/Ground Truth/<n>.png. The bundle also has a
    # TIF/ copy with the same folder names, so look under PNG/ (or root itself) only.
    base = root / "PNG" if (root / "PNG").is_dir() else root
    img_dir, gt_dir = base / "Original", base / "Ground Truth"
    for img in sorted(img_dir.glob("*.png"), key=lambda p: int(p.stem)):
        # 138 of the 612 masks have soft edges (values like 8-12). The generic ``> 0`` loader would
        # count them as polyp and inflate some masks by up to 44%; threshold at 127 as for Kvasir-SEG.
        with Image.open(gt_dir / img.name) as source:
            mask = np.asarray(source.convert("L"), dtype=np.uint8) > 127
        # TODO: map frame numbers to the 31 source videos for cluster-level splits.
        yield _row("cvc", f"cvc_{int(img.stem):03d}", img, mask, "polyp")


DMID_LONG_SIDE = 1024  # every model resizes to ~1024 px; the raw mammograms are up to 6000 x 4750


def _dmid_metadata(path: Path) -> dict[str, list[dict]]:
    """Abnormality rows of DMID's Metadata.xlsx, by image number (read without openpyxl)."""
    import xml.etree.ElementTree as ET
    import zipfile

    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as book:
        strings = [''.join(t.itertext()) for t in ET.fromstring(book.read("xl/sharedStrings.xml")).findall("m:si", ns)]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows: dict[str, list[dict]] = {}
    for row in sheet.iter(f"{{{ns['m']}}}row"):
        cells = {}
        for cell in row.findall("m:c", ns):
            value = cell.find("m:v", ns)
            value = None if value is None else value.text
            if cell.get("t") == "s" and value is not None:
                value = strings[int(value)]
            cells[ord(re.match(r"[A-Z]", cell.get("r")).group()) - ord("A")] = (value or "").strip()
        match = re.fullmatch(r"IMG(\d+)", cells.get(0, ""), re.I)
        if match:  # columns: image, view, background tissue, abnormality type, class (B/M/N), x, y, radius
            rows.setdefault(f"{int(match.group(1)):03d}", []).append(
                {"type": cells.get(3, "").replace(" ", "").upper(), "class": cells.get(4, "").upper()})
    return rows


def dmid(root: Path):
    """DMID (Digital Mammography Dataset for Breast Cancer Diagnosis Research, figshare 24522883).

    Lesion: the image has a ROI mask; subtype malignant if any abnormality is class M, else benign.
    Normal: the radiology report gives BI-RADS 1, the metadata lists only NORM, and there is no mask.
    Every other image (abnormal but unmasked, or BI-RADS 1 with calcifications listed) is skipped.
    Images and masks are downscaled to DMID_LONG_SIDE and saved under data/processed/dmid.
    """
    meta = _dmid_metadata(root / "archive" / "metadata.xlsx")
    for img in sorted((root / "TIFF Images").glob("IMG*.tif")):
        match = re.fullmatch(r"IMG(\d+)", img.stem)
        if match is None:  # e.g. the stray "IMG279 - Copy.tif"
            continue
        num = f"{int(match.group(1)):03d}"
        report = (root / "Reports" / f"Img{num}.txt").read_text(errors="ignore")
        birads = re.search(r"BIRADS\s*:\s*([^\n]*)", report, re.I)
        birads = birads.group(1).strip() if birads else ""
        mask_file = root / "ROI Masks" / f"IMG{num}.tif"
        rows = meta.get(num, [])
        if mask_file.is_file():
            classes = {r["class"] for r in rows}
            subtype = "malignant" if "M" in classes else "benign"
        elif birads == "1" and rows and all(r["type"] == "NORM" for r in rows):
            subtype = "normal"
        else:
            print(f"skip (abnormal, no mask): IMG{num} BI-RADS {birads or '?'}", file=sys.stderr)
            continue
        with Image.open(img) as source:
            gray = source.convert("L")
        scale = DMID_LONG_SIDE / max(gray.size)
        size = (round(gray.width * scale), round(gray.height * scale))
        if subtype == "normal":
            mask = np.zeros(size[::-1], dtype=bool)
        else:
            with Image.open(mask_file) as source:
                full = source.convert("L")
            if full.size != gray.size:
                raise ValueError(f"IMG{num}: mask {full.size} != image {gray.size}")
            # Area-average then threshold, so a small lesion keeps its true extent.
            soft = (np.asarray(full, dtype=np.float32) > 127).astype(np.float32)
            soft = Image.fromarray(soft).resize(size, Image.BOX)
            mask = np.asarray(soft) >= 0.5
        out_img = Path(PROCESSED) / "dmid" / "images" / f"dmid_{num}.png"
        out_img.parent.mkdir(parents=True, exist_ok=True)
        gray.resize(size, Image.LANCZOS).save(out_img)
        # No patient IDs in the release; the four views of one patient cannot be grouped.
        yield _row("dmid", f"dmid_{num}", out_img, mask, subtype)


BUILDERS = {"busi": busi, "busi_reconstructed": busi_reconstructed, "kvasir": kvasir, "cvc": cvc, "dmid": dmid}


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
