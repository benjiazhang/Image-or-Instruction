"""Download the official Kvasir-SEG archive into the layout used by this project.

The official release is public and restricted to research/education use.  The
download is deliberately separate from manifest construction: the downloaded
JPEGs remain raw data, while ``prepare_manifest.py`` derives binary PNG masks
for evaluation.

Usage:
    python data/fetch_kvasir_seg.py
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
TARGET = ROOT / "data/raw/Kvasir-SEG"
ARCHIVE = TARGET / "archive/kvasir-seg.zip"


def image_count(folder: Path) -> int:
    return len(list(folder.glob("*.jpg"))) + len(list(folder.glob("*.jpeg")))


def main() -> None:
    images, masks = TARGET / "images", TARGET / "masks"
    if image_count(images) == image_count(masks) == 1000:
        print(f"Kvasir-SEG already available: {images} and {masks} (1,000 pairs)")
        return

    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.is_file() or ARCHIVE.stat().st_size == 0:
        print(f"Downloading official Kvasir-SEG archive from {URL}")
        # Python.org's framework build on some macOS installations does not
        # inherit the system certificate roots.  curl does, and keeps normal
        # certificate verification enabled.  --continue-at makes an interrupted
        # 44 MB download safe to resume.
        subprocess.run(
            ["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-", "--output", str(ARCHIVE), URL],
            check=True,
        )

    with tempfile.TemporaryDirectory(prefix="kvasir-seg-") as tmp_name:
        tmp = Path(tmp_name)
        with zipfile.ZipFile(ARCHIVE) as archive:
            archive.extractall(tmp)
        candidates = [(p / "images", p / "masks") for p in tmp.rglob("Kvasir-SEG") if p.is_dir()]
        candidates += [(p, p.parent / "masks") for p in tmp.rglob("images") if p.is_dir()]
        source_images, source_masks = next(
            ((i, m) for i, m in candidates if image_count(i) == image_count(m) == 1000),
            (None, None),
        )
        if source_images is None:
            raise RuntimeError("official archive did not contain 1,000 matching images/ and masks/ JPEGs")
        for source, destination in ((source_images, images), (source_masks, masks)):
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(source, destination)

    if image_count(images) != 1000 or image_count(masks) != 1000:
        raise RuntimeError("Kvasir-SEG extraction verification failed")
    print(f"Kvasir-SEG ready: 1,000 image/mask pairs -> {TARGET}")


if __name__ == "__main__":
    main()
