#!/usr/bin/env python3
"""Fetch a fixed-seed HyperKvasir cecum candidate set for polyp-free review.

The script queries HyperKvasir's public OSF file tree and downloads only the
selected cecum images--not the 3.7 GB labeled-image archive.  Cecum is an
anatomical label, not a clinical guarantee of no visible polyp: every output
row is deliberately marked ``pending_manual_review``.  After visual screening,
use the recorded reserve order to replace any excluded frames deterministically.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
# The OSF API caps folders at 100 entries per page.  The cecum class has about
# 1,000 images, so remaining pages are fetched concurrently.
OSF_CECUM_BASE_URL = "https://api.osf.io/v2/nodes/mh9sj/files/osfstorage/5dfb5b530236b8000c746a8e/"
PAGE_SIZE = 100
SOURCE = "HyperKvasir labeled-images/lower-gi-tract/anatomical-landmarks/cecum"


def get_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "CS286-research-download/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:  # nosec B310 -- fixed public OSF endpoint
        return json.load(response)


def list_cecum_files() -> list[dict]:
    """Return every image record in the public cecum directory, across pages."""
    # OSF's documented pagination link uses ``page=<n>``; it does not honour
    # the common ``page[number]`` spelling.
    page_url = lambda number: f"{OSF_CECUM_BASE_URL}?page={number}&page%5Bsize%5D={PAGE_SIZE}"
    first = get_json(page_url(1))
    total = first["links"]["meta"]["total"]
    page_count = ceil(total / PAGE_SIZE)
    pages = [first]
    if page_count > 1:
        with ThreadPoolExecutor(max_workers=min(page_count - 1, 12)) as executor:
            pages.extend(executor.map(get_json, (page_url(n) for n in range(2, page_count + 1))))
    files = [item for page in pages for item in page["data"] if item["attributes"]["kind"] == "file"]
    if len({item["id"] for item in files}) != len(files):
        raise RuntimeError("OSF pagination returned duplicate file IDs; refusing to sample an invalid pool")
    return sorted(files, key=lambda item: item["attributes"]["name"])


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "CS286-research-download/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as stream:  # nosec B310
        while chunk := response.read(1024 * 1024):
            stream.write(chunk)
    temporary.replace(destination)


def contact_sheets(items: list[dict], image_dir: Path, output_dir: Path, columns: int = 5) -> None:
    """Create small review sheets; source files themselves remain unmodified."""
    output_dir.mkdir(parents=True, exist_ok=True)
    thumb_w, thumb_h, label_h = 220, 155, 26
    per_page = columns * 4
    for page_index, start in enumerate(range(0, len(items), per_page), start=1):
        page = items[start : start + per_page]
        rows = (len(page) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * thumb_w, rows * (thumb_h + label_h)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, item in enumerate(page):
            path = image_dir / item["attributes"]["name"]
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((thumb_w, thumb_h))
                x = (index % columns) * thumb_w + (thumb_w - image.width) // 2
                y = (index // columns) * (thumb_h + label_h) + (thumb_h - image.height) // 2
                sheet.paste(image, (x, y))
            label = f"{start + index + 1:03d}: {path.stem[:18]}"
            draw.text(((index % columns) * thumb_w + 4, (index // columns + 1) * thumb_h + (index // columns) * label_h + 3), label, fill="black")
        sheet.save(output_dir / f"cecum_review_{page_index:02d}.jpg", quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=133, help="number of pending-review controls")
    parser.add_argument("--reserve", type=int, default=40, help="extra deterministic replacements to retain")
    parser.add_argument("--seed", type=int, default=286, help="fixed sampling seed")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/raw/HyperKvasir/cecum_controls")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/hyperkvasir_cecum_review.csv")
    parser.add_argument("--sheets", type=Path, default=ROOT / "data/review/hyperkvasir_cecum")
    args = parser.parse_args()
    if args.count < 1 or args.reserve < 0:
        raise SystemExit("--count must be positive and --reserve cannot be negative")

    files = list_cecum_files()
    if len(files) < args.count + args.reserve:
        raise RuntimeError(f"only {len(files)} cecum images available; requested {args.count + args.reserve}")
    selected = random.Random(args.seed).sample(files, args.count + args.reserve)
    active, reserve = selected[: args.count], selected[args.count :]

    with ThreadPoolExecutor(max_workers=12) as executor:
        list(executor.map(
            lambda item: download(item["links"]["download"], args.out_dir / item["attributes"]["name"]),
            selected,
        ))

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "order", "role", "source_file_id", "source_filename", "source_url",
            "local_path", "review_status", "review_note", "seed",
        ])
        writer.writeheader()
        for order, item in enumerate(selected, start=1):
            name = item["attributes"]["name"]
            writer.writerow({
                "order": order,
                "role": "candidate" if order <= args.count else "reserve",
                "source_file_id": item["id"],
                "source_filename": name,
                "source_url": item["links"]["download"],
                "local_path": (args.out_dir / name).relative_to(ROOT).as_posix(),
                "review_status": "pending_manual_review",
                "review_note": "",
                "seed": args.seed,
            })
    contact_sheets(active, args.out_dir, args.sheets)
    print(f"HyperKvasir cecum pool: {len(files)} public images")
    print(f"Downloaded {len(selected)} frames: {len(active)} candidates + {len(reserve)} reserves")
    print(f"Review sheets: {args.sheets}")
    print(f"Manifest: {args.manifest}")


if __name__ == "__main__":
    main()
