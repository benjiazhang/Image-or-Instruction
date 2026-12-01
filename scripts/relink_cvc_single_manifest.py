"""Retain the frozen 582-frame CVC panel while updating paths to local data/CVC.

The partner's text and Medical SAM3 results use exactly these 582 single-polyp
frame IDs.  The original manifest may reference the alternate Kaggle layout
under ``data/raw/CVC-ClinicDB``; this script copies only those frozen IDs from
the current full CVC manifest, retaining the local image/mask paths.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import read_manifest, write_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", type=Path, required=True, help="current 612-frame CVC manifest")
    ap.add_argument("--frozen", type=Path, required=True, help="existing 582-frame ID selection")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    frozen = read_manifest(args.frozen)
    full = {row["sample_id"]: row for row in read_manifest(args.full)}
    ids = [row["sample_id"] for row in frozen]
    if len(ids) != 582 or len(set(ids)) != len(ids):
        raise ValueError(f"expected 582 unique frozen CVC IDs, found {len(ids)}")
    missing = [sample_id for sample_id in ids if sample_id not in full]
    if missing:
        raise ValueError(f"frozen CVC IDs missing from full manifest: {missing[:5]}")
    write_manifest([full[sample_id] for sample_id in ids], args.out)
    print(f"relinked {len(ids)} frozen CVC rows -> {args.out}")


if __name__ == "__main__":
    main()
