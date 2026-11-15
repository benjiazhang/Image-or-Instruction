#!/usr/bin/env python3
"""Derive the frozen BUSI text-suite manifest from its prompt IDs.

The generated manifest is intentionally not versioned: the frozen prompt file
is the source of truth for the text-v2 sample set.  This keeps local analysis
and remote inference on exactly the same 763 images without re-running lesion
counting on raw dataset folders.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, read_manifest, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/busi_single_lesion.csv")
    parser.add_argument("--source-manifest", type=Path, default=ROOT / "data/manifests/busi.csv")
    parser.add_argument("--prompts", type=Path, default=ROOT / "prompts/busi_text_v2.jsonl")
    args = parser.parse_args()

    prompt_rows = read_jsonl(args.prompts)
    frozen_ids = {
        row["sample_id"]
        for row in prompt_rows
        if row.get("kind") == "text" and row.get("suite") == "text_v2"
    }
    full_rows = read_manifest(args.source_manifest)
    selected = [row for row in full_rows if row["sample_id"] in frozen_ids]
    missing = frozen_ids - {row["sample_id"] for row in selected}
    if missing:
        raise RuntimeError(f"{len(missing)} text-suite IDs are absent from {args.source_manifest}")
    write_manifest(selected, args.manifest)
    print(f"Wrote {len(selected)} frozen text-suite samples to {args.manifest}")


if __name__ == "__main__":
    main()
