#!/usr/bin/env python3
"""Split a legacy combined SAM-Med2D result directory into one box-test stage.

Early Kvasir SAM-Med2D launches wrote every condition into results/kvasir/
instead of the stage-specific result directory.  This recovery tool copies
only the requested prediction rows and their masks; it never changes the
combined source directory.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def include(condition: str, stage: str) -> bool:
    if stage == "tight":
        return condition == "box_correct"
    if stage == "expanded":
        return condition.startswith("box_expanded")
    if stage == "partial":
        return condition.startswith("box_partial")
    if stage == "decoy":
        return condition.startswith(("box_decoy", "box_normal"))
    raise ValueError(stage)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["kvasir"])
    ap.add_argument("stage", choices=["tight", "expanded", "partial", "decoy"])
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    suffix = {"tight": "", "expanded": "_expanded_10", "partial": "_partial", "decoy": "_decoy"}[args.stage]
    source = root / "results" / args.dataset / "sammed2d"
    destination = root / "results" / f"{args.dataset}{suffix}" / "sammed2d"
    source_predictions = source / "predictions.jsonl"
    if not source_predictions.is_file():
        raise SystemExit(f"missing combined source predictions: {source_predictions}")
    if source == destination:
        print(f"Tight results already reside in {source}")
        return

    rows = [json.loads(line) for line in source_predictions.read_text().splitlines() if line.strip()]
    selected = [row for row in rows if include(row["condition"], args.stage)]
    if not selected:
        raise SystemExit(f"no {args.stage} rows found in {source_predictions}")

    destination_masks = destination / "masks"
    destination_masks.mkdir(parents=True, exist_ok=True)
    for row in selected:
        old_mask = row.get("mask_path")
        if not old_mask:
            continue
        source_mask = root / old_mask
        if not source_mask.is_file():
            raise SystemExit(f"missing mask referenced by prediction: {source_mask}")
        new_mask = destination_masks / source_mask.name
        shutil.copy2(source_mask, new_mask)
        row["mask_path"] = (Path("results") / f"{args.dataset}{suffix}" / "sammed2d" / "masks" / new_mask.name).as_posix()

    (destination / "predictions.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in selected))
    metadata = source / "run_metadata.json"
    if metadata.is_file():
        shutil.copy2(metadata, destination / "run_metadata.json")
    print(f"Recovered {len(selected)} {args.stage} predictions -> {destination}")


if __name__ == "__main__":
    main()
