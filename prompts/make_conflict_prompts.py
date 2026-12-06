#!/usr/bin/env python3
"""Create P2.09 Medical SAM3 box--text conflict prompts.

The source ``*_text_v2.jsonl`` is frozen.  This script copies its existing
tight and decoy joint boxes byte-for-byte, but replaces the correct text with
the exact per-image wrong label already used in the text suite.  Outputs have
new condition names and are written to a new file, so previous runs cannot be
overwritten or mixed with this experiment.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import read_jsonl, write_jsonl  # noqa: E402

VERSION = "conflict_v1"


def build(source: list[dict]) -> list[dict]:
    wrong = {
        row["sample_id"]: row
        for row in source
        if row.get("kind") == "text" and row.get("condition") == "wrong"
    }
    result = []
    for row in source:
        condition = row.get("condition", "")
        if condition == "joint_box_correct":
            new_condition = "joint_tight_wrong"
        elif condition.startswith("joint_box_decoy_"):
            new_condition = "joint_decoy_wrong_" + condition.rsplit("_", 1)[-1]
        else:
            continue
        wrong_row = wrong.get(row["sample_id"])
        if wrong_row is None:
            raise ValueError(f"No frozen wrong-label prompt for {row['sample_id']}")
        copied = dict(row)
        copied.update({
            "condition": new_condition,
            "prompt_id": f"{row['sample_id']}__{new_condition}",
            "target": wrong_row["target"],
            "phrase": wrong_row["phrase"],
            "template": "native",
            "suite": VERSION,
            "box_source_condition": row["box_source_condition"],
            "text_source_condition": "wrong",
        })
        result.append(copied)
    if not result:
        raise ValueError("No eligible joint tight/decoy prompts found in source")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    rows = build(list(read_jsonl(args.source)))
    write_jsonl(rows, args.out)
    counts = {}
    for row in rows:
        counts[row["condition"]] = counts.get(row["condition"], 0) + 1
    print(f"{len(rows)} P2.09 prompts -> {args.out}")
    print("; ".join(f"{condition}: {count}" for condition, count in sorted(counts.items())))


if __name__ == "__main__":
    main()
