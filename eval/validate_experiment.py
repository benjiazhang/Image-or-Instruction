"""Validate the common manifest + prompt contract before spending GPU time.

    python eval/validate_experiment.py --manifest data/manifests/busi.csv --prompts prompts/busi.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import load_mask, read_jsonl, read_manifest, resolve  # noqa: E402

TEXT = {"correct", "para1", "para2", "wrong", "open"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", type=Path, help="optional JSON validation report")
    ap.add_argument("--require-expanded", action="store_true",
                    help="require box_expanded_10 for every lesion case")
    ap.add_argument("--require-partials", action="store_true",
                    help="require the four directional partial boxes for every lesion case")
    ap.add_argument("--require-balanced-decoys", action="store_true",
                    help="reject lesion cases with 1--3 decoys; permits zero when four same-size healthy boxes do not fit")
    args = ap.parse_args()
    rows, prompts = read_manifest(args.manifest), list(read_jsonl(args.prompts))
    errors, warnings = [], []
    by_id = {r["sample_id"]: r for r in rows}
    if len(by_id) != len(rows):
        errors.append("manifest has duplicate sample_id values")
    for row in rows:
        image, mask = resolve(row["image_path"]), resolve(row["mask_path"])
        if not image.is_file() or not mask.is_file():
            errors.append(f"missing artefact for {row['sample_id']}: image={image.is_file()} mask={mask.is_file()}")
            continue
        actual = load_mask(mask, (row["height"], row["width"]))
        if bool(actual.any()) != bool(row["has_lesion"]):
            errors.append(f"has_lesion disagrees with mask: {row['sample_id']}")

    seen, by_sample = set(), defaultdict(list)
    for prompt in prompts:
        pid, sid = prompt.get("prompt_id"), prompt.get("sample_id")
        if pid in seen:
            errors.append(f"duplicate prompt_id: {pid}")
        seen.add(pid)
        if sid not in by_id:
            errors.append(f"unknown sample_id in prompt: {sid}")
            continue
        by_sample[sid].append(prompt)
        row = by_id[sid]
        if prompt["kind"] == "text" and prompt.get("suite") and prompt["condition"] != "open" and not prompt.get("phrase"):
            errors.append(f"text-suite prompt without a phrase: {pid}")
        if prompt["kind"] in ("box", "joint"):
            box = prompt.get("box")
            if not isinstance(box, list) or len(box) != 4:
                errors.append(f"invalid box for {pid}")
                continue
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= row["width"] and 0 <= y0 < y1 <= row["height"]):
                errors.append(f"out-of-bounds box for {pid}: {box}")
            elif prompt["condition"] == "box_decoy" or prompt["condition"].startswith(("box_decoy_", "joint_box_decoy_")):
                gt = load_mask(row["mask_path"], (row["height"], row["width"]))
                if gt[y0:y1, x0:x1].any():
                    errors.append(f"decoy box overlaps lesion: {pid}")

    for sid, row in by_id.items():
        conditions = {p["condition"] for p in by_sample[sid]}
        missing = TEXT - conditions
        if missing:
            errors.append(f"missing text conditions for {sid}: {sorted(missing)}")
        if row["has_lesion"] and "box_correct" not in conditions:
            errors.append(f"missing box_correct for lesion case: {sid}")
        if args.require_expanded and row["has_lesion"] and "box_expanded_10" not in conditions:
            errors.append(f"missing box_expanded_10 for lesion case: {sid}")
        if args.require_partials and row["has_lesion"]:
            required = {f"box_partial_{direction}" for direction in ("left", "right", "top", "bottom")}
            missing_partials = required - conditions
            if missing_partials:
                errors.append(f"missing directional partial boxes for {sid}: {sorted(missing_partials)}")
            else:
                for prompt in by_sample[sid]:
                    if prompt["condition"] in required:
                        coverage = prompt.get("lesion_in_box")
                        if coverage is None or not 0.45 <= coverage <= 0.55:
                            errors.append(f"partial box coverage outside 45--55% for {prompt['prompt_id']}: {coverage}")
        if args.require_balanced_decoys and row["has_lesion"]:
            decoys = {condition for condition in conditions if condition.startswith("box_decoy_")}
            if decoys and decoys != {f"box_decoy_{index:02d}" for index in range(1, 5)}:
                errors.append(f"unbalanced decoy set for {sid}: {sorted(decoys)}")
        if row["has_lesion"] and not any(condition == "box_decoy" or condition.startswith("box_decoy_")
                                       for condition in conditions):
            warnings.append(f"no geometrically valid decoy box: {sid}")

    report = {
        "manifest_samples": len(rows), "prompts": len(prompts),
        "condition_counts": dict(sorted(Counter(p["condition"] for p in prompts).items())),
        "decoy_eligible_lesion_cases": sum(
            all(f"box_decoy_{index:02d}" in {p["condition"] for p in by_sample[row["sample_id"]]}
                for index in range(1, 5))
            for row in rows if row["has_lesion"]
        ),
        "errors": errors, "warnings": warnings,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        raise SystemExit(f"validation failed with {len(errors)} error(s)")


if __name__ == "__main__":
    main()
