"""Run one model over a manifest + prompt file and save masks and a predictions JSONL.

    python run_inference.py --model unibiomed --manifest data/manifests/busi.csv \
        --prompts prompts/busi.jsonl --out results/busi --limit 20

Resumable: (sample, prompt) pairs already in <out>/<model>/predictions.jsonl are skipped.
Masks are stored only when non-empty, at <out>/<model>/masks/<prompt_id>.png.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path
from datetime import datetime, timezone

from common.io import load_rgb, portable, read_jsonl, read_manifest, resolve, save_mask, write_jsonl
from models.base import get_runner

TEXT_CONDITIONS = ["correct", "para1", "para2", "wrong", "open"]


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record_run_metadata(path: Path, args, runner, conditions: set[str], prompt_count: int, sample_count: int) -> None:
    """Keep an append-only record of the exact input artefacts and run settings."""
    invariant = {
        "schema_version": 1,
        "model": args.model,
        "manifest": str(Path(args.manifest)),
        "manifest_sha256": file_hash(args.manifest),
        "prompts": str(Path(args.prompts)),
        "prompts_sha256": file_hash(args.prompts),
        "supports_text": runner.supports_text,
        "supports_box": runner.supports_box,
        # How a multi-candidate model (Medical SAM3) turns candidates into one mask; None otherwise.
        "mask_selection": getattr(runner, "mask_selection", None),
    }
    metadata = json.loads(path.read_text()) if path.exists() else {**invariant, "invocations": []}
    # Metadata written before mask_selection was recorded used the runner's legacy rule.
    metadata.setdefault("mask_selection", getattr(runner, "legacy_mask_selection", None))
    if {key: metadata.get(key) for key in invariant} != invariant:
        raise RuntimeError(f"existing run metadata does not match current inputs: {path}")
    metadata["invocations"].append({
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "conditions": sorted(conditions),
        "limit": args.limit,
        "todo_prompts": prompt_count,
        "todo_samples": sample_count,
        "checkpoint": args.checkpoint,
        "model_path": args.model_path,
        "repo_root": args.repo_root,
        "mask_threshold": args.mask_threshold,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["dummy", "stamp", "unibiomed", "medplib", "medsam3", "medsam", "sammed2d", "biomedparse"],
                    help="dummy/stamp are CPU stand-ins for testing the pipeline")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default=",".join(TEXT_CONDITIONS),
                    help="comma list of conditions or families (box_decoy = box_decoy_01..04); "
                         "add box_* / joint_* for box- and joint-capable models")
    ap.add_argument("--limit", type=int, default=None, help="first N images only (smoke test)")
    # model-specific paths (see envs/*.sh for where these come from)
    ap.add_argument("--model-path")
    ap.add_argument("--vision-tower", default="openai/clip-vit-large-patch14-336")
    ap.add_argument("--sam-med2d-ckpt")
    ap.add_argument("--checkpoint")
    ap.add_argument("--repo-root")
    ap.add_argument("--mask-threshold", type=float, help="MedPLIB sigmoid threshold (default 0.1, as vqa_infer.py)")
    ap.add_argument("--mask-selection", choices=["top1", "union"],
                    help="Medical SAM3: keep the top-scoring candidate (default) or merge all above threshold")
    args = ap.parse_args()

    kwargs = {k: v for k, v in {
        "model_path": args.model_path, "vision_tower": args.vision_tower,
        "sam_med2d_ckpt": args.sam_med2d_ckpt, "checkpoint": args.checkpoint, "repo_root": args.repo_root,
        "mask_threshold": args.mask_threshold, "mask_selection": args.mask_selection,
    }.items() if v is not None}
    runner = get_runner(args.model, **kwargs)

    out_dir = Path(args.out) / args.model
    pred_file = out_dir / "predictions.jsonl"
    # Prompts that raised are retried: drop their rows so each prompt keeps one row.
    previous = list(read_jsonl(pred_file))
    if any(r["error"] for r in previous):
        write_jsonl([r for r in previous if not r["error"]], pred_file)
    done = {r["prompt_id"] for r in previous if not r["error"]}

    conditions = set(args.conditions.split(","))

    def wanted(condition: str) -> bool:
        # Exact name, or a family prefix: "box_decoy" selects box_decoy_01..04.
        return condition in conditions or any(condition.startswith(c + "_") for c in conditions)

    by_sample = defaultdict(list)
    for p in read_jsonl(args.prompts):
        if wanted(p["condition"]) and p["prompt_id"] not in done:
            if not runner.supports_prompt(p):
                continue
            by_sample[p["sample_id"]].append(p)

    rows = read_manifest(args.manifest)
    if args.limit:
        # Round-robin over subtypes so a smoke test sees every class, not just the first one.
        groups = defaultdict(list)
        for r in rows:
            groups[r["subtype"]].append(r)
        rows = [r for tier in zip_longest(*groups.values()) for r in tier if r][: args.limit]
    todo = [r for r in rows if by_sample.get(r["sample_id"])]
    print(f"{args.model}: {sum(len(by_sample[r['sample_id']]) for r in todo)} prompts on {len(todo)} images")
    record_run_metadata(out_dir / "run_metadata.json", args, runner, conditions,
                        sum(len(by_sample[r["sample_id"]]) for r in todo), len(todo))

    t0 = time.time()
    for i, row in enumerate(todo):
        image = load_rgb(row["image_path"])
        runner.set_image(image, str(resolve(row["image_path"])))
        records = []
        for p in by_sample[row["sample_id"]]:
            rec = {"model": args.model, "sample_id": row["sample_id"], "prompt_id": p["prompt_id"],
                   "condition": p["condition"], "mask_path": None, "mask_area_frac": 0.0,
                   "abstained": True, "text": None, "score": None, "instruction": None, "error": None}
            try:
                pred = runner.predict(p)
                rec.update(text=pred.text, score=pred.score, instruction=pred.instruction)
                if pred.mask is not None:
                    if pred.mask.shape != image.shape[:2]:
                        raise ValueError(f"mask shape {pred.mask.shape} != image {image.shape[:2]}")
                    mask_path = out_dir / "masks" / f"{p['prompt_id']}.png"
                    save_mask(pred.mask, mask_path)
                    rec.update(mask_path=portable(mask_path), mask_area_frac=round(float(pred.mask.mean()), 6),
                               abstained=False)
            except Exception as e:  # keep going; failures are visible in the JSONL
                rec["error"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            records.append(rec)
        write_jsonl(records, pred_file, append=True)
        if i == 0 and all(r["error"] for r in records):
            sys.exit(f"every prompt on the first image raised ({records[0]['error']}); stopping")
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f"  {i + 1}/{len(todo)} images, {(time.time() - t0) / (i + 1):.1f}s/image")


if __name__ == "__main__":
    main()
