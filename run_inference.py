"""Run one model over a manifest + prompt file and save masks and a predictions JSONL.

    python run_inference.py --model unibiomed --manifest data/manifests/busi.csv \
        --prompts prompts/busi.jsonl --out results/busi --limit 20

Resumable: (sample, prompt) pairs already in <out>/<model>/predictions.jsonl are skipped.
Masks are stored only when non-empty, at <out>/<model>/masks/<prompt_id>.png.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from common.io import load_rgb, portable, read_jsonl, read_manifest, resolve, save_mask, write_jsonl
from models.base import get_runner

TEXT_CONDITIONS = ["correct", "para1", "para2", "wrong", "open"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["dummy", "stamp", "unibiomed", "medplib", "medsam3"],
                    help="dummy/stamp are CPU stand-ins for testing the pipeline")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default=",".join(TEXT_CONDITIONS),
                    help="comma list; add box_correct,box_decoy for box-capable models")
    ap.add_argument("--limit", type=int, default=None, help="first N images only (smoke test)")
    # model-specific paths (see envs/*.sh for where these come from)
    ap.add_argument("--model-path")
    ap.add_argument("--vision-tower", default="openai/clip-vit-large-patch14-336")
    ap.add_argument("--sam-med2d-ckpt")
    ap.add_argument("--checkpoint")
    ap.add_argument("--repo-root")
    args = ap.parse_args()

    kwargs = {k: v for k, v in {
        "model_path": args.model_path, "vision_tower": args.vision_tower,
        "sam_med2d_ckpt": args.sam_med2d_ckpt, "checkpoint": args.checkpoint, "repo_root": args.repo_root,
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
    by_sample = defaultdict(list)
    for p in read_jsonl(args.prompts):
        if p["condition"] in conditions and p["prompt_id"] not in done:
            if p["kind"] == "box" and not runner.supports_box:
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
