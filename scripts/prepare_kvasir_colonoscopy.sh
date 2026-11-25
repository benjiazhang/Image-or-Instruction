#!/usr/bin/env bash
# Download the official Kvasir-SEG positives, add the fixed cecum controls, and
# freeze the box/text prompt protocol.  This performs no model inference.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
[[ -x "$python_bin" ]] || { echo "Missing $python_bin. Activate/create .venv first." >&2; exit 1; }

cd "$root_dir"
"$python_bin" data/fetch_kvasir_seg.py
"$python_bin" data/prepare_manifest.py kvasir \
  --root data/raw/Kvasir-SEG \
  --out data/manifests/kvasir_seg_positives.csv
"$python_bin" data/build_kvasir_colonoscopy_manifest.py \
  --positives data/manifests/kvasir_seg_positives.csv \
  --controls data/manifests/hyperkvasir_cecum_review.csv \
  --out data/manifests/kvasir.csv
"$python_bin" prompts/make_prompts.py --manifest data/manifests/kvasir.csv --out prompts/kvasir.jsonl
"$python_bin" prompts/make_text_prompts.py \
  --manifest data/manifests/kvasir.csv \
  --box-prompts prompts/kvasir.jsonl \
  --out-manifest data/manifests/kvasir_single_lesion.csv \
  --out prompts/kvasir_text_v2.jsonl
"$python_bin" eval/validate_experiment.py \
  --manifest data/manifests/kvasir.csv --prompts prompts/kvasir.jsonl \
  --require-balanced-decoys --require-expanded --require-partials \
  --out results/kvasir/preflight.json

echo "Kvasir colonoscopy panel is ready: data/manifests/kvasir.csv and prompts/kvasir*.jsonl"
