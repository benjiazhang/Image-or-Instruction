#!/usr/bin/env bash
# Prepare the local data/CVC bundle without changing the partner's frozen
# 582-frame evaluation cohort or prompt geometry.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
[[ -x "$python_bin" ]] || { echo "Missing $python_bin." >&2; exit 1; }

cd "$root_dir"
"$python_bin" data/prepare_manifest.py cvc --root data/CVC --out data/manifests/cvc.csv
"$python_bin" scripts/relink_cvc_single_manifest.py \
  --full data/manifests/cvc.csv \
  --frozen data/manifests/cvc_single_lesion.csv \
  --out data/manifests/cvc_single_lesion.csv
"$python_bin" eval/validate_experiment.py \
  --manifest data/manifests/cvc_single_lesion.csv \
  --prompts prompts/cvc_text_v2.jsonl \
  --require-balanced-decoys --require-expanded --require-partials \
  --out results/cvc_medsam/preflight.json >/dev/null
echo "CVC ready: 582 frozen shared-panel frames; prompts/cvc_text_v2.jsonl"
