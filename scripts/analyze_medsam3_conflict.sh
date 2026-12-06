#!/usr/bin/env bash
# Analyze one downloaded P2.09 result folder.  This is CPU-only.
# Usage: bash scripts/analyze_medsam3_conflict.sh {busi|kvasir|cvc|dmid} [full|smoke]
set -euo pipefail

dataset="${1:-}"
stage="${2:-full}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
case "$dataset" in busi|kvasir|cvc|dmid) ;; *)
  echo "usage: $0 {busi|kvasir|cvc|dmid} [full|smoke]" >&2; exit 1 ;;
esac
case "$stage" in full|smoke) ;; *) echo "stage must be full or smoke" >&2; exit 1 ;; esac

prefix=""
[[ "$stage" == "smoke" ]] && prefix="smoke/"
result_dir="results/${prefix}${dataset}_conflict"
[[ -f "$result_dir/medsam3/predictions.jsonl" ]] || { echo "Missing $result_dir/medsam3/predictions.jsonl" >&2; exit 1; }

prompt_file="prompts/${dataset}_conflict_v1.jsonl"
[[ -f "$prompt_file" ]] || .venv/bin/python prompts/make_conflict_prompts.py \
  --source "prompts/${dataset}_text_v2.jsonl" --out "$prompt_file"
manifest="data/manifests/${dataset}_single_lesion.csv"
[[ -f "$manifest" ]] || { echo "Missing frozen manifest: $manifest" >&2; exit 1; }

clean="results/${dataset}_text_box/analysis/medsam3/per_prediction.csv"
[[ -f "$clean" ]] || clean="results/results/${dataset}_text_box/analysis/medsam3/per_prediction.csv"
[[ -f "$clean" ]] || { echo "Missing Medical SAM3 correct joint baseline for $dataset" >&2; exit 1; }

.venv/bin/python eval/analyze.py --manifest "$manifest" --prompts "$prompt_file" \
  --results "$result_dir" --models medsam3 --clean-baseline "$clean"
echo "P2.09 $dataset $stage analysis complete: $result_dir/analysis/medsam3"
