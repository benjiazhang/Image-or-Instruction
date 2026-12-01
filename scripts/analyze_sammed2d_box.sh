#!/usr/bin/env bash
# Analyze one downloaded SAM-Med2D box stage on CPU.
# Usage: bash scripts/analyze_sammed2d_box.sh {busi|kvasir|cvc} {tight|expanded|partial|decoy}
set -euo pipefail

dataset="${1:-}"
stage="${2:-}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-$root_dir/.venv/bin/python}"
cd "$root_dir"
[[ -n "$dataset" && -n "$stage" ]] || {
  echo "usage: analyze_sammed2d_box.sh {busi|kvasir|cvc} {tight|expanded|partial|decoy}" >&2
  exit 1
}

case "$dataset" in
  busi)
    manifest="data/manifests/$dataset.csv"
    case "$stage" in
      tight) prompts="prompts/busi.jsonl" ;;
      expanded) prompts="prompts/busi_expanded_v1.jsonl" ;;
      partial) prompts="prompts/busi_partial_v1.jsonl" ;;
      decoy) prompts="prompts/busi_decoy_v1.jsonl" ;;
    esac
    ;;
  kvasir)
    manifest="data/manifests/$dataset.csv"
    prompts="prompts/$dataset.jsonl"
    ;;
  cvc)
    manifest="data/manifests/cvc_single_lesion.csv"
    prompts="prompts/cvc_text_v2.jsonl"
    ;;
  *) echo "unknown dataset: $dataset" >&2; exit 1 ;;
esac
case "$stage" in
  tight) folder="$dataset" ;;
  expanded) folder="${dataset}_expanded_10" ;;
  partial) folder="${dataset}_partial" ;;
  decoy) folder="${dataset}_decoy" ;;
  *) echo "unknown stage: $stage" >&2; exit 1 ;;
esac

result_dir="$root_dir/results/$folder"
tight_table="$root_dir/results/$dataset/analysis/sammed2d/per_prediction.csv"
[[ -f "$result_dir/sammed2d/predictions.jsonl" ]] || { echo "Missing $result_dir/sammed2d/predictions.jsonl" >&2; exit 1; }
if [[ "$stage" != "tight" && ! -f "$tight_table" ]]; then
  echo "Analyze tight first: bash scripts/analyze_sammed2d_box.sh $dataset tight" >&2
  exit 1
fi
export MPLCONFIGDIR="$result_dir/.matplotlib"

analyze=("$python_bin" eval/analyze.py --manifest "$manifest" --prompts "$prompts" --results "$result_dir" --models sammed2d)
if [[ "$stage" == "partial" || "$stage" == "decoy" ]]; then
  analyze+=(--clean-baseline "$tight_table")
fi
"${analyze[@]}"
"$python_bin" eval/plots.py --manifest "$manifest" --results "$result_dir" --models sammed2d --overlays 16

case "$stage" in
  expanded)
    "$python_bin" eval/compare_box_conditions.py --tight "$tight_table" \
      --comparison "$result_dir/analysis/sammed2d/per_prediction.csv" \
      --comparison-label "Expanded box +10%" --out "$result_dir/analysis"
    ;;
  partial)
    "$python_bin" eval/compare_partial_boxes.py --tight "$tight_table" \
      --partial "$result_dir/analysis/sammed2d/per_prediction.csv" --out "$result_dir/analysis"
    ;;
esac

echo "SAM-Med2D $dataset $stage analysis complete: $result_dir"
