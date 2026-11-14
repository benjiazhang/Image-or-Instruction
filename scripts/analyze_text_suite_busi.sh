#!/usr/bin/env bash
# Analyze whichever text-panel models have predictions under results/busi_text
# (or results/smoke/busi_text with "smoke"). Runs locally on CPU.
#
#   bash scripts/analyze_text_suite_busi.sh            # full run
#   bash scripts/analyze_text_suite_busi.sh smoke      # 20-image smoke test
#
# With two or more models present this also writes text-panel agreement (consensus,
# AC-Err, unanimous hallucination) and failure dependence for the shared prompt IDs.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-$root_dir/.venv/bin/python}"
manifest="$root_dir/data/manifests/busi_single_lesion.csv"
prompts="$root_dir/prompts/busi_text_v2.jsonl"
if [[ "${1:-}" == "smoke" ]]; then result_dir="$root_dir/results/smoke/busi_text"; else result_dir="$root_dir/results/busi_text"; fi
export MPLCONFIGDIR="$result_dir/.matplotlib"

# Every model folder with predictions, so a newly added model is picked up automatically.
models=$(for p in "$result_dir"/*/predictions.jsonl; do
  [[ -s "$p" ]] && printf '%s,' "$(basename "$(dirname "$p")")"; done)
models="${models%,}"
[[ -n "$models" ]] || { echo "No predictions under $result_dir (run gcp/pull.sh first)." >&2; exit 1; }
echo "Models: $models"

cd "$root_dir"
"$python_bin" eval/analyze.py --manifest "$manifest" --prompts "$prompts" \
  --results "$result_dir" --models "$models"
"$python_bin" eval/plots.py --results "$result_dir" --models "$models" \
  --manifest "$manifest" --overlays 16

echo
echo "Summary: $result_dir/analysis/summary.csv"
