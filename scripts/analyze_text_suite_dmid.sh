#!/usr/bin/env bash
# Analyze all available DMID text-panel predictions locally on CPU.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-$root_dir/.venv/bin/python}"
manifest="$root_dir/data/manifests/dmid_single_lesion.csv"
prompts="$root_dir/prompts/dmid_text_v2.jsonl"
result_dir="$root_dir/results/dmid_text"
export MPLCONFIGDIR="$result_dir/.matplotlib"

models=$(for p in "$result_dir"/*/predictions.jsonl; do
  [[ -s "$p" ]] && printf '%s,' "$(basename "$(dirname "$p")")"
done)
models="${models%,}"
[[ -n "$models" ]] || { echo "No predictions under $result_dir." >&2; exit 1; }

cd "$root_dir"
echo "Models: $models"
"$python_bin" eval/analyze.py --manifest "$manifest" --prompts "$prompts" --results "$result_dir" --models "$models"
"$python_bin" eval/plots.py --manifest "$manifest" --results "$result_dir" --models "$models" --overlays 16
echo "Summary: $result_dir/analysis/<model>/summary.csv"
