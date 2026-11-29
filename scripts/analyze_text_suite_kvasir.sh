#!/usr/bin/env bash
# Analyze available Kvasir text-panel model outputs locally on CPU.
#
#   bash scripts/analyze_text_suite_kvasir.sh          # full output
#   bash scripts/analyze_text_suite_kvasir.sh smoke    # 20-image smoke output
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-$root_dir/.venv/bin/python}"
manifest="$root_dir/data/manifests/kvasir_single_lesion.csv"
prompts="$root_dir/prompts/kvasir_text_v2.jsonl"
if [[ "${1:-}" == "smoke" ]]; then result_dir="$root_dir/results/smoke/kvasir_text"; else result_dir="$root_dir/results/kvasir_text"; fi
export MPLCONFIGDIR="$result_dir/.matplotlib"

models=$(for p in "$result_dir"/*/predictions.jsonl; do
  [[ -s "$p" ]] && printf '%s,' "$(basename "$(dirname "$p")")"
done)
models="${models%,}"
[[ -n "$models" ]] || { echo "No predictions under $result_dir." >&2; exit 1; }
echo "Models: $models"
cd "$root_dir"
"$python_bin" eval/analyze.py --manifest "$manifest" --prompts "$prompts" --results "$result_dir" --models "$models"
"$python_bin" eval/plots.py --manifest "$manifest" --results "$result_dir" --models "$models" --overlays 16
echo "Summary: $result_dir/analysis/<models>/summary.csv"
