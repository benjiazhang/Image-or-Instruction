#!/usr/bin/env bash
# Full MedSAM robustness experiment: four mask-balanced directional partial boxes.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
checkpoint="$root_dir/checkpoints/medsam/medsam_vit_b.pth"
manifest="$root_dir/data/manifests/busi.csv"
prompts="$root_dir/prompts/busi_partial_v1.jsonl"
result_dir="$root_dir/results/busi_partial"
conditions="box_partial_left,box_partial_right,box_partial_top,box_partial_bottom"
export MPLCONFIGDIR="$result_dir/.matplotlib"

[[ -x "$python_bin" ]] || { echo "Missing $python_bin. Create the local environment first." >&2; exit 1; }
[[ -s "$checkpoint" ]] || { echo "Missing MedSAM checkpoint: $checkpoint" >&2; exit 1; }
[[ -f "$manifest" ]] || { echo "Missing BUSI manifest: $manifest" >&2; exit 1; }

cd "$root_dir"
# Preserve this exact generated protocol once it exists.
if [[ ! -f "$prompts" ]]; then
  "$python_bin" prompts/make_prompts.py --manifest "$manifest" --out "$prompts"
fi

"$python_bin" eval/validate_experiment.py --manifest "$manifest" --prompts "$prompts" \
  --require-partials --out "$result_dir/preflight.json" >/dev/null

"$python_bin" run_inference.py \
  --model medsam --checkpoint "$checkpoint" --manifest "$manifest" --prompts "$prompts" \
  --out "$result_dir" --conditions "$conditions"

"$python_bin" eval/analyze.py \
  --manifest "$manifest" --prompts "$prompts" --results "$result_dir" --models medsam \
  --clean-baseline "$root_dir/results/busi/analysis/medsam/per_prediction.csv"

"$python_bin" eval/plots.py \
  --results "$result_dir" --models medsam --manifest "$manifest" --overlays 12

"$python_bin" eval/compare_partial_boxes.py \
  --tight "$root_dir/results/busi/analysis/medsam/per_prediction.csv" \
  --partial "$result_dir/analysis/medsam/per_prediction.csv" --out "$result_dir/analysis/medsam"

echo
echo "Directional partial-box experiment complete: $result_dir"
echo "Summary: $result_dir/analysis/medsam/paired_tight_vs_partial_summary.csv"
