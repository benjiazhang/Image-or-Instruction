#!/usr/bin/env bash
# Full inference-only MedSAM directional half-lesion-box experiment on Kvasir.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
checkpoint="$root_dir/checkpoints/medsam/medsam_vit_b.pth"
manifest="$root_dir/data/manifests/kvasir.csv"
prompts="$root_dir/prompts/kvasir.jsonl"
result_dir="$root_dir/results/kvasir_partial"
tight="$root_dir/results/kvasir/analysis/medsam/per_prediction.csv"
conditions="box_partial_left,box_partial_right,box_partial_top,box_partial_bottom"
export MPLCONFIGDIR="$result_dir/.matplotlib"
[[ -x "$python_bin" && -s "$checkpoint" && -f "$manifest" && -f "$prompts" && -f "$tight" ]] || {
  echo "Run preparation and the tight Kvasir baseline first." >&2; exit 1;
}
cd "$root_dir"
"$python_bin" run_inference.py --model medsam --checkpoint "$checkpoint" \
  --manifest "$manifest" --prompts "$prompts" --out "$result_dir" --conditions "$conditions"
"$python_bin" eval/analyze.py --manifest "$manifest" --prompts "$prompts" --results "$result_dir" --models medsam \
  --clean-baseline "$tight"
"$python_bin" eval/plots.py --manifest "$manifest" --results "$result_dir" --models medsam --overlays 16
"$python_bin" eval/compare_partial_boxes.py --tight "$tight" \
  --partial "$result_dir/analysis/medsam/per_prediction.csv" --out "$result_dir/analysis/medsam"
echo "Kvasir partial-box experiment complete: $result_dir"
