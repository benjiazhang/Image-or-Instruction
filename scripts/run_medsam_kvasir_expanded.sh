#!/usr/bin/env bash
# Full inference-only +10%-margin MedSAM experiment on Kvasir-SEG positives.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
checkpoint="$root_dir/checkpoints/medsam/medsam_vit_b.pth"
manifest="$root_dir/data/manifests/kvasir.csv"
prompts="$root_dir/prompts/kvasir.jsonl"
result_dir="$root_dir/results/kvasir_expanded_10"
tight="$root_dir/results/kvasir/analysis/medsam/per_prediction.csv"
export MPLCONFIGDIR="$result_dir/.matplotlib"
[[ -x "$python_bin" && -s "$checkpoint" && -f "$manifest" && -f "$prompts" && -f "$tight" ]] || {
  echo "Run preparation and the tight Kvasir baseline first." >&2; exit 1;
}
cd "$root_dir"
"$python_bin" run_inference.py --model medsam --checkpoint "$checkpoint" \
  --manifest "$manifest" --prompts "$prompts" --out "$result_dir" --conditions box_expanded_10
"$python_bin" eval/analyze.py --manifest "$manifest" --prompts "$prompts" --results "$result_dir" --models medsam
"$python_bin" eval/plots.py --manifest "$manifest" --results "$result_dir" --models medsam --overlays 24
"$python_bin" eval/compare_box_conditions.py --tight "$tight" \
  --comparison "$result_dir/analysis/medsam/per_prediction.csv" --comparison-label "Expanded box +10%" \
  --out "$result_dir/analysis/medsam"
echo "Kvasir expanded-box experiment complete: $result_dir"
