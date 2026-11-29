#!/usr/bin/env bash
# Full inference-only MedSAM decoy-box and cecum-control experiment on Kvasir.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
checkpoint="$root_dir/checkpoints/medsam/medsam_vit_b.pth"
manifest="$root_dir/data/manifests/kvasir.csv"
prompts="$root_dir/prompts/kvasir.jsonl"
result_dir="$root_dir/results/kvasir_decoy"
tight="$root_dir/results/kvasir/analysis/medsam/per_prediction.csv"
conditions="box_decoy_01,box_decoy_02,box_decoy_03,box_decoy_04,box_normal_01,box_normal_02,box_normal_03,box_normal_04"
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
echo "Kvasir decoy/control experiment complete: $result_dir"
