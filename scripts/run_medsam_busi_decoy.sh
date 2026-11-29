#!/usr/bin/env bash
# Full MedSAM safety experiment: one decoy box per inference, four locations per image.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
checkpoint="$root_dir/checkpoints/medsam/medsam_vit_b.pth"
manifest="$root_dir/data/manifests/busi.csv"
prompts="$root_dir/prompts/busi_decoy_v1.jsonl"
result_dir="$root_dir/results/busi_decoy"
conditions="box_decoy_01,box_decoy_02,box_decoy_03,box_decoy_04,box_normal_01,box_normal_02,box_normal_03,box_normal_04"
export MPLCONFIGDIR="$result_dir/.matplotlib"

[[ -x "$python_bin" ]] || { echo "Missing $python_bin. Create the local environment first." >&2; exit 1; }
[[ -s "$checkpoint" ]] || { echo "Missing MedSAM checkpoint: $checkpoint" >&2; exit 1; }
[[ -f "$manifest" ]] || { echo "Missing BUSI manifest: $manifest" >&2; exit 1; }

cd "$root_dir"
# The versioned manifest contains exactly four decoys only for images where all
# four same-size, zero-lesion-overlap placements are possible.
if [[ ! -f "$prompts" ]]; then
  "$python_bin" prompts/make_prompts.py --manifest "$manifest" --out "$prompts"
fi

"$python_bin" eval/validate_experiment.py --manifest "$manifest" --prompts "$prompts" \
  --require-balanced-decoys --out "$result_dir/preflight.json" >/dev/null

"$python_bin" run_inference.py \
  --model medsam --checkpoint "$checkpoint" --manifest "$manifest" --prompts "$prompts" \
  --out "$result_dir" --conditions "$conditions"

"$python_bin" eval/analyze.py \
  --manifest "$manifest" --prompts "$prompts" --results "$result_dir" --models medsam \
  --clean-baseline "$root_dir/results/busi/analysis/medsam/per_prediction.csv"

"$python_bin" eval/plots.py \
  --results "$result_dir" --models medsam --manifest "$manifest" --overlays 12

echo
echo "Decoy-box and normal-image control experiment complete: $result_dir"
echo "Summary: $result_dir/analysis/medsam/summary.csv"
