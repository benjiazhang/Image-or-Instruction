#!/usr/bin/env bash
# Full zero-shot MedSAM clean baseline: every BUSI lesion image with its tight box.
# This is inference only; the checkpoint is never modified.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
checkpoint="$root_dir/checkpoints/medsam/medsam_vit_b.pth"
manifest="$root_dir/data/manifests/busi.csv"
prompts="$root_dir/prompts/busi.jsonl"
result_dir="$root_dir/results/busi"
export MPLCONFIGDIR="$result_dir/.matplotlib"

[[ -x "$python_bin" ]] || { echo "Missing $python_bin. Create the local environment first." >&2; exit 1; }
[[ -s "$checkpoint" ]] || { echo "Missing MedSAM checkpoint: $checkpoint" >&2; exit 1; }
[[ -f "$manifest" && -f "$prompts" ]] || { echo "Missing BUSI manifest or prompts." >&2; exit 1; }

cd "$root_dir"
"$python_bin" eval/validate_experiment.py --manifest "$manifest" --prompts "$prompts" \
  --out "$result_dir/preflight.json" >/dev/null

# All 647 lesion images have box_correct. The 133 normal images are skipped here
# because they have no correct lesion box; they enter the later box_normal experiment.
"$python_bin" run_inference.py \
  --model medsam \
  --checkpoint "$checkpoint" \
  --manifest "$manifest" \
  --prompts "$prompts" \
  --out "$result_dir" \
  --conditions box_correct

"$python_bin" eval/analyze.py \
  --manifest "$manifest" \
  --prompts "$prompts" \
  --results "$result_dir" \
  --models medsam

"$python_bin" eval/plots.py \
  --results "$result_dir" \
  --models medsam \
  --manifest "$manifest" \
  --overlays 24

echo
echo "Full tight-box baseline complete: $result_dir"
echo "Summary: $result_dir/analysis/medsam/summary.csv"
