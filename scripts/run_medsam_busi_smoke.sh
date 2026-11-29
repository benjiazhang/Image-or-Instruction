#!/usr/bin/env bash
# Run the reproducible local MedSAM tight-box smoke test for Task 1.
# It performs inference only; the checkpoint is never modified.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
checkpoint="$root_dir/checkpoints/medsam/medsam_vit_b.pth"
manifest="$root_dir/data/manifests/busi.csv"
prompts="$root_dir/prompts/busi.jsonl"
result_dir="$root_dir/results/smoke/medsam_busi_tight"
export MPLCONFIGDIR="$result_dir/.matplotlib"

[[ -x "$python_bin" ]] || { echo "Missing $python_bin. Create the local environment first." >&2; exit 1; }
[[ -s "$checkpoint" ]] || { echo "Missing MedSAM checkpoint: $checkpoint" >&2; exit 1; }
[[ -f "$manifest" && -f "$prompts" ]] || { echo "Missing BUSI manifest or prompts." >&2; exit 1; }

cd "$root_dir"

# Confirm that source images, masks, and tight boxes are valid before inference.
"$python_bin" eval/validate_experiment.py --manifest "$manifest" --prompts "$prompts" \
  --out "$result_dir/preflight.json" >/dev/null

# --limit selects a stratified 20-image subset. The run is resumable: successful
# prompt IDs in predictions.jsonl are skipped if this command is rerun.
"$python_bin" run_inference.py \
  --model medsam \
  --checkpoint "$checkpoint" \
  --manifest "$manifest" \
  --prompts "$prompts" \
  --out "$result_dir" \
  --conditions box_correct \
  --limit 20

"$python_bin" eval/analyze.py \
  --manifest "$manifest" \
  --prompts "$prompts" \
  --results "$result_dir" \
  --models medsam

"$python_bin" eval/plots.py \
  --results "$result_dir" \
  --models medsam \
  --manifest "$manifest" \
  --overlays 20

echo
echo "Smoke-test outputs: $result_dir"
echo "Report table:        $result_dir/analysis/medsam/summary.csv"
echo "Per-case table:      $result_dir/analysis/medsam/per_prediction.csv"
echo "Overlays:            $result_dir/figures/medsam/overlays/"
