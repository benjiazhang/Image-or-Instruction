#!/usr/bin/env bash
# Full MedSAM robustness experiment: correct box expanded by 10% per side.
# Outputs are separate from the immutable tight-box baseline.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
checkpoint="$root_dir/checkpoints/medsam/medsam_vit_b.pth"
manifest="$root_dir/data/manifests/busi.csv"
prompts="$root_dir/prompts/busi_expanded_v1.jsonl"
result_dir="$root_dir/results/busi_expanded_10"
export MPLCONFIGDIR="$result_dir/.matplotlib"

[[ -x "$python_bin" ]] || { echo "Missing $python_bin. Create the local environment first." >&2; exit 1; }
[[ -s "$checkpoint" ]] || { echo "Missing MedSAM checkpoint: $checkpoint" >&2; exit 1; }
[[ -f "$manifest" ]] || { echo "Missing BUSI manifest: $manifest" >&2; exit 1; }

cd "$root_dir"
# Versioned prompts are deliberately not regenerated if they already exist: the
# run metadata records their exact checksum and must remain reproducible.
if [[ ! -f "$prompts" ]]; then
  "$python_bin" prompts/make_prompts.py --manifest "$manifest" --out "$prompts"
fi

"$python_bin" eval/validate_experiment.py --manifest "$manifest" --prompts "$prompts" \
  --require-expanded --out "$result_dir/preflight.json" >/dev/null

"$python_bin" run_inference.py \
  --model medsam \
  --checkpoint "$checkpoint" \
  --manifest "$manifest" \
  --prompts "$prompts" \
  --out "$result_dir" \
  --conditions box_expanded_10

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

"$python_bin" eval/compare_box_conditions.py \
  --tight "$root_dir/results/busi/analysis/medsam/per_prediction.csv" \
  --comparison "$result_dir/analysis/medsam/per_prediction.csv" \
  --comparison-label "Expanded box +10%" \
  --out "$result_dir/analysis/medsam"

echo
echo "Expanded-box experiment complete: $result_dir"
echo "Summary: $result_dir/analysis/medsam/summary.csv"
