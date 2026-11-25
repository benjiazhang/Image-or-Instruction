#!/usr/bin/env bash
# Full inference-only MedSAM tight-box baseline on Kvasir-SEG positives.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
checkpoint="$root_dir/checkpoints/medsam/medsam_vit_b.pth"
manifest="$root_dir/data/manifests/kvasir.csv"
prompts="$root_dir/prompts/kvasir.jsonl"
result_dir="$root_dir/results/kvasir"
export MPLCONFIGDIR="$result_dir/.matplotlib"

[[ -x "$python_bin" && -s "$checkpoint" && -f "$manifest" && -f "$prompts" ]] || {
  echo "Prepare data first: bash scripts/prepare_kvasir_colonoscopy.sh" >&2; exit 1;
}
cd "$root_dir"
"$python_bin" run_inference.py --model medsam --checkpoint "$checkpoint" \
  --manifest "$manifest" --prompts "$prompts" --out "$result_dir" --conditions box_correct
"$python_bin" eval/analyze.py --manifest "$manifest" --prompts "$prompts" --results "$result_dir" --models medsam
"$python_bin" eval/plots.py --manifest "$manifest" --results "$result_dir" --models medsam --overlays 24
echo "Kvasir MedSAM tight baseline complete: $result_dir"
