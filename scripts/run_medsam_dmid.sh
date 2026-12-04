#!/usr/bin/env bash
# Reproduce one local MedSAM DMID box-prompt stage on the frozen shared panel.
#
#   bash scripts/run_medsam_dmid.sh tight
#   bash scripts/run_medsam_dmid.sh expanded
#   bash scripts/run_medsam_dmid.sh partial
#   bash scripts/run_medsam_dmid.sh decoy
#
# DMID has 197 single-lesion mammograms and 198 radiologist-normal controls.
# The decoy stage includes four healthy-tissue decoys and four normal controls.
set -euo pipefail

stage="${1:?usage: run_medsam_dmid.sh tight|expanded|partial|decoy}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$root_dir/.venv/bin/python"
checkpoint="$root_dir/checkpoints/medsam/medsam_vit_b.pth"
manifest="$root_dir/data/manifests/dmid_single_lesion.csv"
prompts="$root_dir/prompts/dmid_text_v2.jsonl"
tight_dir="$root_dir/results/dmid"
tight_table="$tight_dir/analysis/medsam/per_prediction.csv"

[[ -x "$python_bin" && -s "$checkpoint" && -f "$manifest" && -f "$prompts" ]] || {
  echo "Missing DMID inputs or MedSAM checkpoint." >&2
  exit 1
}

case "$stage" in
  tight)
    result_dir="$tight_dir"
    conditions="box_correct"
    ;;
  expanded)
    result_dir="$root_dir/results/dmid_expanded_10"
    conditions="box_expanded_10"
    ;;
  partial)
    result_dir="$root_dir/results/dmid_partial"
    conditions="box_partial_left,box_partial_right,box_partial_top,box_partial_bottom"
    ;;
  decoy)
    result_dir="$root_dir/results/dmid_decoy"
    conditions="box_decoy_01,box_decoy_02,box_decoy_03,box_decoy_04,box_normal_01,box_normal_02,box_normal_03,box_normal_04"
    ;;
  *) echo "unknown stage: $stage" >&2; exit 1 ;;
esac

if [[ "$stage" != "tight" && ! -f "$tight_table" ]]; then
  echo "Run tight first: bash scripts/run_medsam_dmid.sh tight" >&2
  exit 1
fi

export MPLCONFIGDIR="$result_dir/.matplotlib"
cd "$root_dir"
"$python_bin" run_inference.py --model medsam --checkpoint "$checkpoint" \
  --manifest "$manifest" --prompts "$prompts" --out "$result_dir" --conditions "$conditions"

analyze=("$python_bin" eval/analyze.py --manifest "$manifest" --prompts "$prompts" \
  --results "$result_dir" --models medsam)
if [[ "$stage" == "partial" || "$stage" == "decoy" ]]; then
  analyze+=(--clean-baseline "$tight_table")
fi
"${analyze[@]}"
"$python_bin" eval/plots.py --manifest "$manifest" --prompts "$prompts" \
  --results "$result_dir" --models medsam --overlays 16

case "$stage" in
  expanded)
    "$python_bin" eval/compare_box_conditions.py --tight "$tight_table" \
      --comparison "$result_dir/analysis/medsam/per_prediction.csv" \
      --comparison-label "Expanded box +10%" --out "$result_dir/analysis/medsam"
    ;;
  partial)
    "$python_bin" eval/compare_partial_boxes.py --tight "$tight_table" \
      --partial "$result_dir/analysis/medsam/per_prediction.csv" --out "$result_dir/analysis/medsam"
    ;;
esac

echo "DMID MedSAM $stage experiment complete: $result_dir"
