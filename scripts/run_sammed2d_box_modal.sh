#!/usr/bin/env bash
# Run one SAM-Med2D native box-prompt stage on Modal's L40S.
# Usage: bash scripts/run_sammed2d_box_modal.sh {busi|kvasir|cvc} {tight|expanded|partial|decoy} [limit]
set -euo pipefail

dataset="${1:-}"
stage="${2:-}"
limit="${3:-0}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }

[[ -n "$dataset" && -n "$stage" ]] || {
  echo "usage: run_sammed2d_box_modal.sh {busi|kvasir|cvc} {tight|expanded|partial|decoy} [limit]" >&2
  exit 1
}

case "$dataset" in busi|kvasir|cvc) ;; *) echo "unknown dataset: $dataset" >&2; exit 1 ;; esac
case "$stage" in
  tight) conditions="box_correct" ;;
  expanded) conditions="box_expanded_10" ;;
  partial) conditions="box_partial_left,box_partial_right,box_partial_top,box_partial_bottom" ;;
  decoy)
    conditions="box_decoy_01,box_decoy_02,box_decoy_03,box_decoy_04"
    # BUSI and Kvasir each provide lesion-free box controls in the same frozen
    # prompt protocol. CVC has no corresponding normal-image panel.
    if [[ "$dataset" == "busi" || "$dataset" == "kvasir" ]]; then
      conditions+=",box_normal_01,box_normal_02,box_normal_03,box_normal_04"
    fi
    ;;
  *) echo "unknown stage: $stage" >&2; exit 1 ;;
esac
[[ "$limit" =~ ^[0-9]+$ ]] || { echo "limit must be a non-negative integer" >&2; exit 1; }
# BUSI has frozen, stage-specific v1 prompt files.  They contain the exact
# four-direction partial and four-placement decoy protocol used for MedSAM.
if [[ "$dataset" == "busi" ]]; then
  case "$stage" in
    tight) prompt_file="busi.jsonl" ;;
    expanded) prompt_file="busi_expanded_v1.jsonl" ;;
    partial) prompt_file="busi_partial_v1.jsonl" ;;
    decoy) prompt_file="busi_decoy_v1.jsonl" ;;
  esac
elif [[ "$dataset" == "kvasir" ]]; then
  # Kvasir already has one frozen complete prompt protocol. Passing it through
  # the stage-aware path keeps expanded/partial/decoy results separate.
  prompt_file="kvasir.jsonl"
fi

# CVC uses the frozen 582-frame single-polyp panel and partner-shared geometry.
if [[ "$dataset" == "cvc" ]]; then
  if [[ "$limit" != "0" ]]; then
    exec env MODAL_SKIP_BIOMEDPARSE=1 modal run modal_app.py --model sammed2d --dataset cvc --suite text_v2 --conditions "$conditions" --limit "$limit"
  fi
  exec env MODAL_SKIP_BIOMEDPARSE=1 modal run modal_app.py --model sammed2d --dataset cvc --suite text_v2 --conditions "$conditions"
fi
if [[ "$limit" != "0" ]]; then
  if [[ "$dataset" == "busi" || "$dataset" == "kvasir" ]]; then
    exec env MODAL_SKIP_BIOMEDPARSE=1 modal run modal_app.py --model sammed2d --dataset "$dataset" --conditions "$conditions" --limit "$limit" --prompt-file "$prompt_file"
  fi
  exec env MODAL_SKIP_BIOMEDPARSE=1 modal run modal_app.py --model sammed2d --dataset "$dataset" --conditions "$conditions" --limit "$limit"
fi
if [[ "$dataset" == "busi" || "$dataset" == "kvasir" ]]; then
  exec env MODAL_SKIP_BIOMEDPARSE=1 modal run modal_app.py --model sammed2d --dataset "$dataset" --conditions "$conditions" --prompt-file "$prompt_file"
fi
exec env MODAL_SKIP_BIOMEDPARSE=1 modal run modal_app.py --model sammed2d --dataset "$dataset" --conditions "$conditions"
