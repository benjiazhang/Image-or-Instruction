#!/usr/bin/env bash
# P2.09: run Medical SAM3 with a wrong text label plus an existing tight/decoy box.
# Usage: bash scripts/run_medsam3_conflict_modal.sh {busi|kvasir|cvc|dmid} [pilot-images]
# Examples:
#   bash scripts/run_medsam3_conflict_modal.sh busi 12  # pilot: 12 stratified images
#   bash scripts/run_medsam3_conflict_modal.sh busi     # full frozen dataset
set -euo pipefail

dataset="${1:-}"
limit="${2:-}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
case "$dataset" in busi|kvasir|cvc|dmid) ;; *)
  echo "usage: $0 {busi|kvasir|cvc|dmid} [pilot-images]" >&2; exit 1 ;;
esac
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }

prompt_file="prompts/${dataset}_conflict_v1.jsonl"
.venv/bin/python prompts/make_conflict_prompts.py \
  --source "prompts/${dataset}_text_v2.jsonl" --out "$prompt_file"

conditions="joint_tight_wrong,joint_decoy_wrong_01,joint_decoy_wrong_02,joint_decoy_wrong_03,joint_decoy_wrong_04"
args=(--model medsam3 --dataset "$dataset" --suite conflict_v1 --conditions "$conditions")
[[ -n "$limit" ]] && args+=(--limit "$limit")
exec env MODAL_SKIP_BIOMEDPARSE=1 modal run modal_app.py "${args[@]}"
