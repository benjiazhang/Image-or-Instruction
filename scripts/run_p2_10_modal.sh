#!/usr/bin/env bash
# Run one P2.10 model/dataset unit. Usage: bash scripts/run_p2_10_modal.sh {busi|dmid} {medsam3|unibiomed|medplib|medsam} [pilot-images]
set -euo pipefail
dataset="${1:-}"; model="${2:-}"; limit="${3:-0}"
case "$dataset" in busi|dmid) ;; *) echo "dataset must be busi or dmid" >&2; exit 1 ;; esac
case "$model" in medsam3|unibiomed|medplib|medsam) ;; *) echo "unknown P2.10 model" >&2; exit 1 ;; esac
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$root_dir"
[[ -f "data/manifests/p2_10_${dataset}.csv" ]] || .venv/bin/python scripts/prepare_p2_10.py --dataset "$dataset"
args=(modal run modal_app.py::p2_10 --model "$model" --dataset "$dataset")
[[ "$limit" != 0 ]] && args+=(--limit "$limit")
exec env MODAL_SKIP_BIOMEDPARSE=1 "${args[@]}"
