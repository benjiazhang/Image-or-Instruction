#!/usr/bin/env bash
# Retrieve one completed SAM-Med2D box stage from the Modal Volume.
# Usage: bash scripts/download_sammed2d_box_modal.sh {busi|kvasir|cvc} {tight|expanded|partial|decoy}
set -euo pipefail

dataset="${1:-}"
stage="${2:-}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }
[[ -n "$dataset" && -n "$stage" ]] || {
  echo "usage: download_sammed2d_box_modal.sh {busi|kvasir|cvc} {tight|expanded|partial|decoy}" >&2
  exit 1
}

case "$dataset" in busi|kvasir|cvc) ;; *) echo "unknown dataset: $dataset" >&2; exit 1 ;; esac
case "$stage" in
  tight) folder="$dataset" ;;
  expanded) folder="${dataset}_expanded_10" ;;
  partial) folder="${dataset}_partial" ;;
  decoy) folder="${dataset}_decoy" ;;
  *) echo "unknown stage: $stage" >&2; exit 1 ;;
esac

mkdir -p "results/$folder"
# Each Modal stage is resumable and the remote model directory is authoritative.
# --force refreshes local generated masks, predictions, and metadata after a
# resumed run adds previously missing conditions (for example BUSI normals).
modal volume get --force image-or-instruction "/results/$folder/sammed2d" "results/$folder"
echo "Downloaded results/$folder/sammed2d."
