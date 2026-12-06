#!/usr/bin/env bash
# Upload generated P2.10 images/masks once per dataset before Modal inference.
# Usage: bash scripts/upload_p2_10_modal.sh {busi|dmid}
set -euo pipefail
dataset="${1:-}"
case "$dataset" in busi|dmid) ;; *) echo "usage: $0 {busi|dmid}" >&2; exit 1 ;; esac
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$root_dir"
[[ -d "data/processed/p2_10/$dataset" ]] || { echo "Run prepare_p2_10.py first." >&2; exit 1; }
modal volume put image-or-instruction "data/processed/p2_10/$dataset" "/data/processed/p2_10/$dataset"
echo "Uploaded P2.10 $dataset images and flipped masks."
