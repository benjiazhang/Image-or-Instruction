#!/usr/bin/env bash
# Retrieve P2.09 Medical SAM3 outputs from the Modal Volume, without overwriting local files.
# Usage: bash scripts/download_medsam3_conflict_modal.sh {busi|kvasir|cvc|dmid} [full|smoke]
set -euo pipefail

dataset="${1:-}"
stage="${2:-full}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
case "$dataset" in busi|kvasir|cvc|dmid) ;; *)
  echo "usage: $0 {busi|kvasir|cvc|dmid} [full|smoke]" >&2; exit 1 ;;
esac
case "$stage" in full|smoke) ;; *) echo "stage must be full or smoke" >&2; exit 1 ;; esac
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }

prefix=""
[[ "$stage" == "smoke" ]] && prefix="smoke/"
destination="results/${prefix}${dataset}_conflict"
[[ ! -e "$destination/medsam3" ]] || {
  echo "Refusing to overwrite $destination/medsam3. Move it aside only after verifying it is obsolete." >&2
  exit 1
}
mkdir -p "$destination"
modal volume get image-or-instruction "/results/${prefix}${dataset}_conflict/medsam3" "$destination"
echo "Downloaded $destination/medsam3."
