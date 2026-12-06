#!/usr/bin/env bash
# Retrieve or refresh one P2.10 model output. The Modal Volume is authoritative
# because a full run resumes after its pilot and adds the missing prompt IDs.
# Usage: bash scripts/download_p2_10_modal.sh {busi|dmid} {medsam3|unibiomed|medplib|medsam}
set -euo pipefail
dataset="${1:-}"; model="${2:-}"
case "$dataset" in busi|dmid) ;; *) echo "dataset must be busi or dmid" >&2; exit 1 ;; esac
case "$model" in medsam3|unibiomed|medplib) folder=text ;; medsam) folder=box ;; *) echo "unknown P2.10 model" >&2; exit 1 ;; esac
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$root_dir"
destination="results/p2_10/$dataset/$folder"
mkdir -p "$destination"
modal volume get --force image-or-instruction "/results/p2_10/$dataset/$folder/$model" "$destination"
echo "Downloaded $destination/$model."
