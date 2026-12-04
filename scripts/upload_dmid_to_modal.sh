#!/usr/bin/env bash
# Upload locally prepared DMID images and masks to the Modal Volume. No GPU run.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }
[[ -d data/processed/dmid/images && -d data/processed/dmid/masks ]] || {
  echo "Expected data/processed/dmid/{images,masks}." >&2; exit 1;
}

modal volume put image-or-instruction data/processed/dmid /data/processed/dmid
echo "DMID processed images and masks uploaded to Modal. No GPU was started."
