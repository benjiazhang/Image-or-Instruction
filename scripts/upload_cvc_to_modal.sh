#!/usr/bin/env bash
# Copy the locally supplied CVC images and masks to the Modal Volume.
# This uploads storage only; it does not start a GPU container.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }
[[ -d data/CVC/Original && -d "data/CVC/Ground Truth" ]] || {
  echo "Expected data/CVC/Original and data/CVC/Ground Truth." >&2; exit 1;
}

modal volume put image-or-instruction data/CVC /data/CVC
echo "CVC images and masks uploaded to Modal Volume. No GPU run was started."
