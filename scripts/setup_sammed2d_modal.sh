#!/usr/bin/env bash
# Download the verified SAM-Med2D ViT-B checkpoint to the Modal Volume.
# This does not start a GPU container.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }
exec env MODAL_SKIP_BIOMEDPARSE=1 modal run modal_app.py::download_weights --models sammed2d
