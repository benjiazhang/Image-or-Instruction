#!/usr/bin/env bash
# Copy only Kvasir/HyperKvasir raw images and derived binary masks to the Modal
# Volume.  It does not start a GPU container or incur compute billing.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }

modal volume put image-or-instruction data/raw/Kvasir-SEG /data/raw/Kvasir-SEG
modal volume put image-or-instruction data/raw/HyperKvasir/cecum_controls /data/raw/HyperKvasir/cecum_controls
modal volume put image-or-instruction data/processed/kvasir /data/processed/kvasir
echo "Kvasir colonoscopy data uploaded to Modal Volume. No GPU run was started."
