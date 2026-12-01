#!/usr/bin/env bash
# Retrieve only the completed BiomedParse CVC output from the Modal Volume.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }
mkdir -p results/cvc_text
modal volume get image-or-instruction /results/cvc_text/biomedparse results/cvc_text
echo "Downloaded results/cvc_text/biomedparse."
