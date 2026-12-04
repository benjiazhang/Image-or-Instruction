#!/usr/bin/env bash
# Retrieve completed BiomedParse DMID predictions from the Modal Volume.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }
mkdir -p results/dmid_text
modal volume get --force image-or-instruction /results/dmid_text/biomedparse results/dmid_text
echo "Downloaded results/dmid_text/biomedparse."
