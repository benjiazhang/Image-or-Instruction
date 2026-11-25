#!/usr/bin/env bash
# Full inference-only BiomedParse v1 Kvasir text suite on Modal's L40S.
# Run after preparation and after copying raw/processed Kvasir data to the Volume.
set -euo pipefail
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }
exec modal run modal_app.py --model biomedparse --dataset kvasir --suite text_v2
