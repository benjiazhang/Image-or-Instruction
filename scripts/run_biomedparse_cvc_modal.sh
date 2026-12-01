#!/usr/bin/env bash
# Full inference-only BiomedParse v1 CVC text suite on Modal's L40S.
# Uses the frozen 582-frame panel and correct/para1/para2/wrong/open prompts.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }

exec modal run modal_app.py --model biomedparse --dataset cvc --suite text_v2
