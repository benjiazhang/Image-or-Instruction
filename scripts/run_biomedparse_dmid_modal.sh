#!/usr/bin/env bash
# Full inference-only BiomedParse v1 DMID text suite on Modal's L40S.
# Runs correct, two paraphrases, wrong-label, and open prompts on the frozen
# 395-image panel (197 lesions and 198 radiologist-normal mammograms).
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
command -v modal >/dev/null || { echo "Modal CLI unavailable; activate .venv." >&2; exit 1; }
exec modal run modal_app.py --model biomedparse --dataset dmid --suite text_v2
