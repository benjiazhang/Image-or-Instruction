#!/usr/bin/env bash
# Full, inference-only BiomedParse v1 BUSI text-prompt suite on Modal.
#
# Runs 763 frozen BUSI samples × five text conditions:
# correct, para1, para2, wrong, and open.
# Results are committed to the Modal Volume under /results/busi_text, so a
# repeated command resumes completed prompt IDs instead of starting over.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

command -v modal >/dev/null || {
  echo "Modal CLI is not available. Activate .venv or install it with: pip install modal" >&2
  exit 1
}

exec modal run modal_app.py --model biomedparse --suite text_v2
