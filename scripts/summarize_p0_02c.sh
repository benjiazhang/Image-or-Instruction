#!/usr/bin/env bash
# CPU-only P0.02c summary from saved text-model outputs.
set -euo pipefail
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-$root_dir/.venv/bin/python}"
cd "$root_dir"
"$python_bin" scripts/summarize_p0_02c.py "$@"
