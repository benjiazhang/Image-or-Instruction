#!/usr/bin/env bash
# CPU-only: summarize already-computed text-model baselines for P0.02a.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-$root_dir/.venv/bin/python}"

cd "$root_dir"
"$python_bin" scripts/summarize_p0_02a.py "$@"
