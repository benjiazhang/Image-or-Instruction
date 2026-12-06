#!/usr/bin/env bash
set -euo pipefail
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"${PYTHON:-$root_dir/.venv/bin/python}" "$root_dir/scripts/summarize_p0_04.py" "$@"
