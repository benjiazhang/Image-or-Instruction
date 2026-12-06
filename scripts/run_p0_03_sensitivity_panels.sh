#!/usr/bin/env bash
# Rebuild the fixed agreement panels used in the final sensitivity analysis.
# CPU-only: uses saved masks and saved prediction tables; never calls a model.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
py="${PYTHON:-$root_dir/.venv/bin/python}"

run_panel() {
  local label="$1" models="$2"
  if [[ -s "results/p0_03_panels/$label/agreement_units.csv" ]]; then
    echo "Already complete: $label"
    return
  fi
  "$py" scripts/summarize_p0_03.py \
    --models "$models" \
    --out "results/p0_03_panels/$label"
}

# Primary panel: the three text models used for the DMID 14-consensus / five
# all-model-failure sanity check.  The other panels are sensitivity analyses,
# including the BiomedParse-inclusive four-model panel.
run_panel primary_m3_unibiomed_medplib "medsam3,unibiomed,medplib"
run_panel leave_m3 "biomedparse,unibiomed,medplib"
run_panel leave_unibiomed "biomedparse,medsam3,medplib"
run_panel leave_medplib "biomedparse,medsam3,unibiomed"
run_panel all_four "biomedparse,medsam3,unibiomed,medplib"

echo "Agreement-panel sensitivity outputs -> results/p0_03_panels"
