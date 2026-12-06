#!/usr/bin/env bash
# CPU-only analysis after all P2.10 outputs for one dataset are downloaded.
# Usage: bash scripts/analyze_p2_10.sh {busi|dmid}
set -euo pipefail
dataset="${1:-}"
case "$dataset" in busi|dmid) ;; *) echo "usage: $0 {busi|dmid}" >&2; exit 1 ;; esac
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$root_dir"
manifest="data/manifests/p2_10_${dataset}.csv"
[[ -f "$manifest" ]] || { echo "Missing generated P2.10 manifest." >&2; exit 1; }
for model in medsam3 unibiomed medplib; do [[ -f "results/p2_10/$dataset/text/$model/predictions.jsonl" ]] || { echo "Missing $model text output" >&2; exit 1; }; done
[[ -f "results/p2_10/$dataset/box/medsam/predictions.jsonl" ]] || { echo "Missing MedSAM box output" >&2; exit 1; }
.venv/bin/python eval/analyze.py --manifest "$manifest" --prompts "prompts/p2_10_${dataset}_text.jsonl" \
  --results "results/p2_10/$dataset/text" --models medsam3,unibiomed,medplib --name primary_text
.venv/bin/python eval/analyze.py --manifest "$manifest" --prompts "prompts/p2_10_${dataset}_box.jsonl" \
  --results "results/p2_10/$dataset/box" --models medsam --name medsam
echo "P2.10 $dataset analysis complete."
