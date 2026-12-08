# Results guide

This directory separates compact, report-ready artifacts from large local
inference products.

## What is versioned

- Dataset/run READMEs describing protocol, denominators, and interpretation.
- Compact analysis CSVs under `analysis/`.
- Selected qualitative overlays and report-ready figures under `figures/`.

## What remains local

- Model masks, `predictions.jsonl`, run logs, checkpoints, and Matplotlib
  caches. These can be regenerated from the frozen manifests, prompts, and run
  scripts when the required model weights and raw data are available.

## Result groups

- `busi*`, `kvasir*`, `cvc*`, and `dmid*`: dataset-specific baselines and
  prompt-condition ablations.
- `p0_*` and `p1_*`: cross-model analyses, threshold/panel sensitivity, and
  qualitative selection.
- `p2_*`: joint box-plus-text conflict and image-corruption sensitivity.
- `final_reporting/`: report-facing agreement, risk/coverage, and confidence
  interval artifacts regenerated from saved predictions.

Read a run's own `README.md` before comparing models or conditions: box and
text interfaces answer different questions and must not be interpreted as one
common abstention benchmark.
