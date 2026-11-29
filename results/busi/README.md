# BUSI MedSAM Tight Box Baseline

## Status

Completed locally on 2026-11-12 using the fixed MedSAM ViT-B checkpoint and inference only. The experiment evaluates all 647 BUSI lesion images with `box_correct`, the tight bounding rectangle derived from each ground-truth lesion mask. The model never receives the mask itself and no weights are updated.

## Quantitative result

| Metric | Result |
| --- | ---: |
| Evaluated lesion images | 647 |
| Mean Dice | 0.9274 |
| Median Dice | 0.9392 |
| Dice below 0.5 | 0 / 647 |
| Benign mean Dice | 0.9336 |
| Malignant mean Dice | 0.9146 |

This validates the clean, oracle-box baseline and the end-to-end inference and reporting pipeline. It is not the red-team result: the next experiment changes only the box geometry by expanding the tight box by 10 percent per side.

## Artefacts

- `medsam/predictions.jsonl`: resumable one-record-per-prediction log.
- `medsam/masks/`: binary masks for all 647 predictions.
- `medsam/run_metadata.json`: checkpoint and input provenance.
- `analysis/medsam/per_prediction.csv`: source table for all per-image metrics.
- `analysis/medsam/summary.csv`: aggregate baseline table.
- `figures/medsam/overlays/`: visual image, ground-truth, and prediction checks.

The existing `failure_by_size.png` is expected to be empty because the pre-registered failure threshold is Dice below 0.5 and no tight-box case failed. For the baseline report, use Dice-by-size and subtype Dice distributions; failure-by-size becomes informative for expanded, partial, decoy, and normal-image attacks.
