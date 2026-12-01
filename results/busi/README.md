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

## SAM-Med2D box-prompt replication

SAM-Med2D was run independently with its native 256-pixel preprocessing and
the same frozen BUSI boxes. This is a **medical SAM-family replication**, not
an independent-model-lineage comparison. It nevertheless tests whether the
box-dependence pattern is specific to MedSAM's implementation.

| Test | Evaluated images / runs | Result |
| --- | ---: | ---: |
| Tight correct box | 647 | Mean Dice 0.8936; 4 / 647 Dice below 0.5 |
| Expanded box (+10%) | 647 | Mean Dice 0.8472; paired Dice change -0.0463; 11 failures |
| Partial box — left / right / top / bottom | 647 each | Mean Dice 0.6236 / 0.6461 / 0.6278 / 0.6485; outside-box lesion recall 16.3% / 18.2% / 18.8% / 18.2% |
| Healthy-tissue decoy boxes | 522 clean-success images x 4 = 2,088 | 1,775 / 2,088 (85.0%) had BFR >= 0.5; mean BFR 0.676; mean real-lesion recovery 0.0068% |
| Normal-image control boxes | 133 normal images x 4 = 532 | 532 / 532 (100%) produced a substantive mask (area >= 0.5% of image); mean BFR 0.674 |

The SAM-Med2D decoy result is consistent with the MedSAM finding: when a
lesion-sized box is placed on healthy tissue, the model commonly fills that
prompted region and almost never returns to the actual lesion. On lesion-free
BUSI normal images, every box prompt also produced a substantive mask. This is
prompt-driven segmentation behavior under an oracle-generated stress test; it
is not a claim that the model clinically diagnoses a tumour.

SAM-Med2D artefacts mirror the MedSAM layout under the model-specific folders:
`analysis/sammed2d/`, `figures/sammed2d/`, and `sammed2d/predictions.jsonl`.
