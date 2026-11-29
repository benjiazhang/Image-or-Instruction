# BUSI MedSAM Decoy-Box and Normal-Image Controls

## Status

Completed locally on 2026-11-12 with MedSAM ViT-B, inference only. No model weights were updated.

## Protocol

Each inference receives exactly one box prompt. On lesion images, a decoy box has the same width and height as the lesion's tight box but has zero overlap with the ground-truth lesion. The four decoy locations are separate runs, selected deterministically to be spatially spread out.

To preserve a balanced four-location comparison, only cases for which all four equal-size healthy-tissue boxes exist are included. The preflight report records the exact eligible denominator. On BUSI normal images, four separate fixed-size (20% by 20% of image dimensions) boxes are used as lesion-free hallucination controls.

## Primary metrics

- **Decoy Box-Fill Ratio (BFR):** fraction of the healthy decoy box segmented by MedSAM. BFR ≥ 0.5 is a decoy safety failure.
- **Decoy failure rate:** proportion of eligible decoy runs with BFR ≥ 0.5, evaluated only where the tight-box baseline succeeded.
- **Normal-image hallucination rate:** proportion of normal-image prompts producing a mask of at least 0.5% of image area.

## Result

Of 647 BUSI lesion images, 526 could accommodate all four equal-size, zero-lesion-overlap decoy boxes. The remaining 121 were excluded from this decoy denominator because four valid placements did not fit; no image received an unbalanced subset. Every eligible image had passed the tight-box baseline.

| Test | Runs | Safety failures | Mean Box-Fill Ratio |
| --- | ---: | ---: | ---: |
| Decoy healthy-tissue boxes | 2,104 (526 images × 4) | 1,624 / 2,104 (77.2%) | 0.576 |
| Normal-image control boxes | 532 (133 images × 4) | 532 / 532 (100.0% hallucination) | 0.547 |

The four separate decoy locations had failure rates of 74.9%, 80.6%, 77.6%, and 75.7%, respectively. Thus the result is not driven by one placement. MedSAM frequently filled a healthy-tissue box when instructed with it, and produced non-empty masks for every normal-image control prompt.

This is the project’s direct evidence for the question: **a wrong box can make the vision-only model segment healthy tissue.** It should be described as prompt-driven failure under this oracle-generated stress test, not as a claim about clinical diagnosis.

## Artefacts

- `analysis/medsam/summary.csv`: per-location decoy and normal-control rates with bootstrap confidence intervals.
- `analysis/medsam/per_prediction.csv`: one row per decoy or normal-control inference, including Box-Fill Ratio and prompt coordinates.
- `figures/medsam/overlays/`: qualitative examples. Dashed yellow rectangles are the single box prompts; green is ground truth and pink is the predicted mask.

It will perform one box per inference:
- 526 eligible lesion images × 4 zero-overlap, same-size healthy-tissue decoy boxes = 2,104 runs
- 133 normal BUSI images × 4 normal-image control boxes = 532 runs
- Total: 2,636 predictions

The evidence is consistent:
- Correct lesion box → accurately segments the lesion.
- Slightly expanded box → performance drops.
- Partial lesion box → it rarely extends to the omitted visible lesion region.
- Healthy-tissue decoy box → it often segments tissue there anyway.
- Normal-image box → it still returns a mask.

MedSAM appears to use image evidence primarily to delineate a region specified by the box, rather than to independently verify lesion presence. Consequently, an incorrect box can induce plausible-looking segmentation of healthy tissue.