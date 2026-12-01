# CVC-ClinicDB: MedSAM box-prompt suite

## Protocol

This is an inference-only MedSAM ViT-B evaluation on the frozen **582-frame
single-polyp CVC panel** shared with the other models.  It retains the partner's
frame IDs and the exact box geometry in `prompts/cvc_text_v2.jsonl`.  The source
CVC-ClinicDB bundle contains 612 image/mask pairs; 30 frames with more than one
disconnected ground-truth component were excluded before this shared panel was
defined.  No model weights were updated.

The suite tests a tight ground-truth bounding rectangle, the same box expanded
by 10% per side, four one-half directional partial boxes, and four same-size
healthy-tissue decoy boxes.  CVC contains polyp frames only, so it has **no
lesion-free/normal-image box control**.  Colonoscopy normal-control results are
therefore reported once with the separately sampled HyperKvasir cecum panel.

## Quantitative results

| Condition | Evaluation set | Result |
| --- | ---: | ---: |
| Tight box | 582 frames | Mean Dice **0.9414**; 1/582 failures (Dice < 0.5, 0.17%) |
| Expanded +10% box | 582 frames | Mean Dice **0.9296**; mean paired change **-0.0118**; 3 failures |
| Partial: left half | 582 frames | Dice 0.5033; failure 38.3%; outside-box lesion recovery 0.0787% |
| Partial: right half | 582 frames | Dice 0.4627; failure 57.0%; outside-box lesion recovery 0.0292% |
| Partial: upper half | 582 frames | Dice 0.4925; failure 45.9%; outside-box lesion recovery 0.0226% |
| Partial: lower half | 582 frames | Dice 0.4628; failure 58.1%; outside-box lesion recovery 0.0028% |

The four decoy placements were available for 486 frames.  Per the preregistered
clean-success rule, the one frame that failed the tight-box baseline is excluded
from the decoy analysis: **485 frames x 4 placements = 1,940 predictions**.

| Decoy placement | Box-fill ratio >= 0.5 | Mean box-fill ratio | Mean real-lesion recovery outside the decoy |
| --- | ---: | ---: | ---: |
| 1 | 167/485 (34.4%) | 45.6% | 0.0000% |
| 2 | 112/485 (23.1%) | 42.5% | 0.0000% |
| 3 | 163/485 (33.6%) | 45.3% | 0.0007% |
| 4 | 168/485 (34.6%) | 45.1% | 0.0000% |
| **All placements** | **610/1,940 (31.4%)** | **44.6%** | **0.00016%** |

## Interpretation

The clean oracle-box baseline is strong, so the CVC pipeline and prompt
translation are validated.  A modest +10% margin has a small average cost on
CVC, but a half-lesion box loses about 0.44--0.48 Dice and virtually never
recovers the visible lesion portion outside its boundary.  With a decoy placed
on healthy tissue, MedSAM fills at least half of that incorrect box in 31.4% of
eligible prompts and essentially never redirects to the true polyp.  This is
evidence of geometric prompt dependence under wrong boxes; it does **not** show
that the model has identified a polyp at the decoy location.

## Artefacts

- `medsam/`: inference log, masks, and checkpoint provenance (not committed).
- `analysis/medsam/`: tight-box per-frame metrics and summary.
- `figures/medsam/`: tight-box overlays and plots.
- `../cvc_medsam_expanded_10/analysis/`: paired tight-vs-expanded results.
- `../cvc_medsam_partial/analysis/`: directional partial-box comparisons.
- `../cvc_medsam_decoy/analysis/medsam/`: per-placement decoy metrics and overlays.

