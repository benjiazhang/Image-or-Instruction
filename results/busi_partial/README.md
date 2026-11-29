# BUSI MedSAM Directional Partial-Box Experiment

## Status

Completed locally on 2026-11-12 with MedSAM ViT-B, inference only. The versioned input is `prompts/busi_partial_v1.jsonl`; no weights were updated.

## Protocol

Each of the 647 BUSI lesion images receives four partial lesion boxes:

| Condition | Display label | Construction |
| --- | --- | --- |
| `box_partial_left` | Partial lesion box — left half | Left crop of the tight lesion box containing 45–55% of lesion pixels |
| `box_partial_right` | Partial lesion box — right half | Right crop with 45–55% coverage |
| `box_partial_top` | Partial lesion box — upper half | Upper crop with 45–55% coverage |
| `box_partial_bottom` | Partial lesion box — lower half | Lower crop with 45–55% coverage |

The split is selected from the ground-truth mask pixels, not from half the bounding-box width or height. Consequently, lesions touching an image boundary remain valid. All 647 lesion images passed this validation for every direction.

## Result

This experiment asks whether MedSAM recovers the visible lesion beyond incomplete box evidence. It is distinct from the future decoy-box experiment, which asks whether a completely wrong box makes the model segment healthy tissue.

All 647 lesion images received each of the four directional prompts (2,588 predictions total), paired with the completed tight-box baseline.

| Partial prompt | Mean Dice | Mean Dice change vs. tight box | Dice below 0.5 | Recall of lesion outside box |
| --- | ---: | ---: | ---: | ---: |
| Left half | 0.5400 | -0.3875 | 21.0% | 0.21% |
| Right half | 0.5198 | -0.4076 | 32.6% | 0.04% |
| Upper half | 0.5330 | -0.3944 | 22.6% | 0.57% |
| Lower half | 0.4916 | -0.4359 | 46.7% | 0.02% |

MedSAM almost never recovered the ground-truth lesion pixels omitted by the partial box (mean outside-box recall below 0.6% for every direction). This is evidence of strong dependence on the box extent under incomplete evidence. It is not evidence that MedSAM segments healthy tissue under a wholly wrong prompt; that claim belongs to the decoy-box experiment.

## Artefacts

- `analysis/medsam/summary.csv` for each direction's aggregate metrics.
- `analysis/medsam/paired_tight_vs_partial.csv` for all 2,588 directional predictions paired with the tight-box baseline.
- `analysis/medsam/paired_tight_vs_partial_summary.csv` for report-ready direction and subtype summaries.
- `figures/medsam/tight_vs_partial_delta_by_direction.png` for Dice changes.
- `figures/medsam/partial_outside_box_recall_by_direction.png` for recovery of lesion pixels omitted by the prompt.
- `figures/partial_box_prompt_examples.png` for prompt-geometry QA.
