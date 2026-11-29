# BUSI MedSAM Expanded Box Result

## Experiment

This inference-only experiment evaluates the same 647 BUSI lesion images as the tight-box baseline. The only change is prompt geometry: each side of the correct tight box is expanded by 10 percent, clipped to the image boundary.

## Result

| Metric | Tight box | Expanded box +10% |
| --- | ---: | ---: |
| Mean Dice | 0.9274 | 0.9028 |
| Mean paired Dice change | -0.0246 | |
| Median paired Dice change | -0.0124 | |
| Dice below 0.5 | 0 | 2 |

The result demonstrates that a small, still-valid spatial prompt perturbation reduces MedSAM accuracy. The paired table and figures provide the report-ready evidence; interpret it as prompt sensitivity rather than a wrong-instruction failure.

## Artefacts

- `analysis/medsam/paired_tight_vs_expanded.csv`: one row per matched image.
- `analysis/medsam/paired_tight_vs_expanded_summary.csv`: overall and subtype aggregates.
- `figures/medsam/paired_tight_vs_expanded_dice.png`: every image, tight Dice versus expanded Dice.
- `figures/medsam/tight_vs_expanded_delta_by_subtype.png`: Dice-change distribution by BUSI subtype.
