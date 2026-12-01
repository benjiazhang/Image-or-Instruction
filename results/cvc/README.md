# CVC-ClinicDB: tight-box prompts

Medical SAM3 and SAM-Med2D box-only results, evaluated on the frozen 582-frame
single-polyp panel using `prompts/cvc_text_v2.jsonl`. Results and the BUSI
comparison are written up in `results/cvc_text/README.md`.

## SAM-Med2D box-prompt replication

The complete SAM-Med2D CVC panel contains 5,436 predictions across tight,
expanded, partial, and decoy conditions. All runs completed with zero inference
errors and every prediction-referenced mask is present locally. SAM-Med2D is a
medical SAM-family replication, not an independent-lineage comparison.

| Test | Evaluated images / runs | Result |
| --- | ---: | ---: |
| Tight correct box | 582 | Mean Dice 0.9342; 1 / 582 Dice below 0.5 |
| Expanded box (+10%) | 582 | Mean Dice 0.8933; paired Dice change -0.0408; 4 failures |
| Partial box — left / right / top / bottom | 582 each | Mean Dice 0.6827 / 0.7423 / 0.6139 / 0.6317; omitted-polyp recall 26.6% / 35.7% / 9.5% / 8.4% |
| Healthy-tissue decoy boxes | 485 clean-success frames x 4 = 1,940 | 1,077 / 1,940 (55.5%) had BFR >= 0.5; mean BFR 0.525; mean real-polyp recovery 0.0021% |

CVC has no lesion-free control frames: every released CVC-ClinicDB frame
contains a polyp. Consequently, its absence/hallucination control is reported
once from HyperKvasir rather than duplicated here.

SAM-Med2D artefacts are in `sammed2d/`, `analysis/sammed2d/`, and
`figures/sammed2d/` within each corresponding CVC stage directory.
