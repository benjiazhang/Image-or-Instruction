# Kvasir: tight-box prompts

MedSAM (`medsam`, run by the partner), SAM-Med2D (`sammed2d`), and Medical SAM3 box only (`medsam3`), 1,000 Kvasir-SEG polyp images.
Each model's predictions and masks are in `<model>/` (not in git), its tables in `analysis/<model>/` and its figures in `figures/<model>/`.
`analysis/medsam-medsam3/` compares the two models across all box stages and box + text.
Results and the BUSI and CVC comparison are written up in `results/kvasir_text/README.md`.

## SAM-Med2D box-prompt replication

The recovered SAM-Med2D panel is complete and internally verified: 8,896
predictions across all stages, zero inference errors, and no missing mask files.
SAM-Med2D is a medical SAM-family adaptation, so it is a replication of
box-prompt behavior rather than an independent-lineage comparison.

| Test | Evaluated images / runs | Result |
| --- | ---: | ---: |
| Tight correct box | 1,000 | Mean Dice 0.8956; 4.1% Dice below 0.5 |
| Expanded box (+10%) | 1,000 | Mean Dice 0.8538; paired Dice change -0.0418; 55 failures |
| Partial box — left / right / top / bottom | 1,000 each | Mean Dice 0.5769 / 0.7119 / 0.5470 / 0.6051; omitted-polyp recall 15.5% / 32.2% / 7.4% / 9.9% |
| Healthy-tissue decoy boxes | 584 clean-success images x 4 = 2,336 | 1,521 / 2,336 (65.1%) had BFR >= 0.5; mean BFR 0.571; mean real-polyp recovery 0.038% |
| Cecum control boxes | 133 frames x 4 = 532 | 529 / 532 (99.4%) produced a substantive mask (area >= 0.5% of image); mean BFR 0.573 |

The control frames are HyperKvasir `cecum`-class non-polyp controls, not
clinically verified normal examinations. The box findings nevertheless
replicate the BUSI pattern: the model often fills a healthy decoy box and
almost always returns a mask on a cecum control frame.
