# DMID: tight-box prompts

MedSAM (`medsam`), SAM-Med2D (`sammed2d`) and Medical SAM3 box only (`medsam3`), 197 single-lesion mammograms.
Each model's predictions and masks are in `<model>/` (not in git), its tables in `analysis/<model>/` and its figures in `figures/<model>/`.
`analysis/medsam-medsam3-sammed2d/` compares the three box models across all box stages and Medical SAM3 box + text.
Results and the BUSI comparison are written up in `results/dmid_text/README.md`.
