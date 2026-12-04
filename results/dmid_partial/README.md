# DMID: partial (half) box prompts

MedSAM (`medsam`), SAM-Med2D (`sammed2d`) and Medical SAM3 box only (`medsam3`), 197 single-lesion mammograms.
Each model's predictions and masks are in `<model>/` (not in git), its tables in `analysis/<model>/` and its figures in `figures/<model>/`.
`paired_tight_vs_partial*.csv` pair each image with its tight-box result.
Results and the BUSI comparison are written up in `results/dmid_text/README.md`.
