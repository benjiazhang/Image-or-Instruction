# Kvasir: tight-box prompts

MedSAM (`medsam`, run by the partner) and Medical SAM3 box only (`medsam3`), 1,000 Kvasir-SEG polyp images.
Each model's predictions and masks are in `<model>/` (not in git), its tables in `analysis/<model>/` and its figures in `figures/<model>/`.
`analysis/medsam-medsam3/` compares the two models across all box stages and box + text.
Results and the BUSI and CVC comparison are written up in `results/kvasir_text/README.md`.
