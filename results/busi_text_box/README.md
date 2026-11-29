# BUSI box + text prompts: Medical SAM3

Medical SAM3's joint box + text runs: each prompt gives the box coordinates and the phrase "breast tumor" in one
forward pass. The boxes are the same frozen boxes MedSAM received (copied from `prompts/busi_decoy_v1.jsonl` into
`prompts/busi_text_v2.jsonl`), on the 763 single-lesion BUSI images.

| Condition | Box | Images |
|---|---|---|
| `joint_box_correct` | tight lesion box | 630 lesion |
| `joint_box_decoy_01..04` | healthy-tissue decoy box | 511 decoy-eligible × 4 |
| `joint_box_normal_01..04` | box on a lesion-free image | 133 normal × 4 |

- `medsam3/`: predictions, run metadata and masks (not in git)
- `analysis/medsam3/`: tables (`summary.csv`, `per_prediction.csv`, ...)
- `figures/medsam3/`: overlays and figures

Results and their comparison with text only and box only are written up in `results/busi_text/README.md`
("Box prompts: MedSAM vs Medical SAM3" and "Medical SAM3 joint box + text"). Run it with
`modal run modal_app.py --model medsam3 --suite text_v2` (text and box + text) or `bash scripts/run_text_suite_busi.sh medsam3`.
