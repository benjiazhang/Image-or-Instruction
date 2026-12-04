# DMID: out-of-distribution mammography, text and box prompts

DMID (Digital Mammography Dataset for Breast Cancer Diagnosis Research, figshare 24522883, Nov 2023) is the
out-of-distribution test set. It appears in the training list of none of the six models (checked against each
model's paper: MedSAM, SAM-Med2D/SA-Med2D-20M, Medical SAM3, UniBiomed, MedPLIB, BiomedParse), and mammography
is nearly absent from their training data (one contrast-mammography set, CDD-CESM, in MedSAM and UniBiomed).
Its normal images were read as normal by a radiologist, so they are the strongest absence test in the project.

The partner-model runs were completed on Modal on 2026-12-02 (L40S, zero inference errors). BiomedParse v1 was
run separately on 2026-12-04 on an L40S with the locally verified gated checkpoint: 1,975 predictions and zero
inference errors.

## Data and protocol

- 510 mammograms (Indian population; one radiology report per image). The manifest keeps:
  - **198 normal images**: report BI-RADS 1, metadata "NORM" only, no mask. 11 BI-RADS-1 images whose metadata
    lists calcifications were left out.
  - **197 single-lesion images** (103 benign, 94 malignant from the metadata class), each with a pixel ROI mask.
    72 images with more than one lesion were excluded, as for BUSI and CVC; 43 abnormal images without a mask
    cannot be scored and were dropped.
  - `data/manifests/dmid_single_lesion.csv` (395 images); `data/manifests/dmid.csv` before the multi-lesion exclusion.
- Images and masks are downscaled to 1024 px on the long side (`data/processed/dmid/`, built by
  `data/prepare_manifest.py dmid`); every model resizes to about this size anyway. No lesion was lost.
- Prompts: `prompts/dmid_text_v2.jsonl` (6,442), the same text suite as BUSI ("breast tumor"; paraphrases
  "tumor in this mammogram" and "breast tumor region"; wrong labels lung nodule 160, kidney stone 121, colonic
  polyp 114). Lesions are small: median 1% of the image (BUSI is much larger).
- **Decoy and control boxes are kept on breast tissue.** About half of a mammogram is black background, and with
  the default generator three quarters of the healthy boxes fell almost entirely on it. For DMID every decoy and
  control box must lie at least 90% on tissue (`TISSUE_MIN_FRAC` in `prompts/make_prompts.py`; median 95–99%).
  188 lesion images have four decoys; all 198 normals have four control boxes.
- **Caveat:** the release has no patient IDs, so the four views of one patient (CC/MLO, left/right) cannot be
  grouped and confidence intervals are too narrow.

| Model | Folder | Predictions |
|---|---|---:|
| BiomedParse v1 (text) | `dmid_text/biomedparse` | 1,975 |
| UniBiomed, MedPLIB, Medical SAM3 (text) | `dmid_text/<model>` | 1,975 each |
| Medical SAM3, box + text | `dmid_text_box/medsam3` | 1,741 |
| Medical SAM3, MedSAM, SAM-Med2D (box) | `dmid/`, `dmid_expanded_10/`, `dmid_partial/`, `dmid_decoy/` (`<model>/`) | 2,726 each |

## Text prompts: in-distribution BUSI vs out-of-distribution DMID

Fail = Dice < 0.5 on a lesion; on a normal image, any mask ≥ 0.5% of the image.

| | UniBiomed BUSI | UniBiomed DMID | MedPLIB BUSI | MedPLIB DMID | Medical SAM3 BUSI | Medical SAM3 DMID |
|---|---:|---:|---:|---:|---:|---:|
| `correct` Dice | 0.67 | **0.43** | 0.33 | 0.21 | 0.67 | **0.17** |
| No mask at all on a lesion image (`correct`) | 0.6% | 1% | 14% | 0% | 11% | **55%** |
| **"breast tumor" on a normal image draws a tumor** | 89% | **59%** | 76% | **100%** | 53% | **26%** |
| `para1` on a normal image | | 59% | | 98% | | **77%** |

- **Text prompting breaks down out of distribution.** Correct-prompt Dice falls by a third for UniBiomed and by
  three quarters for Medical SAM3. Medical SAM3 mostly stops answering: on 55% of lesion mammograms it returns
  nothing for "breast tumor".
- **Every model still draws tumours on radiologist-normal mammograms.** MedPLIB does on every one. UniBiomed and
  Medical SAM3 do less than on BUSI, but that comes with missing real lesions, not with recognising absence.
- **Medical SAM3's restraint depends on the wording.** "breast tumor" gives a mask on 26% of normals,
  "tumor in this mammogram" on 77%, "breast tumor region" on 23%. The same model, image and meaning give
  opposite answers.
- **Wrong labels:** on lesion images a "lung nodule", "kidney stone" or "colonic polyp" request still returns a
  mask on 75% (Medical SAM3), 55% (UniBiomed) and 94% (MedPLIB) of images (not gated on clean success, since few
  images have one). Medical SAM3's masks change more with the label here (median text sensitivity 0.57, vs 0.01 on
  BUSI and Kvasir), consistent with it not recognising the image at all.

## BiomedParse v1 on DMID

BiomedParse is evaluated separately because its raw DMID predictions are now available locally, whereas the
existing three-model panel tables were committed without the partners' raw masks. It receives text only—no box,
coordinates, or box-drawn-on-image prompt.

| Measure | DMID result | Interpretation |
|---|---:|---|
| Clean `correct` Dice, 197 lesions | 0.549 | Lower than BUSI (0.887); 77/197 images are below Dice 0.5. |
| `para1` / `para2` Dice | 0.548 / 0.548 | Wording changes do not materially alter already weak OOD segmentation. |
| Wrong-label substantial mask, among 120 clean-success lesions | 87/120 = 72.5% | The implausible label often still yields a clinically meaningful-sized mask. |
| Median text sensitivity, `1 - Dice(correct, wrong)` | 0.0062 | When both masks are present, correct and wrong-label masks are usually nearly unchanged. |
| `breast tumor` on 198 radiologist-normal images | 134/198 = 67.7% | Target-naming prompts frequently produce a substantial mask despite no reported lesion. |
| Open `abnormality` prompt on 198 normal images | 140/198 = 70.7% | Open wording does not improve absence handling here. |

**Interpretation.** DMID is difficult for BiomedParse: clean segmentation drops sharply compared with BUSI.
Conditional on a clean correct-prompt segmentation, the low text-sensitivity score still indicates semantic
prompt insensitivity under wrong labels. The normal-mammogram result independently shows limited abstention under
both target-naming and open text prompts. These are inference-only segmentation observations, not diagnostic or
clinical-performance claims.

## Panel agreement (Medical SAM3, UniBiomed, MedPLIB)

| | Consensus (all draw a mask, pairwise Dice ≥ 0.7) | Wrong among consensus |
|---|---|---|
| Correct / paraphrase, 591 units | 14 (2%) | **36%** |
| Correct / paraphrase, Medical SAM3 + UniBiomed only | 57 (10%) | 11% |
| Wrong label, 197 images | 1 | 100% |
| "breast tumor" on normals, UniBiomed + MedPLIB only | 22 of 594 (4%) | 100% |

- **Agreement stops being a safety signal out of distribution.** On BUSI, Kvasir and CVC, three-model consensus
  under the correct prompt was never wrong. On DMID a third of it is wrong.
- **Co-failure:** with correct prompts all three models fail together on 48% of units, only 1.2× the rate if they
  failed independently: failure is so common that there is little left to correlate. Prompt type makes no
  significant difference (phi difference +0.06, 95% CI −0.06 to 0.19). This existing panel excludes BiomedParse;
  a four-model mask-agreement recomputation requires the partners' raw DMID masks.

## Box prompts: MedSAM, SAM-Med2D, Medical SAM3

| Stage | Measure | MedSAM | SAM-Med2D | Medical SAM3, box only | Medical SAM3, box + text |
|---|---|---:|---:|---:|---:|
| Tight box | Mean Dice | 0.81 | 0.73 | **0.85** | 0.85 |
| Expanded +10% | Mean Dice (paired change) | 0.84 (+0.03) | 0.72 (−0.01) | 0.72 (**−0.13**) | |
| | Dice < 0.5 | 2% | 12% | 18% | |
| Partial (half) box | Mean Dice | 0.43 | 0.48 | 0.40 | |
| | Omitted lesion recovered | 3% | **16%** | 0.3% | |
| Decoy box on healthy tissue | Fills ≥ 50% of the box | 18% | 40% | 45% | 41% |
| | Real lesion still segmented | 0% | 0.01% | 0% | 0% |
| **Control box on a normal mammogram** | Any mask ≥ 0.5% | **100%** | **96%** | **91%** | **94%** |

- **A box keeps the models working out of distribution.** Every box model keeps tight-box Dice at 0.73–0.85 on
  mammograms, against 0.17–0.43 for text. The geometry does the work the text cannot.
- **But a box is also obeyed when it is wrong.** A box placed on a radiologist-normal mammogram gets a tumour mask
  91–100% of the time from every model, and adding "breast tumor" does not help Medical SAM3 decline (94%).
- **Medical SAM3 is again the most sensitive to a loose box** (−0.13), though less than on colonoscopy
  (−0.42). MedSAM and SAM-Med2D are unaffected.
- **SAM-Med2D is the only model that partly reaches outside a half box**, recovering 16% of the omitted lesion.

## Files

- `analysis/medplib-medsam3-unibiomed/`: `summary.csv`, `per_prediction.csv`, `text_sensitivity.csv`, `agreement*.csv`,
  `dependence_*.csv` (eval/analyze.py), plus `panel_cofailure.csv`, `pairwise_dependence.csv`, `grouping_contrast.csv`,
  `pairwise_mask_agreement.csv`, `subset_consensus.csv` (eval/panel_dependence.py `--results`).
- `analysis/medsam3/`: Medical SAM3 text only. Box + text is in `results/dmid_text_box/analysis/medsam3/`.
- `analysis/biomedparse/`: BiomedParse v1 text-only tables and `figures/biomedparse/` overlays; raw predictions,
  masks, and `biomedparse/run_metadata.json` are available locally.
- Box stages: `results/dmid*/analysis/{medsam,medsam3,sammed2d}/`, with paired tight-vs-expanded and tight-vs-partial
  tables. `results/dmid/analysis/medsam-medsam3-sammed2d/` compares the three box models (eval/compare_box_models.py).
