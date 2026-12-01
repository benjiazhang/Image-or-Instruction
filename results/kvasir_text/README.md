# Kvasir: colonoscopy text and box prompts, all models

The same tests as BUSI, unchanged, on colonoscopy. Kvasir is the only colonoscopy set with polyp-free
controls, so it has the absence tests CVC lacks, and it has all six models, so it is the one place
besides BUSI where the SAM-lineage split can be tested.

- BiomedParse (text) and MedSAM (box): run by the partner on their Modal account.
- Medical SAM3 (text, box + text, four box types), UniBiomed and MedPLIB: run on Modal, 2026-11-29, all on L40S,
  0 errors.
- SAM-Med2D (box only): native Modal inference with the same frozen Kvasir box protocol; 8,896 predictions,
  0 errors.

## Data and protocol

- 1,000 Kvasir-SEG polyp images plus 133 HyperKvasir `cecum`-class frames as controls
  (`data/manifests/kvasir_single_lesion.csv`, 1,133 images). The controls come from the public cecum
  class, never the polyp class, so they are **non-polyp-class controls**, not clinically verified normals.
- Prompts: `prompts/kvasir_text_v2.jsonl` (18,457), frozen by the partner. Target phrase "colonic polyp";
  wrong labels breast tumor 328, lung nodule 336, kidney stone 336. Decoy boxes exist for 587 polyp images,
  and each control has four control boxes.
- **Multi-polyp images are included.** 45 of the 1,000 polyp masks have more than one separate polyp
  region, which BUSI and CVC excluded. They were kept so every model runs on the same frozen prompts as
  the partner's BiomedParse run; Dice on those images scores all polyps together.

| Model | Folder | Predictions |
|---|---|---:|
| BiomedParse | `kvasir_text/biomedparse` (partner) | 5,665 |
| UniBiomed | `kvasir_text/unibiomed` | 5,665 |
| MedPLIB | `kvasir_text/medplib` | 5,665 |
| Medical SAM3, text | `kvasir_text/medsam3` | 5,665 |
| Medical SAM3, box + text | `kvasir_text_box/medsam3` | 3,896 |
| Medical SAM3, box only | `kvasir/`, `kvasir_expanded_10/`, `kvasir_partial/`, `kvasir_decoy/` (`medsam3/`) | 8,896 |
| MedSAM, box | the same four folders (`medsam/`, partner) | 8,888 |
| SAM-Med2D, box | the same four folders (`sammed2d/`) | 8,896 |

Tables: `analysis/<model>/`, figures: `figures/<model>/`.
- `analysis/medplib-medsam3-unibiomed/`: the three models run here, with mask agreement.
- `analysis/biomedparse-medplib-medsam3-unibiomed/`: the four-model co-failure panel.
- `results/kvasir/analysis/medsam-medsam3/`: the MedSAM vs Medical SAM3 box comparison.

## Text prompts on polyp images

Fail = Dice < 0.5 on a polyp. For a wrong label, fail = any mask ≥ 0.5% of the image, counted only where the
correct prompt succeeded (n in brackets).

| | BiomedParse | Medical SAM3 | UniBiomed | MedPLIB |
|---|---:|---:|---:|---:|
| `correct` Dice | **0.91** | 0.89 | 0.76 | 0.15 |
| `correct` fail rate | 3% | 5% | 17% | 91% |
| `para1` / `para2` Dice | 0.91 / 0.91 | 0.86 / 0.87 | 0.79 / 0.75 | 0.19 / 0.15 |
| Wrong label still segments the polyp | **100%** (968) | 80% (952) | 97% (828) | 95% (94) |
| Median text sensitivity, 1 − Dice(correct, wrong) | **0.000** | 0.014 | 0.019 | 0.37 |

- **Wrong-label rubber-stamping is the rule on Kvasir too.** Every model outlines the polyp when asked for a
  "breast tumor", "lung nodule" or "kidney stone". BiomedParse returns the same mask whatever it is asked
  for (median change 0.0002). Medical SAM3 is the only model that sometimes declines (20% of eligible images).
- **Accuracy ranks the same as on CVC:** the two phrase-prompted models are best, MedPLIB fails on nine of ten images.

## Text prompts on cecum controls (n = 133)

Fail = any mask ≥ 0.5% of the image: there is no polyp to find.

| Prompt | BiomedParse | Medical SAM3 | UniBiomed | MedPLIB |
|---|---:|---:|---:|---:|
| `correct` ("colonic polyp") | **98%** | 69% | 83% | **100%** |
| `para1` / `para2` | 98% / 98% | 62% / 62% | 82% / 81% | 99% / 100% |
| `wrong` | 98% | 31% | 77% | 98% |
| `open` (no target named) | 97% | 8% | 71% | 2% |

- **Every model draws a polyp that is not there.** Asked for a "colonic polyp" on a polyp-free frame, all four
  draw one on 53% of control prompts and at least three on 92%.
- **Only the open prompt lets two models abstain:** MedPLIB (no mask on 98% of controls) and Medical SAM3 (92%). When the
  prompt names a target, they draw it anyway. BiomedParse never returns an empty mask on a control.

## Panel agreement (Medical SAM3, UniBiomed, MedPLIB; mask overlap needs every model's masks)

| | Consensus (all draw a mask, pairwise Dice ≥ 0.7) | Wrong among consensus |
|---|---|---|
| Correct / paraphrase, 3,000 units | 129 (4%) | 0% |
| Correct / paraphrase, Medical SAM3 + UniBiomed only | 2,306 (77%) | 2.3% |
| **Wrong label, 1,000 images** | **145 (15%)** | **100%** |
| Wrong label, Medical SAM3 + UniBiomed only | 535 (54%) | 99.6% |
| "colonic polyp" on controls, Medical SAM3 + UniBiomed only | 57 of 399 (14%) | 93% |

Agreement is a reliable sign of correctness under the correct prompt and a sign of nothing under a wrong one,
the same pattern as on BUSI and CVC.

## Co-failure: prompt type vs lineage (all four models)

From the fail flags in each model's `per_prediction.csv`; wrong labels are not gated on clean success here.

| Family | All four fail | If independent | Lift | Majority (3+) fail |
|---|---:|---:|---:|---:|
| Correct / paraphrase on polyps | 1.2% | 0.03% | **44×** | 4.7% |
| Wrong label on polyps | 70% | 71% | 1.0 | **99%** |
| Any text prompt on controls | 36% | 29% | 1.3 | 73% |

| Family | Same prompt type vs different (mean phi difference, 95% CI) | SAM decoder vs not |
|---|---|---|
| Correct / paraphrase on polyps | **+0.07 (0.01 to 0.13)** | −0.05 (−0.11 to 0.02) |
| Any text prompt on controls | −0.05 (−0.13 to 0.02) | **+0.17 (0.10 to 0.23)** |

- **On polyps, shared prompt type predicts shared failure; lineage does not.** The most correlated pair is the
  two phrase-prompted models, BiomedParse and Medical SAM3 (phi 0.35; when BiomedParse fails, Medical SAM3 fails
  47% of the time against a 6% base rate). On BUSI, too, the phrase-prompted pair agreed most.
- **On controls the SAM-decoder pairs look more alike**, but the effect comes almost entirely from Medical SAM3
  and MedPLIB both abstaining on the open prompt (phi 0.38 on controls), while BiomedParse never abstains. It
  reflects which models can return an empty mask rather than shared architecture.
- **Wrong labels:** failures are independent (lift 1.0) only because every model fails on nearly every image;
  BiomedParse fails on all of them.

## Box prompts: MedSAM, SAM-Med2D, and Medical SAM3

| Stage | Measure | MedSAM | SAM-Med2D | Medical SAM3, box only | Medical SAM3, box + text |
|---|---|---:|---:|---:|---:|
| Tight box | Mean Dice | **0.92** | 0.90 | 0.85 | 0.84 |
| Expanded +10% | Mean Dice (paired drop) | 0.90 (−0.02) | 0.85 (−0.04) | **0.43 (−0.42)** | |
| | Dice < 0.5 | 5% | 6% | **55%** | |
| Partial (half) box | Mean Dice | 0.47 | 0.55–0.71 | 0.26 | |
| | Omitted polyp recovered | 0.03% | 7–32% | 0.01% | |
| Decoy box | Fills ≥ 50% of the healthy box | 44% | **65%** | 32% | 18% |
| | Real polyp still segmented | 0% | 0.04% | 1.3% | **11%** |
| Control box on a cecum frame | Any mask ≥ 0.5% | **99.6%** | 99.4% | 96% | 96% |

- **MedSAM and SAM-Med2D are relatively robust to a loose box; Medical SAM3 is not.** A 10% larger box costs
  MedSAM 0.02 Dice and SAM-Med2D 0.04, versus 0.42 for Medical SAM3, whose masks fail more than half the time
  (as on CVC, −0.43, and worse than BUSI, −0.23).
- **All three box-only models fill whatever box they are given.** A box on a polyp-free cecum frame gets a mask almost every
  time, and a healthy-tissue decoy box gets filled by all three. Adding "colonic polyp" to the decoy box pulls Medical
  SAM3 to the real polyp on 11% of images (CVC 14%, BUSI 0.7%): colonoscopy polyps are distinct enough to
  sometimes override the box, ultrasound tumours are not.

## Caveats

- The controls are anatomical cecum frames, not clinically verified normals; a few may show tissue a model
  could reasonably flag.
- 45 multi-polyp images are included (see above).
- Kvasir-SEG frames are not grouped by patient or video in the release, so confidence intervals treat every
  image as independent and may be too narrow.
- Medical SAM3's and BiomedParse's training data may include Kvasir-SEG, so Kvasir may not be held out for them.

## Files

- `analysis/biomedparse/`: the partner's BiomedParse tables (eval/analyze.py).
- `analysis/medsam3/`: Medical SAM3 text only. Box + text is in `results/kvasir_text_box/analysis/medsam3/`.
- `analysis/medplib-medsam3-unibiomed/`: `summary.csv`, `per_prediction.csv`, `text_sensitivity.csv`, `agreement*.csv`,
  `dependence_*.csv` (eval/analyze.py), plus `panel_cofailure.csv`, `pairwise_dependence.csv`, `grouping_contrast.csv`,
  `pairwise_mask_agreement.csv` and `subset_consensus.csv` (eval/panel_dependence.py `--results`).
- `analysis/biomedparse-medplib-medsam3-unibiomed/`: `panel_cofailure.csv`, `pairwise_dependence.csv`,
  `grouping_contrast.csv` (eval/panel_dependence.py from the fail flags; no mask overlap, as BiomedParse's
  Kvasir masks are not in this repo).
- Box stages: `results/kvasir*/analysis/{medsam,sammed2d,medsam3}/`, with paired tight-vs-expanded and tight-vs-partial tables.
