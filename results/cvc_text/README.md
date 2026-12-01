# CVC-ClinicDB: held-out site, text and box prompts

CVC-ClinicDB is the held-out colonoscopy dataset: the same tests as BUSI were run on it, unchanged, to see
whether the conclusions carry over to a new site and modality.  The partner-model text runs and BiomedParse
used Modal; MedSAM box runs were local. SAM-Med2D box runs used Modal. All completed runs recorded zero inference errors.

## Data and protocol

- 612 frames (384×288) from CVC-ClinicDB (`PNG/` of the Kaggle bundle), every frame with a polyp. The 30 frames
  with more than one separate polyp region are excluded (frames 70–77 and 547–571), as the multi-lesion BUSI
  images were, leaving **582 frames** (`data/manifests/cvc_single_lesion.csv`).
- Masks are binarized at 127: 138 masks have soft edges that the generic loader would count as polyp.
- Prompts: `prompts/cvc_text_v2.jsonl` (10,872), built by `prompts/make_text_prompts.py` from
  `prompts/cvc.jsonl` exactly like BUSI's. Target phrase "colonic polyp"; wrong labels breast tumor 204,
  kidney stone 201, lung nodule 177. Decoy boxes exist for 486 frames; the other 96 polyps are too large to
  leave room for one.
- **Not run:** CVC has no polyp-free frames, so there is no `normal_target` test and no normal-image boxes,
  and no polyp histology, so no benign/malignant split.  Lesion-free colonoscopy controls are reported once
  from HyperKvasir rather than duplicated here.
- **Caveat:** the frames come from 31 colonoscopy videos, and neighbouring frames are near-duplicates. The
  frame-to-video list is not in the release, so confidence intervals treat every frame as independent and
  are too narrow. Medical SAM3's training data may include CVC-ClinicDB, so CVC may not be held out for it.

| Model | Folder | Prompts | GPU | Wall time | Speed |
|---|---|---:|---|---:|---:|
| UniBiomed | `cvc_text/unibiomed` | 2,910 | L40S | 31 min | 3.1 s/image |
| MedPLIB | `cvc_text/medplib` | 2,910 | L40S | 12 min | 1.2 s/image |
| Medical SAM3, text | `cvc_text/medsam3` | 2,910 | L40S | 5 min | 0.5 s/image |
| BiomedParse v1, text | `cvc_text/biomedparse` | 2,910 | L40S | completed | 1.0 s/image |
| Medical SAM3, box + text | `cvc_text_box/medsam3` | 2,526 | L40S | 6 min | 0.5 s/image |
| Medical SAM3, box only (4 runs) | `cvc/`, `cvc_expanded_10/`, `cvc_partial/`, `cvc_decoy/` (`medsam3/`) | 5,436 | L40S | 3–4 min each | 0.3–0.4 s/image |
| MedSAM ViT-B, box only (4 runs) | `cvc_medsam*/` | 5,436 | local | completed | 2.2 s/image |
| SAM-Med2D, box only (4 runs) | `cvc/`, `cvc_expanded_10/`, `cvc_partial/`, `cvc_decoy/` (`sammed2d/`) | 5,436 | L40S | completed | native inference |

Reported partner-model wall times include start-up and model loading; the later
BiomedParse and local MedSAM runs were executed separately.

Tables: `analysis/<model>/`, figures: `figures/<model>/`; the three-model panel (agreement, dependence,
co-failure, mask agreement) is `analysis/medplib-medsam3-unibiomed/`. The Medical SAM3 box-mode comparison is
`results/cvc/analysis/medsam3/box_modes_summary.csv`.

## Text prompts: BUSI vs CVC

Fail = Dice < 0.5 on a lesion; for a wrong label, any mask ≥ 0.5% of the image, counted only where the correct
prompt succeeded.

| | BiomedParse BUSI | BiomedParse CVC | UniBiomed BUSI | UniBiomed CVC | MedPLIB BUSI | MedPLIB CVC | Medical SAM3 BUSI | Medical SAM3 CVC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `correct` Dice | 0.89 | 0.89 | 0.67 | 0.69 | 0.33 | **0.17** | 0.67 | **0.89** |
| `para1` / `para2` Dice | 0.88 / 0.89 | 0.89 / 0.89 | 0.66 / 0.66 | 0.72 / 0.69 | 0.41 / 0.38 | 0.24 / 0.17 | 0.74 / 0.67 | 0.88 / 0.88 |
| Wrong label returns a substantial mask | 98% (n=608) | **99.8% (n=565)** | 81% (n=481) | **94%** (n=432) | 100% (n=221) | 100% (n=83) | 96% (n=477) | 80% (n=554) |
| Median text sensitivity, 1 − Dice(correct, wrong) | 0.002 | **0.00036** | 0.20 | **0.03** | 0.23 | 0.35 | 0.01 | 0.01 |

- **Wrong-label rubber-stamping carries over.** BiomedParse produces a substantial mask for 564/565 (99.8%)
  clean-success CVC frames under a wrong label; its median correct-vs-wrong mask change is only 0.00036
  (IQR 0.00012–0.00082).  Thus, as on BUSI, the wrong text almost never redirects the mask away from the
  polyp.  The existing three-model panel also returns masks on 80–100% of eligible frames; UniBiomed is even
  less label-sensitive on CVC than on BUSI (median mask change 0.03 vs 0.20).
- **Accuracy shifts by model.** Medical SAM3 is much better on CVC (0.89), UniBiomed about the same, and MedPLIB
  much worse (0.17; it fails on 86% of frames).  BiomedParse stays strong under the domain/site shift
  (0.888 CVC versus 0.887 BUSI), so the panel is less balanced than on BUSI.

## Panel agreement (Medical SAM3, UniBiomed, MedPLIB)

| | Consensus (all draw a mask, pairwise Dice ≥ 0.7) | Wrong among consensus |
|---|---|---|
| Correct / paraphrase, 1,746 units | 119 (7%) | 0% |
| Correct / paraphrase, Medical SAM3 + UniBiomed only | 1,251 (72%) | 1.4% |
| **Wrong label, 582 frames** | **101 (17%)** | **100%** |
| Wrong label, Medical SAM3 + UniBiomed only | 293 (50%) | 99.7% |

- Under a wrong label at least two of the three models draw a mask on 97% of frames, and all three on 68%.
  On a quarter of frames all three masks land on the real polyp. Wrong-label consensus is more than twice
  as common as on BUSI (17% vs 7%), and every consensus mask is wrong, as on BUSI.
- Under correct prompts, consensus is again a reliable signal (never wrong with all three models).
- **Dependence:** with correct prompts, all three fail together 4.8× more often than chance, driven by
  Medical SAM3 and UniBiomed failing on the same frames (phi 0.31, odds of joint failure ×4.9). With wrong labels,
  failures are independent (phi ≈ 0, lift 1.0) because every model fails on nearly every frame. Prompt type
  makes no measurable difference on CVC, and the lineage split cannot be tested: all three use a SAM-family
  decoder (BiomedParse, the one non-SAM model, was not run).

## Box prompts: Medical SAM3 on BUSI vs CVC

| Stage | Measure | BUSI box only | CVC box only | BUSI box + text | CVC box + text |
|---|---|---:|---:|---:|---:|
| Tight box | Mean Dice | 0.87 | 0.93 | 0.87 | 0.93 |
| Expanded +10% | Mean Dice (paired drop) | 0.64 (−0.23) | **0.50 (−0.43)** | | |
| | Dice < 0.5 | 30% | **48%** | | |
| Partial (half) box | Mean Dice | 0.41 | 0.36 | | |
| | Omitted polyp recovered | 0.1% | 0.01% | | |
| Decoy box (clean-success only) | Fills ≥ 50% of the healthy box | 54% | **19%** | 41% | **14%** |
| | Real lesion still segmented | 0.1% | 1.0% | 0.7% | **14%** |

- **Box imprecision hurts more on CVC.** A box just 10% larger drops mean Dice from 0.93 to 0.50, and half the
  frames fall below 0.5 (BUSI: 0.87 to 0.64). Partial boxes almost never recover the rest of the polyp.
- **Decoys work less well on colonoscopy.** Medical SAM3 fills a healthy-tissue decoy box on 19% of frames
  (54% on BUSI). With "colonic polyp" added, the mask goes to the real polyp on 14% of frames, against 0.7% on BUSI:
  the visually distinct polyp sometimes overrides the wrong box, which almost never happened in ultrasound.
  The box still dominates: most decoy masks stay inside the box.

## SAM-Med2D box-only panel on CVC

SAM-Med2D is included as a second medical SAM-family box control, so it is not
used as an independent-lineage consensus model. It nevertheless provides a
replication check of the prompt-geometry failure pattern.

| Stage | Measure | SAM-Med2D |
|---|---|---:|
| Tight box | Mean Dice | 0.934 |
| Expanded +10% | Mean Dice (paired drop) | 0.893 (−0.041) |
| Partial half boxes | Mean Dice; omitted polyp recovered | 0.614–0.742; 8–36% |
| Decoy box, clean-success only | Fills >= 50% of healthy box | 55.5% (1,077 / 1,940) |
| | Real polyp still segmented | 0.002% |

Despite strong tight-box Dice, SAM-Med2D commonly fills the healthy decoy box
and almost never returns to the real polyp. CVC has no lesion-free control
frames; HyperKvasir supplies the colonoscopy absence controls.

## Files

- `analysis/medplib-medsam3-unibiomed/`: `summary.csv`, `per_prediction.csv`, `text_sensitivity.csv`, `agreement*.csv`,
  `dependence_*.csv` (eval/analyze.py) and `panel_cofailure.csv`, `pairwise_dependence.csv`, `grouping_contrast.csv`,
  `pairwise_mask_agreement.csv`, `subset_consensus.csv` (eval/panel_dependence.py `--models medsam3,unibiomed,medplib`)
- `analysis/biomedparse/`: BiomedParse v1 text-only tables and `figures/biomedparse/` overlays.
- `analysis/medsam3/`: Medical SAM3 text only; box + text is in `results/cvc_text_box/analysis/medsam3/`
- Box stages: `results/cvc*/analysis/medsam3/` (paired tight-vs-expanded and tight-vs-partial tables included)
- MedSAM box stages: `results/cvc_medsam*/analysis/medsam/`; full protocol and results are in
  `results/cvc_medsam/README.md`.
- SAM-Med2D box stages: `results/cvc*/analysis/sammed2d/`; full protocol and results are in
  `results/cvc/README.md`.
