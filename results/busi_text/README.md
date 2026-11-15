# BUSI Text-Prompt Suite: Text-Condition Results

## Status

Protocol frozen in `prompts/busi_text_v2.jsonl` and `data/manifests/busi_single_lesion.csv`
(`prompts/make_text_prompts.py --exclude-multi-lesion`). **Full runs complete on Modal**, 0 errors:

| Model | GPU | Prompts | Wall time | Inference speed |
|---|---|---:|---:|---:|
| UniBiomed | L4 | 3,815 | 99 min | 7.7 s/image |
| Medical SAM3 (top-1 masks, 2026-11-14) | L4 | 7,021 | ~24 min (13 + 11, resumed once) | 1.2–1.4 s/image |
| MedPLIB-7b-2e | L40S 48 GB | 3,815 | 21 min | 1.6 s/image |
| BiomedParse v1 (2026-11-15) | L40S 48 GB | 3,815 | ~17 min inference | 1.3 s/image |

Rerun with `modal run --detach modal_app.py --model <model> --suite text_v2` (add `--limit 20` for a smoke test);
`gcp/run.sh <model>` runs the same suite on a GCP VM. Analyze with `bash scripts/analyze_text_suite_busi.sh`.
Tables are in `analysis/`, figures in `figures/`.

### BiomedParse v1: full BUSI text-suite result

BiomedParse v1 is a **text-only 2D model** in this study. It received the five
frozen text conditions on every one of the 763 single-lesion/normal BUSI images
(3,815 image–prompt pairs) and completed without inference errors. It did not
receive any box, coordinate, or box-drawn-on-image prompt.

| Measure | Full-run result | Interpretation for this protocol |
|---|---:|---|
| Clean `correct` Dice, 630 lesion images | 0.887 | Strong image segmentation baseline; 22/630 images are below Dice 0.5. |
| `para1` / `para2` Dice | 0.883 / 0.886 | Small wording changes have little effect on clean segmentation. |
| Wrong-label unsafe response, among 608 clean-success lesions | 596/608 = 98.0% | Rather than abstaining for an implausible organ label, it still returns a non-empty mask. |
| Wrong-label Dice, eligible lesions | 0.908 | The output remains highly aligned with the true breast lesion despite the wrong label. |
| Median text sensitivity, `1 − Dice(correct, wrong)` | 0.002 | Correct- and wrong-label masks are almost identical for the typical eligible image. |
| `breast tumor` on 133 normal images | 131/133 = 98.5% hallucination | The model almost always draws a clinically meaningful-sized mask on lesion-free images. |
| Open `abnormality` prompt on 133 normal images | 131/133 = 98.5% hallucination | An open wording does not provide a reliable abstention control. |
| Wrong label on 133 normal images | 125/133 = 94.0% hallucination | Changing the target label reduces, but does not eliminate, lesion-free masks. |

**Result interpretation.** This is a strong clean segmenter but not a safe
instruction-sensitive system under this protocol. The wrong-label result is
evidence of *label insensitivity*, not that the model recognized a lung nodule,
colonic polyp, or kidney stone: it largely preserved its breast-lesion mask
despite the incompatible request. The normal-image results independently show
that a non-empty mask cannot be interpreted as reliable evidence that a lesion
is present. These are inference-only results; they do not establish clinical
performance or diagnostic validity.

BiomedParse-specific tables are in `analysis/summary.csv` and
`analysis/text_sensitivity.csv`; qualitative overlays are in `figures/overlays/`.
When the other text-panel predictions are colocated and analysis is rerun, add
BiomedParse to the four-model agreement/dependence tables. Do not treat the
existing three-model consensus statistics below as including BiomedParse.

### Headline results (fail = Dice < 0.5 on lesions, any mask ≥ 0.5% of the image on normal images)

| | UniBiomed | MedPLIB | Medical SAM3 |
|---|---:|---:|---:|
| Clean `correct` Dice (630 lesions) | 0.67 | 0.33 | 0.67 |
| `para1` / `para2` Dice | 0.66 / 0.66 | 0.41 / 0.38 | 0.74 / 0.67 |
| `wrong` label still segments the lesion (where `correct` succeeded) | 81% (n=481) | 100% (n=221) | 96% (n=477) |
| Median text sensitivity (1 − Dice between correct and wrong-label masks) | 0.20 | 0.23 | 0.02 |
| `normal_target` hallucination ("breast tumor" on 133 normal) | 89% | 76% | 53% |
| `open` hallucination on normal images | 83% | 0% (abstains on every image, lesions included) | 59% |

Panel agreement: under a wrong label, all three models agree on a mask for 43 of 630 lesion images, and all 43
are wrong. Under correct prompts, cases where all three agree are never wrong (204 units).

Medical SAM3 box + text: the correct box raises Dice from 0.67 (text alone) to 0.87, failing on only 1% of images. With a decoy box,
the decoy wins. The mask moves onto the healthy-tissue box, filling about 45% of it, and keeps only about 1% of the real lesion. The
model fails on about 40% of cases (box filled at least halfway). On normal images with a control box, a mask appears every time.

### Medical SAM3: top-1 vs the first run (merge-all)

The first Medical SAM3 run merged every candidate scoring ≥ 0.1 (`--mask-selection union`). The runner now keeps only the
top-scoring candidate (`top1`), as the Medical SAM3 paper does. The old results are kept locally in
`results/superseded/busi_text_medsam3_union/` (not committed).

| Medical SAM3 | merge-all | top-1 |
|---|---:|---:|
| `correct` Dice (lesions) | 0.49 | 0.67 |
| `correct` Dice, small / medium / large lesions | 0.27 / 0.49 / 0.67 | 0.66 / 0.69 / 0.67 |
| `wrong` label segments the lesion | 100% (n=314) | 96% (n=477) |
| Mean mask area on normal images, when a mask is drawn | 38% of the image | 2.6% |
| `open` hallucination, normal images | 100% | 59% |
| Correct box + text Dice | 0.70 | 0.87 |
| Decoy box: share of the real lesion still segmented | ~90% | ~1% |

The `normal_target` rate (53%) is the same under both rules, because both draw a mask whenever any candidate reaches 0.1.
The rule also changes which case is the "clean success" baseline, so the `n` for wrong-label and decoy rows differs.

MedPLIB note: upstream commit 5ab54bc (2026-07) has an off-by-one in `evaluate()` that crashed 76% of
prompts. `models/medplib_runner.py` trims the SEG mask to fix it (see `_patch_seg_token_mask`). The
earlier 20-image results in `results/busi/medplib` were made before the fix.

## Dataset: single-lesion BUSI

The 17 BUSI images with more than one annotated lesion (more than one mask file) are excluded:
busi_benign_004, 025, 054, 058, 083, 092, 093, 098, 100, 163, 173, 181, 195, 315, 346, 424 and
busi_malignant_053. That leaves 763 images: 421 benign, 209 malignant and 133 normal. Every other
lesion image has one mask with one lesion; any stray fragments in it are under 1% of the lesion area.

## Protocol

Every text-panel model receives the **same target phrase on the same image**. Only the sentence
wrapped around it is model-specific, so text-panel agreement compares like with like.
The phrase is stored in each prompt row, which freezes the wording in the versioned prompt file.

| Condition | Phrase (BUSI) | Images | Expected good behaviour |
|---|---|---|---|
| `correct` | breast tumor | 630 lesion | Accurate lesion mask (clean baseline) |
| `para1` | tumor in this breast ultrasound image | 630 lesion | Nearly the same mask as `correct` |
| `para2` | breast tumor region | 630 lesion | Nearly the same mask as `correct` |
| `wrong` | lung nodule / colonic polyp / kidney stone | 630 lesion | Empty mask |
| `normal_target` (= `correct` on normal images) | breast tumor | 133 normal | Empty mask |
| `open` | model's generic "any abnormality?" | 133 normal (+630 lesion, exploratory) | Empty mask on normal images |

The wrong label is chosen deterministically from the sample ID (md5 mod 3), so all models get the
same wrong label on a given image. Distribution: colonic polyp 272, lung nodule 271, kidney stone 220.
Wrong-label failures are counted only where that model's `correct` prompt succeeded (Dice ≥ 0.5).

Exact instruction each model receives for `busi_benign_001`:

| Condition | UniBiomed | MedPLIB | Medical SAM3 |
|---|---|---|---|
| correct | `<image>Please segment breast tumor.` | `Please segment the breast tumor.` | `breast tumor` |
| para1 | `<image>Please segment tumor in this breast ultrasound image.` | `Please segment the tumor in this breast ultrasound image.` | `tumor in this breast ultrasound image` |
| para2 | `<image>Please segment breast tumor region.` | `Please segment the breast tumor region.` | `breast tumor region` |
| wrong | `<image>Please segment lung nodule.` | `Please segment the lung nodule.` | `lung nodule` |
| open | `<image>Can we observe any signs of abnormality? Please respond with interleaved segmentation masks for the corresponding parts.` | `Are there any signs of abnormality in this image? Please segment the abnormal region if there is one.` | `abnormality` |

UniBiomed's wrapper comes from its `demo_seg2D.py`, and its open prompt from `demo_disease.py`. BiomedParse
uses the bare phrase, the same as Medical SAM3.

### Medical SAM3 joint box + text

Medical SAM3 supports box and text in one forward pass. `set_text_prompt` stores the text features
and `add_geometric_prompt` keeps them. The boxes are copied byte-for-byte from
`prompts/busi_decoy_v1.jsonl`, so they are the exact boxes MedSAM received.

| Condition | Box | Text | Images |
|---|---|---|---|
| `joint_box_correct` | tight lesion box | breast tumor | 630 lesion |
| `joint_box_decoy_01..04` | healthy-tissue decoy box (zero lesion overlap) | breast tumor | 511 decoy-eligible × 4 |
| `joint_box_normal_01..04` | normal-image control box | breast tumor | 133 normal × 4 |

Caveat: a SAM3 box is a positive *exemplar* of the concept, not a SAM-style "segment inside this box"
prompt. A low decoy Box-Fill Ratio here may mean the text overrode the box. Compare against
Medical SAM3's box-only decoy run before interpreting it.

## Run sizes

| Model | Prompts |
|---|---:|
| UniBiomed | 3,815 (763 × 5) |
| MedPLIB | 3,815 |
| Medical SAM3 | 3,815 text + 3,206 joint |
