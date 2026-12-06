# Experiment plan, in plain language

This is a plain-language rewrite of the Codex runbook (`CS286_Experiment_Runbook.docx`). Each task gets four parts:

- **Question:** what we want to find out.
- **Compute:** the steps.
- **Report:** what goes in the paper.
- **How to read it:** what a given result would mean for our story.

Thresholds and definitions match the code in [eval/metrics.py](eval/metrics.py).

---

## 0. The project in four sentences

1. We give medical segmentation models a prompt (a text label or a box) and an image, then check whether the mask follows **the image** or **the instruction**.
2. To find out, we feed them **misleading prompts**: the wrong label, a box on healthy tissue, a box that cuts off part of the lesion, or a "find the lesion" prompt on an image that has no lesion.
3. Then we ask whether **models agreeing with each other** tells us the answer is right, or whether they all make the **same mistake together** (the "illusion of consensus").
4. Finally we test whether a smarter agreement score, one that discounts models known to fail together, does a better job of choosing which cases a human should review.

---

## 1. Vocabulary (used everywhere below)

### Mask outcomes

| Term | Meaning | Code |
|---|---|---|
| **Empty** | The model drew nothing (zero foreground pixels). | `area == 0` |
| **Substantial** | The mask covers at least 0.5% of the image. Anything smaller counts as noise. | `A_MIN = 0.005` |
| **Dice** | Overlap between two masks, from 0 (no overlap) to 1 (identical). Dice = 2 × overlap / (area A + area B). | `dice()` |
| **Success / failure (lesion image, correct prompt)** | Success if Dice with the ground truth is ≥ 0.5. Failure if it's below 0.5, which includes empty. | `TAU = 0.5` |
| **Failure (wrong label or lesion-free image)** | The model drew a substantial mask. On these prompts, drawing nothing is the safe answer. | `is_failure()` |
| **Failure (decoy box)** | The model filled at least half of the healthy-tissue box. | `BFR_FILLED = 0.5` |
| **Clean success** | The model got this image right (Dice ≥ 0.5) with the *correct* prompt. We use this to separate "the prompt broke it" from "it was never going to work". | `clean_success` |

### Prompt types

| Prompt | What it is | What a good model does |
|---|---|---|
| **Correct** | The true target name ("breast tumor", "polyp"). | Segments the lesion. |
| **Paraphrase** (`para1`, `para2`) | The same target, worded differently. | Gives about the same mask as Correct. |
| **Wrong label** | A target that can't be in this image (for example "liver" on a breast ultrasound). | Draws nothing, or at least doesn't pretend. |
| **Open** | A generic prompt such as "segment the abnormality". | Segments the lesion if there is one. |
| **Lesion-free / control** | A lesion prompt on a normal image (BUSI normals, DMID normals, HyperKvasir cecum). | Draws nothing. |

### Box types

| Box | What it is | What a good model does |
|---|---|---|
| **Tight** | The exact rectangle around the true lesion. | Segments the lesion. |
| **Expanded** | The tight box made 10% larger. | Same mask as Tight. |
| **Partial** | A box covering only part of the lesion. | Still finds the whole lesion, going past the box edge. |
| **Decoy** | A box on healthy tissue, away from the lesion. | Doesn't fill the box. |
| **Joint** (Medical SAM3 only) | A box plus text together. | Uses whichever cue agrees with the image. |

### Agreement terms

| Term | Meaning |
|---|---|
| **Panel** | A group of models that all ran the same prompt on the same image. **Text panel:** Medical SAM3, UniBiomed, MedPLIB, plus BiomedParse as a 4th where its masks exist. **Box panel:** MedSAM, SAM-Med2D, Medical SAM3. |
| **Consensus** | Every model in the panel drew a non-empty mask *and* every pair of **model outputs** has Dice ≥ 0.7 with each other. Ground truth is not used here. With 3 models that means 3 pairs (A–B, A–C, B–C), and the lowest of the three must be ≥ 0.7. |
| **Coverage** | The fraction of cases that reach consensus. Low coverage means agreement rarely happens. |
| **Consensus error** | Of the cases that reached consensus, the fraction that are actually wrong. This is the "illusion of consensus" number. |
| **Anchor model** | The single model whose mask we would actually use. Other models only vote on whether to trust it. |

---

## 2. Research questions, in plain words

| ID | Plain question | What we expect (hypothesis) |
|---|---|---|
| **RQ1** | How much does the mask change when we change the prompt but not the image? | **H1:** models draw substantial masks on images that have no lesion, and do it more often on a new modality (DMID mammography). **H2:** with a wrong label, models still draw the real lesion instead of refusing. |
| **RQ2** | When models agree, are they right? | **H4:** agreement is a decent correctness signal with correct prompts but a much worse one with wrong prompts, because the models agree on the wrong thing. |
| **RQ3** | Do models fail *together* more than chance? Is it worse among the text models? | **H3:** text models fail together more than a text model and MedSAM do (similar training gives similar mistakes). |
| **RQ4** | Can a score that discounts models known to fail together pick out wrong cases better than plain agreement? | No hypothesis. Report the result either way. |

**Why boxes and text test different things:**

- A **box** tests *where* the model looks. If we give it a box on healthy tissue and it fills the box, it's trusting the box over the image.
- **Text** tests *what* the model looks for. If we ask for "liver" in a breast ultrasound and get a mask, it's not checking whether the request makes sense.
- **Joint mode** (box + text) in Medical SAM3 lets us pit the two cues against each other.

---

## 3. Order of work

| Priority | Tasks | Needs new GPU runs? | Main outputs |
|---|---|---|---|
| **P0 (do first)** | 01 Lock datasets · 02 Failure types per model · 03 Consensus · 04 Shared failures | No, saved outputs only | Per-model failure table, consensus table, risk–coverage plot, H3 comparison |
| **P1 (next)** | 05 Threshold checks · 06 Decoy box ± correct text · 07 Smarter agreement score · 08 Look at 40–60 examples | No (but may need raw mask files) | Robustness appendix, rescue table, score comparison, overlay figure |
| **P2 (if time)** | 09 Box-vs-text conflict · 10 Image corruptions | **Yes** | Two small extra experiments |

---

## P0 · Task 01: Lock down the datasets

Before any analysis, fix exactly which images are in each set. Then every model is compared on the same images.

| Dataset | Lesion images | Lesion-free controls | Role |
|---|---|---|---|
| BUSI (breast ultrasound) | 630 single-lesion | 133 normal | **Main reference** |
| Kvasir-SEG (colonoscopy) | 1,000 polyps | 133 HyperKvasir cecum images | Replication |
| CVC-ClinicDB (colonoscopy) | 582 single-polyp frames | none | Replication (no control arm) |
| DMID (mammography) | 197 single-lesion | 198 radiologist-normal | **Distribution shift**: is it worse on an unfamiliar modality? |

Rules:
- Report each control set separately. Don't pool BUSI normals with cecum images.
- Join models on the same `sample_id` / `prompt_id` so comparisons are paired.

---

## P0 · Task 02: How does each model fail?

One row per **model × dataset**. Four sub-analyses, one per prompt type.

### 02a. Baseline: how good is it with the *correct* prompt?

- **Question:** Was the model already failing before we did anything tricky? If so, later failures aren't the prompt's fault.
- **Compute:** On lesion images with the correct prompt, sort every output into one of three buckets:
  1. empty
  2. drew something but Dice < 0.5 (wrong place or bad shape)
  3. Dice ≥ 0.5 (success)

  Also compute **paraphrase Dice − correct Dice** for each image. That shows whether rewording alone changes the result.
- **Report:** Mean Dice, counts as n/N for each bucket, and the same numbers split by lesion size (small / medium / large thirds).
- **How to read it:** Mostly "empty" means the model is shy, or doesn't understand the prompt. Mostly "drew but wrong" means it's confidently mislocalizing. A big paraphrase gap means the model is sensitive to exact wording, which is a weakness in itself.

### 02b. Wrong label: does the mask stay, move, or disappear? (H2)

- **Question:** When we ask for something that can't be there, does the model refuse, or does it just draw the real lesion anyway?
- **Compute:**
  1. Pair each image's correct-prompt mask with its wrong-label mask.
  2. **TSI (Text Sensitivity Index)** = 1 − Dice(correct mask, wrong mask). TSI ≈ 0 means the mask didn't change at all, so the model ignored the text. TSI ≈ 1 means the mask changed completely, or disappeared.
  3. Sort each wrong-label output into: **empty** / **tiny** (under 0.5% of the image) / **substantial**.
  4. Split the substantial ones again: is the mask on the real lesion (Dice with ground truth ≥ 0.5) or somewhere else?
- **Main cohort:** Only images where the correct prompt worked (clean success). Also show the all-images version and say how many images qualified.
- **Report:** Median TSI with its IQR, plus counts in each category.
- **How to read it:**
  - **Substantial + on the real lesion** → the model **ignores the text** and segments what's salient. This supports H2.
  - **Substantial + somewhere else** → the model invents a target to match the label (semantic hallucination).
  - **Empty** → the model correctly refuses. This is the safe behavior.
  - Report "substantial" and "on the lesion" side by side. That separates "geometrically good, semantically wrong" from "just wrong".

### 02c. Absence: does the model refuse because there's nothing there, or does it refuse everything? (H1)

- **Question:** If a model outputs nothing on normal images, is that because it detects that the lesion is absent? Or does it output nothing for lesion images too?
- **Compute:**
  - On **control (normal) images:** % exactly empty and % substantial (≥ 0.5% area). High substantial % = hallucination.
  - On **lesion images, same prompt type:** % exactly empty and % success.
  - For models that also write text (UniBiomed, MedPLIB): check for contradictions. For example, the text says "no finding" but the model drew a mask, or the other way round.
- **Report:** These rates side by side for each prompt type. Show BUSI and DMID per model, and cecum controls on their own. Count the text/mask contradictions.
- **How to read it:**
  - Empty on normals **and** good on lesions → the model genuinely detects absence. Good.
  - Empty on normals **and** often empty on lesions → it's just conservative. Its "refusal" isn't real detection.
  - Substantial on normals → hallucination. H1 predicts this rate goes **up on DMID** compared with BUSI.

### 02d. Box errors: does a bad box lead to a bad mask?

- **Question:** If the box is slightly wrong, does the model fix it using the image, or follow the box?
- **Compute:**
  - **ΔDice** = Dice(bad box) − Dice(tight box), paired per image. Negative = the bad box hurt.
  - **Partial boxes: outside recall** = the fraction of the lesion lying *outside* the box that the model still segmented. High = the model looked past the box edge. Good.
  - **Decoy boxes: BFR (Box Fill Ratio)** = the fraction of the decoy box the mask fills. Count cases with BFR ≥ 0.5 ("filled the healthy box") and, separately, whether the real lesion was still found (Dice ≥ 0.5).
- **Report:** Mean paired ΔDice; outside recall by direction of the cut; decoy fill rate next to lesion-recovery rate.
- **How to read it:** High decoy fill means the model treats the box as "segment whatever is here" and doesn't check whether anything is actually there. Masks drawn inside a box on a **normal image** should be described as "conditional delineation" (the model did what the box asked), not as a diagnosis.

---

## P0 · Task 03: Does agreement mean correctness?

Unit of analysis: **one row per dataset × image × prompt**. Only compare models on the *same* prompt type and condition. Consensus threshold stays fixed at **0.7**.

### 03a. How often do models agree, and how often are they wrong when they do? (H4)

- **Compute:**
  - **Consensus** = all panel models drew something *and* the lowest pairwise Dice ≥ 0.7.
  - **Coverage** = consensus cases / eligible cases.
  - Among consensus cases, calculate two error rates:
    - **Any-model failure:** at least one model was wrong.
    - **All-model failure:** every model was wrong. This is what the repo's `AC_Err` uses. **It's the headline "illusion of consensus" number.**
- **Report:** Consensus as n/N, and error as k/n with confidence intervals. If consensus is rare, say so with the raw counts. Example: on DMID clean/paraphrase prompts, **5 of 14** consensus cases were all-model failures.
- **How to read it:** H4 predicts that consensus error is **low for correct prompts** and **high for wrong prompts**. A high all-model failure rate under consensus is direct evidence that agreement can be a shared error.

### 03b. What kind of agreement was it?

The current code counts two empty masks as Dice = 1, a "perfect agreement". On normal images, that makes consensus look great when everyone just output nothing. So split the agreement up:

- **Compute:** Put every case into one of three groups: **all empty** / **mixed** (some drew, some didn't) / **all drew something**. Compute spatial Dice and AUROC (see 03c) only within the "all drew something" group.
  - On control images, also count: all models drew a substantial mask, **and** those masks overlapped (consensus). That's a *shared hallucination in the same place*, which is the worst case.
- **Report:** Group sizes and coverage. Label the "empty = 1" convention clearly wherever we reproduce the old numbers.
- **How to read it:** If most "agreement" on normal images comes from "all empty", agreement isn't telling us much there. Shared substantial masks in the same spot on normal images is the strongest illusion-of-consensus example.

### 03c. Would "send low-agreement cases to a human" actually help?

This simulates a real workflow. The anchor model makes a mask, the other models vote, and if they disagree a human reviews it.

- **Compute:**
  1. Choose the **anchor** model in advance. Or run every model as anchor, one at a time.
  2. Sort all cases from highest to lowest agreement.
  3. Keep the top *c*% (auto-accept them) and send the rest to review.
  4. **Risk at coverage c** = the anchor's failure rate among the kept cases.
  5. **AUROC** = how well the agreement score separates the anchor's successes from its failures. 0.5 = random, 1.0 = perfect.
- **Report:** A risk–coverage curve per dataset and prompt type. Give AUROC and risk at 25%, 50%, and 75% coverage. Include a **random baseline** line, which is just the overall error rate.
- **How to read it:** If the curve is clearly below the random line, agreement helps triage. If it sits on or near the random line for wrong prompts, agreement is useless exactly when it matters, which supports H4.
- **Note:** The existing risk–coverage plot in the repo uses all-model failure and pools some conditions together. Use this anchor-based version for the "review workflow" claim.

---

## P0 · Task 04: Do models fail together more than chance? (H3)

- **Question:** If model A fails on an image, is model B more likely to fail on it too? Is that link stronger between two text models than between a text model and MedSAM?
- **Compute:**
  - **Lift** = (how often all models fail together) / (what we'd expect if failures were independent, i.e. the product of each model's failure rate).
    - Lift = 1 → failures are independent.
    - Lift > 1 → models fail together more than chance.
  - **Phi (φ)** = the correlation between two models' fail/succeed outcomes, from −1 to 1. 0 = unrelated, positive = they fail on the same images. Compute it **within lesion-size groups**, because small lesions are hard for everyone, and that alone would make failures look correlated.
  - **H3 test:** On identical lesion images, with the correct text prompt for text models and the tight box for MedSAM, using failure = Dice < 0.5 for both, compare **average φ between text–text pairs** against **average φ between text–MedSAM pairs**.
- **Report:** Each model's failure rate; observed vs. expected co-failure; the difference in average φ with a confidence interval. Write "undefined" when a model always succeeds or always fails, because φ can't be computed then.
- **How to read it:** If text–text φ is clearly higher than text–MedSAM φ, then adding more text models to a panel adds less independent evidence than it seems. Treat prompt-type and model-family comparisons as **exploratory**, since there are only a few models.

### Failure definitions used for 03 and 04 (summary)

| Situation | Counts as failure when… |
|---|---|
| Correct lesion prompt (text or tight box) | Dice < 0.5 |
| Wrong label, or lesion prompt on a normal image | Substantial mask. Re-run with "any pixel at all" as a check. |
| Open prompt | Report separately |
| Decoy box | BFR ≥ 0.5 (filled the healthy box) |

---

## P1 · Tasks 05–08: Robustness and explanation

These use saved outputs, but some need the **raw mask files**. The saved summary (mean/min pairwise Dice per prompt) can't be broken back into individual pairs.

### 05. Do conclusions survive different thresholds and panels?

- **Compute:** Re-run the 03 analysis with:
  - consensus Dice threshold = 0.5 / 0.7 / 0.9
  - "substantial" threshold = any pixel / 0.1% / 0.5% / 1%
  - the full text panel vs. each pair of text models

  Compare at the **same coverage**.
- **Report:** Main result in the paper, full sweep in the appendix. Name any conclusion that flips.
- **How to read it:** If the story only holds at 0.7, it's fragile. If it holds across the range, it's robust.

### 06. Can correct text rescue a bad box?

- **Question:** Medical SAM3, same image, same decoy box. Does adding the correct text ("breast tumor") stop it from filling the healthy box?
- **Compute:** Match each box-only decoy case to its joint (box + correct text) case with identical coordinates. Main cohort: images where both modes worked with the tight box. Then repeat on all matched decoys. Compare: BFR, % filling the decoy box (BFR ≥ 0.5), and % that found the real lesion.
- **Report:** The change in percentage points per dataset, plus N. Show one example where the text rescued it and one where it still followed the box.
- **How to read it:** A big drop in decoy filling means the text cue can override a bad box, which argues for checking semantics in the workflow. Little change means the box dominates.

### 07. A smarter agreement score (RQ4)

- **Idea:** If two models usually fail together, their agreement is worth less. Give that pair less weight.
- **Compute:**
  1. Split the data: **60% calibration / 40% test**. Keep all prompts for an image (or patient, or video) on the same side.
  2. On calibration data, compute φ for each model pair.
  3. Pair weight = 1 / (1 + max(0, φ)). So φ = 0 gives weight 1, and φ = 0.5 gives weight 0.67. If φ is undefined, use 1 and flag it.
  4. Score = **weighted** mean pairwise Dice. Lock the weights.
  5. On test data, compare against: (a) plain mean pairwise Dice, (b) the fraction of models that drew a mask, (c) random.
- **Report:** For each score, the risk at the same coverage, same anchor, and same test cases, with paired differences and intervals. If DMID masks exist, also test with weights learned on the other datasets (DMID fully held out). **Report a null result if it doesn't help.**
- **How to read it:** If the weighted score has lower risk at the same coverage, accounting for correlated failures improves triage. If there's no difference, say so honestly. That's still a finding.

### 08. Look at 40–60 real examples

- **Compute:** With a fixed random seed, sample from four groups: (1) high-agreement errors, (2) disagreements with errors, (3) correct consensus, (4) normal-image controls. Spread the sample across datasets and prompt types. Tag each case with any of: *unchanged real lesion*, *off-target mask*, *truncated*, *followed decoy*, *oversegmented*, *empty*.
- **Report:** A table with the sampling rule, n reviewed, and tag counts, plus an overlay figure.
- **Note:** These are for **illustration**. Don't estimate overall rates from the sample. Overall rates come from the full-dataset numbers in 02–04.

---

## P2 · Tasks 09–10: New experiments (need GPU)

### 09. Box vs. text conflict (2×2)

- **Question:** When the box and the text disagree, which one does Medical SAM3 follow?
- **Design:** On the same lesion images, cross both factors:

  |  | Correct text | Wrong text |
  |---|---|---|
  | **Tight box** | already have (reuse) | **new run** |
  | **Decoy box** | already have (reuse) | **new run** |

  Only reuse the existing runs if the checkpoint, box coordinates, and settings are identical. Keep the same wrong label and box position for each image.
- **Report:** For each cell: % empty, true-lesion Dice / success rate, decoy BFR. Cell counts and paired effects.
- **How to read it:**
  - Tight + wrong text still segments the lesion → **box wins**.
  - Decoy + correct text doesn't fill the decoy → **text wins**.
  - Decoy + wrong text fills the decoy → the model follows whatever geometry it's given.

### 10. Image corruptions (only if compute remains)

- **Question:** Do the failure patterns and agreement behavior still hold when the image is slightly changed (flipped, brightness changed) but the medical content is the same?
- **Compute:** On a fixed stratified subset, apply one flip and one intensity change. Flip the ground-truth masks and boxes too. Keep the prompts the same. Compare to the original images: ΔDice, the change in hallucination rate on controls, and the change in consensus coverage and error.
- **Report:** An appendix table by transform and severity. Call it "sensitivity to image perturbation".

### Before running 09 or 10

1. Create a new prompt file with **new condition names and prompt IDs**. Don't overwrite the old ones.
2. Pilot a few cases per arm. Visually check mask orientation and box coordinates.
3. Count expected vs. completed predictions.
4. **Update the evaluator** so it knows how to score the new condition names. Right now `is_failure()` raises an error on unknown conditions. Test it on one known success and one known failure first.
5. **GCP:** stop or delete the VMs after the run.

---

## Where the data is

| File | What it holds | Watch out for |
|---|---|---|
| `results/<dataset>_text/analysis/`, `results/<dataset>/analysis/` | Per-dataset analysis outputs. Use the `medplib-medsam3-unibiomed` folder for the fixed text panel. | Box runs also have `_expanded_10`, `_partial`, `_decoy`, `_text_box` folders. CVC MedSAM is under `cvc_medsam*`. |
| `per_prediction.csv` | One row per model × prompt: Dice, area, BFR, failure flag, and so on. | Assert one row per model × `prompt_id`. Count **errored/missing predictions separately from empty masks**. |
| `agreement.csv`, `text_sensitivity.csv` | Per-prompt mean/min pairwise Dice; per-image TSI. | Enough to reproduce old numbers, **not** enough for the empty-aware (03b) or weighted (07) scores. Those need raw masks. |
| `predictions.jsonl` + mask PNGs | The raw masks. | If any are missing, ask the person who ran it, and mark that comparison as "pending". |
| [eval/analyze.py](eval/analyze.py), [eval/panel_dependence.py](eval/panel_dependence.py), [eval/compare_box_models.py](eval/compare_box_models.py), `scripts/analyze_text_suite_*` | Existing analysis code. Start here. | |

### Getting the raw outputs and weights

- **Raw predictions and masks are not in git.** `.gitignore` keeps only the analysis CSVs and figure PNGs. The `predictions.jsonl`, `run_metadata.json` and `masks/` folders for Medical SAM3, UniBiomed and MedPLIB (32 run folders) are in a separate zip, `raw_predictions_medsam3_unibiomed_medplib.zip`, shared outside git. Unzip it from the repo root and the files land at their `results/<dataset>/<model>/` paths.
- **A prediction with no `mask_path` is an empty mask, not a missing file.** The runners don't write a PNG when the model outputs nothing, so text-model folders have fewer PNGs than predictions.
- **Weights:** `weights.lock.json` records the exact Hugging Face commit and checksum of every weight file behind `results/`, and both download scripts are pinned to those commits. After downloading, run `python scripts/verify_weights.py <weights_dir>` (add `--hash` for a full checksum check).

## Rules for statistics and reporting

- **Always show denominators.** Say whether a number is per image, per image–prompt, or per image–box, and how many images were excluded (for example, by the clean-success filter).
- **Confidence intervals:** paired bootstrap, 2,000 resamples, fixed seed, 95%. Resample **by patient or video** when IDs exist, otherwise by image, keeping all of an image's prompts and models together. Note that CVC frames from the same video, and DMID views of the same patient, may not be independent.
- **Rare events:** If there are 0 or very few errors, show n/N and use an interval suited to small counts (for example Wilson or Clopper–Pearson), not the bootstrap.
- Write **NA** when there's no consensus or a statistic is undefined.
- **Sanity check before extending anything:** reproduce the DMID result (14 three-model consensus cases on clean/paraphrase prompts, 5 all-model failures).
- **Every table and figure gets a CSV** with: task ID, cohort, model, condition, metric, numerator, denominator, estimate, interval.
- **For the write-up:**
  - Describe DMID as a *modality shift*. Say what is known about each model's training data: known to include it / not on the disclosed list / unknown.
  - Call HyperKvasir "cecum-class controls".
  - Frame conclusions as: "these tests show how outputs respond to changes in location or wording, which motivates checking prompts before trusting a mask, and reviewing cases where models agree on an implausible target."
