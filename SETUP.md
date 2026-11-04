# Image or Instruction? — running the first three models

Models: **UniBiomed**, **MedPLIB**, **Medical SAM3**, **MedSAM**, and **BiomedParse**.
MedSAM is box-only; BiomedParse v1 is text-only; Medical SAM3 can use both prompt kinds.
Each model runs in its own conda env because their pinned torch/transformers versions conflict.
Analysis and plotting run anywhere (CPU is fine).

```
common/io.py              file formats shared by every step (numpy + Pillow only)
data/prepare_manifest.py  BUSI / Kvasir-SEG / CVC-ClinicDB folder -> manifest CSV + binary masks
prompts/make_prompts.py   manifest -> every prompt (correct, paraphrases, wrong label, open question, boxes)
models/*_runner.py        one wrapper per model, same predict() interface
run_inference.py          model x manifest x prompts -> masks + predictions.jsonl (resumable)
eval/analyze.py           Dice, BFR, hallucination, text-mask consistency, agreement, AC-Err, UHR, dependence
eval/plots.py             dependence heatmaps, failure by lesion size, risk-coverage, overlay grids
envs/setup.sh             conda env + repo clone + weights, per model
tests/test_pipeline.py    end-to-end run on synthetic data with two CPU stand-in models
```

## Option A: Modal (no VM to manage)

`modal_app.py` builds one container image per model and keeps data, weights and results
on a Modal Volume. Prepare data on your Mac first (section 2), then:

```bash
python3 -m venv .venv && source .venv/bin/activate                 # once; then just `source` it
pip install -r requirements.txt && modal setup                     # once
modal volume create image-or-instruction                          # once
modal volume put image-or-instruction data/raw /data/raw            # once per dataset
modal volume put image-or-instruction data/BUSI-reconstructed /data/BUSI-reconstructed
modal run modal_app.py::download_weights                           # unibiomed + medsam3 (~14 GB)
modal run modal_app.py --model unibiomed --limit 20                 # smoke test
modal run modal_app.py --model medsam3 --limit 20
modal volume get image-or-instruction results/busi/unibiomed results/busi/     # then run eval/ locally
```

Manifests (`data/manifests/`) and prompts (`prompts/*.jsonl`) are shipped with the code, so
regenerate them locally and rerun; image builds are cached after the first run.

## Option B: GPU VM

MedPLIB-7b-2e has 2 experts per layer (~12B parameters, 24 GB of bf16 weights plus activations),
so use a **40-48 GB GPU** (A100-40GB, L40S or A6000). A 24 GB L4 (`g2-standard-8` on Google Cloud)
runs UniBiomed and Medical SAM3.
A 16 GB T4 is enough for UniBiomed (~4 GB) and Medical SAM3, but probably not MedPLIB.

```bash
huggingface-cli login            # token from huggingface.co/settings/tokens
bash envs/setup.sh unibiomed
bash envs/setup.sh medplib
bash envs/setup.sh medsam3
```

All three checkpoints are public (not gated) on Hugging Face as of 2026-10-29.

## 2. Data -> manifests -> prompts

Put the downloads under `data/raw/`, then:

```bash
python data/prepare_manifest.py busi_reconstructed --root data/BUSI-reconstructed --out data/manifests/busi.csv
python data/prepare_manifest.py kvasir --root data/raw/Kvasir-SEG          --out data/manifests/kvasir.csv
python data/prepare_manifest.py cvc    --root data/raw/CVC-ClinicDB        --out data/manifests/cvc.csv
python prompts/make_prompts.py --manifest data/manifests/busi.csv --out prompts/busi.jsonl
python eval/validate_experiment.py --manifest data/manifests/busi.csv --prompts prompts/busi.jsonl
```

LIDC-IDRI (slicing, reader consensus) is not wired in yet.

## 3. Week-1 smoke test (20 images per model)

```bash
conda activate unibiomed
python run_inference.py --model unibiomed --model-path weights/unibiomed \
  --manifest data/manifests/busi.csv --prompts prompts/busi.jsonl --out results/busi --limit 20

conda activate medplib
python run_inference.py --model medplib --repo-root third_party/medplib \
  --model-path weights/medplib --vision-tower weights/clip-vit-large-patch14-336 \
  --sam-med2d-ckpt weights/sam-med2d/sam-med2d_b.pth \
  --manifest data/manifests/busi.csv --prompts prompts/busi.jsonl --out results/busi --limit 20

conda activate medsam3
python run_inference.py --model medsam3 --repo-root third_party/Medical-SAM3 \
  --checkpoint weights/medsam3/checkpoint_2D.pt \
  --conditions correct,para1,para2,wrong,open,box_correct,box_partial,box_decoy \
  --manifest data/manifests/busi.csv --prompts prompts/busi.jsonl --out results/busi --limit 20
```

Then check, per model: `error` is null in `results/busi/<model>/predictions.jsonl`, the
`text` replies look sensible, and the overlays line up:

```bash
python eval/analyze.py --manifest data/manifests/busi.csv --prompts prompts/busi.jsonl \
  --results results/busi --models unibiomed,medplib,medsam3
python eval/plots.py --results results/busi --models unibiomed,medplib,medsam3 \
  --manifest data/manifests/busi.csv
```

Drop `--limit` for the full run; reruns skip prompts that are already done.

## What each model returns

| | Prompt we send (native) | Abstains when | Text |
|---|---|---|---|
| UniBiomed | `<image>Please segment {target}.` (from `demo_seg2D.py`) | it writes no `[SEG]` token | yes |
| MedPLIB | `Please segment the {target} in this image.` | it writes no `<SEG>` token | yes |
| Medical SAM3 | `{target}` noun phrase, or a box | no instance scores above 0.1 | no; `score` = top presence-weighted score |

`open` asks "any abnormality?" without naming a target (UniBiomed gets its own
disease-recognition phrasing from `demo_disease.py`), which is the "No findings" test.

## Not verified yet

This code was written against the three repos and tested end to end on CPU with stand-in
models only. None of the three real models has been run. Things the smoke test must confirm:
- the UniBiomed checkpoint loads with `AutoModelForCausalLM` + `device_map="auto"` as in its demo;
- MedPLIB builds from `vqa_infer.parse_args` with the README's flags and the 0.1 mask threshold
  reproduces its published Dice;
- Medical SAM3 `checkpoint_2D.pt` loads with few missing keys (the loader prints the count).

## Tests

```bash
pip install numpy pandas pillow matplotlib pytest && pytest tests/
```
