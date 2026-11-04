# Image or Instruction? The Illusion of Consensus in Medical Segmentation



# Project Setup

## 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Dataset Setup

Download and prepare the BUSI dataset using:

```bash
python scripts/download_original_busi.py
python scripts/convert_busi_parquet.py
```

The reconstructed dataset is stored under `data/BUSI-reconstructed/`.

## 3. Project Structure

```text
.
├── data/          # Datasets (not tracked by Git)
├── scripts/       # Dataset download, conversion and validation scripts
├── checkpoints/   # Model weights (not tracked by Git)
├── outputs/       # Generated visualizations and results (not tracked by Git)
├── .gitignore
├── requirements.txt
└── README_SETUP.md
```

## 4. Notes

- Activate `.venv` before running project scripts.
- Dataset files, model checkpoints, and generated outputs are excluded from Git.
- Some model repositories may require access approval or authentication.
- Run scripts from the project root directory.
Do medical segmentation foundation models follow the **image** or the **instruction**? We prompt
each model with correct, paraphrased and wrong text labels, and with correct, partially shifted and
decoy boxes, then measure when models agree on the same wrong answer ("rubber-stamp consensus").

Models run on [Modal](https://modal.com) GPUs (`modal_app.py`). Data prep, analysis, plots and
tests run on your laptop. [SETUP.md](SETUP.md) has more detail, including running on a GPU VM instead.

```
data/prepare_manifest.py  dataset folder -> manifest CSV + binary masks
prompts/make_prompts.py   manifest -> every prompt (correct, paraphrases, wrong label, open, boxes)
models/*_runner.py        one wrapper per model, same predict() interface
run_inference.py          model x manifest x prompts -> masks + predictions.jsonl (resumable)
modal_app.py              per-model container images, weight downloads, GPU runs
eval/analyze.py           Dice, BFR, hallucination, agreement, AC-Err, UHR, failure dependence
eval/plots.py             heatmaps, failure by lesion size, risk-coverage, overlay grids
tests/test_pipeline.py    end-to-end run on synthetic data with two CPU stand-in models
```

## 1. Local environment (once)

```bash
python3 -m venv .venv
source .venv/bin/activate          # every new terminal
pip install -r requirements.txt
modal setup                        # log in to Modal in the browser
```

## 2. Data: manifests, masks and prompts

Put each dataset under `data/raw/` with its original folder and file names:

```
data/raw/Dataset_BUSI_with_GT/{benign,malignant,normal}/...
data/raw/Kvasir-SEG/{images,masks}/...
data/raw/CVC-ClinicDB/.../{Original,Ground Truth}/...
```

Build the manifest (one row per image: paths, lesion size, class) and the binary masks in `data/processed/`:

```bash
python data/prepare_manifest.py busi   --root data/raw/Dataset_BUSI_with_GT --out data/manifests/busi.csv
python data/prepare_manifest.py kvasir --root data/raw/Kvasir-SEG          --out data/manifests/kvasir.csv
python data/prepare_manifest.py cvc    --root data/raw/CVC-ClinicDB        --out data/manifests/cvc.csv
```

Generate the prompts:

```bash
python prompts/make_prompts.py --manifest data/manifests/busi.csv --out prompts/busi.jsonl
```

Every random choice (wrong label, decoy and partial boxes) is seeded from the sample ID, so the same
dataset always gives the same prompts. To check you match a teammate, compare `md5 prompts/busi.jsonl`.
None of these files are in git; everyone regenerates them.

Optional: draw the boxes on a few images to check them by eye.

```bash
python prompts/preview_boxes.py --manifest data/manifests/busi.csv --prompts prompts/busi.jsonl \
  --out results/busi/box_examples.png busi_benign_001 busi_malignant_010 busi_normal_001
```

## 3. Tests

```bash
pytest tests/
```

Runs the whole pipeline on synthetic images with two CPU stand-in models: `dummy` follows the
image and ignores instructions, `stamp` follows the instruction and ignores the image. The
analysis must tell them apart. No GPU, data or weights needed; takes a few seconds.

## 4. Modal: upload images and download checkpoints (once)

```bash
modal volume create image-or-instruction
modal volume put image-or-instruction data/raw /data/raw         # images only; masks stay local
modal run modal_app.py::download_weights                         # UniBiomed + Medical SAM3 (~14 GB)
modal run modal_app.py::download_weights --models medplib        # MedPLIB + CLIP + SAM-Med2D (~28 GB)
```

`download_weights` copies the checkpoints from Hugging Face onto the Volume, so each run doesn't
download them again. All are public, so no token is needed. The SAM-Med2D file is checked against
the official checksum.

| Model | Checkpoints | GPU |
|---|---|---|
| UniBiomed | `Luffy503/UniBiomed` | L4 (24 GB) |
| Medical SAM3 | `ChongCong/Medical-SAM3` → `checkpoint_2D.pt` | L4 (24 GB) |
| MedPLIB | `Huangxs/MedPLIB-7b-2e` + `openai/clip-vit-large-patch14-336` + `sam-med2d_b.pth` | L40S (48 GB) |

Check what is on the Volume with `modal volume ls image-or-instruction weights`.

GPUs need a payment method on the Modal workspace even when you're using credits. Leave the
*spend* limit at $0 and set the *usage* limit to your credit balance, or leave it unset.

## 5. Run inference

Smoke test on 20 images (a mix of benign, malignant and normal), then the full dataset:

```bash
modal run modal_app.py --model unibiomed --limit 20
modal run modal_app.py --model medsam3   --limit 20
modal run modal_app.py --model medplib   --limit 20

modal run modal_app.py --model unibiomed            # all images
```

Options: `--dataset kvasir` (default `busi`), and `--conditions correct,wrong,...` to run a subset.
Runs are resumable: prompts already in `predictions.jsonl` are skipped and prompts that errored are
retried. Your local manifests, prompts and code are uploaded with every run, so regenerate locally and rerun.

Don't edit project files while `modal run` is uploading; Modal aborts the run if a file changes.

Download results, one model per call. Delete an older local copy first:

```bash
rm -rf results/busi/unibiomed
modal volume get image-or-instruction results/busi/unibiomed results/busi/
```

Each model folder has `predictions.jsonl` (one row per prompt: reply text, score, error, mask
path) and `masks/`. Check that `error` is null before analysing.

## 6. Analyze and plot

```bash
python eval/analyze.py --manifest data/manifests/busi.csv --prompts prompts/busi.jsonl \
  --results results/busi --models unibiomed,medsam3,medplib
python eval/plots.py --results results/busi --models unibiomed,medsam3,medplib \
  --manifest data/manifests/busi.csv
```

`--models` takes any subset. One model gives per-model tables only; agreement and dependence
need two or more models with the same prompts.

Tables in `results/busi/analysis/`:

| File | Contents |
|---|---|
| `per_prediction.csv` | one row per (model, image, prompt): Dice, BFR, healthy fill, failure flag |
| `summary.csv` | per model × condition × lesion/lesion-free: failure rate (95% cluster-bootstrap CI), Dice, abstention, hallucination |
| `text_sensitivity.csv` | how much the mask changes between the correct and the wrong label |
| `agreement.csv`, `agreement_summary.csv` | pairwise Dice, consensus, AC-Err (error rate when all models agree), UHR, agreement AUROC |
| `dependence_{true,wrong,all}.csv` | failure correlation (phi), co-failure lift, effective number of models N_eff |

Figures in `results/busi/figures/`: failure-dependence heatmaps, failure by lesion size,
risk-coverage, and `overlays/<sample>.png` (each model's mask under every condition).

## Adding another model

UniBiomed, Medical SAM3 and MedPLIB are wired in. For any other model (e.g. MedSAM,
nnInteractive, BiomedParse from the proposal):

1. **Runner**: `models/<name>_runner.py`, a `Runner` subclass with `set_image()` and
   `predict(prompt) -> Prediction(mask, text, score, instruction)`. Set `supports_box = True` if it
   takes boxes. Return `mask=None` when the model abstains.
2. **Register** it in `get_runner()` in `models/base.py` and in `--model` choices in `run_inference.py`.
3. **Modal**: add an image (its pinned torch/transformers), a branch in `download_weights`, a
   `run_<name>` function, and an entry in `main()` in `modal_app.py`. Add any checkpoint paths as
   arguments to `run_inference.py`.
4. Download its weights (`modal run modal_app.py::download_weights --models <name>`), then run the
   20-image smoke test and check the `error` field and overlays before the full run.
