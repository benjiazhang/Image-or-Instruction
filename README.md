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
