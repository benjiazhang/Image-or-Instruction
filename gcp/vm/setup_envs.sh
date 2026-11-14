#!/usr/bin/env bash
# Runs ON THE VM. One isolated Python env per model (their torch/transformers pins conflict),
# with the same package pins as the per-model images in modal_app.py.
#
#   bash gcp/vm/setup_envs.sh unibiomed,medsam3      # on the L4 VM
#   bash gcp/vm/setup_envs.sh medplib                # on the A100 VM
#
# Layout:  ~/envs/<model>   ~/third_party/<repo>   ~/weights/<model>   ~/project (code + data)
set -euo pipefail

models="${1:?usage: setup_envs.sh unibiomed,medsam3,medplib}"
ENVS="$HOME/envs"; TP="$HOME/third_party"; W="$HOME/weights"
mkdir -p "$ENVS" "$TP" "$W"
ANALYSIS_DEPS=("numpy<2" pandas pillow matplotlib)

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  || { echo "No working NVIDIA driver yet; wait a minute after first boot and retry." >&2; exit 1; }

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
export PATH="$HOME/.local/bin:$PATH"

new_env() {  # new_env <model>: Python 3.10 venv with pip, as in the Modal images
  [[ -x "$ENVS/$1/bin/python" ]] || uv venv --seed --python 3.10 "$ENVS/$1"
  "$ENVS/$1/bin/python" -m pip install -q --upgrade pip
  echo "$ENVS/$1/bin/python"
}

clone() {  # clone <url> <dir> [commit]
  [[ -d "$2/.git" ]] || git clone -q "$1" "$2"
  [[ -n "${3:-}" ]] && git -C "$2" checkout -q "$3"
  return 0
}

for model in ${models//,/ }; do
  echo "=== $model ==="
  case "$model" in
    unibiomed)
      py=$(new_env unibiomed)
      "$py" -m pip install -q torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
      "$py" -m pip install -q transformers==4.44.2 timm==1.0.9 hydra-core==1.3.2 peft==0.12.0 \
        accelerate==0.33.0 einops sentencepiece "huggingface_hub[hf_transfer]" "${ANALYSIS_DEPS[@]}"
      ;;
    medsam3)
      py=$(new_env medsam3)
      clone https://github.com/AIM-Research-Lab/Medical-SAM3 "$TP/Medical-SAM3"
      "$py" -m pip install -q torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
      "$py" -m pip install -q -r "$TP/Medical-SAM3/requirements.txt"
      "$py" -m pip install -q -e "$TP/Medical-SAM3[train]"
      "$py" -m pip install -q einops pycocotools scikit-learn psutil "huggingface_hub[hf_transfer]" "${ANALYSIS_DEPS[@]}"
      echo "Medical-SAM3 commit: $(git -C "$TP/Medical-SAM3" rev-parse --short HEAD)"
      ;;
    medplib)
      py=$(new_env medplib)
      clone https://github.com/shawnhuang497/medplib "$TP/medplib"
      CU118=https://download.pytorch.org/whl/cu118
      "$py" -m pip install -q torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url "$CU118"
      # Same exclusions as modal_app.py (unresolvable or unused by the inference code).
      grep -vE '^(vllm|outlines|mpi4py|bitsandbytes)==' "$TP/medplib/requirements.txt" > /tmp/medplib-req.txt
      "$py" -m pip install -q -r /tmp/medplib-req.txt --extra-index-url "$CU118"
      "$py" -m pip install -q pandas "huggingface_hub[hf_transfer]"
      echo "medplib commit: $(git -C "$TP/medplib" rev-parse --short HEAD)"
      ;;
    medsam)
      py=$(new_env medsam)
      clone https://github.com/bowang-lab/MedSAM "$TP/MedSAM"
      "$py" -m pip install -q torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
      "$py" -m pip install -q -e "$TP/MedSAM" scikit-image "huggingface_hub[hf_transfer]" "${ANALYSIS_DEPS[@]}"
      ;;
    *) echo "unknown model: $model" >&2; exit 1 ;;
  esac
  HF_HUB_ENABLE_HF_TRANSFER=1 "$ENVS/$model/bin/python" "$HOME/project/gcp/vm/download_weights.py" "$model" "$W"
done
echo "Environments ready: $(ls "$ENVS")"
