#!/usr/bin/env bash
# Restore the P2.10 model weights expected by modal_app.py on the active Modal
# account/Volume.  This is useful after switching Modal accounts or creating a
# fresh `image-or-instruction` Volume.
#
# The local MedSAM and UniBiomed checkpoints are copied directly; MedPLIB plus
# its CLIP and SAM-Med2D dependencies are fetched by the project’s pinned
# downloader.  The downloader is CPU-only (no GPU container is allocated).
#
# Usage: bash scripts/repair_p2_10_weights_modal.sh
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

[[ -f checkpoints/medsam/medsam_vit_b.pth ]] || {
  echo "Missing local checkpoints/medsam/medsam_vit_b.pth" >&2
  exit 1
}
[[ -d checkpoints/unibiomed ]] || {
  echo "Missing local checkpoints/unibiomed/" >&2
  exit 1
}

echo "Uploading local MedSAM checkpoint to /weights/medsam/..."
modal volume put --force image-or-instruction \
  checkpoints/medsam/medsam_vit_b.pth /weights/medsam/medsam_vit_b.pth

echo "Uploading local UniBiomed checkpoint directory to /weights/unibiomed/..."
modal volume put --force image-or-instruction \
  checkpoints/unibiomed /weights/unibiomed

echo "Downloading pinned MedPLIB, CLIP, and SAM-Med2D weights to the Volume."
echo "This function uses no GPU; it may take several minutes because MedPLIB is large."
exec env MODAL_SKIP_BIOMEDPARSE=1 \
  modal run modal_app.py::download_weights --models medplib
