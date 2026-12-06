"""Download one model's public checkpoints (same sources and checks as modal_app.download_weights).

    python gcp/vm/download_weights.py <unibiomed|medsam3|medplib|medsam|biomedparse> ~/weights
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from urllib.request import urlretrieve

from huggingface_hub import hf_hub_download, snapshot_download

# Exact Hugging Face commits used for every run in results/ (see weights.lock.json).
HF_REVISIONS = {
    "Luffy503/UniBiomed": "5ec17d5524d8c60ee9d351595a9fddae014c2f0d",
    "ChongCong/Medical-SAM3": "6ea30a225c29e685f00d526cf064303041567181",
    "Huangxs/MedPLIB-7b-2e": "4720f90b5b38e18cf869c4d62815e5388bbc4e8d",
    "openai/clip-vit-large-patch14-336": "ce19dc912ca5cd21c8a653c79e251e808ccabcd1",
    "schengal1/SAM-Med2D_model": "e15be0cb74c1051bba8b53e717425d39bae65673",
}
SAM_MED2D_SHA256 = "921d8c130cc4bcc4b7220c064e60f207f15ad59f17ab36de340e41c67a490d18"
MEDSAM_MD5 = "3bb6db55bd0c9ca30b61248bca72f8d6"


def digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main(model: str, w: Path) -> None:
    if model == "unibiomed":
        snapshot_download("Luffy503/UniBiomed", revision=HF_REVISIONS["Luffy503/UniBiomed"], local_dir=w / "unibiomed", ignore_patterns=["__pycache__/*"])
    elif model == "medsam3":
        hf_hub_download("ChongCong/Medical-SAM3", "checkpoint_2D.pt", revision=HF_REVISIONS["ChongCong/Medical-SAM3"], local_dir=w / "medsam3")  # ~10 GB
    elif model == "biomedparse":
        hf_hub_download("microsoft/BiomedParse", "biomedparse_v1.pt", local_dir=w / "biomedparse")
    elif model == "medplib":
        # The repo ships a .bin index only, so fetch the .bin shards, not the .safetensors copies.
        snapshot_download("Huangxs/MedPLIB-7b-2e", revision=HF_REVISIONS["Huangxs/MedPLIB-7b-2e"], local_dir=w / "medplib", ignore_patterns=["*.safetensors"])
        snapshot_download("openai/clip-vit-large-patch14-336", revision=HF_REVISIONS["openai/clip-vit-large-patch14-336"], local_dir=w / "clip-vit-large-patch14-336",
                          ignore_patterns=["*.msgpack", "*.h5", "*.safetensors"])
        # Third-party HF mirror of SAM-Med2D, checked byte-for-byte against the official release.
        ckpt = Path(hf_hub_download("schengal1/SAM-Med2D_model", "sam-med2d_b.pth", revision=HF_REVISIONS["schengal1/SAM-Med2D_model"], local_dir=w / "sam-med2d"))
        if digest(ckpt, "sha256") != SAM_MED2D_SHA256:
            raise RuntimeError(f"{ckpt} sha256 does not match the official SAM-Med2D release")
    elif model == "medsam":
        target = w / "medsam" / "medsam_vit_b.pth"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            urlretrieve("https://zenodo.org/records/10689643/files/medsam_vit_b.pth", target)
        if digest(target, "md5") != MEDSAM_MD5:
            raise RuntimeError("MedSAM checkpoint MD5 does not match the official release")
    else:
        raise SystemExit(f"unknown model {model}")
    print(f"{model} weights ready under {w}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]).expanduser())
