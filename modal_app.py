"""Run the models on Modal GPUs. One container image per model (their torch/transformers
pins conflict), one Volume for data, weights and results.

One-time setup (from the project root, on your Mac):
    pip install modal && modal setup
    modal volume create image-or-instruction
    modal volume put image-or-instruction data/raw /data/raw      # images only; masks stay local
    modal run modal_app.py::download_weights                      # unibiomed + medsam3
    modal run modal_app.py::download_weights --models medplib     # later, ~28 GB

Each run (manifests and prompts in data/manifests, prompts/ travel with the code):
    modal run modal_app.py --model unibiomed --limit 20
    modal run modal_app.py --model medsam3 --limit 20
    modal volume get image-or-instruction results/busi/unibiomed results/busi/   # one model per call

Shared text suite, single-lesion BUSI (prompts/busi_text_v2.jsonl; same outputs as the GCP runs):
    modal run modal_app.py --model medplib --suite text_v2 --limit 20   # -> results/smoke/busi_text
    modal run modal_app.py --model medplib --suite text_v2              # -> results/busi_text
    modal run modal_app.py --model medsam3 --suite text_v2              # text -> results/busi_text,
                                                                        # box + text -> results/busi_text_box
    modal volume get image-or-instruction results/busi_text/medplib results/busi_text/

Volume layout:  /data/{raw,processed}   /weights/<model>   /results/<dataset>/<model>

Every `modal run` builds the images of all registered functions. When running another model, prefix
MODAL_SKIP_BIOMEDPARSE=1 to skip the slow BiomedParse image build.
"""

from __future__ import annotations

import os

from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parent
CODE = "/root/project"
VOL_PATH = "/vol"
volume = modal.Volume.from_name("image-or-instruction", create_if_missing=True)
app = modal.App("image-or-instruction")

# Large or machine-specific folders stay out of the image; the Volume provides them.
IGNORE = ["data/raw", "data/processed", "data/BUSI-reconstructed", "data/CVC", "results", "weights", "third_party",
          ".git", ".venv", ".venv-*", "**/__pycache__", "**/.pytest_cache", "*.pdf", "*.tex"]
ANALYSIS_DEPS = ["numpy<2", "pandas", "pillow", "matplotlib"]

# Current Modal images support Python 3.11+. Keep all functions on the same
# supported base unless a model needs a separate system dependency set.
base = modal.Image.debian_slim(python_version="3.11").apt_install("git", "libgl1", "libglib2.0-0")


def with_code(image: modal.Image) -> modal.Image:
    # copy=True: run() writes symlinks into the project folder, which a read-only mount would refuse.
    return image.add_local_dir(PROJECT, CODE, ignore=IGNORE, copy=True)


# UniBiomed: versions from its README / requirements.txt. Only what its HF model code imports
# is installed; flash-attn and apex are optional there (it falls back to eager attention).
unibiomed_image = with_code(
    base.pip_install("torch==2.3.1", "torchvision==0.18.1", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install("transformers==4.44.2", "timm==1.0.9", "hydra-core==1.3.2", "peft==0.12.0",
                 "accelerate==0.33.0", "einops", "sentencepiece", *ANALYSIS_DEPS)
)

# Medical SAM3: repo installs the bundled sam3 package; upstream SAM3 targets torch 2.7 + CUDA 12.6.
medsam3_image = with_code(
    base.pip_install("torch==2.7.0", "torchvision==0.22.0", index_url="https://download.pytorch.org/whl/cu126")
    .run_commands(
        "git clone --depth 1 https://github.com/AIM-Research-Lab/Medical-SAM3 /opt/Medical-SAM3",
        "pip install -r /opt/Medical-SAM3/requirements.txt",
        "pip install -e '/opt/Medical-SAM3[train]'",
    )
    # Imported by sam3/ but only listed in the repo's "notebooks" extra (or nowhere).
    .pip_install("einops", "pycocotools", "scikit-learn", "psutil", *ANALYSIS_DEPS)
)

# MedSAM is the vision-only box-prompted control. Its official package provides
# segment_anything; the released ViT-B checkpoint is fetched separately below.
medsam_image = with_code(
    base.pip_install("torch==2.3.1", "torchvision==0.18.1", index_url="https://download.pytorch.org/whl/cu121")
    .run_commands(
        "git clone --depth 1 https://github.com/bowang-lab/MedSAM /opt/MedSAM",
        "pip install -e /opt/MedSAM",
    )
    .pip_install("scikit-image", *ANALYSIS_DEPS)
)

# SAM-Med2D is a separate medical SAM adaptation. Its native test path uses a
# 256x256 BGR-normalised image and a bounding-box prompt; models/sammed2d_runner.py
# reproduces that inference path while retaining the shared experiment protocol.
sammed2d_image = with_code(
    base.pip_install("torch==2.3.1", "torchvision==0.18.1", index_url="https://download.pytorch.org/whl/cu121")
    .run_commands(
        "git clone https://github.com/openmedlab/SAM-Med2D /opt/SAM-Med2D",
        "git -C /opt/SAM-Med2D checkout 4d2f0e66f0ebb5c1d14c6c59d4690acc2661463b",
    )
    .pip_install(*ANALYSIS_DEPS)
)

# BiomedParse v1 is the released 2D model compatible with biomedparse_v1.pt.
# Pin the official inference branch revision; v2 has a different 3D architecture.
# Modal no longer supplies a Python 3.9 image. The 20-image smoke test verifies
# this supported Python 3.11 container before any full v1 inference run.
biomedparse_base = modal.Image.debian_slim(python_version="3.11").apt_install(
    "git", "git-lfs", "libgl1", "libglib2.0-0", "openmpi-bin", "libopenmpi-dev"
)
biomedparse_image = with_code(
    biomedparse_base
    .pip_install("torch==2.4.0", "torchvision==0.19.0", index_url="https://download.pytorch.org/whl/cu124")
    .run_commands(
        "git clone https://github.com/microsoft/BiomedParse /opt/BiomedParse",
        "git -C /opt/BiomedParse checkout d8454dee5f9a3604d40eebca1cc35aa2285f20ee",
        # target_dist.json is stored with Git LFS in the official checkout.
        "git -C /opt/BiomedParse lfs pull",
        # v1 imports target_dist.json at module-import time even though the
        # text-prompt API used here (interactive_infer_image) never consults
        # it.  Public GitHub clones can leave the LFS pointer in place; replace
        # only that unusable pointer with an empty JSON object so the unused
        # statistical-filter resource cannot prevent segmentation inference.
        "python -c \"import json; json.load(open('/opt/BiomedParse/inference_utils/target_dist.json'))\" || printf '{}' > /opt/BiomedParse/inference_utils/target_dist.json",
        # detectron2's build metadata imports torch, installed in the prior layer.
        "pip install --no-build-isolation -r /opt/BiomedParse/assets/requirements/requirements.txt",
        "pip install git+https://github.com/cocodataset/panopticapi.git",
    )
    .pip_install("numpy==1.26.4", "matplotlib", "pandas", "pillow")
)

# MedPLIB: requirements.txt pins torch 2.1.2+cu118 and transformers 4.31.0. It also lists vllm 0.3.3
# (needs transformers>=4.38, so pip cannot resolve it), outlines and mpi4py (needs system MPI to
# compile; deepspeed only uses it for multi-node); the code imports none of them. bitsandbytes
# (4/8-bit loading only; we run bf16) crashes at import without the system CUDA libs, and peft
# imports it whenever it is installed, so it is left out too.
# torch goes first because deepspeed's setup imports it.
CU118 = "https://download.pytorch.org/whl/cu118"
medplib_image = with_code(
    base.run_commands(
        "git clone --depth 1 https://github.com/shawnhuang497/medplib /opt/medplib",
        f"pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url {CU118}",
        "grep -vE '^(vllm|outlines|mpi4py|bitsandbytes)==' /opt/medplib/requirements.txt > /tmp/medplib-req.txt",
        f"pip install -r /tmp/medplib-req.txt --extra-index-url {CU118}",
    )
    .pip_install("pandas")
)

# Exact Hugging Face commits used for every run in results/ (see weights.lock.json).
HF_REVISIONS = {
    "Luffy503/UniBiomed": "5ec17d5524d8c60ee9d351595a9fddae014c2f0d",
    "ChongCong/Medical-SAM3": "6ea30a225c29e685f00d526cf064303041567181",
    "Huangxs/MedPLIB-7b-2e": "4720f90b5b38e18cf869c4d62815e5388bbc4e8d",
    "openai/clip-vit-large-patch14-336": "ce19dc912ca5cd21c8a653c79e251e808ccabcd1",
    "schengal1/SAM-Med2D_model": "e15be0cb74c1051bba8b53e717425d39bae65673",
}
SAM_MED2D_SHA256 = "921d8c130cc4bcc4b7220c064e60f207f15ad59f17ab36de340e41c67a490d18"
download_image = base.pip_install("huggingface_hub[hf_transfer]").env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})


@app.function(image=download_image, volumes={VOL_PATH: volume}, timeout=3 * 3600)
def download_weights(models: str = "unibiomed,medsam3"):
    """All checkpoints are public on Hugging Face; no token needed."""
    import hashlib

    from huggingface_hub import hf_hub_download, snapshot_download

    w = f"{VOL_PATH}/weights"
    wanted = models.split(",")
    if "unibiomed" in wanted:
        snapshot_download("Luffy503/UniBiomed", revision=HF_REVISIONS["Luffy503/UniBiomed"], local_dir=f"{w}/unibiomed", ignore_patterns=["__pycache__/*"])
    if "medsam3" in wanted:
        hf_hub_download("ChongCong/Medical-SAM3", "checkpoint_2D.pt", revision=HF_REVISIONS["ChongCong/Medical-SAM3"], local_dir=f"{w}/medsam3")  # ~10 GB
    if "medsam" in wanted:
        from urllib.request import urlretrieve
        target = Path(w) / "medsam" / "medsam_vit_b.pth"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            urlretrieve("https://zenodo.org/records/10689643/files/medsam_vit_b.pth", target)
        if hashlib.md5(target.read_bytes()).hexdigest() != "3bb6db55bd0c9ca30b61248bca72f8d6":
            raise RuntimeError("MedSAM checkpoint MD5 does not match the official release")
    if "sammed2d" in wanted:
        # Same verified official SAM-Med2D checkpoint used by the MedPLIB adapter.
        target = Path(w) / "sam-med2d" / "sam-med2d_b.pth"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            ckpt = hf_hub_download("schengal1/SAM-Med2D_model", "sam-med2d_b.pth", revision=HF_REVISIONS["schengal1/SAM-Med2D_model"], local_dir=target.parent)
            target = Path(ckpt)
        h = hashlib.sha256()
        with target.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        if h.hexdigest() != SAM_MED2D_SHA256:
            raise RuntimeError(f"sam-med2d_b.pth sha256 {h.hexdigest()} != official {SAM_MED2D_SHA256}")
    if "biomedparse" in wanted:
        # BiomedParse is gated on Hugging Face. A checkpoint uploaded from the
        # local verified copy is sufficient and avoids putting an HF token in Modal.
        target = Path(w) / "biomedparse" / "biomedparse_v1.pt"
        if target.exists():
            print("BiomedParse checkpoint already present on the Volume:", target)
        else:
            hf_hub_download("microsoft/BiomedParse", "biomedparse_v1.pt", local_dir=f"{w}/biomedparse")
    if "medplib" in wanted:
        # The repo ships a .bin index only, so fetch the .bin shards rather than the .safetensors copies.
        snapshot_download("Huangxs/MedPLIB-7b-2e", revision=HF_REVISIONS["Huangxs/MedPLIB-7b-2e"], local_dir=f"{w}/medplib", ignore_patterns=["*.safetensors"])
        snapshot_download("openai/clip-vit-large-patch14-336", revision=HF_REVISIONS["openai/clip-vit-large-patch14-336"], local_dir=f"{w}/clip-vit-large-patch14-336",
                          ignore_patterns=["*.msgpack", "*.h5", "*.safetensors"])
        # Third-party HF mirror of SAM-Med2D (official copy is on Google Drive only). Checked byte-for-byte
        # against the official file linked from github.com/OpenGVLab/SAM-Med2D on 2026-11-01.
        ckpt = hf_hub_download("schengal1/SAM-Med2D_model", "sam-med2d_b.pth", revision=HF_REVISIONS["schengal1/SAM-Med2D_model"], local_dir=f"{w}/sam-med2d")
        h = hashlib.sha256()
        with open(ckpt, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        if h.hexdigest() != SAM_MED2D_SHA256:
            raise RuntimeError(f"sam-med2d_b.pth sha256 {h.hexdigest()} != official {SAM_MED2D_SHA256}")
    volume.commit()
    print("weights on volume:", sorted(p.name for p in Path(w).iterdir()))


def suite_folder(dataset: str, condition: str) -> str:
    """Result folder for one condition of a suite run, matching the layout of the BUSI results."""
    if condition == "joint_tight_wrong" or condition.startswith("joint_decoy_wrong_"):
        return f"{dataset}_conflict"  # P2.09: wrong text paired with frozen tight/decoy boxes
    if condition.startswith("joint_"):
        return f"{dataset}_text_box"  # box + text
    if condition == "box_correct":
        return dataset  # tight box
    if condition.startswith("box_expanded"):
        return f"{dataset}_expanded_10"
    if condition.startswith("box_partial"):
        return f"{dataset}_partial"
    if condition.startswith(("box_decoy", "box_normal")):
        return f"{dataset}_decoy"
    return f"{dataset}_text"  # text prompts


def _run(
    model: str,
    dataset: str,
    limit: int,
    conditions: str,
    extra: list[str],
    suite: str = "",
    prompt_file: str = "",
    manifest_file: str = "",
    prompts_file: str = "",
    out_folder: str = "",
):
    import os
    import subprocess

    # Point the project's data/ and results/ folders at the Volume, so the relative paths
    # written on the Mac (data/raw/..., data/processed/...) resolve unchanged.
    for sub in ("data/raw", "data/processed", "data/BUSI-reconstructed", "data/CVC", "results"):
        target = Path(VOL_PATH) / sub  # the Volume mirrors the project layout
        target.mkdir(parents=True, exist_ok=True)
        if not (Path(CODE) / sub).exists():
            os.symlink(target, Path(CODE) / sub)

    # suite="text_v2": the shared text suite on single-lesion images (prompts/<dataset>_text_v2.jsonl,
    # data/manifests/<dataset>_single_lesion.csv), written to the same folders as the GCP runs
    # (results/<dataset>_text, or results/smoke/<dataset>_text). Other prompt families go to their own
    # folder (suite_folder), so one call may only hold conditions of one family.
    if manifest_file or prompts_file or out_folder:
        if not (manifest_file and prompts_file and out_folder):
            raise ValueError("custom runs require manifest_file, prompts_file, and out_folder")
        if any(Path(value).is_absolute() or ".." in Path(value).parts
               for value in (manifest_file, prompts_file, out_folder)):
            raise ValueError("custom paths must be repository-relative")
        manifest, prompts, out = manifest_file, prompts_file, out_folder
    elif suite:
        manifest = f"data/manifests/{dataset}_single_lesion.csv"
        prompts = f"prompts/{dataset}_{suite}.jsonl"
        folders = {suite_folder(dataset, c) for c in conditions.split(",") if c} or {f"{dataset}_text"}
        if len(folders) > 1:
            raise ValueError(f"conditions span several result folders {sorted(folders)}; run each on its own")
        name = folders.pop()
        out = f"results/smoke/{name}" if limit else f"results/{name}"
        # The single-lesion manifest is normally git-ignored on the Mac. Derive
        # it from the already frozen text-prompt sample IDs--never regenerate the
        # prompt file or re-decide multi-lesion eligibility on the remote worker.
        if not (Path(CODE) / manifest).is_file():
            import sys

            if CODE not in sys.path:
                sys.path.insert(0, CODE)
            from common.io import read_jsonl, read_manifest, write_manifest
            frozen_ids = {p["sample_id"] for p in read_jsonl(Path(CODE) / prompts)
                          if p.get("suite") == suite}
            full_manifest = read_manifest(Path(CODE) / f"data/manifests/{dataset}.csv")
            selected = [row for row in full_manifest if row["sample_id"] in frozen_ids]
            if len(selected) != len(frozen_ids):
                raise RuntimeError(f"frozen text prompts reference {len(frozen_ids)} samples, "
                                   f"but only {len(selected)} appear in the manifest")
            write_manifest(selected, Path(CODE) / manifest)
            print(f"derived {len(selected)}-image text manifest from frozen prompts")
    elif prompt_file:
        # Versioned box protocols are deliberately kept separate from the
        # general prompt file.  For example, BUSI's directional partial and
        # four-location decoy protocols each have a frozen v1 prompt file.
        # They still use the complete dataset manifest.
        if "/" in prompt_file or not prompt_file.endswith(".jsonl"):
            raise ValueError("prompt_file must be a filename under prompts/")
        manifest, prompts = f"data/manifests/{dataset}.csv", f"prompts/{prompt_file}"
        folders = {suite_folder(dataset, c) for c in conditions.split(",") if c}
        if len(folders) != 1:
            raise ValueError(f"conditions span several result folders {sorted(folders)}")
        name = folders.pop()
        out = f"results/smoke/{name}" if limit else f"results/{name}"
    else:
        manifest, prompts = f"data/manifests/{dataset}.csv", f"prompts/{dataset}.jsonl"
        out = f"results/smoke/{dataset}" if limit else f"results/{dataset}"
    cmd = ["python", "run_inference.py", "--model", model,
           "--manifest", manifest, "--prompts", prompts,
           "--out", out, *extra]
    if limit:
        cmd += ["--limit", str(limit)]
    if conditions:
        cmd += ["--conditions", conditions]
    # A previous launcher revision could start a BUSI stage with the general
    # prompt file and select zero prompts.  It leaves only incompatible
    # metadata behind.  Remove *only* that empty generated record so the
    # corrected frozen protocol can start; never discard real predictions.
    if prompt_file:
        run_dir = Path(CODE) / out / model
        metadata = run_dir / "run_metadata.json"
        predictions = run_dir / "predictions.jsonl"
        if metadata.exists() and (not predictions.exists() or not predictions.read_text().strip()):
            metadata.unlink()
            print(f"removed stale empty metadata: {metadata}")
    print(" ".join(cmd))
    try:
        subprocess.run(cmd, cwd=CODE, check=True)
    finally:
        volume.commit()  # keep partial results; run_inference.py resumes from them


# Use the 48 GB L40S for the text-model panel, including BiomedParse. It avoids
# memory-margin failures during the initial smoke test while retaining one GPU.
GPU = "L40S"
# MedPLIB has 2 experts per layer (~12B parameters, 24 GB in bf16).
MEDPLIB_GPU = "L40S"  # 48 GB
RUN = dict(volumes={VOL_PATH: volume}, gpu=GPU, timeout=6 * 3600)
W = f"{VOL_PATH}/weights"


@app.function(image=unibiomed_image, **RUN)
def run_unibiomed(dataset: str = "busi", limit: int = 0, conditions: str = "", suite: str = ""):
    _run("unibiomed", dataset, limit, conditions, ["--model-path", f"{W}/unibiomed"], suite=suite)


@app.function(image=medsam3_image, **RUN)
def run_medsam3(dataset: str = "busi", limit: int = 0, conditions: str = "", suite: str = ""):
    _run("medsam3", dataset, limit, conditions or "correct,para1,para2,wrong,open,box_correct,box_partial,box_decoy",
         ["--repo-root", "/opt/Medical-SAM3", "--checkpoint", f"{W}/medsam3/checkpoint_2D.pt"], suite=suite)


@app.function(image=medsam_image, **RUN)
def run_medsam(dataset: str = "busi", limit: int = 0, conditions: str = "", suite: str = ""):
    _run("medsam", dataset, limit, conditions or "box_correct,box_partial,box_decoy",
         ["--repo-root", "/opt/MedSAM", "--checkpoint", f"{W}/medsam/medsam_vit_b.pth"], suite=suite)


@app.function(image=sammed2d_image, **RUN)
def run_sammed2d(
    dataset: str = "busi",
    limit: int = 0,
    conditions: str = "",
    suite: str = "",
    prompt_file: str = "",
):
    _run("sammed2d", dataset, limit, conditions or "box_correct,box_expanded_10,box_partial,box_decoy",
         ["--repo-root", "/opt/SAM-Med2D", "--checkpoint", f"{W}/sam-med2d/sam-med2d_b.pth"],
         suite=suite, prompt_file=prompt_file)


# P2.10: fixed image perturbations.  These functions use separate manifests,
# prompts, and result folders, leaving the original inference outputs intact.
@app.function(image=medsam3_image, **RUN)
def run_p2_10_medsam3(dataset: str = "busi", limit: int = 0):
    _run("medsam3", dataset, limit, "correct,wrong",
         ["--repo-root", "/opt/Medical-SAM3", "--checkpoint", f"{W}/medsam3/checkpoint_2D.pt"],
         manifest_file=f"data/manifests/p2_10_{dataset}.csv",
         prompts_file=f"prompts/p2_10_{dataset}_text.jsonl",
         out_folder=f"results/p2_10/{dataset}/text")


@app.function(image=unibiomed_image, **RUN)
def run_p2_10_unibiomed(dataset: str = "busi", limit: int = 0):
    _run("unibiomed", dataset, limit, "correct,wrong", ["--model-path", f"{W}/unibiomed"],
         manifest_file=f"data/manifests/p2_10_{dataset}.csv",
         prompts_file=f"prompts/p2_10_{dataset}_text.jsonl",
         out_folder=f"results/p2_10/{dataset}/text")


@app.function(image=medplib_image, **{**RUN, "gpu": MEDPLIB_GPU})
def run_p2_10_medplib(dataset: str = "busi", limit: int = 0):
    _run("medplib", dataset, limit, "correct,wrong",
         ["--repo-root", "/opt/medplib", "--model-path", f"{W}/medplib",
          "--vision-tower", f"{W}/clip-vit-large-patch14-336",
          "--sam-med2d-ckpt", f"{W}/sam-med2d/sam-med2d_b.pth"],
         manifest_file=f"data/manifests/p2_10_{dataset}.csv",
         prompts_file=f"prompts/p2_10_{dataset}_text.jsonl",
         out_folder=f"results/p2_10/{dataset}/text")


@app.function(image=medsam_image, **RUN)
def run_p2_10_medsam(dataset: str = "busi", limit: int = 0):
    _run("medsam", dataset, limit, "box_correct",
         ["--repo-root", "/opt/MedSAM", "--checkpoint", f"{W}/medsam/medsam_vit_b.pth"],
         manifest_file=f"data/manifests/p2_10_{dataset}.csv",
         prompts_file=f"prompts/p2_10_{dataset}_box.jsonl",
         out_folder=f"results/p2_10/{dataset}/box")


def run_biomedparse(dataset: str = "busi", limit: int = 0, conditions: str = "", suite: str = ""):
    _run("biomedparse", dataset, limit, conditions or "correct,para1,para2,wrong,open",
         ["--repo-root", "/opt/BiomedParse", "--checkpoint", f"{W}/biomedparse/biomedparse_v1.pt"], suite=suite)


# MODAL_SKIP_BIOMEDPARSE=1 leaves BiomedParse out of the app, so runs of other models do not build
# its slow image (every registered function's image is built on each `modal run`).
SKIP_BIOMEDPARSE = os.environ.get("MODAL_SKIP_BIOMEDPARSE") == "1"
if not SKIP_BIOMEDPARSE:
    run_biomedparse = app.function(image=biomedparse_image, **RUN)(run_biomedparse)


@app.function(image=medplib_image, **{**RUN, "gpu": MEDPLIB_GPU})
def run_medplib(dataset: str = "busi", limit: int = 0, conditions: str = "", suite: str = "", extra: str = ""):
    # extra: more run_inference.py flags, e.g. "--mask-threshold 0.5 --out results/probe/t05"
    # (a later --out overrides the default one).
    _run("medplib", dataset, limit, conditions,
         ["--repo-root", "/opt/medplib", "--model-path", f"{W}/medplib",
          "--vision-tower", f"{W}/clip-vit-large-patch14-336",
          "--sam-med2d-ckpt", f"{W}/sam-med2d/sam-med2d_b.pth", *extra.split()], suite=suite)


@app.local_entrypoint()
def main(model: str, dataset: str = "busi", limit: int = 0, conditions: str = "", suite: str = "",
         extra: str = "", prompt_file: str = ""):
    fn = {"unibiomed": run_unibiomed, "medsam3": run_medsam3, "medplib": run_medplib,
          "medsam": run_medsam, "sammed2d": run_sammed2d, "biomedparse": run_biomedparse}[model]
    runs = [conditions]
    if suite and not conditions:  # same defaults as scripts/run_text_suite_busi.sh
        runs = ["correct,para1,para2,wrong,open"]  # -> results/<dataset>_text
        if model == "medsam3":  # box + text, a separate run -> results/<dataset>_text_box
            runs.append("joint_box_correct,joint_box_decoy,joint_box_normal")
    if suite:  # one call per result folder (e.g. box_correct -> results/<dataset>, box_decoy -> <dataset>_decoy)
        groups: dict[str, list[str]] = {}
        for run in runs:
            for c in filter(None, run.split(",")):
                groups.setdefault(suite_folder(dataset, c), []).append(c)
        runs = [",".join(cs) for cs in groups.values()] or runs
        # With --detach Modal keeps only the last call alive if this client disconnects; for long runs,
        # launch one `modal run` per folder instead.
    if model == "biomedparse" and SKIP_BIOMEDPARSE:
        raise SystemExit("unset MODAL_SKIP_BIOMEDPARSE to run biomedparse")
    if extra and model != "medplib":
        raise SystemExit("--extra is only wired up for medplib")
    if prompt_file and model != "sammed2d":
        raise SystemExit("--prompt-file is only wired up for sammed2d")
    for conds in runs:
        if model == "sammed2d":
            fn.remote(dataset, limit, conds, suite, prompt_file)
        else:
            fn.remote(dataset, limit, conds, suite, *([extra] if extra else []))


@app.local_entrypoint()
def p2_10(model: str, dataset: str = "busi", limit: int = 0):
    """Run one P2.10 model/dataset unit after the generated images are uploaded."""
    functions = {"medsam3": run_p2_10_medsam3, "unibiomed": run_p2_10_unibiomed,
                 "medplib": run_p2_10_medplib, "medsam": run_p2_10_medsam}
    if dataset not in {"busi", "dmid"}:
        raise SystemExit("P2.10 uses the fixed BUSI and DMID subsets only")
    if model not in functions:
        raise SystemExit("P2.10 model must be medsam3, unibiomed, medplib, or medsam")
    functions[model].remote(dataset, limit)
