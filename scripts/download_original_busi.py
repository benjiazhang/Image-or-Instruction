from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
STAGING_DIR = ROOT / "data" / "BUSI-original-staging"

REPO_ID = "MedOtter/BUSI"

if STAGING_DIR.exists() and any(STAGING_DIR.iterdir()):
    raise SystemExit(
        f"Staging directory is not empty: {STAGING_DIR}\n"
        "Inspect it before downloading again."
    )

STAGING_DIR.mkdir(parents=True, exist_ok=True)

print(f"Downloading {REPO_ID}...")
print(f"Destination: {STAGING_DIR}")

snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    local_dir=str(STAGING_DIR),
)

print("\nDownload completed.")
print(f"Files saved in: {STAGING_DIR}")
print("This is a re-hosted dataset; inspect its masks before using it.")
