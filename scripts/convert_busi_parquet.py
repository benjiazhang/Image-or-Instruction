
from pathlib import Path
import io
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data/BUSI-original-staging/data/train-00000-of-00001.parquet"
OUTPUT = ROOT / "data/BUSI-reconstructed"

df = pd.read_parquet(PARQUET)

expected = {"benign": 437, "malignant": 210, "normal": 133}
actual = df["class_label"].value_counts().to_dict()

if len(df) != 780 or actual != expected:
    raise ValueError(f"Unexpected dataset: {len(df)} rows, {actual}")

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise SystemExit(f"Output directory is not empty: {OUTPUT}")

images_dir = OUTPUT / "images"
masks_dir = OUTPUT / "labels"
images_dir.mkdir(parents=True, exist_ok=True)
masks_dir.mkdir(parents=True, exist_ok=True)

def save_png(record, folder, name):
    raw = record["bytes"]
    if not raw:
        raise ValueError(f"Missing image bytes: {name}")

    img = Image.open(io.BytesIO(raw))
    img.load()
    img.save(folder / f"{name}.png", format="PNG")
    return img.size, img.mode

metadata = []

for _, row in df.iterrows():
    image_id = row["image_id"]
    name = image_id.replace(" ", "_")

    image_size, image_mode = save_png(row["image"], images_dir, name)
    mask_size, mask_mode = save_png(row["mask"], masks_dir, name)

    metadata.append({
        "image_id": image_id,
        "filename": f"{name}.png",
        "class_label": row["class_label"],
        "has_multifocal_lesion": row["has_multifocal_lesion"],
        "image_width": image_size[0],
        "image_height": image_size[1],
        "image_mode": image_mode,
        "mask_width": mask_size[0],
        "mask_height": mask_size[1],
        "mask_mode": mask_mode,
    })

pd.DataFrame(metadata).to_csv(OUTPUT / "metadata.csv", index=False)

print("Reconstruction complete.")
print("Images:", len(list(images_dir.glob("*.png"))))
print("Masks:", len(list(masks_dir.glob("*.png"))))
print("Output:", OUTPUT)

