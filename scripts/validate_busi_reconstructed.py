
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/BUSI-reconstructed"

images = DATA / "images"
masks = DATA / "labels"

image_files = {p.name for p in images.glob("*.png")}
mask_files = {p.name for p in masks.glob("*.png")}

print("Image count:", len(image_files))
print("Mask count:", len(mask_files))
print("Missing masks:", len(image_files - mask_files))
print("Missing images:", len(mask_files - image_files))

metadata = pd.read_csv(DATA / "metadata.csv")

empty_masks = []
dimension_mismatches = []
mask_values = set()

for _, row in metadata.iterrows():
    name = row["filename"]

    with Image.open(images / name) as image:
        image_size = image.size

    with Image.open(masks / name) as mask:
        mask_array = np.array(mask)
        mask_size = mask.size

    if image_size != mask_size:
        dimension_mismatches.append(name)

    mask_values.update(np.unique(mask_array).tolist())

    if np.count_nonzero(mask_array) == 0:
        empty_masks.append(name)

print("\nDimension mismatches:", len(dimension_mismatches))
print("Empty masks:", len(empty_masks))
print("Unique mask pixel values:", sorted(mask_values))

print("\nEmpty masks by class:")
empty_df = metadata[metadata["filename"].isin(empty_masks)]
print(empty_df["class_label"].value_counts().to_string())

print("\nClass distribution:")
print(metadata["class_label"].value_counts().to_string())

