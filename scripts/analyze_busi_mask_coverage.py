from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path("data/BUSI-reconstructed")
metadata = pd.read_csv(ROOT / "metadata.csv")

records = []

for _, row in metadata.iterrows():
    mask = np.array(
        Image.open(ROOT / "labels" / row["filename"]).convert("L")
    )
    coverage = np.count_nonzero(mask) / mask.size

    records.append({
        "filename": row["filename"],
        "class_label": row["class_label"],
        "coverage_percent": coverage * 100,
    })

df = pd.DataFrame(records)

print("\nMask coverage by class:")
print(df.groupby("class_label")["coverage_percent"].describe().round(3))

print("\nSmallest 10 non-empty masks:")
print(
    df[df["coverage_percent"] > 0]
    .nsmallest(10, "coverage_percent")
    .to_string(index=False)
)

print("\nLargest 10 masks:")
print(df.nlargest(10, "coverage_percent").to_string(index=False))

df.to_csv("outputs/busi_mask_coverage.csv", index=False)
print("\nSaved: outputs/busi_mask_coverage.csv")
