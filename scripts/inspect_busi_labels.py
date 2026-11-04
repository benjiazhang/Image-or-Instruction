from pathlib import Path
from PIL import Image
import numpy as np

labels_dir = Path("data/BUSI/BUSI/labels")

empty = []
unique_values = set()

for path in sorted(labels_dir.glob("*.png")):
    mask = np.array(Image.open(path))

    values = np.unique(mask)
    unique_values.update(values.tolist())

    if np.count_nonzero(mask) == 0:
        empty.append(path.name)

print(f"Total labels: {len(list(labels_dir.glob('*.png')))}")
print(f"Unique pixel values: {sorted(unique_values)}")
print(f"Empty labels: {len(empty)}")

if empty:
    print("Examples:", empty[:10])
