
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path("data/BUSI-reconstructed")
OUTPUT = Path("outputs/busi_overlays")
OUTPUT.mkdir(parents=True, exist_ok=True)

samples = [
    "benign_(1).png",
    "malignant_(1).png",
    "normal_(1).png",
]

for name in samples:
    image = np.array(
        Image.open(ROOT / "images" / name).convert("RGB")
    ).astype(np.float32)

    mask = np.array(
        Image.open(ROOT / "labels" / name).convert("L")
    ) > 0

    # Highlight the mask in red while preserving the ultrasound image.
    overlay = image.copy()
    overlay[mask] = (
        0.5 * overlay[mask]
        + 0.5 * np.array([255, 0, 0])
    )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    Image.fromarray(overlay).save(OUTPUT / name)

    print(
        f"{name}: "
        f"mask coverage = {100 * mask.mean():.2f}%"
    )

print(f"\nOverlays saved in: {OUTPUT}")

