from pathlib import Path

root = Path("data/BUSI/BUSI")
images_dir = root / "images"
labels_dir = root / "labels"

images = {p.name for p in images_dir.glob("*.png")}
labels = {p.name for p in labels_dir.glob("*.png")}

missing_labels = sorted(images - labels)
orphan_labels = sorted(labels - images)

print(f"Images: {len(images)}")
print(f"Labels: {len(labels)}")
print(f"Images without labels: {len(missing_labels)}")
print(f"Labels without images: {len(orphan_labels)}")

if missing_labels:
    print("\nMissing labels (first 10):", missing_labels[:10])

if orphan_labels:
    print("\nOrphan labels (first 10):", orphan_labels[:10])

if not missing_labels and not orphan_labels:
    print("\nSUCCESS: Every image has a matching label filename.")
