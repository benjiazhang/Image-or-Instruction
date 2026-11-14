"""Portable image, CSV-manifest, and JSONL I/O for the evaluation pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def portable(path: str | Path) -> str:
    """Store paths relative to the repository when possible, absolute otherwise.

    The unresolved path is tried first: on Modal, results/ is a symlink into the Volume, and
    resolving it would turn results/... into an absolute /__modal/volumes/... path.
    """
    path = Path(path)
    for candidate in (Path.cwd() / path if not path.is_absolute() else path, path.resolve()):
        try:
            return candidate.relative_to(ROOT).as_posix()
        except ValueError:
            pass
    return str(path.resolve())


def resolve(path: str | Path) -> Path:
    """Resolve a manifest path from the repository root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_rgb(path: str | Path) -> np.ndarray:
    """Load an image as an HxWx3 uint8 RGB array."""
    with Image.open(resolve(path)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def load_mask(path: str | Path | None, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Load a binary mask, or an all-empty mask if *path* is None."""
    if path is None:
        if shape is None:
            raise ValueError("shape is required when loading an empty mask")
        return np.zeros(shape, dtype=bool)
    with Image.open(resolve(path)) as image:
        if shape is not None and image.size != (shape[1], shape[0]):
            image = image.resize((shape[1], shape[0]), Image.Resampling.NEAREST)
        return np.asarray(image.convert("L"), dtype=np.uint8) > 0


def save_mask(mask: np.ndarray, path: str | Path) -> None:
    """Save a boolean-like mask as a conventional 0/255 single-channel PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(mask, dtype=bool).astype(np.uint8) * 255, mode="L").save(path)


def read_jsonl(path: str | Path) -> Iterable[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(rows: Iterable[dict], path: str | Path, append: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


_INT_FIELDS = {"has_lesion", "height", "width"}
_FLOAT_FIELDS = {"lesion_area_frac"}


def read_manifest(path: str | Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in _INT_FIELDS:
            if key in row:
                row[key] = int(row[key])
        for key in _FLOAT_FIELDS:
            if key in row:
                row[key] = float(row[key])
        row["cluster"] = row.get("cluster") or ""
    return rows


def write_manifest(rows: Iterable[dict], path: str | Path) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("refusing to write an empty manifest")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
