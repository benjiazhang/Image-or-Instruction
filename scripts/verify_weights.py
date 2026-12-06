"""Check a weights folder against weights.lock.json (the exact files behind results/).

    python scripts/verify_weights.py ~/weights            # sizes only (fast)
    python scripts/verify_weights.py ~/weights --hash     # also sha256 / md5 of every weight file (slow)

Expected layout: <weights_dir>/<model>/<file>, as written by gcp/vm/download_weights.py and
modal_app.download_weights. Exits non-zero if any file is missing or differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

LOCK = Path(__file__).resolve().parent.parent / "weights.lock.json"


def digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights_dir", type=Path)
    ap.add_argument("--hash", action="store_true", help="verify sha256/md5, not just sizes")
    ap.add_argument("--models", help="comma-separated subset, e.g. medsam3,unibiomed")
    args = ap.parse_args()

    lock = json.loads(LOCK.read_text())["models"]
    wanted = args.models.split(",") if args.models else list(lock)
    bad = 0
    for model in wanted:
        entry = lock[model]
        for rel, spec in entry["files"].items():
            path = args.weights_dir.expanduser() / model / rel
            if not path.exists():
                print(f"MISSING  {model}/{rel}"); bad += 1; continue
            if spec.get("size") is not None and path.stat().st_size != spec["size"]:
                print(f"SIZE     {model}/{rel}: {path.stat().st_size} != {spec['size']}"); bad += 1; continue
            if args.hash:
                for algo in ("sha256", "md5"):
                    if algo in spec and digest(path, algo) != spec[algo]:
                        print(f"HASH     {model}/{rel}: {algo} mismatch"); bad += 1
        print(f"checked  {model} ({entry.get('revision') or entry.get('source')})")
    print("OK: weights match weights.lock.json" if not bad else f"FAILED: {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
