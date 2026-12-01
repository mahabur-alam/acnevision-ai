#!/usr/bin/env python3
"""Build an Ultralytics image-classification dataset for severity (#6).

Creates the folder structure Ultralytics `yolo classify` expects::

    <out>/train/<severity>/<image>.jpg
    <out>/val/<severity>/<image>.jpg

using symlinks to the processed JPGs. Severity label + split come from
``annotations.jsonl`` (``split`` train -> train, test -> val). CPU-only, no model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANN = PROJECT_ROOT / "data/processed/ACNE04/train/annotations.jsonl"
DEFAULT_IMG = PROJECT_ROOT / "data/processed/ACNE04/train/images"
DEFAULT_OUT = PROJECT_ROOT / "data/processed/ACNE04/cls"
SPLIT_MAP = {"train": "train", "test": "val"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ann", type=Path, default=DEFAULT_ANN)
    p.add_argument("--images", type=Path, default=DEFAULT_IMG)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)

    rows = [json.loads(line) for line in open(args.ann)]
    counts: dict[str, dict[str, int]] = {"train": {}, "val": {}}
    made = 0
    for r in rows:
        split = SPLIT_MAP.get(r["split"])
        if split is None:
            continue
        sev = r["severity"]
        src = (args.images / r["image_file"]).resolve()
        if not src.exists():
            continue
        dst_dir = args.out / split / sev
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / r["image_file"]
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
        counts[split][sev] = counts[split].get(sev, 0) + 1
        made += 1

    print(f"linked {made} images into {args.out}")
    for split in ("train", "val"):
        print(f"  {split}: {counts[split]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
