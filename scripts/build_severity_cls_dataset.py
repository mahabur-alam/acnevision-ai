#!/usr/bin/env python3
"""Build an Ultralytics image-classification dataset for severity (#6).

Creates the folder structure Ultralytics `yolo classify` expects::

    <out>/train/<severity>/<image>.jpg
    <out>/val/<severity>/<image>.jpg

using symlinks to the processed JPGs. Severity label + split come from
``annotations.jsonl`` (``split`` train -> train, test -> val). CPU-only, no model.

Phase 8 (Stage B): ``--oversample`` duplicates the minority severity classes
(severe / very_severe) in the **train split only** so the imbalanced minorities
(very_severe n~103 vs moderate n~506) get more gradient steps. Duplicates are
extra symlinks named ``<stem>.dupN.jpg`` to the same source; the val split is
never touched, so evaluation stays honest.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANN = PROJECT_ROOT / "data/processed/ACNE04/train/annotations.jsonl"
DEFAULT_IMG = PROJECT_ROOT / "data/processed/ACNE04/train/images"
DEFAULT_OUT = PROJECT_ROOT / "data/processed/ACNE04/cls"
SPLIT_MAP = {"train": "train", "test": "val"}


def _link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ann", type=Path, default=DEFAULT_ANN)
    p.add_argument("--images", type=Path, default=DEFAULT_IMG)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--oversample", action="store_true",
                   help="Oversample minority classes in the train split (Stage B).")
    p.add_argument("--oversample-to", default="max",
                   help="'max' (match the largest train class) or an integer target "
                        "count per class. Only classes below the target are duplicated.")
    args = p.parse_args(argv)

    rows = [json.loads(line) for line in open(args.ann)]
    counts: dict[str, dict[str, int]] = {"train": {}, "val": {}}
    # train source paths per class, for oversampling
    train_sources: dict[str, list[tuple[str, Path]]] = defaultdict(list)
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
        _link(src, dst_dir / r["image_file"])
        counts[split][sev] = counts[split].get(sev, 0) + 1
        if split == "train":
            train_sources[sev].append((r["image_file"], src))
        made += 1

    print(f"linked {made} images into {args.out}")
    for split in ("train", "val"):
        print(f"  {split}: {counts[split]}")

    if args.oversample:
        target = (max(counts["train"].values()) if args.oversample_to == "max"
                  else int(args.oversample_to))
        print(f"oversampling train minority classes up to {target} each")
        dup_total = 0
        for sev, sources in train_sources.items():
            have = len(sources)
            dst_dir = args.out / "train" / sev
            k = 0
            while have + k < target:
                orig_name, src = sources[k % len(sources)]
                stem = Path(orig_name).stem
                dup = k // len(sources) + 1
                _link(src, dst_dir / f"{stem}.dup{dup}.jpg")
                k += 1
            dup_total += k
            if k:
                print(f"  {sev}: {have} -> {have + k} (+{k} duplicates)")
        print(f"  added {dup_total} duplicate symlinks (val untouched)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
