#!/usr/bin/env python3
"""#5 Fine-tune the lesion detector with stronger augmentation (CPU only).

Continues from the current reference weights (`acne_yolo11s_960/best.pt`) with a
heavier augmentation recipe aimed at lifting recall on small / faint lesions (which
drives dense-face under-counting). Single detection class, so "imbalance" here means
hard/rare lesion *appearances*, addressed via augmentation, not class weights.

Reuses `acnevision.detection.train.train_detector` (forces device=cpu, merges these
overrides onto the EDA defaults). Evaluate the result with the same val protocol as
`docs/performance_report.md` once it finishes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DEFAULT_WEIGHTS = PROJECT_ROOT / "models/trained/acne_yolo11s_960/weights/best.pt"
DEFAULT_DATA = PROJECT_ROOT / "data/processed/ACNE04/yolo/data.yaml"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--run-name", default="acne_yolo11s_960_aug")
    args = p.parse_args(argv)

    from acnevision.detection.train import train_detector

    # Heavier augmentation than the conservative EDA defaults, to broaden lesion
    # appearances and improve small-object recall. Lower lr0 since we continue from
    # already-trained weights.
    aug = dict(
        lr0=0.005, mosaic=1.0, close_mosaic=10, mixup=0.15, scale=0.6,
        translate=0.12, degrees=5.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.5,
        erasing=0.4, fliplr=0.5,
    )
    train_detector(
        data_yaml=args.data, model_weights=str(args.weights),
        run_name=args.run_name, imgsz=args.imgsz, epochs=args.epochs,
        batch=args.batch, **aug,
    )
    print("FINE-TUNE DONE:",
          PROJECT_ROOT / "models/trained" / args.run_name / "weights/best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
