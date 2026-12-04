#!/usr/bin/env python3
"""#6 Train a direct severity classifier (yolo11n-cls) on the face (CPU only).

A whole-face 4-class classifier (mild/moderate/severe/very_severe) that does NOT
have to count lesions -- aimed at the dense-face regime where count-based grading
saturates. Reports val top-1 accuracy; fusion with the count rule is evaluated
separately once this finishes.

Phase 8 (Stage B) retrains a stronger classifier -- bigger backbone, larger input,
longer schedule, and minority oversampling (built into the dataset)::

    python scripts/build_severity_cls_dataset.py --oversample
    python scripts/train_severity_classifier.py \
        --model yolo11s-cls.pt --imgsz 320 --epochs 80 --run-name acne_sev_cls_v2

then re-evaluate fusion with scripts/calibrate_grading.py (adopt only on a val win
over 0.832). Default --epochs is raised from the original 40 to 80.
"""
from __future__ import annotations

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data/processed/ACNE04/cls"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--model", default="yolo11n-cls.pt")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--run-name", default="acne_sev_cls")
    args = p.parse_args(argv)

    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(
        data=str(args.data.resolve()),
        imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        device="cpu",
        project=str((PROJECT_ROOT / "models" / "trained").resolve()),
        name=args.run_name, exist_ok=True,
        # modest augmentation for the imbalanced minority classes
        fliplr=0.5, hsv_v=0.4, hsv_s=0.4, degrees=5.0, translate=0.1, scale=0.3,
    )
    print("TRAIN DONE. best weights:",
          PROJECT_ROOT / "models/trained" / args.run_name / "weights/best.pt")
    print("val top-1 (from results):", getattr(results, "top1", "see results dir"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
