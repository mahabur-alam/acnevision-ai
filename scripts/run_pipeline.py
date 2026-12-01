#!/usr/bin/env python3
"""Run the full AcneVision pipeline on an image: detect -> grade -> (optional) restore.

Run from the repo root with trained detector weights::

    python scripts/run_pipeline.py --image path/to/face.jpg \
        --weights models/trained/acne_yolo11s_960/weights/best.pt

    # Also produce a blemish-removed image + annotated + before/after comparison
    python scripts/run_pipeline.py --image face.jpg --weights best.pt \
        --restore --out outputs/predictions/face_restored.jpg

    # Reject non-face inputs, or focus on the detected face region
    python scripts/run_pipeline.py --image face.jpg --weights best.pt --require-face
    python scripts/run_pipeline.py --image face.jpg --weights best.pt --face-crop --restore

Everything runs on CPU.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Detect acne lesions, grade severity, optionally remove blemishes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--image", type=Path, required=True, help="Input face image.")
    p.add_argument("--weights", type=Path, required=True,
                   help="Trained YOLO detector weights (best.pt).")
    p.add_argument("--imgsz", type=int, default=960, help="Inference image size.")
    p.add_argument("--conf", type=float, default=0.09,
                   help="Detection confidence (0.09 is calibrated for grading accuracy).")
    p.add_argument("--tta", action="store_true",
                   help="Test-time augmentation: ~+1pt grade accuracy, ~2.3x slower.")
    p.add_argument("--severity-weights", type=Path, default=None,
                   help="Optional yolo11n-cls weights to fuse in (recovers very_severe; "
                        "grade accuracy 0.815 -> 0.832).")
    p.add_argument("--restore", action="store_true",
                   help="Also inpaint the detected lesions and write annotated + "
                        "before/after comparison images.")
    p.add_argument("--method", default="telea", choices=["telea", "ns"],
                   help="Inpainting algorithm.")
    p.add_argument("--require-face", action="store_true",
                   help="Reject the image (exit 2) if no face is detected.")
    p.add_argument("--face-crop", action="store_true",
                   help="Crop to the largest detected face before detection.")
    p.add_argument("--out", type=Path,
                   default=PROJECT_ROOT / "outputs" / "predictions" / "restored.jpg",
                   help="Where to save the restored image (with --restore). The "
                        "annotated and comparison images are saved alongside it.")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S",
    )
    log = logging.getLogger("run_pipeline")

    from acnevision.detection.face import crop_to_face, has_face
    from acnevision.pipeline import AcnePipeline
    from acnevision.restoration.compare import annotate_boxes, build_comparison

    original = Image.open(args.image).convert("RGB")

    # --- optional face gate / crop -------------------------------------------
    if args.require_face and not has_face(original):
        print("REJECTED: no face detected in the image.")
        return 2

    working = original
    if args.face_crop:
        cropped = crop_to_face(original)
        if cropped is None:
            if args.require_face:
                print("REJECTED: no face detected in the image.")
                return 2
            log.warning("No face found to crop; using the full image.")
        else:
            working, _ = cropped
            log.info("Cropped to face region %s -> %s", original.size, working.size)

    # --- detect -> grade -> (optional) restore -------------------------------
    pipe = AcnePipeline(weights=args.weights, imgsz=args.imgsz, conf=args.conf,
                        tta=args.tta, severity_weights=args.severity_weights)
    result = pipe.run(working, restore=args.restore, method=args.method)

    print("\n=== AcneVision result ===")
    print(json.dumps(result.summary(), indent=2))

    if args.restore and result.restored_image is not None:
        out = args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        stem = args.image.stem

        result.restored_image.save(out, quality=92)
        print(f"  restored image  : {out}")

        annotated = annotate_boxes(working, result.boxes)
        annotated_path = out.parent / f"{stem}_annotated.jpg"
        annotated.save(annotated_path, quality=92)
        print(f"  annotated image : {annotated_path}")

        caption = (
            f"{result.severity.replace('_', ' ')}  (level {result.level})  |  "
            f"lesions: {result.lesion_count}  |  severity index: {result.severity_index}/100"
        )
        compare = build_comparison(working, annotated, result.restored_image, caption)
        compare_path = out.parent / f"{stem}_compare.jpg"
        compare.save(compare_path, quality=92)
        print(f"  comparison image: {compare_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
