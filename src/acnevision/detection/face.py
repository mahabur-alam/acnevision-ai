"""Face detection / non-face rejection (CPU only, no training).

The acne pipeline is meant for *face photos*. This module provides a cheap gate so
obvious non-face inputs can be rejected and, optionally, the image cropped to the
face region before lesion detection.

It uses OpenCV's **YuNet** detector (``cv2.FaceDetectorYN``) with a small vendored
ONNX model (``assets/face_detection_yunet_2023mar.onnx``, from the Apache-2.0
OpenCV Zoo). This is the modern replacement for the old Haar cascade, which newer
OpenCV (5.x) no longer bundles. It is CPU-only, needs no download at runtime, and
is used as a *presence* check plus an optional crop -- not a precise localizer.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent / "assets" / "face_detection_yunet_2023mar.onnx"

# Minimum face side as a fraction of the larger image dimension, so a tiny
# background face (or a false positive) doesn't count as "this is a face photo".
# Calibrated on ACNE04: real faces score ~0.51-0.80 (close-up, high-res photos
# make YuNet less confident), while non-faces (noise/flat colour) stay <=0.13.
# 0.40 sits in that gap with margin on both sides.
_MIN_FACE_FRAC = 0.15
_SCORE_THRESHOLD = 0.40

FaceBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels


@lru_cache(maxsize=1)
def _detector():
    """Load (once) the YuNet face detector from the vendored ONNX model."""
    import cv2

    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"YuNet model not found at {MODEL_PATH}. It should be vendored in the "
            "repo under src/acnevision/detection/assets/."
        )
    return cv2.FaceDetectorYN.create(
        str(MODEL_PATH), "", (320, 320),
        score_threshold=_SCORE_THRESHOLD, nms_threshold=0.3, top_k=5000,
    )


def detect_faces(image: Image.Image, min_face_frac: float = _MIN_FACE_FRAC) -> list[FaceBox]:
    """Return face boxes ``(x1, y1, x2, y2)`` found in ``image`` (may be empty).

    ``min_face_frac`` sets the minimum face side as a fraction of the larger image
    dimension, filtering out tiny spurious hits.
    """
    import cv2

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    det = _detector()
    det.setInputSize((w, h))
    _, faces = det.detect(bgr)
    if faces is None:
        return []

    min_side = min(h, w) * min_face_frac
    out: list[FaceBox] = []
    for f in faces:
        x, y, fw, fh = (float(v) for v in f[:4])
        if min(fw, fh) < min_side:
            continue
        x1 = max(0, int(round(x)))
        y1 = max(0, int(round(y)))
        x2 = min(w, int(round(x + fw)))
        y2 = min(h, int(round(y + fh)))
        if x2 > x1 and y2 > y1:
            out.append((x1, y1, x2, y2))
    return out


def has_face(image: Image.Image, min_face_frac: float = _MIN_FACE_FRAC) -> bool:
    """True if at least one face is detected in ``image``."""
    return len(detect_faces(image, min_face_frac=min_face_frac)) > 0


def largest_face(image: Image.Image, min_face_frac: float = _MIN_FACE_FRAC) -> FaceBox | None:
    """Return the biggest detected face box, or ``None`` if no face is found."""
    faces = detect_faces(image, min_face_frac=min_face_frac)
    if not faces:
        return None
    return max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


def crop_to_face(
    image: Image.Image, margin: float = 0.25, min_face_frac: float = _MIN_FACE_FRAC
) -> tuple[Image.Image, FaceBox] | None:
    """Crop ``image`` to its largest face, padded by ``margin`` on each side.

    Returns ``(cropped_image, crop_box)`` where ``crop_box`` is in the *original*
    image's pixel coordinates (so detections on the crop can be mapped back), or
    ``None`` if no face is detected.
    """
    box = largest_face(image, min_face_frac=min_face_frac)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    mx, my = int(w * margin), int(h * margin)
    cx1 = max(0, x1 - mx)
    cy1 = max(0, y1 - my)
    cx2 = min(image.width, x2 + mx)
    cy2 = min(image.height, y2 + my)
    return image.convert("RGB").crop((cx1, cy1, cx2, cy2)), (cx1, cy1, cx2, cy2)
