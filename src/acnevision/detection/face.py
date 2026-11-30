"""Face detection / non-face rejection (CPU only, no training).

The acne pipeline is meant for *face photos*. This module provides a cheap,
classical gate so obvious non-face inputs can be rejected and, optionally, the
image cropped to the face region before lesion detection.

It uses OpenCV's bundled Haar cascade (``haarcascade_frontalface_default.xml``)
-- no download, no GPU, no training. The cascade is conservative: it finds
frontal faces well and is only used as a *presence* check plus an optional crop,
not as a precise localizer. A learned detector (e.g. an SSD/YuNet DNN) can be
swapped in behind the same :func:`detect_faces` interface later.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Fraction of the larger image side used as the cascade's minimum face size, so a
# tiny background face in a group photo doesn't count as "this is a face photo".
_MIN_FACE_FRAC = 0.15

FaceBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels


@lru_cache(maxsize=1)
def _cascade():
    """Load (once) OpenCV's bundled frontal-face Haar cascade."""
    import cv2

    path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    clf = cv2.CascadeClassifier(str(path))
    if clf.empty():
        raise RuntimeError(f"Could not load Haar cascade from {path}")
    return clf


def detect_faces(image: Image.Image, min_face_frac: float = _MIN_FACE_FRAC) -> list[FaceBox]:
    """Return face boxes ``(x1, y1, x2, y2)`` found in ``image`` (may be empty).

    ``min_face_frac`` sets the minimum face side as a fraction of the larger image
    dimension, filtering out tiny spurious hits.
    """
    import cv2

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    min_side = int(min(rgb.shape[:2]) * min_face_frac)
    faces = _cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5,
        minSize=(max(20, min_side), max(20, min_side)),
    )
    return [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in faces]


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
