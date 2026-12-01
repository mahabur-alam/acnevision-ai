"""Tests for the YuNet face-detection gate (deterministic negative paths).

A reliable *positive* face test needs a real face image and is left to the
pipeline-level checks; here we assert the cheap non-face rejection behaviour and
the missing-model error, which are deterministic and fast.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from acnevision.detection import face


def _flat(size=(200, 200), color=(123, 117, 110)) -> Image.Image:
    return Image.new("RGB", size, color)


def test_flat_image_has_no_face() -> None:
    img = _flat()
    assert face.has_face(img) is False
    assert face.detect_faces(img) == []
    assert face.largest_face(img) is None
    assert face.crop_to_face(img) is None


def test_random_noise_has_no_face() -> None:
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    img = Image.fromarray(arr, "RGB")
    assert face.has_face(img) is False


def test_missing_model_raises_runtime_error(monkeypatch, tmp_path) -> None:
    missing = tmp_path / "does_not_exist.onnx"
    monkeypatch.setattr(face, "MODEL_PATH", missing)
    face._detector.cache_clear()  # drop any cached real detector
    try:
        with pytest.raises(RuntimeError):
            face.detect_faces(_flat())
    finally:
        face._detector.cache_clear()  # restore for other tests
