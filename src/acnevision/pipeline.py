"""End-to-end AcneVision inference: detect -> count -> grade -> (optional) restore.

Ties the three pillars together behind one small class:

1. **Detect** lesions with the trained YOLO model (Phase B).
2. **Count** them and **grade** severity with the Hayashi thresholds (Phase C).
3. Optionally **restore** the face by inpainting the detected lesions (Phase D).

Everything runs on CPU. The detector weights are produced by
``scripts/train_detector.py``; until then you can still exercise grading/restoration
logic directly through the Phase C/D modules.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .classification.severity import (
    fuse_severity,
    grade_from_count,
    grade_to_level,
    severity_index,
)
from .preprocessing.transforms import DEFAULT_IMGSZ
from .restoration.inpaint import inpaint_lesions

logger = logging.getLogger(__name__)


@dataclass
class AcneResult:
    """Outcome of running the pipeline on one image."""

    image_path: str
    boxes: list[tuple[float, float, float, float, float]]  # x1,y1,x2,y2,conf
    lesion_count: int
    severity: str
    level: int
    severity_index: int = 0
    restored_image: Image.Image | None = None

    def summary(self) -> dict[str, object]:
        """A JSON-friendly summary (without the restored image)."""
        return {
            "image_path": self.image_path,
            "lesion_count": self.lesion_count,
            "severity": self.severity,
            "level": self.level,
            "severity_index": self.severity_index,
            "num_boxes": len(self.boxes),
        }


class AcnePipeline:
    """Load a trained detector once and run full inference per image (CPU)."""

    def __init__(self, weights: Path, imgsz: int = DEFAULT_IMGSZ, conf: float = 0.09,
                 tta: bool = False, severity_weights: Path | str | None = None):
        from ultralytics import YOLO

        self.weights = str(weights)
        self.imgsz = imgsz
        self.conf = conf
        self.tta = tta  # test-time augmentation: ~+1pt grade accuracy, ~2.3x slower
        self.model = YOLO(self.weights)
        # Optional direct severity classifier, fused in to recover very_severe faces
        # where lesion counting saturates (raises grade accuracy 0.815 -> 0.832).
        self.sev_model = YOLO(str(severity_weights)) if severity_weights else None
        logger.info("Loaded detector %s (imgsz=%d, conf=%.2f, tta=%s, severity_cls=%s)",
                    self.weights, imgsz, conf, tta, bool(severity_weights))

    def detect(
        self, image: Path | str | Image.Image
    ) -> list[tuple[float, float, float, float, float]]:
        """Return detected lesion boxes ``(x1, y1, x2, y2, conf)`` in original px.

        ``image`` may be a file path or an in-memory :class:`PIL.Image.Image`
        (the latter is used by face-cropping and the Gradio demo).
        """
        source = str(image) if isinstance(image, (str, Path)) else image
        results = self.model.predict(
            source=source, imgsz=self.imgsz, conf=self.conf,
            augment=self.tta, device="cpu", verbose=False,
        )
        boxes: list[tuple[float, float, float, float, float]] = []
        for res in results:
            for b in res.boxes:
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
                boxes.append((x1, y1, x2, y2, float(b.conf[0])))
        return boxes

    def run(self, image: Path | str | Image.Image, restore: bool = False,
            method: str = "telea") -> AcneResult:
        """Run detect -> grade -> (optional) restore on one image (path or PIL)."""
        if isinstance(image, (str, Path)):
            label = str(image)
            pil = Image.open(image).convert("RGB")
        else:
            label = "<in-memory image>"
            pil = image.convert("RGB")

        boxes = self.detect(pil)
        count = len(boxes)
        severity = grade_from_count(count)

        # Fuse a direct severity classifier (if provided) to recover very_severe
        # faces the count rule under-grades.
        if self.sev_model is not None:
            res = self.sev_model.predict(source=pil, device="cpu", verbose=False)
            clf_severity = self.sev_model.names[int(res[0].probs.top1)]
            severity = fuse_severity(severity, clf_severity)

        restored = None
        if restore:
            restored = inpaint_lesions(
                pil, [(x1, y1, x2, y2) for x1, y1, x2, y2, _ in boxes],
                method=method,
            )

        return AcneResult(
            image_path=label, boxes=boxes, lesion_count=count,
            severity=severity, level=grade_to_level(severity),
            severity_index=severity_index(count),
            restored_image=restored,
        )
