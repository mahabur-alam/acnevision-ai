#!/usr/bin/env python3
"""Gradio demo for the AcneVision pipeline (CPU only).

Upload a face photo and see, in one view: the detected acne lesions, the severity
grade + 0-100 index, and a before/after (original -> blemish-removed) comparison.

Run from the repo root (after ``pip install gradio``)::

    python app.py                                  # uses the default weights below
    ACNE_WEIGHTS=models/trained/acne_yolo11n_640_baseline/weights/best.pt python app.py
    python app.py --weights path/to/best.pt --conf 0.10 --imgsz 640 --share

The weights default to the reference YOLO11s@960 run; override via ``--weights``
(or the ``ACNE_WEIGHTS`` env var), e.g. to fall back to the lighter baseline.
Everything runs on CPU and reuses :class:`acnevision.pipeline.AcnePipeline`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_WEIGHTS = os.environ.get(
    "ACNE_WEIGHTS",
    str(PROJECT_ROOT / "models" / "trained" / "acne_yolo11s_960" / "weights" / "best.pt"),
)

# Lesion colour / severity palette, mirrored from the EDA + compare renderer.
SEVERITY_BLURB = {
    "mild": "Few lesions — mild acne.",
    "moderate": "A moderate number of lesions.",
    "severe": "Many lesions — severe acne.",
    "very_severe": "Very many lesions — very severe acne.",
}


def build_demo(weights: str, imgsz: int, conf: float, tta: bool = False,
               severity_weights: str | None = None):
    """Build and return the Gradio Blocks app (does not launch it).

    Kept separate from ``launch`` so it can be imported and smoke-tested headlessly.
    """
    import gradio as gr

    from acnevision.pipeline import AcnePipeline
    from acnevision.restoration.compare import annotate_boxes, build_comparison

    # Load the detector once, lazily on first use, so importing this module (e.g.
    # for a smoke test) doesn't require the weights to exist.
    state: dict[str, AcnePipeline] = {}

    def _pipe() -> AcnePipeline:
        if "pipe" not in state:
            if not Path(weights).exists():
                raise FileNotFoundError(
                    f"Detector weights not found: {weights}. Train a model first "
                    "(scripts/train_detector.py) or pass --weights / ACNE_WEIGHTS."
                )
            state["pipe"] = AcnePipeline(weights=weights, imgsz=imgsz, conf=conf, tta=tta,
                                         severity_weights=severity_weights)
        return state["pipe"]

    def analyze(image: Image.Image, restore: bool):
        if image is None:
            return None, None, "Upload a face photo to begin."
        image = image.convert("RGB")
        result = _pipe().run(image, restore=restore)
        annotated = annotate_boxes(image, result.boxes)
        restored = result.restored_image if restore else image
        caption = (
            f"{result.severity.replace('_', ' ')} (level {result.level})  |  "
            f"lesions: {result.lesion_count}  |  index: {result.severity_index}/100"
        )
        comparison = build_comparison(image, annotated, restored, caption)
        summary_md = (
            f"### {result.severity.replace('_', ' ').title()}  "
            f"(severity index **{result.severity_index}/100**)\n\n"
            f"- **Lesions detected:** {result.lesion_count}\n"
            f"- **Grade:** {result.severity} (level {result.level})\n\n"
            f"{SEVERITY_BLURB.get(result.severity, '')}\n\n"
            f"_Research/education tool — not a medical device._"
        )
        return annotated, comparison, summary_md

    with gr.Blocks(title="AcneVision AI") as demo:
        gr.Markdown(
            "# AcneVision AI\n"
            "Upload a face photo to detect acne lesions, grade severity, and preview "
            "blemish removal. CPU-only. **Research/education tool — not a medical "
            "device.** (ACNE04 is academic / non-commercial use only.)"
        )
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Face photo", sources=["upload", "clipboard"])
                restore_cb = gr.Checkbox(value=True, label="Remove blemishes (inpaint)")
                btn = gr.Button("Analyze", variant="primary")
            with gr.Column():
                out_annotated = gr.Image(type="pil", label="Detected lesions")
                out_summary = gr.Markdown()
        out_compare = gr.Image(type="pil", label="Original | Detected | Restored")

        btn.click(analyze, inputs=[inp, restore_cb],
                  outputs=[out_annotated, out_compare, out_summary])

    return demo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AcneVision Gradio demo (CPU).")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Trained detector weights.")
    p.add_argument("--imgsz", type=int, default=960, help="Inference image size.")
    p.add_argument("--conf", type=float, default=0.09,
                   help="Detection confidence (0.09 is calibrated for grading accuracy).")
    p.add_argument("--tta", action="store_true",
                   help="Test-time augmentation: ~+1pt grade accuracy, ~2.3x slower.")
    p.add_argument("--severity-weights", default=None,
                   help="Optional yolo11n-cls weights to fuse in (recovers very_severe).")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="Create a public Gradio link.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    demo = build_demo(args.weights, args.imgsz, args.conf, tta=args.tta,
                      severity_weights=args.severity_weights)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
