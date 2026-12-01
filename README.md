# AcneVision AI

A CPU-only computer-vision pipeline built on the **ACNE04** facial-acne dataset.
Given a face photo, it detects the face, detects acne lesions (YOLO11), grades
severity using rule-based Hayashi thresholds, and can optionally remove lesions
via OpenCV inpainting to produce a before/after comparison. A Gradio web demo is
included. **No GPU is required.**

![AcneVision before/after](docs/assets/hero_before_after.jpg)

*Original · detected lesions · blemish-removed — YOLO11s @ 960px, conf 0.10.*

> **Status:** dataset preparation, full EDA, lesion detection training (baseline +
> YOLO11s@960), face detection, severity grading, restoration, the end-to-end
> pipeline, a results notebook, a Gradio demo, packaging (`pyproject.toml`), and
> CI are all implemented and working. See
> [docs/detection.md](docs/detection.md) for pipeline design,
> [docs/model_card.md](docs/model_card.md) for model details and limitations,
> [docs/acne04_eda_report.md](docs/acne04_eda_report.md) for the EDA, and
> [docs/next_phase_plan.md](docs/next_phase_plan.md) for remaining work
> (5-fold cross-validation metrics).

## Objectives

- Convert the raw ACNE04 Arrow shards into plain JPG images.
- **Preserve every annotation** (severity, lesion counts, lesion bounding boxes,
  train/test split, and 5-fold cross-validation assignments) in an easy-to-use
  `annotations.jsonl` file.
- Produce a reproducible dataset summary.
- Provide a clean, scalable project layout for CV development.

## Dataset

**ACNE04** — 1,457 facial acne photographs with 4-level severity grades and
lesion-level bounding boxes.

- Source: [`Layered-Labs/ACNE04`](https://huggingface.co/datasets/Layered-Labs/ACNE04)
  (repackaging of the original ACNE04 by Wu et al., ICCV 2019).
- **License: academic / research use only — not for commercial use.**

See [docs/dataset_documentation.md](docs/dataset_documentation.md) for the full
schema, severity distribution, citation, and usage restrictions.

## Project structure

```text
acnevision-ai/
├── app.py                          # Gradio demo entry point
├── download_dataset.py             # fetch ACNE04 from Hugging Face
├── extract_images.py
├── data/
│   ├── raw/                        # ACNE04 .arrow shards (git-ignored)
│   └── processed/                  # JPGs, annotations.jsonl, YOLO dataset (git-ignored)
├── docs/                           # EDA report, dataset docs, detection design, model card, plans
├── models/
│   ├── checkpoints/                # (git-ignored contents)
│   └── trained/
│       ├── acne_yolo11n_640_baseline/   # baseline run (YOLO11n @ 640, 20 epochs)
│       └── acne_yolo11s_960/            # reference run (YOLO11s @ 960, 50 epochs)
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_severity_analysis.ipynb
│   ├── 03_bounding_box_analysis.ipynb
│   ├── 04_dataset_visualization.ipynb
│   └── 05_results.ipynb            # detection metrics, severity confusion matrix, examples
├── outputs/                         # detection_eval/ figures/ predictions/ logs/ (git-ignored contents)
├── scripts/
│   ├── convert_acne04.py           # Arrow -> JPG + annotations.jsonl
│   ├── prepare_yolo_dataset.py     # annotations.jsonl -> YOLO-format dataset
│   ├── train_detector.py          # train/evaluate the YOLO11 detector
│   └── run_pipeline.py             # run the full pipeline on one image
├── src/acnevision/
│   ├── data/                       # convert / inspect / validate / EDA
│   ├── detection/                  # face.py (YuNet), train.py, evaluate.py, prepare_yolo.py
│   ├── classification/severity.py  # Hayashi grading + severity index
│   ├── preprocessing/transforms.py
│   ├── restoration/                # inpaint.py, compare.py
│   └── pipeline.py                 # AcnePipeline orchestrator
├── tests/                          # pytest unit tests
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Installation

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install the CPU-only PyTorch build FIRST (never CUDA), then the rest
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
# For tests, notebooks, and the Gradio demo as well:
python -m pip install -r requirements-dev.txt
```

If a fresh venv's `pip` command fails with a stale shebang error, invoke pip via
`python -m pip` as shown above.

## Pipeline usage

All steps run on CPU. See [docs/detection.md](docs/detection.md) for full design
notes.

```bash
# 1. Download the dataset (not committed to git)
python download_dataset.py

# 2. Convert the raw Arrow shards to JPGs + annotations.jsonl
python scripts/convert_acne04.py

# 3. Build the YOLO-format dataset from the processed annotations
python scripts/prepare_yolo_dataset.py                 # uses the default 'split'

# 4. Train the detector (CPU; can be slow)
python scripts/train_detector.py                       # or add --model yolo11s.pt --imgsz 960

# 5. Run the full pipeline on a face image (reference YOLO11s @ 960)
python scripts/run_pipeline.py --image face.jpg \
    --weights models/trained/acne_yolo11s_960/weights/best.pt --imgsz 960 --restore \
    --out outputs/predictions/face_restored.jpg
```

Useful flags:

| Script | Flags |
|---|---|
| `convert_acne04.py` | `--force` `--raw-dir` `--out-dir` `--quality` `--inspect` `--validate` |
| `prepare_yolo_dataset.py` | `--processed-dir` `--out-dir` `--fold` `--log-level` |
| `train_detector.py` | `--model` `--imgsz` `--epochs` `--batch` `--run-name` `--eval-only` `--weights` `--no-eval` |
| `run_pipeline.py` | `--imgsz` `--conf` `--restore` `--method {telea,ns}` `--require-face` `--face-crop` `--out` |

Severity grading needs no training — it maps the detected lesion count to a
class using Hayashi count thresholds (`≤5` mild, `6–20` moderate, `21–50`
severe, `≥51` very severe), which reproduces the dataset's own labels exactly.

**Note:** trained weights (`models/trained/*/weights/*.pt`) are git-ignored, so
you need to run step 4 (or supply your own `best.pt`) before steps 5 or the demo
below will work.

## Gradio demo

```bash
python app.py                                             # uses the baseline checkpoint by default
ACNE_WEIGHTS=models/trained/acne_yolo11s_960/weights/best.pt python app.py
python app.py --weights path/to/best.pt --conf 0.10 --imgsz 640 --share
```

Upload a face photo to see detected lesions, an optional inpainted before/after
comparison, and a summary with severity level, lesion count, and a 0–100
severity index. Flags: `--weights` (default
`models/trained/acne_yolo11n_640_baseline/weights/best.pt`, overridable via the
`ACNE_WEIGHTS` env var), `--imgsz`, `--conf`, `--host`, `--port`, `--share`.

This is a research/education tool, **not a medical device**.

## Results notebook

[notebooks/05_results.ipynb](notebooks/05_results.ipynb) reports detection
metrics (precision/recall/mAP from `results.csv`), a severity confusion matrix,
a predicted-vs-true lesion-count calibration scatter, and a before/after example
grid. Switch the `RUN_NAME`/`WEIGHTS` config cell to evaluate a different
checkpoint.

## Running the tests

```bash
python -m pytest tests/ -q
```

The tests use tiny synthetic data, so they run fast and do not need the full
dataset.

## Current results & limitations

Detection metrics on the official ACNE04 test split used as validation (292
images), final-epoch values from each run's `results.csv`:

| Model | Run | Epochs | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| YOLO11n @ 640 (baseline) | `acne_yolo11n_640_baseline` | 20 | 0.300 | 0.078 | 0.384 | 0.390 |
| **YOLO11s @ 960 (reference)** | `acne_yolo11s_960` | 50 | **0.322** | **0.083** | **0.413** | **0.394** |

These are single-split numbers; 5-fold cross-validation (mean±std) is deferred.
Absolute mAP is modest — acne lesions are small, dense, and overlapping, which is
hard on CPU-scale models; the detector is a reproducible baseline to improve on.
End-to-end this still grades severity correctly **78.8%** of the time (and within
one band **99.7%**) on the full 292-image val set — see
[docs/performance_report.md](docs/performance_report.md) for the full report with
count-calibration and confusion-matrix figures.

See [docs/model_card.md](docs/model_card.md) for full metrics and known
limitations, including: reduced recall on small lesions, class imbalance
(severe/very-severe underrepresented), no fairness/skin-tone evaluation yet,
restoration is cosmetic only (not dermatological), and the pipeline is CPU-only
and not optimized for real-time or mobile use.

## License & data use

The **code** in this repository is yours to license as you wish. The **ACNE04
dataset is academic / research use only and must not be used commercially** —
this project does not change those terms. See
[docs/dataset_documentation.md](docs/dataset_documentation.md).
