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

<!--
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
│       ├── acne_yolo11n_640_baseline/   # baseline detector (YOLO11n @ 640, 20 epochs)
│       ├── acne_yolo11s_960/            # parent detector / grade model (YOLO11s @ 960, 50 epochs)
│       ├── acne_yolo11s_960_aug/        # fine-tuned detector / best counter (30 epochs)
│       ├── acne_sev_cls/                # severity classifier v1 (YOLO11s-cls @ 320)
│       └── acne_sev_cls_v2/             # severity classifier v2 (very_severe fusion)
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
-->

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

## Model comparison & results

All numbers are on the official ACNE04 **test** split used as validation (292
images), CPU-only, single-split (5-fold CV mean±std is deferred). Detection values
are final-epoch from each run's `results.csv`; grading values come from a live
292-face sweep. Full report with figures:
[docs/performance_report.md](docs/performance_report.md).

### 1. Lesion detectors (box-level, single class `lesion`)

| Model | Run | Epochs | mAP@50 | mAP@50-95 | Precision | Recall | Role |
|---|---|---|---|---|---|---|---|
| YOLO11n @ 640 (baseline) | `acne_yolo11n_640_baseline` | 20 | 0.300 | 0.078 | 0.384 | 0.390 | superseded |
| **YOLO11s @ 960 (parent)** | `acne_yolo11s_960` | 50 | 0.322 | 0.083 | 0.413 | 0.394 | **grade model (default)** |
| YOLO11s @ 960 aug (fine-tune) | `acne_yolo11s_960_aug` | 30 | **0.332** | **0.086** | **0.436** | 0.387 | best **counter** |

The `aug` fine-tune has the highest box mAP and the best lesion **count** (MAE
**3.64**, bias −0.01 vs. the parent's 4.15 / +0.72), so it is the recommended
model for count/heatmap features. It grades slightly *worse* than the parent,
so the parent stays the default grade model. A WBF `parent+aug` ensemble was
rejected — grade tie at ~2× CPU cost and worse count MAE (4.61).

### 2. Severity classifiers (auxiliary, YOLO11s-cls @ 320)

| Model | Run | Epochs | Val top-1 | Standalone grade acc | Role |
|---|---|---|---|---|---|
| Severity-cls v1 | `acne_sev_cls` | 40 | 0.747 | 0.791 | superseded |
| **Severity-cls v2** | `acne_sev_cls_v2` | 80 | **0.760** | **0.805** | **very_severe fusion** |

Neither classifier beats the count-only grade (0.815) on its own, so neither
replaces the detector. v2 (minority-oversampled) is used in a narrow **fusion**
rule — it overrides the count-derived grade only when it predicts `very_severe`,
which recovers the dense-face under-count.

### 3. End-to-end severity grading — the metric that matters

Lesion count → rule-based Hayashi band. Measured over all 292 val faces:

| Configuration | Grade exact | Within-1 band | Rel. speed |
|---|---|---|---|
| Baseline — parent @ conf 0.10 | 0.788 | 0.997 | 1× |
| + conf 0.09 + learned cutoffs (4/20/36) | 0.825 | 1.000 | 1× |
| + v1 classifier fusion | 0.832 | 1.000 | 1× |
| **Fast default — + v2 classifier fusion** | **0.836** | 1.000 | 1× |
| **Opt-in best — + TTA + v2 fusion** | **0.843** | 1.000 | ~2.3× |

Within-1-band is **perfect** for every calibrated config, so the remaining ~16%
are all adjacent-band flips (mild↔moderate boundary, very_severe under-prediction).
The improvement program raised the adopted grade accuracy from 0.788 to **0.836**
with no speed cost. See [docs/calibration.json](docs/calibration.json) for the
chosen operating point and [docs/cpu_improvement_plan.md](docs/cpu_improvement_plan.md)
for what was tried and rejected (SAHI, expected-count, count correction, ensemble).

### Known limitations

Absolute box mAP (~0.32) is modest — acne lesions are small, dense, and
overlapping, which is hard on CPU-scale models — and box mAP understates the
system, whose target is the severity grade, not pixel-perfect boxes. Other
limitations: reduced recall on small/faint lesions, class imbalance
(severe/very-severe underrepresented), count saturation on very dense faces, no
fairness/skin-tone evaluation yet, single-split only, cosmetic (non-dermatological)
restoration, and CPU-only inference (~0.35 s/image) not optimized for real-time or
mobile.

See [docs/model_card.md](docs/model_card.md) for full metrics and the complete
discussion of these limitations.
