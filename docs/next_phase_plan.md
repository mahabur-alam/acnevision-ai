# AcneVision AI — Next Phase Plan

**Date:** 2026-11-30 · **Scope:** full `project_outcome.md` delivery · **Execution:**
phase-by-phase with stop gates.

## Context

AcneVision is a CPU-only ACNE04 computer-vision system. Its north-star spec,
[project_outcome.md](project_outcome.md), defines a pipeline that **detects a face →
finds acne lesions → grades severity → removes acne → shows a before/after
comparison**, with reproducible, cross-validated evaluation.

**Where the project stands today** (verified by full-repo exploration):

- ✅ **Done & executed:** ACNE04 → 1457 JPGs, full EDA (report + 26 figures), YOLO
  dataset built (1165 train / 292 val, 18,983 boxes). The `data.yaml` stale-mount
  bug is fixed (`write_data_yaml` now omits `path:`; Ultralytics anchors to the
  yaml's own dir).
- 🟡 **Coded but never run:** detector training (`detection/train.py`), evaluation
  (`detection/evaluate.py`), inference (`pipeline.py`), severity grading
  (`classification/severity.py`, reproduces labels 100%), inpainting
  (`restoration/inpaint.py`). `models/trained/` is empty → nothing downstream has
  produced output.
- ❌ **Missing vs. the outcome spec:** trained weights + CV metrics table;
  before/after `_compare.jpg`; face-detection stage; 0–100 severity index; Gradio
  demo; `notebooks/05_results.ipynb`; `pyproject.toml`; CI; lint config; updated
  README hero + model-card metrics.

**Decisions taken:** go for the **full `project_outcome.md` scope**, and on training
use **baseline-now-then-full-later** — light up the whole chain with a fast model
first, then launch the accurate run in the background.

The critical constraint is compute: everything is **CPU-only** (`torch 2.15.0+cpu`,
`device="cpu"` forced everywhere). A full `YOLO11s @ 960 × 50 epochs` run is many
hours → overnight; the 2-epoch nano smoke test already took ~5 min. So training is
sequenced as a fast baseline (foreground) + full run (background), and the other
deliverables are built in parallel against the baseline weights so progress does not
block on the slow run.

---

## Execution model (phase-by-phase)

Execution is **one phase at a time with a stop gate**:

1. Execute exactly one phase.
2. At the end of the phase, run its **Checkpoint** (the listed verification), report
   results, and **stop**.
3. Review and approve before the next phase starts. No phase begins without that
   go-ahead.
4. Each completed phase ends with a single scoped **commit** on a work branch (not
   `main` directly) so progress is reversible. Branch: `feat/next-phase`.
5. Long CPU training (Phases 1–2) runs as a **background** task; it reports when it
   finishes rather than blocking, and later phases proceed against the baseline
   weights meanwhile.

Phase order below is the default; any phase may be reordered or skipped at its gate.

| # | Phase | Mode | Gate commit |
|---|---|---|---|
| P1 | Fast baseline + end-to-end smoke | foreground (bg train) | `P1: baseline detector trained + inference verified` |
| P2 | Full YOLO11s@960 + 5-fold CV | background | `P2: full YOLO11s@960 + 5-fold CV metrics` |
| P3 | Compare image + severity index + face stage | parallel | `P3: compare image + severity index + face stage` |
| P4 | Results notebook + Gradio demo | parallel | `P4: results notebook + Gradio demo` |
| P5 | pyproject + CI + lint + tests | parallel | `P5: pyproject + CI + lint + tests` |
| P6 | Docs refresh + PR | last | `P6: docs refresh with real metrics` |

---

## Phase 1 — Fast baseline, light up the end-to-end chain *(foreground, ~1–3 h)*

Goal: a real (if weak) detector so every downstream stage produces real output.

1. **Train baseline** — `python scripts/train_detector.py --model yolo11n.pt
   --imgsz 640 --epochs 20 --batch 4 --run-name acne_yolo11n_640_baseline`.
   Produces `models/trained/acne_yolo11n_640_baseline/weights/best.pt` and eval
   metrics in `outputs/detection_eval/`. Run in background (exceeds foreground timeout).
2. **Smoke the inference path** — `scripts/run_pipeline.py --image <val img>
   --weights <baseline best.pt> --restore` on 2–3 validation images; confirm boxes,
   count, severity, and a restored image come out. Reuses `AcnePipeline.run` in
   `src/acnevision/pipeline.py`.

Reuses: `detection/train.py::train_detector`,
`detection/evaluate.py::evaluate_detector`,
`preprocessing/transforms.py::DEFAULT_TRAIN_ARGS`.

**Checkpoint P1 → stop for approval:** `best.pt` exists under
`models/trained/acne_yolo11n_640_baseline/weights/`; eval metrics JSON printed;
`run_pipeline.py` produced a restored image on ≥1 val image.

## Phase 2 — Full accurate training *(background, overnight)*

3. Launch the EDA-recommended run in the background:
   `python scripts/train_detector.py --model yolo11s.pt --imgsz 960 --epochs 50
   --batch 4 --run-name acne_yolo11s_960` → `models/trained/acne_yolo11s_960/`.
4. **5-fold CV for mean±std** (outcome deliverable): a thin new script
   `scripts/run_cv.py` that loops folds `fold_0_split…fold_4_split`, calling the
   existing `prepare_yolo_dataset(fold_column=...)` + `train_detector` +
   `evaluate_detector`, and writes `outputs/detection_eval/cv_summary.json`
   (per-fold + mean±std for map50, map50_95, precision, recall). Only new
   orchestration code; it composes existing functions. Runs after/with the
   single-split run depending on time budget.

**Checkpoint P2 → stop for approval:**
`models/trained/acne_yolo11s_960/weights/best.pt` exists with eval metrics;
`outputs/detection_eval/cv_summary.json` has 5 folds + mean±std (if CV run).

## Phase 3 — Close the pipeline & product-logic gaps *(parallel, against baseline weights)*

5. **Before/after compare image** (outcome step 5, currently missing). Add a small
   renderer — `src/acnevision/restoration/compare.py` (or extend `eda_viz.py`'s
   overlay helper) — producing `original | annotated | restored` with a severity
   caption. Wire it into `scripts/run_pipeline.py` to also save `<name>_compare.jpg`
   and `<name>_annotated.jpg` in `outputs/predictions/` (today it saves only the
   restored image). Reuses box-overlay logic in `data/eda_viz.py`.
6. **0–100 severity index** (outcome step 3, not yet present). Add
   `severity_index(count)` to `classification/severity.py` next to the existing
   `grade_from_count` / `grade_to_level`, and surface it on `AcneResult` in
   `pipeline.py` + its `summary()`.
7. **Face-detection stage** (outcome step 1, no module exists). Add
   `src/acnevision/detection/face.py` using a CPU-friendly OpenCV Haar cascade (or
   `cv2.dnn` face detector) to (a) reject non-face inputs and (b) optionally crop to
   the face region before lesion detection. Opt-in via a `--require-face`/`--face-crop`
   flag in `run_pipeline.py` so existing behavior is unchanged by default.

**Checkpoint P3 → stop for approval:** `run_pipeline.py` on a val image writes
`*_annotated.jpg` + `*_compare.jpg`; printed summary includes `severity_index`;
face rejection works on a non-face test image.

## Phase 4 — Results notebook + Gradio demo *(parallel)*

8. **`notebooks/05_results.ipynb`** (outcome deliverable): render the metrics table
   (from `cv_summary.json`), a severity confusion matrix (reuse
   `severity.evaluate_threshold_grading`), a predicted-vs-true count-calibration
   plot, and a before/after example grid. Pure matplotlib/seaborn (already dev deps).
9. **Gradio demo** — `app.py` (or `scripts/demo.py`): upload a face → run
   `AcnePipeline` → show detections, severity + index, and a before/after view. Add
   `gradio` to `requirements-dev.txt`. Thin UI wrapper over existing `pipeline.py`.

**Checkpoint P4 → stop for approval:** `notebooks/05_results.ipynb` runs
top-to-bottom and renders the metrics table + confusion matrix + calibration +
before/after grid; `app.py` launches locally and processes an uploaded image.

## Phase 5 — Engineering foundation *(parallel)*

10. **`pyproject.toml`** (stated deliverable, currently absent): src-layout package
    metadata for `pip install -e .`, console entry points for the 4 scripts,
    `[tool.pytest.ini_options]` (testpaths=tests), and `[tool.ruff]` + optional
    `[tool.mypy]` config (the `.gitignore` already anticipates
    `.ruff_cache`/`.mypy_cache`). Keep `requirements*.txt` as the CPU-torch install path.
11. **CI** — `.github/workflows/ci.yml`: on push/PR, set up Python 3.12, install CPU
    torch + deps, run `ruff check` and `pytest`. CPU-only; do not train in CI.
12. **Fill test gaps** — add light tests for the new code (severity index, compare
    renderer, face detector on a synthetic image) and a fast training smoke test
    (`yolo11n --imgsz 160 --epochs 1`) marked `slow`/opt-in. Existing tests in
    `tests/` (dataset conversion, prepare_yolo, severity+restoration) stay as-is.

**Checkpoint P5 → stop for approval:** `pip install -e .` succeeds; `ruff check`
clean; `pytest tests/ -q` green; CI workflow present and valid.

## Phase 6 — Docs refresh *(last, once metrics exist)*

13. **README**: uncomment/refresh the stale structure & roadmap sections (they still
    call detection/classification "not yet implemented"), add a hero before/after
    image and the real results table.
14. **`docs/model_card.md`**: fill in actual trained metrics (baseline + full +
    CV mean±std), keep the "research/education tool, not a medical device;
    academic/non-commercial dataset" framing from `project_outcome.md`.

**Checkpoint P6 → stop for approval:** README renders with hero + results table;
model card lists real metrics; final `pytest` + `ruff` green. Then open a PR for the
`feat/next-phase` branch.

---

## Critical files

- **Modify:** `scripts/run_pipeline.py` (compare/annotated output, face flag),
  `src/acnevision/pipeline.py` (severity index + compare hook on `AcneResult`),
  `src/acnevision/classification/severity.py` (`severity_index`), `README.md`,
  `docs/model_card.md`, `requirements-dev.txt`.
- **Create:** `scripts/run_cv.py`, `src/acnevision/restoration/compare.py`,
  `src/acnevision/detection/face.py`, `notebooks/05_results.ipynb`, `app.py`,
  `pyproject.toml`, `.github/workflows/ci.yml`, new tests under `tests/`.
- **Reuse (do not rewrite):** `detection/train.py`, `detection/evaluate.py`,
  `detection/prepare_yolo.py::prepare_yolo_dataset`,
  `preprocessing/transforms.py::{DEFAULT_IMGSZ,DEFAULT_TRAIN_ARGS}`,
  `classification/severity.py`, `restoration/inpaint.py`, `data/eda_viz.py` overlay.

## Verification (whole project, once all phases done)

- **Baseline trained:** `models/trained/acne_yolo11n_640_baseline/weights/best.pt`
  exists; `evaluate_detector` prints a metrics JSON (map50/map50_95/precision/recall).
- **End-to-end:** `run_pipeline.py --restore` on a val image writes
  `*_restored.jpg`, `*_annotated.jpg`, `*_compare.jpg` to `outputs/predictions/`;
  printed summary includes `severity`, `level`, and `severity_index`.
- **CV:** `outputs/detection_eval/cv_summary.json` has 5 folds + mean±std.
- **Severity still exact:** `evaluate_threshold_grading` on annotated counts stays
  at accuracy 1.0 (regression guard).
- **Quality gates:** `ruff check` clean; `python -m pytest tests/ -q` green
  (including new tests); `pip install -e .` succeeds; CI workflow passes.
- **Demo:** `app.py` launches, accepts an upload, renders detections + severity +
  before/after.
- **Docs:** README shows a results table + hero image; model card lists real metrics.
