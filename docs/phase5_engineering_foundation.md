# Phase 5 — Engineering Foundation

> Part of the AcneVision AI next-phase plan. Independent of model training —
> runs in parallel with the YOLO11s@960 job. **Purely additive:** no source
> module changes, so it is safe to execute while training continues.

## Goal

Turn the repo from a loose `src/` + `sys.path.insert` layout into an
installable, linted, CI-tested package **without changing any runtime
behaviour**.

## Verified starting state

- No `pyproject.toml`, `setup.py`, `setup.cfg`, `pytest.ini`, or `[tool.*]`
  config exists anywhere.
- src-layout package, name `acnevision`, `__version__ = "0.1.0"` in
  `src/acnevision/__init__.py`.
- Python **3.12** (`.venv` is 3.12.3).
- GitHub remote `mahabur-alam/acnevision-ai` (HTTPS, single `origin`);
  **no `.github/` dir yet**.
- `ruff` not installed anywhere.
- The 4 CLIs live at repo-root `scripts/` (outside the package), each exposing
  `main(argv=None) -> int` + `parse_args()`, ending `raise SystemExit(main())`.
- Existing 17 tests pass but each bootstraps `sys.path` with `src/` by hand.
- Code uses deliberate post-`sys.path` imports guarded by `# noqa: E402` and
  `from __future__ import annotations`.
- Vendored model
  `src/acnevision/detection/assets/face_detection_yunet_2023mar.onnx` must ship
  as package data.

## Step 10 — `pyproject.toml` (create, repo root)

- **Build backend:** `setuptools>=68` + `wheel`;
  `build-backend = "setuptools.build_meta"`.
- **`[project]`:** `name="acnevision"`, dynamic version
  (`[tool.setuptools.dynamic] version = {attr = "acnevision.__version__"}`),
  `requires-python = ">=3.12"`, description, `readme = "README.md"`, license,
  authors.
- **Runtime deps:** mirror `requirements.txt` abstractly — `datasets`,
  `pillow`, `pyarrow`, `numpy`, `pandas`, `tqdm`, `ultralytics` (pulls
  torch/torchvision/opencv-python). **Do NOT pin the torch CPU index here**
  (PEP 621 can't express `--index-url`); torch CPU stays installed via the
  `requirements.txt` comment / CI step. Loose `>=` pins so the editable install
  doesn't fight the existing `.venv`.
- **`[project.optional-dependencies] dev`:** `pytest`, `ruff`, `matplotlib`,
  `seaborn`, `jupyter`, `gradio>=6,<7` → `pip install -e .[dev]`.
- **Packaging:** `[tool.setuptools.packages.find] where = ["src"]`;
  `[tool.setuptools.package-data] "acnevision.detection" = ["assets/*.onnx"]`.
- **Console scripts — DECISION (recommend B):** scripts are *outside* the
  package, so `[project.scripts]` can't point at them directly.
  - **(A, deferred)** move each `main()` into `acnevision/cli/*.py` and expose
    `acne-train` / `acne-pipeline` / `acne-convert` / `acne-prepare`. More churn.
  - **(B, recommended)** skip entry points this phase. After `pip install -e .`
    the `sys.path` hack is redundant, so `python scripts/train_detector.py …`
    keeps working and imports resolve via the installed package.
- **`[tool.pytest.ini_options]`:** `testpaths=["tests"]`, `addopts="-q"`,
  `markers = ["slow: slow/real-training tests (opt-in)"]`.
- **`[tool.ruff]`:** `target-version="py312"`, `line-length=100`; lint select
  `E,F,I,UP,B`; per-file-ignores for `scripts/*`, `tests/*`,
  `src/acnevision/**` → ignore `E402` so `ruff check` passes on existing code
  with no reformatting.
- **`[tool.mypy]`** (optional, lenient): `python_version="3.12"`,
  `ignore_missing_imports=true`.

## Step 11 — CI (`.github/workflows/ci.yml`, create)

- Trigger: `on: [push, pull_request]` (branches `main`, `feat/**`).
- Job `test`, `ubuntu-latest`, Python 3.12 via `actions/setup-python@v5`
  (`cache: pip`).
- Install (CPU-only, no GPU, no training):
  1. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
  2. `pip install -e .[dev]`
- Steps: `ruff check .` then `pytest -m "not slow"`.
- No dataset download — tests use `tmp_path` + synthetic images; the vendored
  YuNet `.onnx` is already in the repo.

## Step 12 — Fill test gaps (`tests/`, add; existing 17 stay as-is)

- **`tests/test_severity_index.py`** — `severity_index` anchor exactness
  (`0→0, 5→25, 20→50, 50→75, 100→100`), monotonic over `0..120`, interpolation
  midpoints, clamp (`200→100`), `ValueError` on negative. Plus untested
  `evaluate_threshold_grading` branches: mismatch case (accuracy < 1.0),
  length-mismatch `ValueError`, `n==0 → accuracy 0.0`.
- **`tests/test_compare.py`** — `annotate_boxes` returns a new RGB image of the
  same size, does not mutate the original, tolerates boxes with an extra conf
  entry, handles empty list; `build_comparison` width ≈ sum of 3 panels, height
  ≥ max panel, with and without caption.
- **`tests/test_face.py`** — deterministic negative path on synthetic flat /
  noise images (`has_face` False, `largest_face`/`crop_to_face` None,
  `detect_faces == []`); `_detector()` raises `RuntimeError` when the model path
  is monkeypatched missing. Real-face positive case skipped or `@slow`.
- **`tests/test_train_smoke.py`** — fast unit mocking `ultralytics.YOLO`
  (imported lazily inside `train_detector`), asserts `device="cpu"` forced and
  `DEFAULT_TRAIN_ARGS` merge; separate `@pytest.mark.slow` real
  `yolo11n --imgsz 160 --epochs 1` run.

## Checkpoint P5

- `pip install -e .[dev]` succeeds (imports resolve with no `sys.path` hack).
- `ruff check .` clean (no code reformatting).
- `pytest -m "not slow"` green: original 17 + new tests. `pytest -m slow` runs
  the real 1-epoch training (local only, not CI).
- `.github/workflows/ci.yml` present and YAML-valid.
- Regression guard: `evaluate_threshold_grading` on annotated counts still 1.0.
- Commit on `feat/next-phase`: `"P5: pyproject + CI + lint + tests"`.

## Files

- **Create:** `pyproject.toml`, `.github/workflows/ci.yml`,
  `tests/test_severity_index.py`, `tests/test_compare.py`, `tests/test_face.py`,
  `tests/test_train_smoke.py`.
- **Modify:** `requirements-dev.txt` only if adding `ruff` there (optional —
  `.[dev]` covers it).
- **No source modules change.**
