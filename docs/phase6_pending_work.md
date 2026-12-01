# Phase 6 — Docs Refresh & Repoint to YOLO11s@960 (Pending Work)

> The final phase of the AcneVision next-phase plan. All training is finished
> (P1 baseline + P2 YOLO11s@960), and the engineering foundation (P5: pyproject,
> CI, tests) is in place. What remains is documentation + pointing the demo and
> notebook at the better model, using **real** metrics.
>
> **No git push** is part of this phase — commit locally only.

## Real metrics to use everywhere (final epoch, from `results.csv`)

| Model | Run name | Epochs | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| YOLO11n @ 640 (baseline) | `acne_yolo11n_640_baseline` | 20 | 0.300 | 0.078 | 0.384 | 0.390 |
| **YOLO11s @ 960 (reference)** | `acne_yolo11s_960` | 50 | **0.322** | **0.083** | **0.413** | **0.394** |

Source files (git-ignored, already on disk):
- `models/trained/acne_yolo11s_960/results.csv` (50 rows) and `weights/best.pt`
- `outputs/detection_eval/acne_yolo11s_960_val/` (curves, confusion matrices,
  `val_batch*_pred.jpg`)

5-fold CV is still **deferred** — say "single-split validation (292 images)"
anywhere metrics are quoted; do not claim mean±std.

---

## Task 1 — Generate the before/after hero image

The README hero must live somewhere **committed** (`outputs/` is git-ignored), so
put it under `docs/assets/`.

1. Create `docs/assets/` (committed).
2. Pick a representative val face (a moderate/severe one shows the effect best),
   e.g. from `data/processed/ACNE04/yolo/images/val/`.
3. Run the pipeline with the **YOLO11s@960** weights to produce the 3-panel
   `original | detected | restored` comparison:
   ```bash
   .venv/bin/python scripts/run_pipeline.py \
       --image data/processed/ACNE04/yolo/images/val/<pick>.jpg \
       --weights models/trained/acne_yolo11s_960/weights/best.pt \
       --imgsz 960 --conf 0.10 --restore \
       --out outputs/predictions/hero.jpg
   ```
   This writes `outputs/predictions/hero_compare.jpg` (+ `_annotated.jpg`).
4. Copy the `_compare.jpg` to `docs/assets/hero_before_after.jpg` (committed).
5. Acceptance: the image shows visible green lesion boxes in the middle panel and
   a smoothed right panel; caption reads severity + lesion count + index.

> Note: at the baseline/s960 confidence of **0.10** the detector emits many
> low-confidence boxes (documented behaviour). Keep `--conf 0.10` for a lively
> hero; mention the conf value in the README caption.

---

## Task 2 — README refresh (`README.md`)

Exact edits (current line numbers as of this writing):

1. **Status blockquote (lines 9–16):** P5 is done, so stop listing `pyproject.toml`
   / CI as remaining. Replace the "remaining work (full CV metrics table,
   `pyproject.toml`, CI)" clause with just "remaining work (5-fold CV metrics)".
   Keep the links.
2. **Hero image:** add right under the intro paragraph (after line 7), e.g.:
   ```markdown
   ![AcneVision before/after](docs/assets/hero_before_after.jpg)

   *Original · detected lesions · blemish-removed (YOLO11s @ 960, conf 0.10).*
   ```
3. **Project structure (line 54):** change
   `acne_yolo11s_960/  # higher-res run, in progress` →
   `acne_yolo11s_960/  # reference run (YOLO11s @ 960, 50 epochs)`.
4. **Pipeline usage step 5 (lines 115–118):** switch the example `--weights` to the
   s960 best.pt and add `--imgsz 960`, so the headline example uses the reference
   model. (Leave the baseline mention elsewhere intact.)
5. **"Current results & limitations" (lines 171–182):** replace the prose that says
   s960 is "in progress / not yet a full 50-epoch run" with the **results table**
   above (both rows) and one line noting single-split (292-image) validation,
   CV deferred. Keep the limitations bullets pointer to the model card.
6. Acceptance: README renders with a hero image at top + a real 2-row results
   table; no "in progress" / "not yet implemented" language remains.

---

## Task 3 — Model card (`docs/model_card.md`)

1. **Evaluation section (lines 37–39):** replace the generic sentence with the real
   **results table** (both models, columns mAP@50 / mAP@50-95 / precision / recall),
   plus a line: "Validation: official ACNE04 test split used as val (292 images);
   5-fold CV deferred."
2. **Model details (line 6):** keep YOLO11s primary; optionally note the baseline
   checkpoint name for reproducibility.
3. Keep **all** framing intact: "research/education tool, **not** a medical device",
   academic/non-commercial dataset, limitations (small objects, class imbalance,
   population/skin-tone bias not yet evaluated, detection count ≠ clinical count,
   restoration is cosmetic only).
4. Acceptance: model card lists real metrics and keeps every safety/limitation note.

---

## Task 4 — Repoint demo + notebook to YOLO11s@960

**Notebook — `notebooks/05_results.ipynb`** (config cell, currently):
```python
RUN_NAME   = "acne_yolo11n_640_baseline"   # -> change to "acne_yolo11s_960"
IMGSZ      = 640                            # -> change to 960
CONF       = 0.10                           # keep
```
- Edit the config cell: `RUN_NAME = "acne_yolo11s_960"`, `IMGSZ = 960`.
- Optionally re-execute top-to-bottom so the metrics table, severity confusion
  matrix, count-calibration scatter, and before/after grid reflect s960.
  **CPU cost:** it runs the detector on `N_CALIB=40` + `N_EXAMPLES=6` images at
  960px — a few minutes, acceptable but not instant. Executing is optional; the
  notebook is data-driven and will render correctly on demand.
- Acceptance: notebook top cell reads the s960 run; if executed, the metrics table
  shows mAP@50 0.322 etc.

**Demo — `app.py`:**
- Change `DEFAULT_WEIGHTS` (lines 32–35) to default to the s960 best.pt, and the
  `--imgsz` default (line 118) from 640 → 960, so `python app.py` uses the
  reference model out of the box. (The `ACNE_WEIGHTS` env override stays.)
- Keep `--conf` default 0.10.
- Acceptance: `build_demo()` still imports headlessly; `python app.py` loads the
  s960 weights by default.

---

## Verification (end of Phase 6)

- `docs/assets/hero_before_after.jpg` exists and is committed.
- README renders: hero image + 2-row results table; no stale status language.
- `docs/model_card.md` shows real metrics + intact safety framing.
- `notebooks/05_results.ipynb` config cell points at `acne_yolo11s_960` / `IMGSZ=960`.
- `app.py` defaults to s960 weights; headless `build_demo()` smoke still works.
- Quality gates still green (regression): `.venv/bin/ruff check .` clean,
  `.venv/bin/python -m pytest -m "not slow"` passes.
- **Commit locally** on the work branch (e.g.
  `"P6: docs refresh with real YOLO11s@960 metrics + hero"`). **Do not push.**

## Files

- **Create:** `docs/assets/hero_before_after.jpg`.
- **Modify:** `README.md`, `docs/model_card.md`, `notebooks/05_results.ipynb`,
  `app.py`.
- **Reuse (no change):** `scripts/run_pipeline.py` (hero generation),
  `src/acnevision/restoration/compare.py`, trained `acne_yolo11s_960` weights.

## Out of scope / still deferred after P6

- **5-fold CV** (`scripts/run_cv.py` + `cv_summary.json`) — mean±std metrics.
- **Console entry points** (pyproject option A: `acne-train` / `acne-pipeline` …).
- **Pushing to GitHub / opening a PR** — explicitly not done per current instruction.
