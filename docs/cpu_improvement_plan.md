# CPU-Only Model-Improvement Program (#1–#6)

> Goal: raise AcneVision's **end-to-end severity-grading accuracy** (currently
> **78.8% exact / 99.7% within-one-band** on the 292-image val set) **without a
> GPU and without expensive retraining where avoidable**. The product metric is the
> severity grade, not box mAP, so the plan optimizes counting/grading directly.
>
> Baseline to beat (YOLO11s@960, conf 0.10, full val): severity exact 0.788,
> within-1 0.997, count MAE 3.88, bias −0.52. See
> [performance_report.md](performance_report.md).

## Why these levers (and not GPU work)

Box mAP plateaued at ~0.32 because a small model at 960px on CPU is near capacity;
pushing mAP higher needs a bigger model / higher res / longer schedule — i.e. a GPU.
But severity accuracy is driven by the **lesion count**, which is already nearly
unbiased. So the highest-ROI CPU moves tune the count→grade path and squeeze more
recall out of the existing weights, before touching training.

## Methodology (applies throughout)

- **Calibrate on `train` (1165 imgs), evaluate on `val` (292 imgs).** Never tune a
  threshold on the set we report. This avoids optimistic bias.
- **One inference pass, then sweep offline.** Detections are cached at a very low
  confidence (`conf=0.001`) so threshold sweeps and corrections cost nothing to
  re-run. Cache builder: `scratchpad/build_conf_cache.py` → `conf_cache.json`.
- **Report the same four numbers every time:** severity exact, within-1-band,
  count MAE, count bias — baseline vs. candidate.
- **Only wire a change into the pipeline if it improves val**, and record the win.

---

## #1 — Confidence-threshold calibration *(no retrain)*

The default `conf=0.10` was picked for a lively demo, not for accurate counting.
Sweep `conf ∈ [0.05, 0.59]` on train, pick the value that **maximizes severity
exact accuracy** (tiebreak: lower count MAE). Because severity errors cluster at
band boundaries, the right threshold can flip several near-boundary faces.

- Script: `scratchpad/analyze_calibration.py` (reads the cache, instant).
- Output: `best_conf`, plus train/val before-after.

## #2 — Count correction *(no retrain)*

The calibration scatter shows systematic **under-counting on dense faces** (true
50–65 → predicted lower). Fit a correction `corrected = clip(round(a·pred + b), 0)`
by least squares on train at `best_conf`, then apply before grading. Targets the
`very_severe` under-prediction and the RMSE-7 tail.

- Implemented alongside #1 in `analyze_calibration.py`.
- If the linear fit underwhelms, fall back to isotonic/piecewise (monotonic) — still
  no new heavy dependency (hand-rolled, no sklearn).
- **Wiring:** persist `{conf, count_correction:{a,b}}` to a `calibration.json` the
  pipeline can optionally load, default **off** so existing behaviour is unchanged.

## #3 — Test-time augmentation (TTA) *(no retrain)*

Run `model.predict(..., augment=True)` — Ultralytics flips/scales at inference and
merges detections. Typically a small recall gain for small objects at ~2–3× the
per-image cost. Re-cache confidences with TTA on, re-run #1/#2 on top, compare.
Keep it opt-in (flag) since it is slower.

## #4 — SAHI sliced inference *(no retrain)* — biggest CPU recall lever

Lesions are tiny relative to the full face; detecting on the downscaled whole image
loses them. **SAHI** runs the detector on overlapping tiles and stitches results,
the classic small-object fix and usually the largest no-retrain gain.

- Adds the `sahi` dependency (CPU-fine; slower per image — several tiles each).
- Wrap the existing weights with SAHI's sliced predictor, re-measure count MAE +
  severity accuracy on val, expose as an opt-in inference mode (`--infer sahi`) so
  the fast path stays default.

## #5 — Retrain with imbalance handling + longer schedule *(CPU retrain, hours)*

Now touch training. On CPU, keep it feasible:
- **Class/instance imbalance:** stronger copy-paste / mosaic / targeted augmentation
  for the sparse `severe`/`very_severe` faces (via Ultralytics aug args in
  `preprocessing/transforms.py`).
- **Longer / resumed schedule:** continue from the current `best.pt` for more
  epochs, or a fresh run with tuned augmentation.
- Kick off like Phase 2 (background or user-run terminal); compare to the current
  reference by the same val protocol.

## #6 — Direct severity classifier *(CPU retrain, hours)*

Counting saturates on very dense faces (annotations cap ~65), which is exactly where
`very_severe` is mis-graded. A whole-face classifier doesn't have to count:
- Train `yolo11n-cls` (CPU-friendly) on the face → 4 severity classes, using the
  existing severity labels; handle imbalance with class weights.
- **Fuse** with the count-based grade (e.g. trust the classifier for dense faces,
  the count rule elsewhere) and measure the combined severity accuracy on val.

---

## Acceptance / tracking

A running results table (filled as each step lands), all on the **292-image val**
set, same protocol:

| Step | conf | severity exact | within-1 | count MAE | bias |
|---|---|---|---|---|---|
| Baseline (reference) | 0.10 | 0.788 | 0.997 | 3.88 | −0.52 |
| **#1 conf calibration** ✅ | **0.09** | **0.815** | **1.000** | 4.14 | +0.72 |
| #2 + count correction (rejected) | 0.07 | 0.795 | 1.000 | 3.82 | +0.07 |
| **#3 + TTA** (opt-in) | 0.10 | **0.825** | 1.000 | 4.59 | +2.10 |
| #4 SAHI (rejected) | 0.15 | 0.634 | 0.976 | 7.96 | +2.38 |
| #5 retrain (aug/longer, rejected) | 0.07 | 0.791 | 1.000 | 4.85 | +2.91 |
| **#6 + severity-classifier fusion** ✅ | 0.09 | **0.832** | — | — | — |
| **#7 learned count→grade cutoffs (A1)** ✅ | 0.09 | **0.825** | 1.000 | 4.15 | +0.72 |
| **#8 severity-classifier v2 + fusion** ✅ | 0.09 | **0.836** | 1.000 | 4.15 | +0.72 |
| **#8 + TTA** (opt-in) | 0.10 | **0.843** | 1.000 | 4.59 | +2.10 |
| #9 parent+aug WBF ensemble (rejected) | 0.09 | 0.836 | 1.000 | 4.61 | +2.84 |

**#7 adopted (learned cutoffs (4/20/36)):** an A1 grid search on **train** predicted
counts (centerpiece of Phase 8) lowers the band boundaries — notably severe→very_severe
from 50 to **36**, directly countering dense-face under-counting. On val the *count-only*
grade rises **0.815 → 0.825** (+1.0 pt), within-1 stays 1.000. Stacked with fusion it
reaches **0.836** (same as fusion-with-Hayashi under the v2 classifier, i.e. neutral
there), so the cutoffs are kept as the default `grade_thresholds` because they also help
the no-classifier path. Tuning the decision boundaries — untried through #1–#6 — is the
first lever to beat 0.832 without a retrain. The aug detector's A1 (0.777) stayed below
the parent (over-fit train 0.809 → val 0.777). A2 (soft/expected count, 0.705) and A2 on
aug (0.651) were **rejected** — summing box confidences under-counts badly (bias −8.9).

**#8 adopted (classifier v2):** a stronger fusion classifier — `yolo11s-cls@320`, **80
epochs** (up from 40), trained on a **minority-oversampled** dataset (severe/very_severe
duplicated in train to 506 each). val top-1 **0.805** (best epoch 48) vs v1 0.791. Fused
fast-path grade **0.832 → 0.836**; with TTA stacked, **0.843** — the best result on val,
+1.1 pts over the #6 best and +5.5 pts over the 0.788 baseline. within-1 stays 1.000.
Opt-in (needs the v2 weights); the TTA variant is ~2.3× slower.

**#9 rejected (WBF ensemble):** weighted-box fusion of the parent + #5 aug detectors
grades **0.836** (fixed Hayashi) / 0.832 (learned cutoffs) on val — a grade tie with the
single-model fast path — but at **~2× CPU inference** per image, and it *worsens* counting
(MAE 4.15 → **4.61**, bias +0.72 → +2.84) because the box union inflates counts. Not worth
it for either track. **Count/localization track:** the **#5 aug model is confirmed the
better counter/localizer** (MAE **3.64**, bias **−0.01**, mAP50 0.332) and is recorded as
the recommended model for any count/heatmap feature — the parent stays the grade model
(dual-model trade-off documented in `calibration.json`).

> **Phase 8 outcome.** New fast default **0.836** (conf 0.09 + learned cutoffs + v2
> fusion), opt-in best **0.843** (+ TTA). within-1-band remains perfect, so these convert
> adjacent-band flips exactly as the ceiling predicted. Tooling is durable:
> `scripts/calibrate_grading.py` (cache + anchor + A1/A2/A3), `scripts/ensemble_detect.py`;
> results in `outputs/calibration/report.json`. `grade_from_count` with default args stays
> byte-identical; cutoffs load from `docs/calibration.json` via
> `AcnePipeline(grade_thresholds=...)`.

**#6 adopted (fusion F3):** a `yolo11n-cls` severity classifier (val top-1 0.791 alone,
*below* count-only 0.815) is fused by overriding the count-based grade **only when the
classifier predicts `very_severe`**. This fixes the count method's worst failure —
very_severe recall 0.54 → 0.77 (counting saturates on dense faces; annotations cap
~65) — lifting overall grade accuracy to **0.832**, the best result and +4.4 pts over
the 0.788 baseline. Opt-in (needs the classifier weights); cheap at inference
(224px). Classifier-only and the "max band" / "clf@severe+" fusions were worse (0.791
/ 0.829 / 0.818).

**#5 rejected (detection gain did not transfer):** a 30-epoch fine-tune from
`acne_yolo11s_960/best.pt` with heavier augmentation (mosaic 1.0, mixup 0.15, scale
0.6, erasing 0.4, `close_mosaic=10`) → run `acne_yolo11s_960_aug`. It *improved box
detection* — mAP50 0.322 → **0.332**, mAP50-95 0.083 → 0.087, precision 0.413 → 0.436
— and at conf 0.09 gives a better count (MAE 3.65, bias −0.02). But the product metric
regressed: on the 292-img val, **grade accuracy 0.791 count-only (best conf 0.07) /
0.781 @0.09 / 0.795 fused — all below the parent's 0.815 / 0.832.** The sharper boxes
shift lesion counts across the Hayashi band boundaries, so *exact* grading drops even
as MAE improves. Keep the parent `acne_yolo11s_960` weights as the default; the
fine-tuned weights are retained for reference only.

**#3 kept as opt-in** (TTA, conf 0.10 → 0.825, +1.0 pt but 2.3× slower). **#4 SAHI
rejected:** best 0.634 and ~30× slower (~8 s/img) — tiling fragments tiny lesions
across overlapping tiles and floods duplicate detections; the whole-face 960px
detector already resolves them. **No-retrain outcome: fast default conf 0.09 (0.815,
+2.7 pts), optional TTA (0.825).**

**#1 chosen: conf 0.09** (selected on train by best severity-exact within tolerance,
tie-broken by lowest count MAE). +2.7 pts grade accuracy, perfect within-1-band, count
still near-unbiased. **#2 rejected:** the least-squares count-correction improves count
MAE but trades away grade accuracy (0.815 → 0.795); conf 0.09 already leaves the count
near-unbiased, so no correction is applied. Pipeline wiring of the final conf is held
until the no-retrain steps (#1–#4) are all measured, then applied once.

Each improvement that beats the previous best on val gets wired into the pipeline
(opt-in where it costs speed) and committed locally. **No GPU, no push** unless
asked. Regenerate the performance report + figures at the end.

## Files

- **Scratch (iteration):** `scratchpad/build_conf_cache.py`,
  `scratchpad/analyze_calibration.py`.
- **Likely new deliverables:** `scripts/calibrate_counting.py` (promote the
  cache+sweep tool), `calibration.json`, a SAHI inference path, training-config
  tweaks in `src/acnevision/preprocessing/transforms.py`, and (for #6) a small
  classifier train/eval script.
- **Reuse:** `src/acnevision/pipeline.py` (`AcnePipeline.detect`),
  `src/acnevision/classification/severity.py` (`grade_from_count`).

## Out of scope (needs GPU)

Bigger backbones (`yolo11m/l`), `imgsz≥1280` full-image training, a P2 small-object
head, and long 150–300 epoch schedules — deferred until a GPU is available.
