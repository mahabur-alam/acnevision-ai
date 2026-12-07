# Phase 8 — Improving the parent `acne_yolo11s_960` model

> **Status:** ✅ complete. Follow-up to the CPU improvement program (#1–#6, see
> `docs/cpu_improvement_plan.md`).
>
> **Outcome (292-img val):** new fast default **0.836** (conf 0.09 + learned cutoffs
> 4/20/36 + v2 classifier fusion), opt-in best **0.843** (+ TTA) — up from the #6 best
> of 0.832 and the 0.788 raw baseline; within-1-band stays 1.000. Adopted: **#7**
> learned cutoffs, **#8** `acne_sev_cls_v2` (yolo11s-cls@320, 80ep, oversampled; top-1
> 0.805). Rejected: A2 soft-count (0.705), **#9** WBF ensemble (grade tie at 2× cost,
> worse count MAE). Count/localization track: the **#5 aug model** is confirmed the
> recommended counter (MAE 3.64, bias −0.01). Full numbers in
> `outputs/calibration/report.json`; adopted config in `docs/calibration.json`.
>
> **Deliverables:** `scripts/calibrate_grading.py` (durable conf-cache + anchor +
> A1/A2/A3 + A1-plus-fusion sweeps, `cls-cache` for classifier-only rebuilds),
> `scripts/ensemble_detect.py` (Stage C WBF), threshold-aware `grade_from_count` +
> `AcnePipeline(grade_thresholds=...)`, `build_severity_cls_dataset.py --oversample`.
>
> **User requirements driving this phase:**
> 1. Push the **parent `acne_yolo11s_960`** detector further (the deployed model).
> 2. **CPU retrains are allowed** (hours per experiment) — no GPU.
> 3. Optimize **both** the severity **grade accuracy** *and* **count / localization**,
>    not grade alone.

---

## 1. Where we are

| Metric (292-img val) | Value | Notes |
|---|---|---|
| Grade accuracy — fusion (best) | **0.832** | adopted, opt-in classifier fusion |
| Grade accuracy — count-only | **0.815** | adopted default (conf 0.09) |
| Within-1-band accuracy | **1.000** | every error is an *adjacent* band flip |
| Box mAP50 / mAP50-95 | 0.322 / 0.083 | modest detection |
| Count MAE / bias | 4.14 / +0.72 | near-unbiased count |

Program so far: #1 conf 0.09 (+2.7pt), #3 TTA (opt-in, 0.825), #6 classifier fusion
(0.832, best); #2 count-correction, #4 SAHI, #5 aug-retrain all rejected.

## 2. Where the headroom actually is

Two facts pin down the remaining ~17% of grade errors:

1. **All errors are adjacent-band flips** (within-1 = 1.000). The confusion matrix
   (`docs/assets/severity_confusion.png`) is strongly diagonal with exactly two
   off-diagonal modes:
   - **mild ↔ moderate** — faces near the 5–6 lesion boundary flip on a ±1 count error.
   - **severe → very_severe under-prediction** — dense faces are under-counted (the
     detector misses lesions *and* ACNE04 annotations saturate ~65), so a truly
     very_severe face lands in `severe`.

2. **The grade cutoffs are the fixed Hayashi thresholds (5 / 20 / 50) applied to the
   detector's *predicted* count** — but that predicted count is systematically biased,
   and `grade_from_count` has no notion of that bias. **No learned or calibrated
   grade-boundary mechanism exists anywhere in the repo.**

**The key insight nobody has used yet:** #2 tuned *count MAE* (and failed, 0.795); #5
improved count/boxes but was judged only under *fixed* cutoffs (and failed on grade,
0.791). **Tuning the decision boundaries themselves to maximize band accuracy on
predicted counts is untried, free, and attacks both error modes directly** — and it may
*resurrect the #5 aug model*, whose better-calibrated counts (MAE 3.65, bias −0.02)
could grade better once the cutoffs match its bias.

## 3. Methodology (unchanged, non-negotiable)

- **Calibrate on train (1165), evaluate on val (292).** Never tune on the reported set.
- Report the same four numbers each experiment: **grade exact, within-1, count MAE,
  bias**, baseline-vs-candidate.
- **Adopt a change only if it beats the current best on val** (grade 0.832 for the grade
  track; mAP50 0.322 / MAE 4.14 for the count track).
- Cache one low-conf (0.001) detection pass per detector over train+val **durably**
  (`outputs/calibration/`, not the ephemeral scratchpad), so every offline sweep re-runs
  in seconds.

## 4. Plan — staged, cheapest-first

### Stage A — No-retrain levers (minutes, zero risk to the deployed model)

- **A1 — Learned count→grade cutoffs (centerpiece).** Grid-search the three band
  boundaries on *predicted* counts to maximize exact band accuracy on **train**
  (monotonic, small integer grid), then evaluate on val. Directly targets both error
  modes — especially lowering the severe→very_severe cutoff to counter under-counting.
  Run for **both** the parent *and* the #5 aug detector; the aug model may now win.
- **A2 — Confidence-weighted / soft count.** Test expected-count (sum of per-box
  confidences) and per-band conf thresholds as alternative count estimators fed into
  A1's search. Keep only if it beats hard-count under A1.
- **A3 — TTA + fusion stacked.** Never tested together (TTA alone 0.825, fusion alone
  0.832). Cheap to check on the cached TTA pass; adopt if it clears 0.832.

### Stage B — One CPU retrain: a stronger fusion classifier (hours)

Today's fusion classifier is `yolo11n-cls@224`, val top-1 **0.791**, trained with light
aug and **no minority oversampling** (very_severe n=103). Retrain `acne_sev_cls_v2`:
- Bigger backbone (`yolo11s-cls`) and/or `imgsz=320`.
- **Minority oversampling** for severe/very_severe; more epochs.
- Goal: very_severe recall past today's 0.77, and a classifier reliable enough to also
  help the **mild↔moderate** boundary — then re-test the "extended fusion" rules that
  lost before (max-band 0.829, clf@severe+ 0.818) now with the better classifier.

Reuse `scripts/train_severity_classifier.py` (parametrized) and
`scripts/build_severity_cls_dataset.py`.

### Stage C — Count / localization track (the second requirement)

Grade and counting may want *different* models — handle counting on its own merits:
- Confirm the **#5 aug model is the better counter/localizer** (already true: mAP50
  0.332 vs 0.322, MAE 3.65 vs 4.14, bias −0.02 vs +0.72) and record it as the
  recommended model for any count/heatmap feature.
- Optionally **WBF-ensemble** parent + aug boxes (`ensemble-boxes`, or a small IoU
  merge) and measure whether fused boxes beat either alone on mAP and on grade-under-A1.
- **Deployment-shape decision:** one best model for both, or parent-for-grade +
  aug-for-count (documented trade-off: dual-model = ~2× CPU inference).

## 5. Files

- **Create:** `scripts/calibrate_grading.py` (durable conf-cache build + A1/A2/A3
  offline sweeps + report → `outputs/calibration/*.json`); optionally
  `scripts/ensemble_detect.py` (Stage C WBF).
- **Modify:** `src/acnevision/classification/severity.py` — `grade_from_count` gains an
  optional `thresholds=` argument (default = current Hayashi constants, so behavior is
  **byte-identical** unless calibrated cutoffs are passed); surface chosen cutoffs via a
  new optional `grade_thresholds` param on `AcnePipeline`, loaded from
  `docs/calibration.json`. `scripts/train_severity_classifier.py` — parametrize
  model/imgsz/epochs + minority oversampling (Stage B).
- **Update (results):** `docs/calibration.json`, `docs/cpu_improvement_plan.md` tracking
  table (new rows #7 learned-cutoffs, #8 classifier-v2, #9 ensemble), and
  `docs/performance_report.md` if a new default is adopted.
- **Reuse (do not rewrite):** `grade_from_count` / `grade_to_level` / `fuse_severity`
  (`src/acnevision/classification/severity.py`), `AcnePipeline.detect`
  (`src/acnevision/pipeline.py`), the YOLO train/val set at
  `data/processed/ACNE04/yolo/`, `scripts/build_severity_cls_dataset.py`, and the
  existing conf-cache/sweep method.

## 6. Verification

- `scripts/calibrate_grading.py` first **reproduces the current numbers** for the parent
  at fixed Hayashi cutoffs (0.815 count-only / 0.832 fused) as a regression anchor, then
  reports each candidate on val with the four metrics.
- A change is wired into the pipeline **only** if it beats the current best (grade 0.832)
  on val. `grade_from_count()` with default args must stay behavior-identical — existing
  `tests/test_severity_index.py` and the grading tests stay green (`pytest -m "not slow"`).
- Stage B/C retrains launch in the user's own terminal (CPU, hours), evaluated by the
  same protocol, adopted only on a win.
- Gates before every commit: `ruff check .` clean, full suite green. **Commits local
  only (no push)**, consistent with the program so far.

## 7. Expected outcome & honest ceiling

Within-1-band is already perfect, so the realistic prize is converting adjacent-band
flips — plausibly **a few points of grade accuracy** (A1 is the best bet), plus a
**clearly better counting/localization model** for the second goal (Stage C adopts the
aug model and/or an ensemble). Any lever that doesn't beat val best is recorded as
rejected, exactly as #2/#4/#5 were. If Stage A alone moves grade materially past 0.832,
Stage B/C become optional.
