# AcneVision — Model Performance Report

*Validation set: the official ACNE04 **test** split used as validation (292 images).
CPU-only. Detection metrics are final-epoch values from each run's `results.csv`;
end-to-end numbers come from a live sweep of the detector over **all 292** val
images at `imgsz=960, conf=0.10`. Single-split — 5-fold CV (mean±std) is deferred.*

*Research / education tool — **not a medical device**. ACNE04 is academic /
non-commercial use only.*

---

## 1. Detection (box-level, single class `lesion`)

| Model | Epochs | Train time (CPU) | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| YOLO11n @640 (baseline) | 20 | 1.8 h | 0.300 | 0.078 | 0.384 | 0.390 |
| **YOLO11s @960 (reference)** | 50 | 17.2 h | **0.322** | **0.083** | **0.413** | 0.394 |

- Best s960 epoch was **#47** (mAP@50 **0.326**), essentially equal to the final
  epoch — training had plateaued with no overfitting collapse.
- YOLO11s@960 beats the baseline on every metric, but the gain is incremental
  (≈ +0.02 mAP@50 for ~10× the compute).

**Interpretation.** mAP@50 ≈ 0.32 is modest in absolute terms, and that is expected
rather than a defect: acne lesions are tiny, dense, overlapping, and visually close
to pores and healed marks — the hardest regime for an object detector — and this is
a small model trained on CPU. Box-level mAP understates the system's usefulness,
because the product target is the **severity grade**, not pixel-perfect boxes
(Section 2).

## 2. End-to-end grading (the metric that matters)

Severity is produced by counting detected lesions and mapping the count through the
rule-based Hayashi thresholds. Measured over **all 292** validation faces:

| Measure | Result | Meaning |
|---|---|---|
| Lesion-count **MAE** | **3.88** | Mean absolute miscount per face |
| Lesion-count **RMSE** | 7.03 | Larger errors concentrated on very dense faces |
| Count **bias** | **−0.52** | Slight, near-negligible under-count |
| Mean count (true / pred) | 12.9 / 12.3 | Aggregate count tracks closely |
| **Severity accuracy (exact)** | **78.8%** | Detector-driven grade == true grade |
| Severity **within-1 band** | **99.7%** | Almost never off by more than one band |
| Grading **ceiling** | 100% | Rule on *annotated* counts is exact |

**Headline.** Despite modest box mAP, the detector's lesion **count is nearly
unbiased** (−0.5), so the Hayashi grade is **exactly right ~79% of the time** and
**within one band 99.7% of the time**. All grading error comes from the detector's
miscount — the rule itself reproduces the dataset labels with 100% accuracy, so it is
never the bottleneck.

> **Numbers above are the raw `conf=0.10` baseline.** The CPU improvement program
> (#1–#9, see [cpu_improvement_plan.md](cpu_improvement_plan.md)) raised the **adopted**
> end-to-end grade accuracy on the same 292-face val set:
>
> | Configuration | Grade exact | within-1 | Speed |
> |---|---|---|---|
> | Baseline (conf 0.10) | 0.788 | 0.997 | 1× |
> | **Fast default** — conf 0.09 + learned cutoffs (4/20/36) + v2 classifier fusion | **0.836** | 1.000 | 1× |
> | **Opt-in best** — + TTA | **0.843** | 1.000 | ~2.3× |
>
> within-1-band is perfect, so the remaining ~16% are all adjacent-band flips. The
> lesion **count** track is best served by the `acne_yolo11s_960_aug` model (MAE 3.64,
> bias −0.01); the parent stays the grade model.

### Count calibration — predicted vs. true

![Count calibration](assets/count_calibration.png)

Points hug the diagonal for low–moderate counts (where most faces sit). Scatter and a
downward pull appear at high counts (~50–65), where lesions crowd together and the
dataset's own annotations saturate near 65 — the detector under-counts exactly where
counting is hardest.

### Severity confusion — detector-driven

![Severity confusion](assets/severity_confusion.png)

The matrix is strongly diagonal, and **every** off-diagonal error is an *adjacent*
band (no mild↔severe or moderate↔very_severe jumps). The two visible error modes are:

- **mild ↔ moderate boundary** — faces near 5–6 lesions flip bands on a count of ±1.
- **very_severe under-prediction** — dense faces get under-counted (saturation), so
  some land in `severe` instead of `very_severe`.

## 3. Severity grading logic (training-free)

Hayashi thresholds on the detected count: `≤5 mild · 6–20 moderate · 21–50 severe ·
≥51 very_severe`. On the dataset's annotated counts this reproduces the official
labels with **100% accuracy**, so it adds no error of its own.

## 4. Restoration

Cosmetic OpenCV inpainting (Telea) over the detected boxes. Qualitative only — there
is no "clean-skin" ground truth to score against. It visibly smooths lesions but
leaves patchy artifacts in dense regions, and is explicitly **not** a dermatological
correction.

## 5. Known limitations

- **Small / faint lesions** drive most missed detections (the low-recall tail).
- **Class imbalance** — severe (~12%) and very_severe (~9%) are under-represented.
- **Count saturation** on very dense faces (annotations cap near 65) → very_severe
  under-prediction.
- **No fairness / skin-tone evaluation** yet; ACNE04's demographics may not
  generalize.
- **Single-split only** — no 5-fold CV mean±std yet (deferred).
- **CPU-only**, ~0.35 s/image at 960px — fine for the demo, not real-time / mobile.

## 6. Bottom line

- **As a detector:** a solid, reproducible *baseline* (mAP@50 0.32), not a SOTA model.
- **As a grading product:** genuinely useful — **~79% exact** and **99.7%
  within-one-band** severity accuracy, on a near-unbiased lesion count. That is the
  number that matters for the stated goal.
- **Biggest improvement lever** (future work): GPU training with more epochs, a
  larger backbone, and/or a small-object (P2) detection head — a new effort beyond
  the current plan.

---

*Figures and numbers regenerated from `models/trained/acne_yolo11s_960/` and a live
292-image validation sweep on 2026-12-01.*
