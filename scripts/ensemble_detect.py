#!/usr/bin/env python3
"""Phase 8 — Stage C: WBF-ensemble the parent + #5 aug detectors. CPU, offline.

The count/localization track is a *second* requirement, distinct from grade. The
#5 aug model is already the better counter/localizer (mAP50 0.332 vs 0.322, count
MAE 3.65 vs 4.14, bias -0.02 vs +0.72). This script tests whether *fusing* the two
detectors' boxes (weighted-box fusion) beats either alone, measured as grade-under-
learned-cutoffs (A1) and count MAE on val.

Reads the durable detection caches written by ``calibrate_grading.py cache``
(``outputs/calibration/conf_cache_{acne_yolo11s_960,acne_yolo11s_960_aug}.json``),
so it re-runs in seconds and needs no model or GPU. Hand-rolled WBF (no
``ensemble-boxes`` dependency).

    python scripts/calibrate_grading.py cache     # once, builds the caches
    python scripts/ensemble_detect.py             # this script

Adopt the ensemble only if it beats val best on the metric you care about (grade
0.832, or count MAE 3.65 for the count track). Records the deployment-shape
trade-off in the report: one fused model = ~2x CPU inference per image.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from calibrate_grading import (  # noqa: E402  (sibling script, reused helpers)
    CALIB_DIR,
    GRID_T1,
    GRID_T2,
    GRID_T3,
    PARENT,
    RECO_CONF,
    SEVERITY_TO_LEVEL,
    levels_from_counts,
    load_cache,
    metrics,
)

AUG = "acne_yolo11s_960_aug"
log = logging.getLogger("ensemble_detect")


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def wbf_count(parent_boxes: list, aug_boxes: list, conf: float,
              iou_thr: float = 0.55) -> int:
    """Weighted-box-fusion merge of two models' boxes; return the fused count."""
    boxes = [np.array(b, dtype=float) for b in (*parent_boxes, *aug_boxes)
             if b[4] >= conf]
    boxes.sort(key=lambda b: b[4], reverse=True)
    clusters: list[dict] = []  # {sum: weighted xyxy sum, w: conf sum, repr: fused xyxy}
    for b in boxes:
        placed = False
        for c in clusters:
            if _iou(b[:4], c["repr"]) > iou_thr:
                c["sum"] += b[4] * b[:4]
                c["w"] += b[4]
                c["repr"] = c["sum"] / c["w"]
                placed = True
                break
        if not placed:
            clusters.append({"sum": b[4] * b[:4], "w": b[4], "repr": b[:4].copy()})
    return len(clusters)


def fused_counts(parent_cache: dict, aug_cache: dict, split: str, conf: float):
    """Return (names, fused_counts[np], gt_counts[np], gt_levels[np]) for a split."""
    names, counts, gt_counts, gt_levels = [], [], [], []
    for name, prec in parent_cache["images"].items():
        if prec["split"] != split:
            continue
        arec = aug_cache["images"].get(name)
        if arec is None:
            continue
        names.append(name)
        counts.append(wbf_count(prec["boxes"], arec["boxes"], conf))
        gt_counts.append(prec["gt_count"])
        gt_levels.append(SEVERITY_TO_LEVEL[prec["gt_severity"]])
    return names, np.array(counts), np.array(gt_counts), np.array(gt_levels)


def search_cutoffs(counts: np.ndarray, gt_levels: np.ndarray):
    best, best_exact = (5, 20, 50), -1.0
    for t1 in GRID_T1:
        for t2 in GRID_T2:
            if t2 <= t1:
                continue
            for t3 in GRID_T3:
                if t3 <= t2:
                    continue
                exact = (levels_from_counts(counts, t1, t2, t3) == gt_levels).mean()
                if exact > best_exact:
                    best_exact, best = exact, (t1, t2, t3)
    return best


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s",
                        datefmt="%H:%M:%S")
    parent_cache = load_cache(PARENT)
    aug_cache = load_cache(AUG)
    conf = RECO_CONF

    _, tr_counts, tr_gc, tr_gl = fused_counts(parent_cache, aug_cache, "train", conf)
    _, va_counts, va_gc, va_gl = fused_counts(parent_cache, aug_cache, "val", conf)

    # Learn cutoffs on the fused train counts, evaluate on val (A1 protocol).
    t1, t2, t3 = search_cutoffs(tr_counts, tr_gl)
    tr_m = metrics(levels_from_counts(tr_counts, t1, t2, t3), tr_counts, tr_gl, tr_gc)
    va_m = metrics(levels_from_counts(va_counts, t1, t2, t3), va_counts, va_gl, va_gc)
    # Also report fused under the fixed Hayashi cutoffs, for reference.
    va_hayashi = metrics(levels_from_counts(va_counts, 5, 20, 50), va_counts, va_gl, va_gc)

    report = {
        "conf": conf,
        "iou_thr": 0.55,
        "ensemble": "WBF(parent + aug)",
        "learned_cutoffs": [int(t1), int(t2), int(t3)],
        "train_under_learned": tr_m,
        "val_under_learned": va_m,
        "val_under_hayashi": va_hayashi,
        "compare_to_beat": {"grade_exact_val": 0.832, "count_mae_val": 3.65},
        "deployment_note": "dual-model fusion ~2x CPU inference per image vs a single "
                           "detector; adopt only if the win on grade or count MAE justifies it.",
    }
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    out = CALIB_DIR / "ensemble_report.json"
    out.write_text(json.dumps(report, indent=2))

    print("\n=== Stage C: WBF ensemble (val) ===")
    print(f"learned cutoffs {report['learned_cutoffs']}")
    print(f"val grade exact (learned): {va_m['exact']}  | count MAE {va_m['count_mae']}  "
          f"bias {va_m['count_bias']}  (beat 0.832 / MAE 3.65)")
    print(f"val grade exact (Hayashi): {va_hayashi['exact']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
