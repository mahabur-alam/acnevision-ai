#!/usr/bin/env python3
"""Phase 8 — learned count->grade calibration (durable, offline). CPU only.

Promotes the old ephemeral ``scratchpad/{build_conf_cache,analyze_calibration}.py``
method into a durable, reproducible tool. Two steps:

    # 1) One low-conf (0.001) detection pass per detector over train+val, cached
    #    durably so every sweep below re-runs in seconds. Also caches the severity
    #    classifier's top-1 per image, and a TTA pass for the parent (for A3).
    python scripts/calibrate_grading.py cache

    # 2) Offline sweeps off the cache: regression anchor, A1 learned cutoffs,
    #    A2 soft/expected count, A3 TTA+fusion. Writes outputs/calibration/report.json
    python scripts/calibrate_grading.py report

Methodology (non-negotiable, matches docs/cpu_improvement_plan.md):
  * Calibrate on **train** (1165 imgs), evaluate on **val** (292 imgs). Never tune
    on the reported set.
  * Report the same four numbers every candidate: grade exact, within-1, count MAE,
    count bias — baseline vs candidate.
  * A candidate is only worth adopting if it beats the current best on **val**
    (grade 0.832). This script only measures and reports; wiring is a separate,
    manual step into docs/calibration.json once a win is confirmed.

Reuses ``AcnePipeline.detect`` (conf plumbing), ``grade_from_count`` (now
threshold-aware), ``grade_to_level``, and ``fuse_severity``. No heavy new deps.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from acnevision.classification.severity import (  # noqa: E402
    SEVERITY_TO_LEVEL,
    fuse_severity,
    grade_from_count,
    grade_to_level,
)

log = logging.getLogger("calibrate_grading")

# --- paths -------------------------------------------------------------------
ANN = PROJECT_ROOT / "data/processed/ACNE04/train/annotations.jsonl"
YOLO_IMAGES = PROJECT_ROOT / "data/processed/ACNE04/yolo/images"  # {train,val}/*.jpg
CALIB_DIR = PROJECT_ROOT / "outputs/calibration"
SPLIT_DIRS = ("train", "val")  # yolo split dir == annotation split (test->val)

DETECTORS = {
    "acne_yolo11s_960": PROJECT_ROOT / "models/trained/acne_yolo11s_960/weights/best.pt",
    "acne_yolo11s_960_aug": PROJECT_ROOT / "models/trained/acne_yolo11s_960_aug/weights/best.pt",
}
PARENT = "acne_yolo11s_960"
DEFAULT_CLS = PROJECT_ROOT / "models/trained/acne_sev_cls/weights/best.pt"

CACHE_CONF = 0.001   # low-conf pass; threshold sweeps happen offline on the cache
RECO_CONF = 0.09     # the adopted default conf (docs/calibration.json)

# A1 grid (monotonic integer cutoffs). Hayashi default is (5, 20, 50).
GRID_T1 = range(2, 10)     # mild | moderate
GRID_T2 = range(12, 29)    # moderate | severe
GRID_T3 = range(35, 56)    # severe | very_severe


# --- ground truth ------------------------------------------------------------
def load_truth() -> dict[str, dict]:
    """image_file -> {split, gt_count, gt_severity}. Annotation 'test' -> 'val'."""
    split_map = {"train": "train", "test": "val"}
    truth: dict[str, dict] = {}
    for line in open(ANN):
        r = json.loads(line)
        split = split_map.get(r["split"])
        if split is None:
            continue
        truth[r["image_file"]] = {
            "split": split,
            "gt_count": int(r["num_lesions_annotated"]),
            "gt_severity": r["severity"],
        }
    return truth


def iter_images():
    """Yield (split, image_file, path) over the YOLO train+val images."""
    for split in SPLIT_DIRS:
        d = YOLO_IMAGES / split
        for p in sorted(d.glob("*.jpg")):
            yield split, p.name, p


# ============================================================================
# STEP 1 — build durable caches
# ============================================================================
def build_detector_cache(model_name: str, tta: bool, truth: dict) -> Path:
    from acnevision.pipeline import AcnePipeline

    weights = DETECTORS[model_name]
    pipe = AcnePipeline(weights=weights, conf=CACHE_CONF, tta=tta)
    images: dict[str, dict] = {}
    n = 0
    for split, name, path in iter_images():
        if name not in truth:
            continue
        boxes = pipe.detect(path)  # [(x1,y1,x2,y2,conf), ...] at conf>=0.001
        confs = sorted((b[4] for b in boxes), reverse=True)
        images[name] = {
            "split": split,
            "gt_count": truth[name]["gt_count"],
            "gt_severity": truth[name]["gt_severity"],
            "confs": [round(c, 4) for c in confs],
            "boxes": [[round(v, 2) for v in b] for b in boxes],  # Stage C ensemble
        }
        n += 1
        if n % 100 == 0:
            log.info("  %s%s: cached %d images", model_name, " +TTA" if tta else "", n)

    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_tta" if tta else ""
    out = CALIB_DIR / f"conf_cache_{model_name}{suffix}.json"
    out.write_text(json.dumps(
        {"model": model_name, "weights": str(weights), "tta": tta,
         "cache_conf": CACHE_CONF, "images": images}, indent=1))
    log.info("wrote %s (%d images)", out, len(images))
    return out


def build_cls_cache(cls_weights: Path, truth: dict, val_only: bool = False) -> Path:
    """Cache the classifier's top-1 per image. The report only ever uses the VAL
    predictions, so ``val_only=True`` skips the 1165 train images (~4x faster)."""
    from ultralytics import YOLO

    model = YOLO(str(cls_weights))
    preds: dict[str, str] = {}
    n = 0
    for split, name, path in iter_images():
        if name not in truth or (val_only and split != "val"):
            continue
        res = model.predict(source=str(path), device="cpu", verbose=False)
        preds[name] = model.names[int(res[0].probs.top1)]
        n += 1
        if n % 100 == 0:
            log.info("  cls: cached %d images", n)

    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    out = CALIB_DIR / "cls_cache.json"
    out.write_text(json.dumps(
        {"weights": str(cls_weights), "val_only": val_only, "top1": preds}, indent=1))
    log.info("wrote %s (%d images)", out, len(preds))
    return out


# ============================================================================
# STEP 2 — offline sweeps off the cache
# ============================================================================
def load_cache(model_name: str, tta: bool = False) -> dict:
    suffix = "_tta" if tta else ""
    path = CALIB_DIR / f"conf_cache_{model_name}{suffix}.json"
    if not path.exists():
        raise SystemExit(f"missing cache {path}; run `calibrate_grading.py cache` first")
    return json.loads(path.read_text())


def split_arrays(cache: dict, split: str):
    """Return (names, confs_list, gt_counts[np], gt_levels[np]) for one split."""
    names, confs, gt_counts, gt_levels = [], [], [], []
    for name, rec in cache["images"].items():
        if rec["split"] != split:
            continue
        names.append(name)
        confs.append(rec["confs"])
        gt_counts.append(rec["gt_count"])
        gt_levels.append(SEVERITY_TO_LEVEL[rec["gt_severity"]])
    return names, confs, np.array(gt_counts), np.array(gt_levels)


def hard_counts(confs_list: list[list[float]], conf: float) -> np.ndarray:
    """Predicted lesion count = number of boxes with confidence >= conf."""
    return np.array([sum(1 for c in cs if c >= conf) for cs in confs_list])


def soft_counts(confs_list: list[list[float]], floor: float) -> np.ndarray:
    """Expected count = sum of per-box confidences above a floor (A2)."""
    return np.array([sum(c for c in cs if c >= floor) for cs in confs_list])


def levels_from_counts(counts: np.ndarray, t1: float, t2: float, t3: float) -> np.ndarray:
    """Vectorized band level 0-3 from (monotonic) cutoffs (count > upper steps up)."""
    return (counts > t1).astype(int) + (counts > t2) + (counts > t3)


def metrics(pred_levels: np.ndarray, pred_counts: np.ndarray,
            gt_levels: np.ndarray, gt_counts: np.ndarray) -> dict:
    exact = float((pred_levels == gt_levels).mean())
    within1 = float((np.abs(pred_levels - gt_levels) <= 1).mean())
    mae = float(np.abs(pred_counts - gt_counts).mean())
    bias = float((pred_counts - gt_counts).mean())
    return {"exact": round(exact, 4), "within1": round(within1, 4),
            "count_mae": round(mae, 2), "count_bias": round(bias, 2)}


def fused_levels(counts: np.ndarray, names: list[str], cls_top1: dict[str, str],
                 t1=5, t2=20, t3=50) -> np.ndarray:
    """Count grade fused with the classifier (override only on very_severe)."""
    out = []
    for c, name in zip(counts, names):
        count_sev = grade_from_count(int(round(c)), [(t1, "mild"), (t2, "moderate"), (t3, "severe")])
        clf = cls_top1.get(name, count_sev)
        out.append(grade_to_level(fuse_severity(count_sev, clf)))
    return np.array(out)


# --- anchor ------------------------------------------------------------------
def run_anchor(parent_cache: dict, cls_top1: dict) -> dict:
    """Reproduce the current parent numbers at fixed Hayashi cutoffs, conf 0.09."""
    names, confs, gt_counts, gt_levels = split_arrays(parent_cache, "val")
    counts = hard_counts(confs, RECO_CONF)
    hayashi = levels_from_counts(counts, 5, 20, 50)
    count_only = metrics(hayashi, counts, gt_levels, gt_counts)
    fused = fused_levels(counts, names, cls_top1)
    fused_m = metrics(fused, counts, gt_levels, gt_counts)
    log.info("ANCHOR val: count-only exact=%.4f (expect 0.815), fused exact=%.4f (expect 0.832)",
             count_only["exact"], fused_m["exact"])
    return {"conf": RECO_CONF, "count_only": count_only, "fused": fused_m}


# --- A1 ----------------------------------------------------------------------
def run_a1(model_name: str, cls_top1: dict | None = None,
           conf: float = RECO_CONF) -> dict:
    """Grid-search integer cutoffs on TRAIN exact, evaluate the winner on VAL."""
    cache = load_cache(model_name)
    tr_names, tr_confs, tr_gc, tr_gl = split_arrays(cache, "train")
    va_names, va_confs, va_gc, va_gl = split_arrays(cache, "val")
    tr_counts = hard_counts(tr_confs, conf)
    va_counts = hard_counts(va_confs, conf)

    best, best_exact = (5, 20, 50), -1.0
    for t1 in GRID_T1:
        for t2 in GRID_T2:
            if t2 <= t1:
                continue
            for t3 in GRID_T3:
                if t3 <= t2:
                    continue
                lvl = levels_from_counts(tr_counts, t1, t2, t3)
                exact = (lvl == tr_gl).mean()
                if exact > best_exact:
                    best_exact, best = exact, (t1, t2, t3)

    t1, t2, t3 = best
    tr_m = metrics(levels_from_counts(tr_counts, t1, t2, t3), tr_counts, tr_gl, tr_gc)
    va_m = metrics(levels_from_counts(va_counts, t1, t2, t3), va_counts, va_gl, va_gc)
    log.info("A1 %s: cutoffs (%d,%d,%d) train=%.4f val=%.4f",
             model_name, t1, t2, t3, tr_m["exact"], va_m["exact"])
    result = {"model": model_name, "conf": conf, "cutoffs": [t1, t2, t3],
              "train": tr_m, "val": va_m}

    # A1 + fusion stacked: learned cutoffs for the count grade, classifier still
    # overrides up to very_severe. The two levers target different error modes
    # (cutoffs: mild<->moderate; fusion: severe->very_severe), so they may stack.
    if cls_top1:
        va_fused = fused_levels(va_counts, va_names, cls_top1, t1, t2, t3)
        va_fm = metrics(va_fused, va_counts, va_gl, va_gc)
        log.info("A1+fusion %s: val exact=%.4f", model_name, va_fm["exact"])
        result["val_fused"] = va_fm
    return result


# --- A2 ----------------------------------------------------------------------
def run_a2(model_name: str, floor: float = CACHE_CONF) -> dict:
    """Expected-count estimator fed into the cutoff search (float cutoffs)."""
    cache = load_cache(model_name)
    tr_names, tr_confs, tr_gc, tr_gl = split_arrays(cache, "train")
    va_names, va_confs, va_gc, va_gl = split_arrays(cache, "val")
    tr_counts = soft_counts(tr_confs, floor)
    va_counts = soft_counts(va_confs, floor)

    best, best_exact = (5.0, 20.0, 50.0), -1.0
    for t1 in np.arange(2, 12, 0.5):
        for t2 in np.arange(10, 30, 1.0):
            if t2 <= t1:
                continue
            for t3 in np.arange(30, 60, 1.0):
                if t3 <= t2:
                    continue
                lvl = levels_from_counts(tr_counts, t1, t2, t3)
                exact = (lvl == tr_gl).mean()
                if exact > best_exact:
                    best_exact, best = exact, (t1, t2, t3)

    t1, t2, t3 = (float(x) for x in best)
    tr_m = metrics(levels_from_counts(tr_counts, t1, t2, t3), tr_counts, tr_gl, tr_gc)
    va_m = metrics(levels_from_counts(va_counts, t1, t2, t3), va_counts, va_gl, va_gc)
    log.info("A2 %s (soft count): cutoffs (%.1f,%.1f,%.1f) train=%.4f val=%.4f",
             model_name, t1, t2, t3, tr_m["exact"], va_m["exact"])
    return {"model": model_name, "estimator": "expected_count", "floor": floor,
            "cutoffs": [t1, t2, t3], "train": tr_m, "val": va_m}


# --- A3 ----------------------------------------------------------------------
def run_a3(cls_top1: dict, conf: float = 0.10) -> dict:
    """TTA + fusion stacked (never tested together). Evaluate on VAL."""
    cache = load_cache(PARENT, tta=True)
    names, confs, gt_counts, gt_levels = split_arrays(cache, "val")
    counts = hard_counts(confs, conf)
    count_only = metrics(levels_from_counts(counts, 5, 20, 50), counts, gt_levels, gt_counts)
    fused = fused_levels(counts, names, cls_top1)
    fused_m = metrics(fused, counts, gt_levels, gt_counts)
    log.info("A3 TTA+fusion val: count-only=%.4f fused=%.4f",
             count_only["exact"], fused_m["exact"])
    return {"conf": conf, "tta": True, "count_only": count_only, "fused": fused_m}


# ============================================================================
# CLI
# ============================================================================
def cmd_cache(args) -> int:
    truth = load_truth()
    for model_name in DETECTORS:
        build_detector_cache(model_name, tta=False, truth=truth)
    if not args.no_tta:
        build_detector_cache(PARENT, tta=True, truth=truth)  # for A3
    if args.cls_weights and Path(args.cls_weights).exists():
        build_cls_cache(Path(args.cls_weights), truth)
    else:
        log.warning("classifier weights %s missing; skipping cls cache (A3/fusion)",
                    args.cls_weights)
    return 0


def cmd_cls_cache(args) -> int:
    """Rebuild ONLY the classifier cache (e.g. after retraining a v2 classifier).

    The detector caches are slow and unchanged, so this skips them -- it just
    re-runs the chosen classifier over train+val and overwrites cls_cache.json.
    Follow with `report` to see the new fusion number.
    """
    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"classifier weights not found: {weights}")
    build_cls_cache(weights, load_truth(), val_only=args.val_only)
    return 0


def cmd_report(args) -> int:
    cls_path = CALIB_DIR / "cls_cache.json"
    cls_blob = json.loads(cls_path.read_text()) if cls_path.exists() else {}
    cls_top1 = cls_blob.get("top1", {})
    if not cls_top1:
        log.warning("no cls cache; fusion/anchor-fused/A3 will fall back to count grade")

    parent_cache = load_cache(PARENT)
    report = {
        "best_to_beat": {"grade_exact_val": 0.832, "note": "classifier fusion (#6)"},
        "fusion_classifier": cls_blob.get("weights", "(none)"),
        "anchor": run_anchor(parent_cache, cls_top1),
        "A1_learned_cutoffs": {m: run_a1(m, cls_top1) for m in DETECTORS},
        "A2_soft_count": {m: run_a2(m) for m in DETECTORS},
    }
    if (CALIB_DIR / f"conf_cache_{PARENT}_tta.json").exists():
        report["A3_tta_fusion"] = run_a3(cls_top1)
    else:
        log.warning("no TTA cache; skipping A3 (run `cache` without --no-tta)")

    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    out = CALIB_DIR / "report.json"
    out.write_text(json.dumps(report, indent=2))
    log.info("wrote %s", out)
    _print_summary(report)
    return 0


def _print_summary(report: dict) -> None:
    print("\n=== Phase 8 calibration report (val set) ===")
    print(f"best to beat: grade exact {report['best_to_beat']['grade_exact_val']}")
    print(f"fusion classifier: {report.get('fusion_classifier', '(none)')}")
    a = report["anchor"]
    print(f"anchor @conf {a['conf']}: count-only {a['count_only']['exact']} "
          f"(expect 0.815) | fused {a['fused']['exact']} (expect 0.832)")
    for m, r in report["A1_learned_cutoffs"].items():
        extra = (f" | +fusion {r['val_fused']['exact']}" if "val_fused" in r else "")
        print(f"A1 {m}: cutoffs {r['cutoffs']} -> val exact {r['val']['exact']}{extra} "
              f"(train {r['train']['exact']}, MAE {r['val']['count_mae']}, bias {r['val']['count_bias']})")
    for m, r in report["A2_soft_count"].items():
        print(f"A2 {m} (soft): cutoffs {r['cutoffs']} -> val exact {r['val']['exact']}")
    if "A3_tta_fusion" in report:
        r = report["A3_tta_fusion"]
        print(f"A3 TTA+fusion: count-only {r['count_only']['exact']} | fused {r['fused']['exact']}")
    print("\nAdopt a candidate ONLY if its val exact beats 0.832, then wire the cutoffs "
          "into docs/calibration.json (grade_thresholds block).")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("cache", help="build durable low-conf caches (slow, CPU).")
    pc.add_argument("--cls-weights", type=Path, default=DEFAULT_CLS)
    pc.add_argument("--no-tta", action="store_true",
                    help="skip the parent TTA cache (A3 then unavailable).")
    pc.set_defaults(func=cmd_cache)

    pcls = sub.add_parser("cls-cache",
                          help="rebuild ONLY the classifier cache (fast-ish; after a v2 retrain).")
    pcls.add_argument("--weights", type=Path, required=True,
                      help="classifier weights to cache, e.g. "
                           "models/trained/acne_sev_cls_v2/weights/best.pt")
    pcls.add_argument("--val-only", action="store_true",
                      help="cache only the 292 val images (all the report needs; ~4x faster).")
    pcls.set_defaults(func=cmd_cls_cache)

    pr = sub.add_parser("report", help="run anchor + A1/A2/A3 sweeps off the cache (fast).")
    pr.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s",
                        datefmt="%H:%M:%S")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
