"""Acne severity grading from a lesion count.

ACNE04's four classes follow the **Hayashi global acne grading** thresholds, which
are defined on the number of lesions:

====  ===========  ================
level  severity     lesion count
====  ===========  ================
0      mild         <= 5
1      moderate     6 - 20
2      severe       21 - 50
3      very_severe  >= 51
====  ===========  ================

This matches the EDA (mild 1-5, moderate 6-20, severe 21-42, very_severe 51-65):
the empty 43-50 band simply never occurred in the data but belongs to *severe*.

So once the detector (Phase B) has counted lesions on a face, severity grading is a
simple, interpretable, training-free mapping. :func:`grade_from_count` does exactly
that; :func:`evaluate_threshold_grading` checks the mapping reproduces the dataset's
own severity labels from the annotated counts.

A learned ``YOLO11-cls`` classifier is a possible alternative (handle the ~4.9x
class imbalance with class weights), but the count mapping is the recommended
baseline because it is exact on the annotated data and needs no CPU training.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Upper bound (inclusive) of each class on lesion count; ordered mild -> severe.
# very_severe is everything above the 'severe' bound.
HAYASHI_THRESHOLDS = [
    (5, "mild"),
    (20, "moderate"),
    (50, "severe"),
]
VERY_SEVERE = "very_severe"
SEVERITY_TO_LEVEL = {"mild": 0, "moderate": 1, "severe": 2, "very_severe": 3}


def grade_from_count(
    lesion_count: int,
    thresholds: list[tuple[int, str]] | None = None,
) -> str:
    """Return the severity label for a given number of lesions.

    ``thresholds`` is a list of ``(inclusive_upper, label)`` pairs ordered
    low -> high; any count above the last upper bound grades as ``very_severe``
    (the same shape as :data:`HAYASHI_THRESHOLDS`). When omitted (the default),
    the fixed Hayashi cutoffs are used, so behaviour is byte-identical to the
    original mapping. Passing calibrated cutoffs (Phase 8 / A1) lets the
    decision boundaries track the detector's count bias.

    >>> grade_from_count(3)
    'mild'
    >>> grade_from_count(25)
    'severe'
    >>> grade_from_count(60)
    'very_severe'
    >>> grade_from_count(7, thresholds=[(3, "mild"), (15, "moderate"), (40, "severe")])
    'moderate'
    """
    if lesion_count < 0:
        raise ValueError("lesion_count cannot be negative")
    bands = HAYASHI_THRESHOLDS if thresholds is None else thresholds
    for upper, label in bands:
        if lesion_count <= upper:
            return label
    return VERY_SEVERE


def grade_to_level(severity: str) -> int:
    """Map a severity label back to its numeric level (0-3)."""
    return SEVERITY_TO_LEVEL[severity]


# Piecewise-linear anchors (lesion_count, index) aligning the Hayashi band
# boundaries to index quartiles: mild tops at 25, moderate at 50, severe at 75,
# and very_severe saturates the scale.
_INDEX_ANCHORS = [(0, 0), (5, 25), (20, 50), (50, 75), (100, 100)]


def severity_index(lesion_count: int) -> int:
    """Map a lesion count to an interpretable 0-100 severity index.

    The four Hayashi bands map to index quartiles, piecewise-linearly, so the
    index rises smoothly within a band and crossing a band boundary is a 25-point
    step::

        count 0   -> 0        count 20 (moderate top) -> 50
        count 5   (mild top)  -> 25    count 50 (severe top)   -> 75
        count >= 100          -> 100

    The result is rounded to an int and clamped to ``[0, 100]``.

    >>> severity_index(0)
    0
    >>> severity_index(5)
    25
    >>> severity_index(50)
    75
    >>> severity_index(200)
    100
    """
    if lesion_count < 0:
        raise ValueError("lesion_count cannot be negative")
    if lesion_count >= _INDEX_ANCHORS[-1][0]:
        return 100
    for (c0, i0), (c1, i1) in zip(_INDEX_ANCHORS, _INDEX_ANCHORS[1:]):
        if lesion_count <= c1:
            frac = (lesion_count - c0) / (c1 - c0)
            return int(round(i0 + frac * (i1 - i0)))
    return 100  # pragma: no cover - guarded by the saturate check above


def fuse_severity(count_severity: str, classifier_severity: str) -> str:
    """Fuse the count-based grade with a direct severity classifier.

    The count rule is accurate except on very dense faces, where lesion counting
    saturates (annotations cap ~65) and ``very_severe`` is under-predicted. A
    whole-face classifier recovers those cases, so we trust it **only** when it
    predicts ``very_severe`` and otherwise keep the (more reliable) count grade.
    On ACNE04 val this raises exact grade accuracy from 0.815 (count-only) to 0.832.

    >>> fuse_severity("severe", "very_severe")
    'very_severe'
    >>> fuse_severity("moderate", "severe")
    'moderate'
    """
    if classifier_severity == VERY_SEVERE:
        return VERY_SEVERE
    return count_severity


def evaluate_threshold_grading(counts: list[int], truth: list[str]) -> dict[str, object]:
    """Check how well :func:`grade_from_count` reproduces known severity labels.

    Parameters
    ----------
    counts:
        Annotated lesion counts per image (e.g. ``num_lesions_annotated``).
    truth:
        The dataset's severity label for each image.

    Returns
    -------
    dict
        Accuracy and a small confusion table (truth -> predicted -> count).
    """
    if len(counts) != len(truth):
        raise ValueError("counts and truth must be the same length")

    correct = 0
    confusion: dict[str, dict[str, int]] = {}
    for count, true_label in zip(counts, truth):
        pred = grade_from_count(count)
        if pred == true_label:
            correct += 1
        confusion.setdefault(true_label, {}).setdefault(pred, 0)
        confusion[true_label][pred] += 1

    n = len(counts)
    accuracy = round(correct / n, 4) if n else 0.0
    logger.info("Threshold grading accuracy: %.4f over %d images", accuracy, n)
    return {"accuracy": accuracy, "n": n, "confusion": confusion}
