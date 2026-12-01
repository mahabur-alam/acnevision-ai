"""Tests for the 0-100 severity index and the grading-evaluation branches."""

from __future__ import annotations

import pytest

from acnevision.classification.severity import (
    evaluate_threshold_grading,
    fuse_severity,
    severity_index,
)


def test_fuse_severity_overrides_only_on_very_severe() -> None:
    # classifier recovers under-graded very_severe faces
    assert fuse_severity("severe", "very_severe") == "very_severe"
    assert fuse_severity("mild", "very_severe") == "very_severe"
    # otherwise the (more reliable) count grade is kept
    assert fuse_severity("moderate", "severe") == "moderate"
    assert fuse_severity("mild", "mild") == "mild"


@pytest.mark.parametrize(
    ("count", "expected"),
    [(0, 0), (5, 25), (20, 50), (50, 75), (100, 100)],
)
def test_severity_index_anchors_are_exact(count: int, expected: int) -> None:
    assert severity_index(count) == expected


def test_severity_index_saturates_above_top_anchor() -> None:
    assert severity_index(100) == 100
    assert severity_index(200) == 100
    assert severity_index(10_000) == 100


def test_severity_index_is_monotonic_non_decreasing() -> None:
    values = [severity_index(c) for c in range(0, 121)]
    assert values == sorted(values)
    assert all(0 <= v <= 100 for v in values)


def test_severity_index_interpolates_within_a_band() -> None:
    # Between anchors (5, 25) and (20, 50): strictly between the endpoints.
    mid = severity_index(10)
    assert 25 < mid < 50


def test_severity_index_rejects_negative() -> None:
    with pytest.raises(ValueError):
        severity_index(-1)


def test_evaluate_threshold_grading_counts_mismatches() -> None:
    # count 3 -> "mild", but truth says "severe": one wrong, accuracy 0.0.
    res = evaluate_threshold_grading([3], ["severe"])
    assert res["accuracy"] == 0.0
    assert res["n"] == 1
    assert res["confusion"] == {"severe": {"mild": 1}}


def test_evaluate_threshold_grading_mixed_accuracy() -> None:
    # 3 -> mild (ok), 60 -> very_severe (ok), 3 -> mild but labelled moderate (wrong).
    res = evaluate_threshold_grading([3, 60, 3], ["mild", "very_severe", "moderate"])
    assert res["n"] == 3
    assert res["accuracy"] == round(2 / 3, 4)


def test_evaluate_threshold_grading_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        evaluate_threshold_grading([1, 2], ["mild"])


def test_evaluate_threshold_grading_empty_is_zero_accuracy() -> None:
    res = evaluate_threshold_grading([], [])
    assert res["n"] == 0
    assert res["accuracy"] == 0.0
    assert res["confusion"] == {}
