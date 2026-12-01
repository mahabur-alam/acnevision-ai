"""Tests for the annotated-overlay and before/after comparison renderer."""

from __future__ import annotations

from PIL import Image

from acnevision.restoration.compare import annotate_boxes, build_comparison


def _solid(size=(60, 40), color=(10, 20, 30)) -> Image.Image:
    return Image.new("RGB", size, color)


def test_annotate_boxes_returns_new_same_size_rgb() -> None:
    img = _solid()
    out = annotate_boxes(img, [(5, 5, 25, 20)])
    assert out is not img
    assert out.mode == "RGB"
    assert out.size == img.size


def test_annotate_boxes_does_not_mutate_original() -> None:
    img = _solid()
    before = img.tobytes()
    annotate_boxes(img, [(5, 5, 25, 20)])
    assert img.tobytes() == before


def test_annotate_boxes_tolerates_extra_conf_entry() -> None:
    img = _solid()
    # box carries a 5th element (confidence) which must be ignored.
    out = annotate_boxes(img, [(5, 5, 25, 20, 0.91)])
    assert out.size == img.size


def test_annotate_boxes_empty_list_is_a_plain_copy() -> None:
    img = _solid()
    out = annotate_boxes(img, [])
    assert out.size == img.size
    assert out.mode == "RGB"


def test_build_comparison_lays_out_three_panels() -> None:
    a, b, c = _solid(), _solid((50, 40)), _solid((70, 40))
    panel = build_comparison(a, b, c)
    assert panel.mode == "RGB"
    # At least as wide as the three panels combined (plus gutters).
    assert panel.width >= a.width + b.width + c.width
    # Taller than the tallest panel (room for titles).
    assert panel.height > 40


def test_build_comparison_caption_adds_height() -> None:
    a = b = c = _solid()
    without = build_comparison(a, b, c, caption="")
    withcap = build_comparison(a, b, c, caption="severe | lesions: 42 | index: 73/100")
    assert withcap.height > without.height
