"""Annotated-overlay and before/after comparison rendering (CPU, no training).

Two helpers used by the end-to-end pipeline to make results human-readable:

* :func:`annotate_boxes` draws the detected lesion boxes on a copy of the image.
* :func:`build_comparison` lays out ``original | annotated | restored`` side by
  side with per-panel titles and a severity caption banner.

Everything is Pillow-only so it stays dependency-light and GPU-free. The box
styling mirrors ``acnevision.data.eda_viz.draw_boxes_on_image`` (green boxes,
thickness scaled to image size) so EDA overlays and pipeline overlays look alike.
"""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

BOX_COLOR = (0, 255, 136)       # same green as the EDA overlays
CAPTION_BG = (24, 24, 28)
CAPTION_FG = (240, 240, 240)

# A box may arrive as (x1,y1,x2,y2) or (x1,y1,x2,y2,conf); we only need the first 4.
Box = tuple[float, ...]


def _font(size: int) -> ImageFont.ImageFont:
    """Load a TrueType font at ``size`` px, falling back to Pillow's bitmap font."""
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate_boxes(
    image: Image.Image,
    boxes: list[Box],
    color: tuple[int, int, int] = BOX_COLOR,
    width_frac: float = 0.004,
) -> Image.Image:
    """Return a copy of ``image`` with each lesion box outlined.

    ``boxes`` are ``(x1, y1, x2, y2[, conf])`` in original pixel coordinates;
    any extra entries (e.g. confidence) are ignored. Line thickness scales with
    image size so boxes stay visible on large photos.
    """
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    line_w = max(2, int(min(img.size) * width_frac))
    for box in boxes:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
    return img


def build_comparison(
    original: Image.Image,
    annotated: Image.Image,
    restored: Image.Image,
    caption: str = "",
    panel_titles: tuple[str, str, str] = ("Original", "Detected", "Restored"),
    pad: int = 12,
) -> Image.Image:
    """Compose ``original | annotated | restored`` into one captioned image.

    All three panels are resized to a common height, laid out horizontally with
    ``pad`` px gutters, titled, and (if ``caption`` is non-empty) given a caption
    banner across the bottom. Returns a new RGB image.
    """
    panels = [p.convert("RGB") for p in (original, annotated, restored)]
    h = min(p.height for p in panels)
    scaled = [p.resize((max(1, round(p.width * h / p.height)), h)) for p in panels]

    title_h = max(18, h // 24)
    caption_h = (max(20, h // 20) + 2 * pad) if caption else 0
    title_font = _font(title_h)
    caption_font = _font(max(16, h // 26))

    total_w = sum(p.width for p in scaled) + pad * (len(scaled) + 1)
    total_h = h + title_h + 3 * pad + caption_h
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    x = pad
    y_title = pad
    y_img = title_h + 2 * pad
    for panel, title in zip(scaled, panel_titles):
        draw.text((x, y_title), title, fill=(20, 20, 20), font=title_font)
        canvas.paste(panel, (x, y_img))
        x += panel.width + pad

    if caption:
        banner_top = total_h - caption_h
        draw.rectangle([0, banner_top, total_w, total_h], fill=CAPTION_BG)
        draw.text((pad, banner_top + pad), caption, fill=CAPTION_FG, font=caption_font)

    return canvas
