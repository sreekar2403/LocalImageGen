"""PIL image helpers shared by backends and the service layer.

Kept torch-free on purpose: overlay/tiling/posterizing are CPU pixel work and
must not drag a CUDA context into processes that only orchestrate.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_FONT_PATHS = (
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)

# position name -> (horizontal anchor, vertical anchor)
_POSITIONS = {
    "top": ("center", "top"),
    "bottom": ("center", "bottom"),
    "center": ("center", "middle"),
    "top-left": ("left", "top"),
    "top-right": ("right", "top"),
    "bottom-left": ("left", "bottom"),
    "bottom-right": ("right", "bottom"),
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in _FONT_PATHS:
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _parse_color(color_str: str) -> tuple[int, int, int, int]:
    """Hex color (#RRGGBB or #RRGGBBAA) -> RGBA tuple; anything else -> white."""
    s = color_str.lstrip("#")
    try:
        if len(s) == 6:
            return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255
        if len(s) == 8:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), int(s[6:8], 16))
    except ValueError:
        pass
    return (255, 255, 255, 255)


def apply_text_overlay(
    image: Image.Image,
    text: str,
    position: str = "bottom",
    color: str = "#FFFFFF",
    bg_color: str = "#00000080",
    font_size: int = 48,
    padding: int = 20,
) -> Image.Image:
    """Draw `text` on a padded background chip over `image`; returns a new RGB image."""
    img = image.copy().convert("RGBA")
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)

    bbox = draw.textbbox((0, 0), text, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    img_w, img_h = img.size
    horiz, vert = _POSITIONS.get(position, ("center", "bottom"))
    x = padding if horiz == "left" else img_w - text_w - padding if horiz == "right" else (img_w - text_w) // 2
    y = padding if vert == "top" else (img_h - text_h) // 2 if vert == "middle" else img_h - text_h - padding

    draw.rectangle(
        [x - padding, y - padding, x + text_w + padding, y + text_h + padding],
        fill=_parse_color(bg_color),
    )
    draw.text((x, y), text, font=font, fill=_parse_color(color))
    return img.convert("RGB")


def tile_images(paths: list[Path], out_path: Path, columns: int = 3, tile_w: int = 512) -> Path:
    """Grid of thumbnails -> one contact-sheet PNG (rows sized to their tallest tile)."""
    tiles = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        h = max(1, round(im.height * tile_w / im.width))
        tiles.append(im.resize((tile_w, h)))
    cols = max(1, min(columns, len(tiles)))
    rows = [(r * cols, min((r + 1) * cols, len(tiles))) for r in range((len(tiles) + cols - 1) // cols)]
    row_h = [max(t.height for t in tiles[a:b]) for a, b in rows]
    sheet = Image.new("RGB", (tile_w * cols, sum(row_h)), (16, 16, 16))
    y = 0
    for (a, b), rh in zip(rows, row_h, strict=True):
        for i, t in enumerate(tiles[a:b]):
            sheet.paste(t, (i * tile_w, y))
        y += rh
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def posterize_image(image: Image.Image, colors: int) -> Image.Image:
    """Median-cut palette reduction (what keeps vtracer output sane in trace mode)."""
    return image.quantize(colors=colors, method=Image.Quantize.MEDIANCUT).convert("RGB")
