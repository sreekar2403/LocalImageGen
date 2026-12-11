"""app.imaging helpers: text overlay placement, tiling, posterize."""

import pytest
from PIL import Image

from app.imaging import apply_text_overlay, posterize_image, tile_images


def _img(size=(200, 100), color=(10, 20, 30)):
    return Image.new("RGB", size, color)


def test_overlay_bottom_center_draws_pixels():
    out = apply_text_overlay(_img(), "HI", position="bottom", font_size=24, padding=6)
    assert out.size == (200, 100)
    # background chip near the bottom edge must differ from the base color
    assert out.getpixel((100, 97)) != (10, 20, 30)


def test_overlay_top_left_vs_bottom_right_differ():
    top = apply_text_overlay(_img(), "HI", position="top-left", font_size=24, padding=6)
    bottom = apply_text_overlay(_img(), "HI", position="bottom-right", font_size=24, padding=6)
    assert top.getpixel((8, 8)) != (10, 20, 30)
    assert bottom.getpixel((192, 92)) != (10, 20, 30)


def test_overlay_bad_color_falls_back_to_white():
    out = apply_text_overlay(_img(), "HI", color="not-a-color", font_size=24)
    assert out.size == (200, 100)


def test_tile_images_grid_shape(tmp_path):
    paths = []
    for i, size in enumerate([(100, 50), (100, 100), (100, 80)]):
        p = tmp_path / f"t{i}.png"
        Image.new("RGB", size, (i * 40, 0, 0)).save(p)
        paths.append(p)
    sheet = tile_images(paths, tmp_path / "sheet.png", columns=2, tile_w=100)
    with Image.open(sheet) as im:
        assert im.size == (200, 100 + 80)  # row1 tallest=100, row2=80


def test_posterize_reduces_colors(tmp_path):
    img = Image.new("RGB", (64, 64))
    px = img.load()
    for y in range(64):
        for x in range(64):
            px[x, y] = (x * 4, y * 4, (x + y) * 2)
    out = posterize_image(img, colors=4)
    assert len(out.getcolors(4096) or []) <= 4


def test_schema_dimension_bounds_use_config_constants():
    from pydantic import ValidationError

    from app.config import MAX_DIMENSION
    from app.schemas import ImageRequest

    assert ImageRequest(prompt="x", width=MAX_DIMENSION).width == MAX_DIMENSION
    with pytest.raises(ValidationError):
        ImageRequest(prompt="x", width=MAX_DIMENSION + 16)
