"""Service-layer behavior: edit aspect derivation, best-of-n, enhance fallback.

Uses a fake manager (same pattern as test_manager.py) -- no GPU involved.
"""

from pathlib import Path

import pytest
from PIL import Image

from app import service
from app.backends.base import Artifact


class FakeManager:
    def __init__(self):
        self.calls = []

    def run(self, name, params, progress=None):
        self.calls.append((name, dict(params)))
        out = Path(params["out_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            Image.new("RGB", (32, 32), (10, 20, 30)).save(out)
        else:
            out.write_bytes(b"fake")
        return Artifact(
            path=out,
            kind="image",
            mime="image/png",
            width=params.get("width"),
            height=params.get("height"),
            seed=params.get("seed"),
            elapsed_s=0.1,
        )


@pytest.fixture
def fake_mgr(monkeypatch):
    mgr = FakeManager()
    monkeypatch.setattr(service, "get_manager", lambda: mgr)
    return mgr


def _png(path: Path, size=(768, 512)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (200, 180, 60)).save(path)
    return str(path)


def test_reference_dimensions_preserve_aspect(tmp_path):
    ref = _png(tmp_path / "ref.png", (768, 512))
    assert service._reference_dimensions(ref) == (768, 512)


def test_reference_dimensions_shrink_oversized(tmp_path):
    ref = _png(tmp_path / "big.png", (3000, 2000))
    w, h = service._reference_dimensions(ref)
    assert max(w, h) == 1024
    assert abs(w / h - 1.5) < 0.01


def test_edit_defaults_to_reference_aspect(fake_mgr, tmp_path):
    ref = _png(tmp_path / "ref.png", (768, 512))
    out = tmp_path / "out.png"
    service.generate_image(prompt="make it night", reference_images=[ref], path=str(out))
    params = fake_mgr.calls[0][1]
    assert (params["width"], params["height"]) == (768, 512)


def test_explicit_edit_size_still_wins(fake_mgr, tmp_path):
    ref = _png(tmp_path / "ref.png", (768, 512))
    service.generate_image(
        prompt="make it night",
        reference_images=[ref],
        width=1024,
        height=1024,
        path=str(tmp_path / "out.png"),
    )
    params = fake_mgr.calls[0][1]
    assert (params["width"], params["height"]) == (1024, 1024)


def test_best_of_n_off_by_default(fake_mgr, tmp_path):
    art = service.generate_image(prompt="a cat", path=str(tmp_path / "out.png"))
    assert len(fake_mgr.calls) == 1
    assert "variants" not in art.meta


def test_best_of_n_renders_consecutive_seeds_and_sheet(fake_mgr, tmp_path):
    out = tmp_path / "out.png"
    art = service.generate_image(prompt="a cat", seed=10, path=str(out), n=3)
    seeds = [c[1]["seed"] for c in fake_mgr.calls]
    assert seeds == [10, 11, 12]
    assert art.path == out
    assert art.meta["n"] == 3
    assert art.meta["variant_seeds"] == [10, 11, 12]
    assert len(art.meta["variants"]) == 3
    assert Path(art.meta["contact_sheet"]).is_file()


def test_enhance_failure_falls_back_to_original(fake_mgr, tmp_path, monkeypatch):
    def boom(prompt, style=None, **kw):
        raise RuntimeError("llm down")

    monkeypatch.setattr("app.backends.enhance.enhance_prompt", boom)
    service.generate_image(prompt="a cat", path=str(tmp_path / "out.png"), enhance=True)
    params = fake_mgr.calls[0][1]
    assert params["prompt"] == "a cat"
    assert any("enhancement failed" in w for w in params["warnings"])


def test_video_enhance_uses_wan_style(fake_mgr, tmp_path, monkeypatch):
    seen = {}

    def fake_enhance(prompt, style=None, **kw):
        seen["style"] = style
        return {"prompt": "enhanced", "model": "m", "style": style}

    monkeypatch.setattr("app.backends.enhance.enhance_prompt", fake_enhance)
    service.generate_video(prompt="a boat", path=str(tmp_path / "v.mp4"), enhance=True)
    assert seen["style"] == "wan"
    assert fake_mgr.calls[0][1]["prompt"] == "enhanced"


def test_best_of_n_bounds_on_schemas():
    from pydantic import ValidationError

    from app.schemas import EditRequest, ImageRequest

    assert ImageRequest(prompt="x", n=4).n == 4
    with pytest.raises(ValidationError):
        ImageRequest(prompt="x", n=5)
    with pytest.raises(ValidationError):
        EditRequest(prompt="x", image_paths=["a.png"], n=0)
