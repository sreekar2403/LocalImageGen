"""Modality orchestration shared by the HTTP routes and the CLI.

Both front-ends previously duplicated the resolve -> load -> generate -> save ->
format sequence. It lives here once now.
"""

from __future__ import annotations

import time
from typing import Any

from app.backends.base import Artifact
from app.config import (
    DEFAULT_STEPS,
    MODEL_NAME,
    SVG_PRESETS,
    resolve_dimensions,
)
from app.imaging import tile_images
from app.manager import get_manager
from app.storage import resolve_output_path


def _reference_dimensions(path: str) -> tuple[int, int]:
    """Size for an edit output: the reference's aspect, fit inside MAX_DIMENSION.

    Without this, edits defaulted to the square 1024x1024 platform preset and
    squashed non-square sources. Snapping/clamping happens in
    resolve_dimensions, so this only needs aspect + rough scale.
    """
    from PIL import Image

    from app.config import MAX_DIMENSION

    with Image.open(path) as im:
        w, h = im.size
    longest = max(w, h) or 1
    scale = min(1.0, MAX_DIMENSION / longest)
    return max(1, round(w * scale)), max(1, round(h * scale))


def _maybe_enhance(
    prompt: str, style: str | None, enhance: bool, warnings: list[str], default_style: str | None = None
) -> str:
    """Best-effort prompt enhancement; failures fall back to the original prompt."""
    if not enhance:
        return prompt
    from app.backends.enhance import enhance_prompt

    try:
        result = enhance_prompt(prompt, style or default_style)
        warnings.append(f"prompt enhanced with {result['model']} ({result['style']})")
        return result["prompt"]
    except Exception as exc:  # noqa: BLE001 - enhancement is best-effort
        warnings.append(f"prompt enhancement failed, using original: {exc}")
        return prompt


def generate_image(
    prompt: str,
    platform: str = "default",
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    seed: int | None = None,
    path: str | None = None,
    negative_prompt: str | None = None,
    guidance_scale: float | None = None,
    reference_images: list[str] | None = None,
    enhance: bool = False,
    style: str | None = None,
    text_overlay: str | None = None,
    text_position: str = "bottom",
    text_color: str = "#FFFFFF",
    text_bg_color: str = "#00000080",
    text_font_size: int = 48,
    text_padding: int = 20,
    n: int = 1,
    progress=None,
) -> Artifact:
    """Text-to-image or reference edit through the GPU lease (kind follows reference_images)."""
    warnings: list[str] = []
    if reference_images and not (width and height):
        width, height = _reference_dimensions(str(reference_images[0]))
    w, h = resolve_dimensions(platform, width, height, warnings)
    mgr = get_manager()

    prompt_used = _maybe_enhance(prompt, style, enhance, warnings)

    kind = "edit" if reference_images else "image"
    out_path = resolve_output_path(path, kind)

    params: dict[str, Any] = {
        "prompt": prompt_used,
        "width": w,
        "height": h,
        "steps": steps or DEFAULT_STEPS,
        "seed": seed,
        "out_path": out_path,
        "negative_prompt": negative_prompt,
        "guidance_scale": guidance_scale,
        "reference_images": reference_images or [],
        "text_overlay": text_overlay,
        "text_position": text_position,
        "text_color": text_color,
        "text_bg_color": text_bg_color,
        "text_font_size": text_font_size,
        "text_padding": text_padding,
        "warnings": warnings,
    }
    variants = max(1, min(int(n or 1), 4))
    if variants == 1:
        return mgr.run("image.flux2-klein", params, progress)

    # Best-of-n (opt-in): render consecutive seeds through the same resident
    # backend, tile a contact sheet, and let the caller pick the winner. The
    # first variant stays the artifact path so existing consumers keep working.
    base_seed = int(seed) if seed is not None else int(time.time() * 1000) % 1_000_000
    start = time.perf_counter()
    arts = []
    for i in range(variants):
        p = dict(params)
        p["seed"] = base_seed + i
        p["warnings"] = list(warnings)
        if i:
            p["out_path"] = out_path.with_name(f"{out_path.stem}-v{i}{out_path.suffix}")
        arts.append(mgr.run("image.flux2-klein", p, progress))
    first = arts[0]
    sheet = tile_images(
        [a.path for a in arts],
        out_path.with_name(f"{out_path.stem}-variants{out_path.suffix}"),
        columns=2,
    )
    first.elapsed_s = round(time.perf_counter() - start, 2)
    first.meta = {
        **first.meta,
        "n": variants,
        "variant_seeds": [base_seed + i for i in range(variants)],
        "variants": [str(a.path) for a in arts],
        "contact_sheet": str(sheet),
    }
    first.warnings = [*first.warnings, f"best-of-{variants}: pick from contact sheet {sheet}"]
    return first


def generate_svg(
    prompt: str,
    mode: str = "author",
    svg_kind: str = "icon",
    size: int | None = None,
    path: str | None = None,
    colors: int = 12,
    seed: int | None = None,
    model: str | None = None,
    max_repairs: int = 2,
    enhance: bool = False,
    style: str | None = None,
    progress=None,
) -> Artifact:
    """SVG via LLM authoring or FLUX-raster tracing, selected by `mode`."""
    warnings: list[str] = []
    mgr = get_manager()
    out_path = resolve_output_path(path, "svg")
    resolved_size = int(size or SVG_PRESETS.get(svg_kind, {}).get("size", 512))

    prompt_used = _maybe_enhance(prompt, style, enhance, warnings)

    backend = "svg.trace" if mode == "trace" else "svg.author"
    return mgr.run(
        backend,
        {
            "prompt": prompt_used,
            "svg_kind": svg_kind,
            "size": resolved_size,
            "colors": colors,
            "seed": seed,
            "model": model,
            "max_repairs": max_repairs,
            "out_path": out_path,
            "warnings": warnings,
        },
        progress,
    )


def edit_svg(svg: str, instruction: str, path: str | None = None, model: str | None = None) -> Artifact:
    """Edit an existing SVG given a path or literal source."""
    import time
    from pathlib import Path

    from app.backends.llm import chat
    from app.prompts import SVG_PROMPTS
    from app.storage import sibling_path
    from app.svgtool import SvgError, extract, path_count, rasterize, sanitize

    source = svg
    candidate = Path(svg)
    try:
        if candidate.suffix.lower() == ".svg" and candidate.is_file():
            source = candidate.read_text(encoding="utf-8")
    except OSError:
        pass

    start = time.perf_counter()
    warnings: list[str] = []
    raw, _ = chat(
        system=SVG_PROMPTS["icon"],
        user=(
            f"Apply this change: {instruction}\n\n"
            f"Return the COMPLETE modified SVG, preserving everything not "
            f"mentioned.\n\nCurrent SVG:\n{source}"
        ),
        model=model,
        temperature=0.3,
    )

    out_path = resolve_output_path(path, "svg")
    try:
        clean, notes = sanitize(extract(raw))
        png = rasterize(clean)
        valid = True
    except SvgError as exc:
        warnings.append(f"edited SVG failed validation: {exc}")
        clean, notes, png, valid = raw, [], None, False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(clean, encoding="utf-8")
    preview = None
    if png:
        preview = sibling_path(out_path, ".png")
        preview.write_bytes(png)

    return Artifact(
        path=out_path,
        kind="svg",
        mime="image/svg+xml",
        preview_path=preview,
        text=clean if valid else raw,
        prompt_used=instruction,
        backend="svg.edit",
        elapsed_s=time.perf_counter() - start,
        warnings=warnings,
        meta={"valid": valid, "mode": "edit", "path_count": path_count(clean), "notes": notes},
    )


def health() -> dict[str, Any]:
    """Worker health: image model load state + manager status. Never loads a model."""
    mgr = get_manager()
    status = mgr.status()
    image = mgr.get("image.flux2-klein")
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "loaded": image.loaded,
        "quantization": getattr(image, "quantization", "none"),
        "load_error": getattr(image, "load_error", None),
        **status,
    }


def generate_video(
    prompt: str,
    preset: str = "short-480p",
    width: int | None = None,
    height: int | None = None,
    num_frames: int | None = None,
    steps: int | None = None,
    guidance_scale: float | None = None,
    fps: int | None = None,
    seed: int | None = None,
    negative_prompt: str | None = None,
    path: str | None = None,
    codec: str | None = None,
    enhance: bool = False,
    style: str | None = None,
    progress=None,
    is_cancelled=None,
) -> Artifact:
    """Wan text-to-video. Synchronous here; HTTP/MCP queue it as a job."""
    from app.config import VIDEO_PRESETS

    warnings: list[str] = []
    cfg = VIDEO_PRESETS.get(preset) or VIDEO_PRESETS["short-480p"]
    if preset not in VIDEO_PRESETS:
        warnings.append(f"unknown preset {preset!r}, using short-480p")

    # Video prompts structure differently from stills: subject -> motion ->
    # camera -> scene. Default to the wan style here.
    prompt_used = _maybe_enhance(prompt, style, enhance, warnings, default_style="wan")

    out_path = resolve_output_path(path, "video")
    return get_manager().run(
        "video.wan21-t2v-1.3b",
        {
            "prompt": prompt_used,
            "negative_prompt": negative_prompt,
            "width": width or cfg["width"],
            "height": height or cfg["height"],
            "num_frames": num_frames or cfg["num_frames"],
            "steps": steps or cfg["steps"],
            "fps": fps or cfg["fps"],
            "guidance_scale": guidance_scale if guidance_scale is not None else 5.0,
            "seed": seed,
            "codec": codec,
            "out_path": out_path,
            "warnings": warnings,
            "is_cancelled": is_cancelled,
        },
        progress,
    )


def job_handlers() -> dict[str, Any]:
    """Kind -> callable used by the job runner.

    Each takes (params, progress, is_cancelled) and returns an Artifact.
    """

    def _video(params, progress, is_cancelled):
        return generate_video(progress=progress, is_cancelled=is_cancelled, **params)

    def _image(params, progress, is_cancelled):
        return generate_image(progress=progress, **params)

    def _svg(params, progress, is_cancelled):
        return generate_svg(progress=progress, **params)

    return {"video": _video, "image": _image, "svg": _svg}
