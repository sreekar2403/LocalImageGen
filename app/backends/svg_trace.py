"""Traced SVG: FLUX renders a flat-colour raster, Pillow posterizes it,
vtracer converts it to paths. Best mode for illustrations and stickers.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from app.backends.base import Artifact, Progress
from app.backends.svg_common import write_output
from app.imaging import posterize_image
from app.prompts import TRACE_STYLE_SUFFIX
from app.storage import sibling_path
from app.svgtool import SvgError, path_count, rasterize, sanitize


class SvgTraceBackend:
    """FLUX raster -> posterize -> vtracer paths.

    Holds a manager reference so the raster step goes through the normal GPU
    lease rather than loading a second copy of FLUX.
    """

    name = "svg.trace"
    kinds = ("svg_trace",)
    needs_gpu = False  # the nested image call takes the lease itself
    vram_estimate_mb = 0

    def __init__(self, manager) -> None:
        self._manager = manager

    @property
    def loaded(self) -> bool:
        return True

    def load(self) -> None:
        return

    def unload(self) -> None:
        return

    def generate(self, params: dict[str, Any], progress: Progress | None = None) -> Artifact:
        import vtracer
        from PIL import Image

        prompt: str = params["prompt"]
        size: int = int(params.get("size") or 1024)
        colors: int = int(params.get("colors") or 12)
        out_path = Path(params["out_path"])
        warnings: list[str] = list(params.get("warnings", []))

        start = time.perf_counter()
        if progress:
            progress(0.1, "rendering raster with FLUX")

        raster_path = sibling_path(out_path, ".raster.png")
        image_artifact = self._manager.run(
            "image.flux2-klein",
            {
                "prompt": prompt + TRACE_STYLE_SUFFIX,
                "width": size,
                "height": size,
                "steps": params.get("steps") or 4,
                "seed": params.get("seed"),
                "out_path": raster_path,
                "_suppress_guidance_warning": True,
            },
        )
        warnings.extend(image_artifact.warnings)

        if progress:
            progress(0.6, f"posterizing to {colors} colours")

        # Posterizing first is what keeps vtracer from emitting a 2000-path mess.
        img = Image.open(image_artifact.path).convert("RGB")
        posterize_image(img, colors).save(raster_path)

        if progress:
            progress(0.75, "tracing to vector paths")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        vtracer.convert_image_to_svg_py(
            str(raster_path),
            str(out_path),
            colormode="color",
            mode="spline",
            filter_speckle=8,
            color_precision=6,
            path_precision=3,
        )

        raw = out_path.read_text(encoding="utf-8")
        try:
            clean, notes = sanitize(raw, size, size)
            png = rasterize(clean)
            valid = True
        except SvgError as exc:  # vtracer output should always be clean; be honest if not
            warnings.append(f"traced SVG failed validation: {exc}")
            clean, notes, png, valid = raw, [], None, False

        preview = write_output(out_path, clean, png)
        paths = path_count(clean)
        size_bytes = len(clean)

        # Trace output is far too large to ever inline into a tool result.
        if size_bytes > 12000:
            warnings.append(
                f"traced SVG is {size_bytes // 1024} KB across {paths} paths -- returned as a file path, not inline"
            )

        return Artifact(
            path=out_path,
            kind="svg",
            mime="image/svg+xml",
            width=size,
            height=size,
            preview_path=preview,
            text=None,  # never inline traced output
            prompt_used=prompt,
            model=image_artifact.model,
            backend=self.name,
            quantization=image_artifact.quantization,
            seed=params.get("seed"),
            elapsed_s=time.perf_counter() - start,
            warnings=warnings,
            meta={
                "valid": valid,
                "mode": "trace",
                "path_count": paths,
                "bytes": size_bytes,
                "colors": colors,
                "raster_path": str(image_artifact.path),
                "notes": notes,
            },
        )
