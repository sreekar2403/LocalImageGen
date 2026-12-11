"""LLM-authored SVG: a local LLM writes real vector paths, sanitized and
render-validated, with a bounded repair loop.

Deliberately NOT in the loop: feeding the rendered PNG back to the local
model for visual critique. The small local models are not multimodal, and
none is worth the VRAM for it. The caller reads the PNG preview instead --
that is the better critic. Eval note (docs/quality-baseline.md): on
qwen3.5-4b this mode is slow (~160s) and variable for icons; trace mode is
the reliable path for artwork.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from app.backends.base import Artifact, Progress
from app.backends.llm import chat
from app.backends.svg_common import write_output
from app.config import LLM_MODEL, SVG_PRESETS
from app.prompts import SVG_PROMPTS, SVG_REPAIR_PROMPT
from app.svgtool import SvgError, extract, path_count, rasterize, sanitize

MAX_REPAIRS = 2


class SvgAuthorBackend:
    """LLM-authored SVG with a bounded sanitize -> render -> repair loop."""

    name = "svg.author"
    kinds = ("svg",)
    needs_gpu = False
    vram_estimate_mb = 0

    @property
    def loaded(self) -> bool:
        return True

    def load(self) -> None:
        return

    def unload(self) -> None:
        return

    def generate(self, params: dict[str, Any], progress: Progress | None = None) -> Artifact:
        prompt: str = params["prompt"]
        kind: str = params.get("svg_kind") or "icon"
        size: int = int(params.get("size") or SVG_PRESETS.get(kind, {}).get("size", 512))
        model = params.get("model")
        max_repairs = int(params.get("max_repairs", MAX_REPAIRS))
        out_path = Path(params["out_path"])
        warnings: list[str] = list(params.get("warnings", []))

        system = SVG_PROMPTS.get(kind, SVG_PROMPTS["icon"])
        hint = SVG_PRESETS.get(kind, {}).get("hint", "")
        user = f"{prompt}\n\nTarget canvas: {size}x{size}. Style: {hint}"

        start = time.perf_counter()
        notes: list[str] = []
        attempts = 0
        last_error: str | None = None
        raw = ""

        if progress:
            progress(0.1, f"authoring {kind} with {model or LLM_MODEL}")

        raw, _ = chat(system=system, user=user, model=model, temperature=0.4)

        while True:
            try:
                svg_src = extract(raw)
                clean, sanitize_notes = sanitize(svg_src, size, size)
                png = rasterize(clean)
                notes.extend(sanitize_notes)
                break
            except SvgError as exc:
                last_error = str(exc)
                if attempts >= max_repairs:
                    # Return the best effort rather than failing outright, so the
                    # caller can see and fix the source themselves.
                    warnings.append(f"SVG failed validation after {attempts} repair attempt(s): {last_error}")
                    preview = write_output(out_path, raw, None)
                    return Artifact(
                        path=out_path,
                        kind="svg",
                        mime="image/svg+xml",
                        width=size,
                        height=size,
                        preview_path=preview,
                        text=raw,
                        prompt_used=prompt,
                        model=model or LLM_MODEL,
                        backend=self.name,
                        elapsed_s=time.perf_counter() - start,
                        warnings=warnings,
                        meta={"valid": False, "repairs": attempts, "error": last_error, "mode": "author"},
                    )
                attempts += 1
                if progress:
                    progress(0.4, f"repair {attempts}/{max_repairs}: {last_error[:60]}")
                notes.append(f"repair {attempts}: {last_error}")
                raw, _ = chat(
                    system=SVG_REPAIR_PROMPT,
                    user=f"Error:\n{last_error}\n\nSVG source:\n{raw}",
                    model=model,
                    temperature=0.2,
                )

        preview = write_output(out_path, clean, png)
        if progress:
            progress(1.0, "done")

        return Artifact(
            path=out_path,
            kind="svg",
            mime="image/svg+xml",
            width=size,
            height=size,
            preview_path=preview,
            text=clean,
            prompt_used=prompt,
            model=model or LLM_MODEL,
            backend=self.name,
            elapsed_s=time.perf_counter() - start,
            warnings=warnings,
            meta={
                "valid": True,
                "repairs": attempts,
                "mode": "author",
                "svg_kind": kind,
                "path_count": path_count(clean),
                "bytes": len(clean),
                "notes": notes,
            },
        )
