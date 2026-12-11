"""Shared helpers for the SVG author/trace backends."""

from __future__ import annotations

from pathlib import Path

from app.storage import sibling_path


def write_output(out_path: Path, svg: str, png: bytes | None) -> Path | None:
    """Write the SVG (and its PNG preview, when rendered) next to the artifact."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    if png is None:
        return None
    preview = sibling_path(out_path, ".png")
    preview.write_bytes(png)
    return preview
