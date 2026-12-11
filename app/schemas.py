from typing import Any

from pydantic import BaseModel, Field

from app import __version__
from app.config import DEFAULT_GUIDANCE_SCALE, DEFAULT_STEPS, MAX_DIMENSION, MIN_DIMENSION, VIDEO_MAX_DIMENSION


class GenerateRequest(BaseModel):
    """Frozen legacy contract for POST /generate. Field names unchanged."""

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "prompt": "a cinematic YouTube video poster with a dramatic hero shot, bold title text, and a vibrant gradient overlay",
                    "platform": "youtube",
                    "num_inference_steps": 4,
                    "seed": 42,
                    "path": "C:/Users/me/Pictures/youtube-poster.png",
                }
            ]
        }
    }

    prompt: str = Field(..., min_length=1, description="Text prompt for image generation")
    platform: str = Field("default", description="Platform preset that determines default dimensions")
    width: int | None = Field(
        None,
        ge=MIN_DIMENSION,
        le=MAX_DIMENSION,
        description="Width (overrides platform preset); snapped to a multiple of 16",
    )
    height: int | None = Field(
        None,
        ge=MIN_DIMENSION,
        le=MAX_DIMENSION,
        description="Height (overrides platform preset); snapped to a multiple of 16",
    )
    num_inference_steps: int = Field(DEFAULT_STEPS, ge=1, le=50)
    guidance_scale: float = Field(
        DEFAULT_GUIDANCE_SCALE,
        ge=0.1,
        le=15.0,
        description="DEPRECATED / IGNORED. FLUX.2-klein is distilled, so classifier-free guidance is disabled. Accepted for compatibility; returns a warning.",
    )
    seed: int | None = Field(None, description="Seed for reproducibility (None = random)")
    negative_prompt: str | None = Field(
        None,
        description="DEPRECATED / IGNORED. Negative prompt embeddings are never applied on a distilled model. Accepted for compatibility; returns a warning.",
    )
    path: str | None = Field(
        None,
        description="Explicit output path. A directory saves a generated filename inside; a filename ending in an image extension is used as-is. Defaults to ~/LocalImageGen/images/",
    )
    enhance: bool = Field(False, description="Expand the prompt with a local Ollama model first")
    style: str | None = Field(None, description="Enhancement style: flux2 (default), flux, sdxl, midjourney")


class GenerateResponse(BaseModel):
    """Frozen legacy shape. `warnings` is the only additive field."""

    image_path: str
    model: str
    width: int
    height: int
    steps: int
    guidance_scale: float
    seed: int | None
    quantization: str
    generation_time_s: float
    warnings: list[str] = []


class ArtifactResponse(BaseModel):
    """Uniform shape for every modality on the /v1 routes."""

    kind: str
    path: str
    preview_path: str | None = None
    mime: str
    width: int | None = None
    height: int | None = None
    text: str | None = None
    prompt_used: str | None = None
    model: str | None = None
    backend: str | None = None
    quantization: str | None = None
    seed: int | None = None
    steps: int | None = None
    elapsed_s: float = 0.0
    warnings: list[str] = []
    meta: dict = {}


class ImageRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    platform: str = "default"
    # Single source of truth: app.config.MAX_DIMENSION (env-tunable, default
    # 1024 measured on this card). Sizes above it are rejected with a 422
    # rather than silently clamped -- raise the env var after benchmarking.
    width: int | None = Field(None, ge=MIN_DIMENSION, le=MAX_DIMENSION)
    height: int | None = Field(None, ge=MIN_DIMENSION, le=MAX_DIMENSION)
    steps: int = Field(DEFAULT_STEPS, ge=1, le=50)
    seed: int | None = None
    path: str | None = None
    enhance: bool = False
    style: str | None = None
    negative_prompt: str | None = Field(None, description="IGNORED on this distilled model")
    guidance_scale: float | None = Field(None, description="IGNORED on this distilled model")
    text_overlay: str | None = Field(None, description="Text to overlay on the generated image")
    text_position: str = Field(
        "bottom",
        description="Position of text overlay: top, bottom, center, top-left, top-right, bottom-left, bottom-right",
    )
    text_color: str = Field("#FFFFFF", description="Text color in hex format")
    text_bg_color: str = Field("#00000080", description="Text background color in hex format with alpha")
    text_font_size: int = Field(48, ge=8, le=200, description="Text font size in pixels")
    text_padding: int = Field(20, ge=0, le=100, description="Padding around text in pixels")
    n: int = Field(
        1,
        ge=1,
        le=4,
        description="Best-of-n variants (1 = off, the productive default). n>1 renders consecutive seeds and returns a contact sheet in meta",
    )


class EditRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    image_paths: list[str] = Field(
        ..., min_length=1, description="One or more reference images (FLUX.2 supports multi-reference editing)"
    )
    width: int | None = Field(None, ge=MIN_DIMENSION, le=MAX_DIMENSION)
    height: int | None = Field(None, ge=MIN_DIMENSION, le=MAX_DIMENSION)
    steps: int = Field(DEFAULT_STEPS, ge=1, le=50)
    seed: int | None = None
    path: str | None = None
    n: int = Field(
        1, ge=1, le=4, description="Best-of-n variants (1 = off). Width/height default to the reference aspect"
    )


class SvgRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "examples": [{"prompt": "a rocket taking off", "mode": "author", "svg_kind": "icon", "size": 512}]
        }
    }

    prompt: str = Field(..., min_length=1)
    mode: str = Field("author", description="author = LLM writes SVG source; trace = FLUX raster then vectorize")
    svg_kind: str = Field("icon", description="icon | logo | diagram | chart | illustration")
    size: int | None = Field(None, ge=64, le=4096)
    colors: int = Field(12, ge=2, le=64, description="Posterization colours for trace mode")
    seed: int | None = None
    model: str | None = Field(None, description="Ollama model override")
    max_repairs: int = Field(2, ge=0, le=5)
    path: str | None = None
    enhance: bool = False
    style: str | None = None


class SvgEditRequest(BaseModel):
    svg: str = Field(..., description="Path to an .svg file, or literal SVG source")
    instruction: str = Field(..., min_length=1)
    path: str | None = None
    model: str | None = None


class EnhanceRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    style: str | None = Field(None, description="flux2 (default), flux, sdxl, midjourney")
    model: str | None = None
    suggest_overlays: bool = Field(
        False, description="Also suggest text overlay settings (text, position, color, font_size)"
    )


class HealthResponse(BaseModel):
    """Keeps all five original fields; everything else is additive."""

    status: str
    model: str
    loaded: bool
    quantization: str
    load_error: str | None = None
    resident_backend: str | None = None
    vram_free_mb: int = 0
    vram_total_mb: int = 0
    swaps: int = 0
    idle_s: float = 0.0
    backends: dict[str, Any] = {}
    worker_pid: int | None = None
    version: str = __version__


class VideoRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "examples": [{"prompt": "a paper boat drifting down a rain gutter", "preset": "short-480p"}]
        }
    }

    prompt: str = Field(..., min_length=1)
    preset: str = Field("short-480p", description="short-480p | tiny-480p | long-480p | square-480p | portrait")
    width: int | None = Field(None, ge=MIN_DIMENSION, le=VIDEO_MAX_DIMENSION, description="Must be divisible by 16")
    height: int | None = Field(None, ge=MIN_DIMENSION, le=VIDEO_MAX_DIMENSION, description="Must be divisible by 16")
    num_frames: int | None = Field(None, ge=5, le=161, description="(n-1) must be divisible by 4; snapped if not")
    steps: int | None = Field(None, ge=1, le=50)
    guidance_scale: float | None = Field(
        None, ge=1.0, le=15.0, description="Wan is NOT distilled, so this genuinely applies"
    )
    fps: int | None = Field(None, ge=1, le=60)
    seed: int | None = None
    negative_prompt: str | None = None
    path: str | None = None
    codec: str | None = Field(None, description="libx264 (default) or h264_nvenc")
    enhance: bool = False
    style: str | None = None


class JobRef(BaseModel):
    job_id: str
    kind: str
    status: str
    created_at: float


class JobStatus(BaseModel):
    id: str
    kind: str
    status: str
    progress: float = 0.0
    progress_msg: str | None = None
    error: str | None = None
    result: dict | None = None
    created_at: float | None = None
    started_at: float | None = None
    finished_at: float | None = None
    elapsed_s: float | None = None
    cancel_requested: bool = False


class JobSubmit(BaseModel):
    kind: str = Field(..., description="video | image | svg")
    params: dict = Field(default_factory=dict)
