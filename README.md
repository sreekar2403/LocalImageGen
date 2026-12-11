# LocalGen

Local **image**, **SVG**, and short **video** generation on your own GPU,
reachable from any MCP harness — Claude Code, Claude Desktop, OpenCode, pi,
deepseek — plus a CLI, an HTTP API, and a small web UI. Fully offline after
the model downloads.

Built and measured on an RTX 4060 Laptop (8 GB VRAM, i7-12700H, 32 GB RAM).

| | Measured |
|---|---|
| Image | **10.4s** warm at 1024×1024, FLUX.2-klein-4B FP8, 5001 MiB peak ([bench.md](bench.md)) |
| Image edit | ~14s (reference-conditioned, aspect derived from the reference) |
| SVG trace | ~8s FLUX raster → posterize → vtracer (best for artwork/stickers) |
| SVG author | 25–160s, LLM-written paths (variable; see quality notes) |
| Video | Wan2.1-T2V-1.3B: `tiny-480p` ~2min/clip, `long-480p` ~8.5min/clip (mostly denoise) |

Quality is tracked, not vibed: `python scripts/eval.py --suite all` runs a fixed
prompt suite at fixed seeds and writes contact sheets + scores
([docs/quality-baseline.md](docs/quality-baseline.md)).

## How it works

One detached worker process owns the GPU. Every front-end — MCP adapter, CLI,
web UI — is a thin HTTP client of that worker, so all of them share one
resident model and restarting a harness costs nothing.

```
any harness/CLI ──HTTP──▶ app/worker.py (uvicorn, app/main.py routes)
                              │
                        app/service.py        orchestration (resolve→enhance→run)
                              │
                        app/manager.py        single GPU thread, one resident backend,
                                              eviction + idle reaper, LM Studio arbitration
                              │
              ┌── app/backends/image_flux.py  FLUX.2-klein-4B (FP8 torchao, cpu offload)
              ├── app/backends/video_wan.py   Wan2.1-1.3B (CPU text-encode → GPU denoise)
              ├── app/backends/svg_author.py  LLM writes SVG, sanitize+render loop
              ├── app/backends/svg_trace.py   FLUX raster → posterize → vtracer
              └── app/backends/enhance.py     LLM prompt expansion (CPU-side)
```

Only one GPU backend fits in 8 GB, so `ModelManager` runs every GPU task on a
single thread and evicts the incumbent before loading anything else. It also
runs `lms unload --all` first: LM Studio otherwise holds ~5.7 GB while a model
is resident. CPU-only backends (SVG author, enhance) bypass the GPU thread.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt   # torch is a cu126 wheel; see requirements.txt notes
```

Then either LM Studio (default — load `qwen3.5-4b`, start its local server) or
Ollama (`LOCALIMAGEGEN_LLM_PROVIDER=ollama`, pinned CPU-only per request).
First generation downloads the models (~15 GB FLUX, ~6 GB Wan + text encoder)
from Hugging Face; everything after that is offline. `requirements.lock.txt`
is the exact frozen environment of the current venv.

## Use

```powershell
python main.py serve        # GPU worker on http://127.0.0.1:8765 (auto-spawned by clients too)
python main.py web          # worker + chat UI at http://127.0.0.1:8765/
python main.py image "a lighthouse at dusk" --platform youtube
python main.py image "hero product shot" --n 4        # best-of-n + contact sheet (opt-in)
python main.py edit ref.png --prompt "make it night"  # aspect follows the reference
python main.py svg "rocket icon"                      # LLM-authored
python main.py svg "fox mascot sticker" --trace       # FLUX raster + vectorize
python main.py video "golden lotus opening on dark water" --preset tiny-480p
python main.py enhance "a cat"                        # prompt expansion only
python main.py status | jobs | evict | bench
```

Video always goes through the SQLite job queue (`POST /v1/video` → job id →
poll); the CLI submits and polls for you. Images/SVG are synchronous (~10s /
seconds-to-minutes). HTTP: `POST /v1/image`, `/v1/image/edit`, `/v1/svg`,
`/v1/svg/edit`, `/v1/enhance`, `/v1/video`, `/jobs...`; Swagger at `/docs`.
MCP tools: `generate_image`, `edit_image`, `generate_svg`, `edit_svg`,
`enhance_prompt`, `generate_video`, `job_status`, `list_jobs`, `cancel_job`,
`list_presets`, `service_status`, `evict_models` — see
[docs/mcp-registration.md](docs/mcp-registration.md). MCP returns **file paths,
never base64** (base64 tool results cost 15–25k tokens per image).

`--n` (default 1 = off) renders best-of-n seed variants for image/edit and
returns a contact sheet to pick from; it multiplies latency, hence opt-in.

Generated files land in `~/LocalImageGen/` (`images/`, `svg/`, `video/`).

## Configuration

All knobs are env vars (see `app/config.py` — the single source of truth;
schemas import its constants). Root `config.py` remains an optional override
for `vision_model` / `ollama_model`.

| Env var | Default | Meaning |
|---|---|---|
| `LOCALIMAGEGEN_IMAGE_MODEL` | `black-forest-labs/FLUX.2-klein-4B` | Image model |
| `LOCALIMAGEGEN_VIDEO_MODEL` | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Video model |
| `LOCALIMAGEGEN_MAX_DIMENSION` | `1024` | Max image dimension (schemas reject larger) |
| `LOCALIMAGEGEN_LLM_PROVIDER` | `lmstudio` | `lmstudio` or `ollama` |
| `LOCALIMAGEGEN_LLM_MODEL` | `qwen3.5-4b` (lmstudio) | Prompt/SVG LLM |
| `LOCALIMAGEGEN_OLLAMA_MODEL` | `qwen2.5-coder:7b` | Ollama fallback model |
| `LOCALIMAGEGEN_LMSTUDIO_URL` | `http://127.0.0.1:1234` | LM Studio server |
| `LOCALIMAGEGEN_OLLAMA_GPU` | `0` | Ollama GPU layers (0 = CPU-only, recommended) |
| `LOCALIMAGEGEN_IDLE_EVICT_S` | `600` | Idle seconds before the resident model is evicted |
| `LOCALIMAGEGEN_HOST` / `_PORT` / `_URL` | `127.0.0.1` / `8765` | Worker address |
| `LOCALIMAGEGEN_AUTOSPAWN` | `1` | Clients auto-start the worker |
| `LOCALIMAGEGEN_ROOT` / `_DIR` | `~/LocalImageGen` | Output root / images dir |

## Where does X happen?

| Question | File |
|---|---|
| Prompt → artifact orchestration, edit aspect derivation, best-of-n | `app/service.py` |
| Which model is resident, eviction, swaps, LM Studio unload | `app/manager.py` (registry at the bottom) |
| FLUX load (FP8 ladder), generation, peak-VRAM warning | `app/backends/image_flux.py` |
| Wan two-stage CPU-encode → GPU denoise, embed cache | `app/backends/video_wan.py` |
| LLM calls + VRAM arbitration helpers | `app/backends/llm.py` (providers), `app/backends/enhance.py` |
| SVG author loop / trace pipeline | `app/backends/svg_author.py`, `svg_trace.py`, shared `svg_common.py` |
| SVG sanitize/render-validate (security gate) | `app/svgtool.py` |
| Text overlay, contact sheets, posterize | `app/imaging.py` |
| Video encode/contact sheet | `app/ffmpeg.py` |
| Job queue (SQLite), recovery, cancellation | `app/jobs.py` |
| HTTP routes | `app/main.py` · request/response shapes: `app/schemas.py` |
| MCP tools (torch-free client) | `app/mcp_server.py` · worker spawn/lock: `app/launcher.py` |
| Presets & env knobs | `app/config.py` · prompt library: `app/prompts.py` |
| CLI (HTTP client) | `main.py` |
| Performance numbers | `bench.md` · quality numbers: `docs/quality-baseline.md` |

## Notes worth knowing

- **`guidance_scale` and `negative_prompt` are ignored for images.** FLUX.2-klein
  is distilled (`is_distilled=true`), so classifier-free guidance is disabled;
  both fields are accepted for compatibility and return warnings. (Wan video is
  *not* distilled — guidance genuinely applies there.)
- **FP8 is required, not optional** — 11× faster than bf16 on this card because
  bf16 spills to system RAM over PCIe every step ([bench.md](bench.md)). Both the
  transformer *and* the text encoder are quantized; the encoder is the bigger one.
- **Image editing is native** — FLUX.2 takes reference images; pass 1+ paths.
  Output size defaults to the first reference's aspect ratio.
- **SVG author quality is variable** on the local 4B LLM; trace mode is the
  reliable path for artwork. Both are render-validated before returning.
- **Video stage A** loads a pre-converted bf16 UMT5 encoder from
  `~/LocalImageGen/video_enc_bf16` when present (~11 GB; avoids a 22 GB fp32
  materialization). Without it, loading is slower and RAM-heavier.
- `legacy/` holds archived pre-refactor scripts — nothing imports them.

## Development

```powershell
python -m pytest tests -q                    # 156 tests, CPU-only (no GPU needed)
python scripts/bench.py --mode fp8 --runs 2  # performance measurement
python scripts/eval.py --suite all           # quality suite (GPU; writes eval_results/)
.\.venv\Scripts\ruff.exe check app main.py tests scripts
```

Layout: `app/` (service) · `main.py` (CLI client) · `scripts/` (bench, eval,
workflow scripts) · `tests/` · `docs/` · `legacy/` (archived, do not import).
