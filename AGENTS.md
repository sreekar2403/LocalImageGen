# AGENTS.md

This file describes the `main` branch as it actually is. (An earlier version
described explainer/TTS/retouch features that live on unmerged branches —
they were removed from this text deliberately. If they merge, update this.)

## Project Overview

Local image + SVG + short-video generation, reachable from any MCP harness.
FLUX.2-klein-4B (single backend) for generation and editing, Wan2.1-T2V-1.3B
for video, a local LLM (LM Studio or Ollama) for SVG authoring and prompt
enhancement. Fully offline after model downloads. Current models are frozen
by decision — quality work happens via knobs/eval, not model swaps.

## Architecture

```
any MCP harness / CLI (main.py)  --HTTP :8765-->  app/worker.py (uvicorn, detached)
  MCP adapter: app/mcp_server.py (thin, NO torch)      |
  CLI:         main.py (thin HTTP client)              v
                                        app/main.py routes → app/service.py
                                                           |
                                              app/manager.py  ModelManager: single GPU
                                              thread, one resident backend, real eviction,
                                              idle reaper, declarative registry w/ loud failures
                                                           |
                              app/backends/  image_flux | svg_author | svg_trace | video_wan
                                             llm (LMStudio/Ollama) | enhance
                              app/imaging.py (PIL: overlay/tiling/posterize, torch-free)
                              app/jobs.py    (SQLite queue; video always async)
```

- `app/mcp_server.py` and `main.py` are clients only — **never import torch
  there, and never call `app.service` in-process from the CLI** (it would load
  a second model outside the worker). `serve`/`web`/`bench` are the exceptions.
- `app/worker.py` — `python -m app.worker`, the GPU-owning process (auto-spawned
  detached by clients via `app/launcher.py`).
- `app/service.py` — orchestration shared by HTTP routes; the ONLY place that
  decides edit output size (derived from reference aspect) and best-of-n.
- `app/svgtool.py` — extract / sanitize / rasterize-to-validate. No LLM.
- `scripts/bench.py` (perf numbers, see `bench.md`), `scripts/eval.py`
  (quality suite, see `docs/quality-baseline.md`).

## Commands

```powershell
.\.venv\Scripts\Activate.ps1
python main.py serve
python main.py image "a lighthouse at dusk" --platform youtube [--n 4]
python main.py edit ref.png --prompt "make it night"
python main.py svg "rocket icon"            # LLM-authored
python main.py svg "fox sticker" --trace    # FLUX + vectorize
python main.py video "lotus opening" --preset tiny-480p   # submits a job, polls
python main.py status | jobs | evict | bench
python scripts/eval.py --suite image --steps 6   # quality knobs need eval, not vibes
python -m pytest tests -q                   # 156 tests, CPU-only
```

## Gotchas (verified, current)

- **`guidance_scale` and `negative_prompt` do NOTHING for images.** FLUX.2-klein
  is distilled (`is_distilled: true`); both are accepted and warn. Wan video is
  not distilled — guidance works there. Never pass guidance/negative to the
  FLUX pipe (`negative_prompt` is not even a valid kwarg).
- **FP8 is required, not optional.** In bf16 each of transformer/text_encoder
  exceeds free VRAM and the driver spills to system RAM every step: 115.7s vs
  **10.4s** under FP8. Quantize **both** (encoder is bigger). Ladder in
  `image_flux.load()`: fp8 (torchao `AOBaseConfig` objects — string `quant_type`
  is rejected by diffusers 0.39/transformers 5.15) → int8 → bf16. **If a load
  silently lands on bf16 on this card, that is an 11× regression** — it is
  surfaced in health/artifact `quantization`, check it.
- **Never pass a pipeline-level `device_map`** — `enable_model_cpu_offload()`
  raises when the pipeline is device-mapped.
- **Eviction needs `pipe.remove_all_hooks()` first** (accelerate hooks hold
  module refs; dropping the reference alone frees nothing).
- **LM Studio holds ~5.7GB VRAM** with a model resident; manager runs
  `lms unload --all` before any GPU lease. Ollama is pinned CPU via
  `options={"num_gpu": 0}` — `OLLAMA_GPU` env does nothing (not a real var).
  Note the reverse contention: SVG-author/enhance (CPU backends) run while a
  GPU model may be resident and squeeze LM Studio — a 900s read timeout was
  observed in eval (see `docs/quality-baseline.md`).
- **MCP tools and CLI return paths/contact sheets, never base64** (15–25k
  tokens per image as text).
- **`Flux2KleinPipeline` lacks `enable_vae_slicing`/`enable_vae_tiling`**;
  `enable_group_offload()` conflicts with `enable_model_cpu_offload()`.
- **Seeds are reproducible**: same seed+settings → identical pixels (verified
  in eval baseline, including after the M3 refactor).
- **Edit output size**: derived from the first reference's aspect inside
  `service._reference_dimensions` — do not reintroduce square defaults.
- **Best-of-n is opt-in** (`n=1` default everywhere): it multiplies latency.
- **cwd does not matter**: `app/config.py` is self-contained; root `config.py`
  is an optional override only. Dimension limits live in `config.py`
  (`MAX_DIMENSION`, default 1024) and schemas import them — keep it that way.
- MCP SDK is v2 (`from mcp.server import MCPServer`); `mcp.server.fastmcp` is gone.
- **Wan is two-stage by necessity**: UMT5-XXL (11GB bf16) never fits the GPU
  alongside the transformer. Stage A encodes prompts on CPU (bf16 copy in
  `~/LocalImageGen/video_enc_bf16` avoids the 22GB fp32 materialization that
  access-violates in c10.dll on this machine), stage B runs GPU with
  `prompt=None` + `prompt_embeds`. `(prompt, negative)` embeds are cached
  in-process in `video_wan._EMBED_CACHE` — identical tensors, safe to reuse.
- **First Wan run downloads the full repo snapshot** if the HF cache lacks it
  (~28GB incl. fp32 encoder) — that download happens inside
  `VideoWanBackend.load()`, so a first video call can take very long. Not a hang.
- **SVG author quality is variable** on qwen3.5-4b (eval: icon prompt scored
  2/5 twice; trace scored 5/5). Recommend trace for artwork in tool text.
  `llm.chat(think=...)` plumbing exists but thinking-off **timed out via
  LM Studio** in eval — do not enable it without a fresh A/B.
- **Dependency drift warning**: venv has diffusers 0.41.dev0, `requirements.txt`
  pins 0.39.0; `requirements.lock.txt` is the frozen truth. Reconcile before
  fresh installs. Lint/format: ruff via `pyproject.toml`.
- **Worker spawn**: clients auto-spawn a detached worker (`app/launcher.py`,
  spawn lock + health poll). A worker spawned from a short-lived shell session
  was observed dying with that session mid-load; a worker from a completed
  CLI call persisted normally. If `status` reports a fresh pid repeatedly,
  start the worker explicitly with `python main.py serve` in its own terminal.
- `legacy/` is archived pre-refactor code. Nothing imports it; do not add to it.
