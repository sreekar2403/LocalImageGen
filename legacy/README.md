# legacy/

Archived pre-refactor scripts and compatibility shims. **Nothing in `app/`,
`tests/`, or `scripts/` imports these** (verified by grep before the move).
They are kept for history only and are slated for deletion once confirmed
unused in practice.

| File | Was | Replaced by |
|---|---|---|
| `vision_model.py` | Standalone bf16 FLUX script (12 steps, no quantization — the slow path) | `app/backends/image_flux.py` via `app/service.py` |
| `nlp_model.py` | Interactive prompt-enhance shim (`input()` prompts) | `app/backends/enhance.py` |
| `utils.py` | Re-export shim for prompt library | `app/prompts.py` |
| `app_pipeline_shim.py` | `app.pipeline.get_pipeline()` deprecated adapter | `app/service.py` / `app/manager.py` |
| `cogvideo.py` | One-off CogVideoX-2B experiment | `app/backends/video_wan.py` |

Imports inside these files are left exactly as they were when archived
(e.g. `vision_model.py` expects `config` and `nlp_model` importable); they are
historical artifacts, not supported entry points. Do not add new code here.
