"""LocalGen CLI.

    python main.py serve                       start the GPU worker
    python main.py image "a lighthouse"        generate an image
    python main.py edit out.png "make it night"
    python main.py svg "rocket icon"           LLM-authored SVG
    python main.py svg "fox sticker" --trace   FLUX + vectorize
    python main.py enhance "a cat"
    python main.py status | evict | bench

This file is a thin HTTP client: every command (except `serve`, `web`, and
the in-process `bench` measurement tool) talks to the GPU worker via
app.launcher, so all entry points share one resident model. Generation
orchestration lives in app/service.py, inside the worker process.
"""

from __future__ import annotations

import argparse
import json
import sys


def _http_call(method: str, path: str, payload: dict | None = None) -> dict:
    """One HTTP round-trip to the worker (auto-spawning it if needed).

    The CLI is a client, exactly like the MCP adapter: it never loads a model
    in-process, so generation shares the worker's resident model instead of
    paying a ~24s cold load on every invocation (and `status` now reports the
    worker's real state, not a fresh in-process manager's).
    """
    import httpx

    from app.config import BASE_URL
    from app.launcher import ensure_worker

    base = ensure_worker(BASE_URL)
    timeout = httpx.Timeout(connect=10.0, read=900.0, write=30.0, pool=10.0)
    with httpx.Client(timeout=timeout) as client:
        resp = client.request(method, f"{base}{path}", json=payload)
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:  # noqa: BLE001
            detail = resp.text
        raise SystemExit(f"worker returned {resp.status_code}: {detail}")
    return resp.json()


def _print_artifact(art) -> None:
    d = art.to_dict() if hasattr(art, "to_dict") else art
    print(f"\n  {d['kind']}: {d['path']}")
    if d.get("preview_path") and d["preview_path"] != d["path"]:
        print(f"  preview: {d['preview_path']}")
    meta = d.get("meta") or {}
    bits = []
    if d.get("width"):
        bits.append(f"{d['width']}x{d['height']}")
    if d.get("quantization"):
        bits.append(d["quantization"])
    if meta.get("peak_vram_mb"):
        bits.append(f"{meta['peak_vram_mb']} MiB peak")
    if meta.get("path_count") is not None:
        bits.append(f"{meta['path_count']} paths")
    bits.append(f"{d.get('elapsed_s', 0)}s")
    print("  " + " · ".join(bits))
    for v in meta.get("variants") or []:
        print(f"  variant: {v}")
    if meta.get("contact_sheet"):
        print(f"  contact sheet: {meta['contact_sheet']}")
    for w in d.get("warnings") or []:
        print(f"  note: {w}")


def cmd_serve(args) -> None:
    from app.worker import main as worker_main

    worker_main()


def cmd_web(args) -> None:
    """Start the GPU worker and serve the chat UI at http://host:port/."""
    import webbrowser

    from app.config import HOST, PORT

    if not args.no_browser:
        # Give the server a moment to bind before opening the browser.
        import threading

        def _open():
            import time

            time.sleep(1.5)
            webbrowser.open(f"http://{HOST}:{PORT}/")

        threading.Thread(target=_open, daemon=True).start()
    cmd_serve(args)


def cmd_image(args) -> None:
    art = _http_call(
        "POST",
        "/v1/image",
        {
            "prompt": args.prompt,
            "platform": args.platform,
            "width": args.width,
            "height": args.height,
            "steps": args.steps,
            "seed": args.seed,
            "path": args.out,
            "enhance": args.enhance,
            "style": args.style,
            "text_overlay": args.text,
            "text_position": args.text_position,
            "text_color": args.text_color,
            "text_bg_color": args.text_bg_color,
            "text_font_size": args.text_font_size,
            "text_padding": args.text_padding,
            "n": args.n,
        },
    )
    _print_artifact(art)


def cmd_edit(args) -> None:
    art = _http_call(
        "POST",
        "/v1/image/edit",
        {
            "prompt": args.prompt,
            "image_paths": args.images,
            "steps": args.steps,
            "seed": args.seed,
            "path": args.out,
            "n": args.n,
        },
    )
    _print_artifact(art)


def cmd_svg(args) -> None:
    art = _http_call(
        "POST",
        "/v1/svg",
        {
            "prompt": args.prompt,
            "mode": "trace" if args.trace else "author",
            "svg_kind": args.kind,
            "size": args.size,
            "path": args.out,
            "colors": args.colors,
            "seed": args.seed,
            "model": args.model,
            "enhance": args.enhance,
        },
    )
    _print_artifact(art)
    if art.get("text") and len(art["text"]) < 4000:
        print("\n" + art["text"])


def cmd_video(args) -> None:
    """Submit a video job to the worker and poll it (the job-queue path).

    Ctrl-C detaches the CLI but leaves the job running in the worker; reattach
    with `jobs <id>`.
    """
    import time

    payload = {
        k: v
        for k, v in {
            "prompt": args.prompt,
            "preset": args.preset,
            "num_frames": args.frames,
            "steps": args.steps,
            "seed": args.seed,
            "fps": args.fps,
            "path": args.out,
            "codec": args.codec,
            "enhance": args.enhance or None,
        }.items()
        if v is not None
    }
    job = _http_call("POST", "/v1/video", payload)
    job_id = job["job_id"]
    print(f"  job {job_id} queued -- polling (Ctrl-C leaves it running in the worker)")
    last = ""
    status = {}
    try:
        while True:
            status = _http_call("GET", f"/jobs/{job_id}")
            line = (
                f"  [{round((status.get('progress') or 0) * 100):3d}%] {status.get('progress_msg') or status['status']}"
            )
            if line != last:
                print(chr(13) + line.ljust(64), end="", flush=True)
                last = line
            if status["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(2)
    except KeyboardInterrupt:
        print(f"\n  detached -- job {job_id} keeps running; inspect with: python main.py jobs {job_id}")
        return
    print()
    if status["status"] != "done":
        print(f"  job {status['status']}: {status.get('error')}")
        raise SystemExit(1)
    art = status["result"]
    _print_artifact(art)
    meta = art.get("meta") or {}
    if meta.get("num_frames"):
        print(f"  {meta['num_frames']} frames @ {meta['fps']}fps = {meta['duration_s']}s")
        print(f"  encode {meta['text_encode_s']}s (CPU) + denoise {meta['denoise_s']}s (GPU)")


def cmd_jobs(args) -> None:
    if args.job_id:
        print(json.dumps(_http_call("GET", f"/jobs/{args.job_id}"), indent=2, default=str))
        return
    for j in _http_call("GET", f"/jobs?limit={args.limit}"):
        pct = round((j.get("progress") or 0) * 100)
        print(f"{j['id']}  {j['kind']:6s} {j['status']:9s} {pct:3d}%  {j.get('progress_msg') or ''}")


def cmd_enhance(args) -> None:
    data = _http_call("POST", "/v1/enhance", {"prompt": args.prompt, "style": args.style})
    print(data["prompt"])


def cmd_status(args) -> None:
    print(json.dumps(_http_call("GET", "/health"), indent=2, default=str))


def cmd_evict(args) -> None:
    print(json.dumps(_http_call("POST", "/admin/evict"), indent=2, default=str))


def cmd_bench(args) -> None:
    sys.argv = ["bench.py", "--mode", args.mode, "--runs", str(args.runs)]
    import runpy

    runpy.run_path("scripts/bench.py", run_name="__main__")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="localgen", description="Local image + SVG generation")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("serve", help="start the GPU worker").set_defaults(func=cmd_serve)

    w = sub.add_parser("web", help="start the worker and serve the web UI")
    w.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    w.set_defaults(func=cmd_web)

    i = sub.add_parser("image", help="generate an image")
    i.add_argument("prompt")
    i.add_argument("--platform", default="default")
    i.add_argument("--width", type=int)
    i.add_argument("--height", type=int)
    i.add_argument("--steps", type=int, default=4)
    i.add_argument("--seed", type=int)
    i.add_argument("--out")
    i.add_argument("--enhance", action="store_true")
    i.add_argument("--style")
    i.add_argument("--text", help="text to overlay on the image")
    i.add_argument(
        "--text-position",
        default="bottom",
        choices=["top", "bottom", "center", "top-left", "top-right", "bottom-left", "bottom-right"],
        help="position of text overlay (default: bottom)",
    )
    i.add_argument("--text-color", default="#FFFFFF", help="text color in hex (default: #FFFFFF)")
    i.add_argument(
        "--text-bg-color", default="#00000080", help="text background color in hex with alpha (default: #00000080)"
    )
    i.add_argument("--text-font-size", type=int, default=48, help="text font size in pixels (default: 48)")
    i.add_argument("--text-padding", type=int, default=20, help="padding around text in pixels (default: 20)")
    i.add_argument("--n", type=int, default=1, choices=[1, 2, 3, 4], help="best-of-n variants (default 1 = off)")
    i.set_defaults(func=cmd_image)

    e = sub.add_parser("edit", help="edit images with a text instruction")
    e.add_argument("images", nargs="+")
    e.add_argument("--prompt", required=True)
    e.add_argument("--steps", type=int, default=4)
    e.add_argument("--seed", type=int)
    e.add_argument("--out")
    e.add_argument("--n", type=int, default=1, choices=[1, 2, 3, 4], help="best-of-n variants (default 1 = off)")
    e.set_defaults(func=cmd_edit)

    s = sub.add_parser("svg", help="generate an SVG")
    s.add_argument("prompt")
    s.add_argument("--trace", action="store_true", help="FLUX raster + vectorize instead of LLM authoring")
    s.add_argument("--kind", default="icon", choices=["icon", "logo", "diagram", "chart", "illustration"])
    s.add_argument("--size", type=int)
    s.add_argument("--colors", type=int, default=12)
    s.add_argument("--seed", type=int)
    s.add_argument("--model")
    s.add_argument("--out")
    s.add_argument("--enhance", action="store_true")
    s.set_defaults(func=cmd_svg)

    v = sub.add_parser("video", help="generate a short video (slow: minutes)")
    v.add_argument("prompt")
    v.add_argument(
        "--preset", default="short-480p", choices=["short-480p", "tiny-480p", "long-480p", "square-480p", "portrait"]
    )
    v.add_argument("--frames", type=int)
    v.add_argument("--steps", type=int)
    v.add_argument("--fps", type=int)
    v.add_argument("--seed", type=int)
    v.add_argument("--codec", choices=["libx264", "h264_nvenc"])
    v.add_argument("--out")
    v.add_argument("--enhance", action="store_true")
    v.set_defaults(func=cmd_video)

    j = sub.add_parser("jobs", help="list or inspect background jobs")
    j.add_argument("job_id", nargs="?")
    j.add_argument("--limit", type=int, default=20)
    j.set_defaults(func=cmd_jobs)

    n = sub.add_parser("enhance", help="expand a prompt with a local LLM")
    n.add_argument("prompt")
    n.add_argument("--style")
    n.set_defaults(func=cmd_enhance)

    sub.add_parser("status", help="worker + VRAM status").set_defaults(func=cmd_status)
    sub.add_parser("evict", help="unload the resident model").set_defaults(func=cmd_evict)

    b = sub.add_parser("bench", help="measure generation performance")
    b.add_argument("--mode", default="fp8", choices=["fp8", "bf16"])
    b.add_argument("--runs", type=int, default=3)
    b.set_defaults(func=cmd_bench)

    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
