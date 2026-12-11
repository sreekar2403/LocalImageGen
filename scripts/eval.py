"""Quality evaluation harness (M1).

Runs a fixed prompt suite (tests/fixtures/eval_prompts.json) at fixed seeds
and records everything needed to compare quality knobs honestly: contact
sheets, per-item settings/timings in settings.json, and a scores.md template
for the human rubric (prompt adherence / text+anatomy / aesthetics / motion).

    python scripts/eval.py --suite image
    python scripts/eval.py --suite image --steps 6 --ids hero-deity,poster-text
    python scripts/eval.py --suite video --steps 20 --guidance 7
    python scripts/eval.py --suite all --repro

Unlike scripts/bench.py (wall-clock + VRAM), this measures output quality.
Generation runs in-process through app.service, like the other workflow
scripts. Per-item failures are recorded in the manifest, never fatal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SUITE_PATH = REPO_ROOT / "tests" / "fixtures" / "eval_prompts.json"
RUBRIC = {
    "image": ["prompt adherence", "text/anatomy", "aesthetics"],
    "edit": ["instruction fidelity", "aspect/composition preserved", "aesthetics"],
    "svg": ["subject recognisable", "clean geometry", "legible at small size"],
    "video": ["prompt adherence", "motion quality/coherence", "aesthetics"],
}


def load_suite() -> dict:
    return json.loads(SUITE_PATH.read_text(encoding="utf-8"))


from app.imaging import tile_images  # noqa: E402  (shared contact-sheet builder)


def pixel_hash(path: Path) -> str:
    from PIL import Image

    with Image.open(path) as im:
        return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()[:16]


def record(item: dict, fn) -> dict:
    """Run one suite item; capture artifact or error into a manifest entry."""
    entry = {"id": item.get("id"), "prompt": item.get("prompt")}
    try:
        art = fn()
        entry.update(
            {
                "status": "done",
                "path": str(art.path),
                "preview_path": str(art.preview_path) if art.preview_path else None,
                "width": art.width,
                "height": art.height,
                "seed": art.seed,
                "steps": art.steps,
                "elapsed_s": round(art.elapsed_s, 1),
                "quantization": art.quantization,
                "peak_vram_mb": (art.meta or {}).get("peak_vram_mb"),
                "prompt_used": art.prompt_used,
                "warnings": art.warnings,
                "meta": {k: v for k, v in (art.meta or {}).items() if k != "peak_vram_mb"},
            }
        )
    except Exception as exc:  # noqa: BLE001 - eval records failures, never dies on one
        entry.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc(limit=3)
    return entry


def select(items: list[dict], args) -> list[dict]:
    if args.ids:
        wanted = {s.strip() for s in args.ids.split(",")}
        items = [i for i in items if i.get("id") in wanted]
    if args.limit:
        items = items[: args.limit]
    return items


def run_image(items, settings, out_dir: Path, args) -> list[dict]:
    from app import service

    results, paths = [], []
    for item in items:
        print(f"[image] {item['id']} ...", flush=True)
        entry = record(
            item,
            lambda item=item: service.generate_image(
                prompt=item["prompt"],
                platform=item.get("platform", "default"),
                steps=args.steps,
                seed=item.get("seed"),
                enhance=args.enhance,
            ),
        )
        results.append(entry)
        if entry["status"] == "done":
            paths.append(Path(entry["path"]))
    if paths:
        entry_sheet = tile_images(paths, out_dir / "contact_sheet.png")
        print(f"[image] contact sheet: {entry_sheet}")
    if args.repro and items and results and results[0]["status"] == "done":
        first = items[0]
        print(f"[image] repro check: {first['id']} seed={first.get('seed')} ...", flush=True)
        again = record(
            first,
            lambda: service.generate_image(
                prompt=first["prompt"],
                platform=first.get("platform", "default"),
                steps=args.steps,
                seed=first.get("seed"),
                enhance=args.enhance,
            ),
        )
        same = again["status"] == "done" and pixel_hash(Path(again["path"])) == pixel_hash(Path(results[0]["path"]))
        settings["repro"] = {
            "id": first["id"],
            "identical_pixels": same,
            "first": results[0]["path"],
            "second": again.get("path"),
        }
        print(f"[image] repro identical pixels: {same}")
    return results


def run_edit(items, settings, out_dir: Path, args) -> list[dict]:
    from PIL import Image

    from app import service

    results = []
    for item in items:
        ref = REPO_ROOT / item["reference"]
        with Image.open(ref) as im:
            ref_w, ref_h = im.size
        print(f"[edit] {item['id']} (ref {ref_w}x{ref_h}) ...", flush=True)

        def _gen(item=item, ref=ref):
            return service.generate_image(
                prompt=item["prompt"],
                reference_images=[str(ref)],
                steps=args.steps,
                seed=item.get("seed"),
                enhance=args.enhance,
            )

        entry = record(item, _gen)
        entry["reference"] = str(ref)
        entry["reference_size"] = [ref_w, ref_h]
        if entry["status"] == "done":
            ref_aspect, out_aspect = ref_w / ref_h, entry["width"] / entry["height"]
            entry["aspect_match"] = abs(ref_aspect - out_aspect) / ref_aspect < 0.03
        results.append(entry)
    done = [Path(r["path"]) for r in results if r["status"] == "done"]
    if done:
        print(f"[edit] contact sheet: {tile_images(done, out_dir / 'contact_sheet.png')}")
    return results


def run_svg(items, settings, out_dir: Path, args) -> list[dict]:
    from app import service

    results, previews = [], []
    for item in items:
        print(f"[svg] {item['id']} ({item.get('mode', 'author')}) ...", flush=True)
        entry = record(
            item,
            lambda item=item: service.generate_svg(
                prompt=item["prompt"],
                mode=item.get("mode", "author"),
                svg_kind=item.get("svg_kind", "icon"),
                size=item.get("size"),
                colors=item.get("colors", 12),
                seed=item.get("seed"),
                enhance=args.enhance,
            ),
        )
        results.append(entry)
        if entry["status"] == "done" and entry.get("preview_path"):
            previews.append(Path(entry["preview_path"]))
    if previews:
        print(f"[svg] contact sheet: {tile_images(previews, out_dir / 'contact_sheet.png')}")
    return results


def run_video(items, settings, out_dir: Path, args) -> list[dict]:
    from app import service

    results, sheets = [], []
    for item in items:
        print(f"[video] {item['id']} ({item.get('preset', 'tiny-480p')}) ...", flush=True)
        entry = record(
            item,
            lambda item=item: service.generate_video(
                prompt=item["prompt"],
                preset=item.get("preset", "tiny-480p"),
                steps=args.steps,
                guidance_scale=args.guidance,
                seed=item.get("seed"),
                enhance=args.enhance,
            ),
        )
        results.append(entry)
        if entry["status"] == "done" and entry.get("preview_path"):
            sheets.append(Path(entry["preview_path"]))
    if sheets:
        print(f"[video] contact sheet: {tile_images(sheets, out_dir / 'contact_sheet.png')}")
    return results


RUNNERS = {"image": run_image, "edit": run_edit, "svg": run_svg, "video": run_video}


def write_scores(out_dir: Path, manifest: dict) -> None:
    lines = [
        "# Eval scores (fill in 1-5 per rubric line)",
        "",
        f"Suite: {manifest['suite']} · steps={manifest['settings'].get('steps')} "
        f"· enhance={manifest['settings'].get('enhance')} · guidance={manifest['settings'].get('guidance')}",
        "",
    ]
    for suite, entries in manifest["results"].items():
        lines.append(f"## {suite}")
        lines.append("")
        for e in entries:
            lines.append(f"### {e['id']} — {e['status']}")
            if e["status"] != "done":
                lines.append(f"error: {e.get('error')}")
            lines.append(f"- artifact: `{e.get('path')}`")
            for crit in RUBRIC.get(suite, []):
                lines.append(f"- {crit}: __/5")
            lines.append("")
    (out_dir / "scores.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="LocalGen quality eval harness")
    ap.add_argument("--suite", choices=[*RUNNERS, "all"], default="image")
    ap.add_argument("--steps", type=int, default=None, help="override steps (default: suite/service defaults)")
    ap.add_argument("--guidance", type=float, default=None, help="video guidance override")
    ap.add_argument("--enhance", action="store_true", help="run prompt enhancement before generation")
    ap.add_argument("--ids", help="comma-separated item ids to run")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--repro", action="store_true", help="image: regenerate first item, compare pixels")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    suite = load_suite()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else REPO_ROOT / "eval_results" / f"{args.suite}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    settings: dict = {"steps": args.steps, "enhance": args.enhance, "guidance": args.guidance}
    manifest: dict = {"suite": args.suite, "settings": settings, "started_at": stamp, "results": {}}
    suites = list(RUNNERS) if args.suite == "all" else [args.suite]
    for name in suites:
        items = select(suite.get(name, []), args)
        if not items:
            print(f"[{name}] no items selected")
            continue
        manifest["results"][name] = RUNNERS[name](items, settings, out_dir / name, args)
        print(f"[{name}] done: {sum(r['status'] == 'done' for r in manifest['results'][name])}/{len(items)} ok")

    (out_dir / "settings.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    write_scores(out_dir, manifest)
    print(f"[eval] manifest: {out_dir / 'settings.json'}")
    print(f"[eval] scores:   {out_dir / 'scores.md'}")


if __name__ == "__main__":
    main()
