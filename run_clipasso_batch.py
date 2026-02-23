#!/usr/bin/env python3
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Optional


DEFAULT_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch CLIPasso pipeline with resume/skip markers and early-stop support."
    )
    parser.add_argument("--targets_dir", default="target_images", help="Input image root (relative to CLIPasso repo).")
    parser.add_argument("--output_dir", default="output_sketches", help="Output root (relative to CLIPasso repo).")
    parser.add_argument(
        "--extensions",
        default="png,jpg,jpeg,bmp,webp",
        help="Comma-separated list of image extensions to include.",
    )
    parser.add_argument("--no_recursive", action="store_true", help="Do not scan subdirectories.")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N images (0 = all).")
    parser.add_argument("--fail_fast", action="store_true", help="Stop on first failed image.")
    parser.add_argument("--dry_run", action="store_true", help="Only print what would run.")

    parser.add_argument("--num_strokes", type=int, default=16)
    parser.add_argument("--num_iter", type=int, default=2001)
    parser.add_argument("--num_sketches", type=int, default=1)
    parser.add_argument("--mask_object", type=int, default=0)
    parser.add_argument("--fix_scale", type=int, default=0)
    parser.add_argument("--multiprocess", type=int, default=0)
    parser.add_argument("--gpunum", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")

    parser.add_argument(
        "--early_stop_min_improvement_pct",
        type=float,
        default=0.15,
        help="Minimum relative eval improvement percent required to reset early-stop patience.",
    )
    parser.add_argument(
        "--early_stop_patience_evals",
        type=int,
        default=6,
        help="Consecutive eval intervals below improvement threshold before early stop.",
    )
    parser.add_argument(
        "--early_stop_min_evals",
        type=int,
        default=8,
        help="Minimum eval intervals before early stop can trigger.",
    )

    parser.add_argument("--force", action="store_true", help="Regenerate even if done marker exists.")
    parser.add_argument(
        "--adopt_existing_success",
        action="store_true",
        help="If output already exists and marker is missing, create done marker and skip.",
    )
    parser.add_argument("--render_preview", action="store_true", help="Render PNG preview from final best SVG.")
    parser.add_argument("--preview_scale", type=int, default=2, help="Scale multiplier used for PNG preview rendering.")
    return parser.parse_args()


def parse_extensions(raw: str) -> set[str]:
    extensions = set()
    for item in raw.split(","):
        token = item.strip().lower()
        if not token:
            continue
        if not token.startswith("."):
            token = "." + token
        extensions.add(token)
    return extensions or set(DEFAULT_EXTENSIONS)


def discover_targets(targets_root: Path, recursive: bool, extensions: set[str]) -> list[Path]:
    if recursive:
        candidates: Iterable[Path] = targets_root.rglob("*")
    else:
        candidates = targets_root.glob("*")
    files = [p for p in candidates if p.is_file() and p.suffix.lower() in extensions]
    return sorted(files)


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def find_best_svg(output_base: Path, num_strokes: int, allow_fallback: bool = False) -> Optional[Path]:
    candidates = sorted(output_base.glob(f"*{num_strokes}strokes*best.svg"))
    if not candidates and allow_fallback:
        candidates = sorted(output_base.glob("*best.svg"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def render_svg_preview(svg_path: Path, png_path: Path, scale: int) -> None:
    import numpy as np
    import pydiffvg
    import torch
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pydiffvg.set_use_gpu(torch.cuda.is_available())
    pydiffvg.set_device(device)

    canvas_width, canvas_height, shapes, shape_groups = pydiffvg.svg_to_scene(str(svg_path))
    if scale > 1:
        canvas_width *= scale
        canvas_height *= scale
        for path in shapes:
            path.points *= scale
            path.stroke_width *= scale

    render = pydiffvg.RenderFunction.apply
    scene_args = pydiffvg.RenderFunction.serialize_scene(
        canvas_width, canvas_height, shapes, shape_groups
    )
    img = render(
        canvas_width,
        canvas_height,
        2,
        2,
        0,
        None,
        *scene_args,
    )
    img = img[:, :, :3] * img[:, :, 3:4] + (1 - img[:, :, 3:4])
    arr = np.clip(img.cpu().numpy(), 0.0, 1.0)
    arr = (arr * 255).astype("uint8")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(png_path)


def build_signature(args: argparse.Namespace) -> Dict:
    return {
        "num_strokes": args.num_strokes,
        "num_iter": args.num_iter,
        "num_sketches": args.num_sketches,
        "mask_object": args.mask_object,
        "fix_scale": args.fix_scale,
        "multiprocess": args.multiprocess,
        "cpu": bool(args.cpu),
        "gpunum": args.gpunum,
        "early_stop_min_improvement_pct": args.early_stop_min_improvement_pct,
        "early_stop_patience_evals": args.early_stop_patience_evals,
        "early_stop_min_evals": args.early_stop_min_evals,
    }


def process_image(
    repo_dir: Path,
    targets_root: Path,
    output_root: Path,
    target_path: Path,
    args: argparse.Namespace,
    run_signature: Dict,
) -> str:
    rel_path = target_path.relative_to(targets_root)
    rel_no_ext = rel_path.with_suffix("")
    output_base = output_root / rel_no_ext
    output_base.mkdir(parents=True, exist_ok=True)

    signature_slug = (
        f"s{args.num_strokes}_n{args.num_iter}_k{args.num_sketches}_"
        f"es{args.early_stop_patience_evals}_{args.early_stop_min_improvement_pct:g}"
    )
    done_marker = output_base / f".clipasso_done_{signature_slug}.json"
    failed_marker = output_base / f".clipasso_failed_{signature_slug}.json"
    running_marker = output_base / f".clipasso_running_{signature_slug}.json"

    best_svg = find_best_svg(output_base, args.num_strokes)
    if not args.force:
        done_payload = read_json(done_marker)
        if done_payload and best_svg and Path(done_payload.get("best_svg", "")).exists():
            print(f"  - skip: already done [{rel_path}]")
            return "skipped"
        if args.adopt_existing_success and best_svg is not None:
            payload = {
                "status": "adopted_success",
                "target": str(rel_path.as_posix()),
                "best_svg": str(best_svg),
                "run_signature": run_signature,
                "timestamp": time.time(),
            }
            write_json(done_marker, payload)
            print(f"  - skip: adopted existing result [{rel_path}]")
            return "skipped"

    run_payload = {
        "status": "running",
        "target": str(rel_path.as_posix()),
        "run_signature": run_signature,
        "pid": os.getpid(),
        "timestamp": time.time(),
    }
    write_json(running_marker, run_payload)
    if failed_marker.exists():
        failed_marker.unlink()

    cmd = [
        sys.executable,
        "run_object_sketching.py",
        "--target_file",
        rel_path.as_posix(),
        "--num_strokes",
        str(args.num_strokes),
        "--num_iter",
        str(args.num_iter),
        "--num_sketches",
        str(args.num_sketches),
        "--mask_object",
        str(args.mask_object),
        "--fix_scale",
        str(args.fix_scale),
        "--multiprocess",
        str(args.multiprocess),
        "--gpunum",
        str(args.gpunum),
        "--early_stop_rel_improvement_pct",
        str(args.early_stop_min_improvement_pct),
        "--early_stop_patience",
        str(args.early_stop_patience_evals),
        "--early_stop_min_evals",
        str(args.early_stop_min_evals),
    ]
    if args.cpu:
        cmd.append("-cpu")

    print(f"  - run: {' '.join(cmd)}")
    if args.dry_run:
        if running_marker.exists():
            running_marker.unlink()
        return "skipped"

    started = time.time()
    proc = subprocess.Popen(cmd, cwd=repo_dir)
    try:
        return_code = proc.wait()
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return_code = 130
    duration = time.time() - started

    best_svg = find_best_svg(output_base, args.num_strokes)
    if return_code != 0 or best_svg is None:
        failure_payload = {
            "status": "failed",
            "target": str(rel_path.as_posix()),
            "run_signature": run_signature,
            "return_code": return_code,
            "duration_sec": round(duration, 3),
            "timestamp": time.time(),
        }
        write_json(failed_marker, failure_payload)
        if running_marker.exists():
            running_marker.unlink()
        print(f"  - fail: return_code={return_code} [{rel_path}]")
        return "failed"

    preview_png = None
    if args.render_preview:
        preview_png = best_svg.with_suffix(".png")
        try:
            render_svg_preview(best_svg, preview_png, max(args.preview_scale, 1))
        except Exception as exc:  # noqa: BLE001
            print(f"  - warning: preview render failed for [{rel_path}] -> {exc}")
            preview_png = None

    done_payload = {
        "status": "success",
        "target": str(rel_path.as_posix()),
        "best_svg": str(best_svg),
        "preview_png": str(preview_png) if preview_png else None,
        "run_signature": run_signature,
        "duration_sec": round(duration, 3),
        "timestamp": time.time(),
    }
    write_json(done_marker, done_payload)
    if running_marker.exists():
        running_marker.unlink()
    if failed_marker.exists():
        failed_marker.unlink()
    print(f"  - ok: {best_svg}")
    return "success"


def main() -> int:
    args = parse_args()
    repo_dir = Path(__file__).resolve().parent
    targets_root = (repo_dir / args.targets_dir).resolve()
    output_root = (repo_dir / args.output_dir).resolve()

    if not targets_root.is_dir():
        print(f"Targets directory does not exist: {targets_root}", file=sys.stderr)
        return 2

    extensions = parse_extensions(args.extensions)
    target_files = discover_targets(targets_root, recursive=not args.no_recursive, extensions=extensions)
    if args.limit > 0:
        target_files = target_files[: args.limit]

    if not target_files:
        print(f"No images found in {targets_root} with extensions {sorted(extensions)}")
        return 0

    run_signature = build_signature(args)
    print(f"Discovered {len(target_files)} image(s) under {targets_root}")
    print(f"Run signature: {json.dumps(run_signature, sort_keys=True)}")

    success = 0
    skipped = 0
    failed = 0

    for idx, target_path in enumerate(target_files, start=1):
        print(f"[{idx}/{len(target_files)}] {target_path.relative_to(targets_root)}")
        status = process_image(repo_dir, targets_root, output_root, target_path, args, run_signature)
        if status == "success":
            success += 1
        elif status == "skipped":
            skipped += 1
        else:
            failed += 1
            if args.fail_fast:
                break

    print("Summary:")
    print(f"  success={success}")
    print(f"  skipped={skipped}")
    print(f"  failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
