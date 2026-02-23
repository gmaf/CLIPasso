#!/usr/bin/env python3
import argparse
import shutil
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CLI wrapper for CLIPasso")
    parser.add_argument("--input", required=True, help="Path to input image")
    parser.add_argument("--num_strokes", type=int, default=16)
    parser.add_argument("--num_iter", type=int, default=1001)
    parser.add_argument("--num_sketches", type=int, default=1)
    parser.add_argument("--mask_object", type=int, default=0)
    parser.add_argument("--fix_scale", type=int, default=0)
    parser.add_argument("--multiprocess", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def prepare_target(repo_dir: Path, input_path: Path) -> str:
    input_path = input_path.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    target_dir = repo_dir / "target_images"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_name = input_path.name
    destination = target_dir / target_name

    if input_path != destination.resolve():
        shutil.copy2(input_path, destination)
        print(f"Copied input image to {destination}")

    return target_name


def main() -> None:
    args = parse_args()
    repo_dir = Path(__file__).resolve().parent
    target_name = prepare_target(repo_dir, Path(args.input))

    cmd = [
        "python",
        "run_object_sketching.py",
        "--target_file",
        target_name,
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
    ]
    if args.cpu:
        cmd.append("-cpu")

    subprocess.run(cmd, cwd=repo_dir, check=True)

    output_dir = repo_dir / "output_sketches" / Path(target_name).stem
    best_candidates = sorted(output_dir.glob(f"*{args.num_strokes}strokes*best.svg"))
    if not best_candidates:
        best_candidates = sorted(output_dir.glob("*best.svg"))

    if best_candidates:
        print(f"Best SVG: {best_candidates[0]}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
