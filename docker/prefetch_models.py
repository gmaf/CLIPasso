import os
from pathlib import Path

import gdown

import CLIP_.clip as clip


def ensure_u2net(repo_root: Path) -> None:
    target = repo_root / "U2Net_" / "saved_models" / "u2net.pth"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print(f"U2Net already exists: {target}")
        return

    print(f"Downloading U2Net weights to {target}")
    gdown.download(id="1ao1ovG1Qtx4b7EoskHXmi2E9rp5CHLcZ", output=str(target), quiet=False)


def prefetch_clip(cache_root: Path) -> None:
    os.environ["XDG_CACHE_HOME"] = str(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    for model_name in ("RN101", "ViT-B/32"):
        print(f"Prefetching CLIP model {model_name}")
        clip.load(model_name, device="cpu", jit=False)


if __name__ == "__main__":
    repo_root = Path(os.getcwd())
    ensure_u2net(repo_root)
    prefetch_clip(repo_root / ".cache")
    print("Model prefetch complete")
