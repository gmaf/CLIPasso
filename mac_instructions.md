# CLIPasso — Apple Silicon Setup Guide

Running CLIPasso on an Apple M-series Mac requires several non-obvious steps.
The original repo targets CUDA GPUs and Python 3.7 / PyTorch 1.7.1 (circa 2022).
This guide documents everything needed to run it on an **Apple Silicon M4 Max**
(no CUDA, macOS 25.x, AppleClang 17, CMake 4.x).

---

## System Requirements

| Item | Version used |
|------|-------------|
| macOS | Darwin 25.3.0 |
| Chip | Apple M4 Max (ARM64) |
| Xcode CLT | AppleClang 17.0.0 |
| CMake | 4.2.1 (Homebrew) |
| conda | 25.11.1 |

---

## Step 1 — Create the conda environment

```bash
conda create -n clipasso python=3.10 -y
```

All subsequent commands use the environment's Python directly via full path to avoid
activation issues in non-interactive shells:

```
PYTHON=/Users/msaf/miniconda3/envs/clipasso/bin/python
PIP=/Users/msaf/miniconda3/envs/clipasso/bin/pip
```

---

## Step 2 — Install PyTorch

```bash
$PIP install torch torchvision torchaudio
```

This installs `torch 2.10.0` with **MPS support enabled** for Apple Silicon.
Verify:

```bash
$PYTHON -c "import torch; print(torch.__version__); print('MPS:', torch.backends.mps.is_available())"
# torch: 2.10.0
# MPS: True
```

> **Why not CUDA?** Apple Silicon uses Metal (MPS) for GPU acceleration, not CUDA.
> The CLIPasso rendering pipeline uses pydiffvg which does not support MPS, so it runs
> on CPU. CLIP and loss computations run on CPU too — this is fast enough on M4 Max.

---

## Step 3 — Build pydiffvg (the hard part)

### What is pydiffvg?

pydiffvg is a **differentiable vector graphics rasterizer** — a C++ extension that
converts Bézier curves into pixel images AND lets gradients flow backward through
the rendering. CLIPasso uses it to optimise stroke positions via gradient descent.

Without it, the entire pipeline breaks at the first render call.

### Why the official repo fails on M4

The official repo is [BachiLi/diffvg](https://github.com/BachiLi/diffvg).
Building it on Apple Silicon in 2025 fails with **two independent issues**:

#### Issue 1 — pybind11 CMake minimum version

```
CMake Error at pybind11/CMakeLists.txt:8 (cmake_minimum_required):
  Compatibility with CMake < 3.5 has been removed from CMake.
```

The pybind11 submodule bundled in the official repo declares
`cmake_minimum_required(VERSION 3.4)`. CMake 4.x removed support for anything
below 3.5, so the configuration step aborts immediately.

#### Issue 2 — Thrust `_VSTD` macro removed in AppleClang 17

```
thrust/thrust/type_traits/is_contiguous_iterator.h:105:3:
  error: use of undeclared identifier '_VSTD'
```

`_VSTD` was an internal macro in Apple's libc++ implementation that `thrust`
(the parallel algorithms library bundled with diffvg) relied on. It was removed
in the libc++ version shipping with Xcode 17 / AppleClang 17.

### The solution: use the `simonbohnen/diffvg` fork + two patches

The fork [simonbohnen/diffvg](https://github.com/simonbohnen/diffvg) has an
**updated pybind11 submodule** (March 2025) that declares `cmake_minimum_required(VERSION 3.5)`,
fixing Issue 1.

Issue 2 (thrust `_VSTD`) still exists in the fork — fixed by injecting a compile
flag: `-D_VSTD=std`, which redefines the missing macro as `std` (its original meaning).

### Build commands

```bash
# Clone the fork and initialise submodules
cd /tmp
git clone https://github.com/simonbohnen/diffvg
cd diffvg
git submodule update --init --recursive
```

Apply the two patches to `setup.py`:

**Patch 1** — fix thrust `_VSTD` (add `-D_VSTD=std` compile flag):

In `setup.py`, find the line that sets `CXXFLAGS` and add the flag:

```python
# Before:
env['CXXFLAGS'] = '{} -DVERSION_INFO=\\"{}\\"'.format(env.get('CXXFLAGS', ''),
                                                      self.distribution.get_version())
# After:
env['CXXFLAGS'] = '{} -DVERSION_INFO=\\"{}\\" -D_VSTD=std'.format(env.get('CXXFLAGS', ''),
                                                                   self.distribution.get_version())
```

**Patch 2** — force CMake to use the conda Python (not Homebrew's Python 3.14):

In `setup.py`, find the `cmake_args` list and add the executable path:

```python
# Before:
cmake_args = ['-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=' + extdir,
              '-DPYTHON_LIBRARY=' + get_config_var('LIBDIR'),
              '-DPYTHON_INCLUDE_PATH=' + include_path]
# After:
cmake_args = ['-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=' + extdir,
              '-DPYTHON_LIBRARY=' + get_config_var('LIBDIR'),
              '-DPYTHON_INCLUDE_PATH=' + include_path,
              '-DPYTHON_EXECUTABLE=' + sys.executable]
```

Build and install (CPU-only, no CUDA):

```bash
DIFFVG_CUDA=0 $PYTHON setup.py install
```

Verify:

```bash
$PYTHON -c "import pydiffvg; print('pydiffvg OK')"
# pydiffvg OK
```

---

## Step 4 — Install CLIP

The repo ships a vendored copy of CLIP in `CLIP_/` but its `setup.py` uses
`pkg_resources` in a way that breaks with modern setuptools in an isolated build.
Install directly from OpenAI's GitHub instead:

```bash
$PIP install git+https://github.com/openai/CLIP.git
```

This installs `clip 1.0`. The local `import CLIP_.clip as clip` in CLIPasso scripts
still works because Python treats `CLIP_/` as a namespace package when scripts are
run from the `CLIPasso/` directory.

---

## Step 5 — Install remaining packages

```bash
$PIP install \
  "numpy<2" \
  ftfy \
  gdown \
  imageio \
  imageio-ffmpeg \
  matplotlib \
  "moviepy<2" \
  opencv-python \
  pandas \
  Pillow \
  scikit-image \
  scikit-learn \
  scipy \
  seaborn \
  svgpathtools \
  svgwrite \
  tqdm \
  wandb \
  regex \
  pyaml \
  cssutils \
  ipykernel \
  ipywidgets \
  jupyterlab
```

**Packages skipped from the original `requirements.txt`:**

| Package | Reason |
|---------|--------|
| `subprocess32` | Python 2 backport — `subprocess` is built-in on Python 3 |
| `nvidia-ml-py3` | NVIDIA-only library, not available on Apple Silicon |
| `torch==1.7.1` | Replaced by torch 2.10.0 |
| `torchvision==0.8.2` | Replaced by torchvision 0.25.0 |
| `numba` | Only used by U2Net; skip unless you hit import errors |
| `visdom` | Optional real-time visualisation server |

### Final installed versions

| Package | Version |
|---------|---------|
| torch | 2.10.0 |
| torchvision | 0.25.0 |
| clip | 1.0 |
| diffvg | 0.0.1 |
| numpy | 1.26.4 |
| scipy | 1.15.3 |
| scikit-image | 0.25.2 |
| scikit-learn | 1.7.2 |
| opencv-python | 4.11.0.86 |
| matplotlib | 3.10.8 |
| Pillow | (via torch deps) |
| moviepy | 1.0.3 |
| wandb | 0.25.0 |
| jupyterlab | 4.5.4 |

---

## Step 6 — Register the Jupyter kernel

```bash
$PYTHON -m ipykernel install --user --name clipasso --display-name "CLIPasso (Python 3.10)"
```

---

## Step 7 — Code patches

Three source files in the repo use APIs that were removed in modern Python/PyTorch/scipy.

### Patch A — `models/painter_params.py` line 10

`scipy.ndimage.filters` was a separate submodule that was **removed in scipy 1.8**.
The public API moved to `scipy.ndimage` directly.

```python
# Before:
from scipy.ndimage.filters import gaussian_filter

# After:
from scipy.ndimage import gaussian_filter
```

### Patch B — `config.py` lines 16–17

`torch.cuda.manual_seed()` does not crash on a no-CUDA build in modern PyTorch,
but guarding it is safer and makes the intent clear.

```python
# Before:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# After:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
```

### Patch C — `CLIP_/clip/auxilary.py` line 16

`torch.nn.functional._pad` was a **private API** that was removed in PyTorch 2.x.
The public equivalent is `torch.nn.functional.pad`.

```python
# Before:
pad = F._pad

# After:
pad = F.pad
```

---

## Step 8 — Notebook adjustments for M4

Open `CLIPasso-local-demo.ipynb` and note the following cell changes:

### Cell 3 — GPU setup (was CUDA-only)

```python
import torch

# Apple Silicon M4 Max: no CUDA, code falls back to CPU automatically
gpunum = 0
device = "cpu"  # pydiffvg does not support MPS; CPU mode is used

print("=" * 50)
print(f"Processing [{target_image}] ...")
img_ = Image_colab(target_)
display(img_)
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"MPS available:  {torch.backends.mps.is_available()}")
print(f"Running on:     CPU (pydiffvg CPU-only mode)")
print("=" * 50)
```

### Cell 4 — Sketch command (was multiprocess + 1001 iters)

```python
mask_object = 0
fix_scale = 0
num_strokes = input("number of strokes (e.g. 8, 16, 32):")

# M4 Max local settings:
#   --num_sketches 1   → single trial (faster, no multiprocess overhead)
#   --multiprocess 0   → avoid macOS fork issues with PyTorch
#   --num_iter 500     → good quality, ~5-15 min on CPU
%run run_object_sketching.py --target_file $target_image --num_sketches 1 \
            --mask_object $mask_object --fix_scale $fix_scale --num_strokes $num_strokes \
            --multiprocess 0 --num_iter 500 \
            -display --gpunum $gpunum
```

**Why `--multiprocess 0`?** The original notebook uses `mp.Pool(10)` via Python's
`multiprocessing`. On macOS, PyTorch triggers a fork-safety warning that can cause
hangs or crashes. Sequential mode (`--multiprocess 0`) avoids this entirely.

**Why `--num_sketches 1`?** The default runs 3 trials and picks the best one.
On CPU with a single trial, a 500-iteration sketch completes in ~5–15 minutes on M4 Max.
Increase to 2–3 once you've confirmed everything works.

---

## How to run

```bash
conda activate clipasso
cd /Users/msaf/PROJECTS/sketchwars/ML/Clipasso/CLIPasso

# Option A — notebook
jupyter lab CLIPasso-local-demo.ipynb
# Select kernel: "CLIPasso (Python 3.10)"

# Option B — CLI smoke test (50 iterations, ~1 min)
python painterly_rendering.py target_images/camel.png \
  --num_paths 8 \
  --output_dir output_sketches/test/ \
  --num_iter 50 \
  --seed 0 \
  --use_gpu 0
```

On first run, `run_object_sketching.py` automatically downloads the U2Net segmentation
weights (~170 MB) to `U2Net_/saved_models/u2net.pth` via `gdown`.

---

## Why CPU and not MPS?

pydiffvg is a C++ extension compiled with either CUDA or CPU backends. The CPU backend
is a pure-C++ implementation using the Thrust parallel algorithms library. pydiffvg has
no Metal/MPS backend.

The gradient optimization loop requires that all tensors involved in the backward pass
share the same device. Since pydiffvg's output is CPU-based, everything stays on CPU.

The M4 Max CPU is fast enough for this workload: a 500-iteration sketch with 16 strokes
takes roughly 5–15 minutes.

---

## Summary of all changes

| File | Change | Reason |
|------|--------|--------|
| `models/painter_params.py:10` | `scipy.ndimage.filters` → `scipy.ndimage` | Removed in scipy 1.8 |
| `config.py:16-17` | Guard `cuda.manual_seed` calls | Clarity on non-CUDA builds |
| `CLIP_/clip/auxilary.py:16` | `F._pad` → `F.pad` | Private API removed in torch 2.x |
| `CLIPasso-local-demo.ipynb` Cell 3 | Replace CUDA check with M4-aware output | No CUDA on Apple Silicon |
| `CLIPasso-local-demo.ipynb` Cell 4 | `--num_sketches 1 --multiprocess 0 --num_iter 500` | macOS fork safety + sensible defaults |
| `run_object_sketching.py:80` | Guard `mp.Manager()` inside `if multiprocess:` | Manager spawn crashes in Jupyter on macOS even with `--multiprocess 0` |
| `simonbohnen/diffvg` `setup.py` | `-D_VSTD=std` compile flag | `_VSTD` removed in AppleClang 17 libc++ |
| `simonbohnen/diffvg` `setup.py` | `-DPYTHON_EXECUTABLE=sys.executable` | Prevent CMake picking Homebrew Python 3.14 |
