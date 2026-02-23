# CLIPasso — Apple Silicon Setup Guide

Running CLIPasso on an Apple M-series Mac requires several non-obvious steps.
The original repo targets CUDA GPUs and Python 3.7 / PyTorch 1.7.1 (circa 2022).
This guide documents everything needed to run it on an **Apple Silicon M4 Max**
(no CUDA, macOS 25.x, AppleClang 17, CMake 4.x) with **MPS acceleration**.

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

## How the pipeline works on M4

```
pydiffvg (C++ render, CPU only)
        │  Bézier → pixels (CPU tensor)
        ▼
  .to(args.device)   ← moves image to MPS
        │
   CLIP + Loss (MPS)
        │
  .backward()        ← gradients on MPS
        │
  optimizer.step_()  ← point updates on MPS (points params)
```

- **pydiffvg** has no Metal/MPS backend — it always runs on CPU
- **CLIP feature extraction and all loss computations** run on MPS (Apple GPU)
- Gradient flow works correctly because tensors are moved between devices with `.to()`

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

Seven source files require patches for modern Python/PyTorch/scipy/macOS compatibility.

### Patch A — `models/painter_params.py` line 10

`scipy.ndimage.filters` was a separate submodule **removed in scipy 1.8**.

```python
# Before:
from scipy.ndimage.filters import gaussian_filter

# After:
from scipy.ndimage import gaussian_filter
```

### Patch B — `config.py` — CUDA seed guard + MPS device detection

Guard CUDA seed calls and add MPS device detection:

```python
# set_seed() — guard CUDA calls:
def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

# Device selection — after parsing args:
if args.use_gpu:
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        args.device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        args.device = torch.device("mps")
    else:
        args.device = torch.device("cpu")
else:
    args.device = torch.device("cpu")

# pydiffvg must always use CPU (no MPS backend):
pydiffvg.set_use_gpu(torch.cuda.is_available() and args.use_gpu)
pydiffvg.set_device(args.device if args.device.type != "mps" else torch.device("cpu"))
```

### Patch C — `CLIP_/clip/auxilary.py` line ~16

`torch.nn.functional._pad` was a **private API removed in PyTorch 2.x**.

```python
# Before:
pad = F._pad

# After:
pad = F.pad
```

### Patch D — `models/loss.py` — pin CLIP models to float32

On MPS, CLIP loads with mixed float16/float32. BatchNorm requires consistent dtype.
Add `.float()` after loading each CLIP model:

```python
# CLIPLoss.__init__:
self.model, clip_preprocess = clip.load('ViT-B/32', args.device, jit=False)
self.model = self.model.float()  # pin to float32 — MPS BatchNorm requires consistent dtype
self.model.eval()

# CLIPConvLoss.__init__:
self.model, clip_preprocess = clip.load(self.clip_model_name, args.device, jit=False)
self.model = self.model.float()  # pin to float32 — MPS BatchNorm requires consistent dtype
```

### Patch E — `models/painter_params.py` — CLIP float32 + CPU stroke points + MPS device fix

Three sub-patches in `painter_params.py`:

**E1** — Pin attention CLIP models to float32 (same BatchNorm issue):
```python
# define_attention_input() and clip_attn():
model, preprocess = clip.load(self.saliency_clip_model, device=self.device, jit=False)
model.float().eval().to(self.device)
```

**E2** — Stroke points must be plain CPU tensors (pydiffvg requirement):
```python
# get_path() — line ~131:
points = torch.tensor(points)  # always CPU — pydiffvg requires CPU tensors
# (do NOT add .to(self.device) here)
```

**E3** — Alpha compositing must use `img.device` not `self.device` (img comes from pydiffvg on CPU):
```python
# init_image():
img = img[:, :, 3:4] * img[:, :, :3] + torch.ones(img.shape[0], img.shape[1], 3, device=img.device) * (1 - img[:, :, 3:4])

# get_image():
img = opacity * img[:, :, :3] + torch.ones(img.shape[0], img.shape[1], 3, device=img.device) * (1 - opacity)
```

### Patch F — `sketch_utils.py` — U2Net device fix

U2Net must be loaded to the same device as the input tensor (MPS or CPU):

```python
# Before:
net = U2NET(3, 1)
if torch.cuda.is_available() and args.use_gpu:
    net.load_state_dict(torch.load(model_dir))
    net.to(args.device)
else:
    net.load_state_dict(torch.load(model_dir, map_location='cpu'))
net.eval()

# After:
net = U2NET(3, 1)
net.load_state_dict(torch.load(model_dir, map_location=args.device))
net.to(args.device)
net.eval()
```

### Patch G — `run_object_sketching.py` — macOS multiprocess fixes

Three sub-patches:

**G1** — Guard `mp.Manager()` inside `if multiprocess:` (crashes in Jupyter on macOS even when multiprocess=0):
```python
# Before:
manager = mp.Manager()
losses_all = manager.dict()

# After:
if multiprocess:
    manager = mp.Manager()
    losses_all = manager.dict()
else:
    losses_all = {}
```

**G2** — Treat MPS as a valid GPU (so `use_gpu=True` is passed to subprocess):
```python
if not torch.cuda.is_available() and not torch.backends.mps.is_available():
    use_gpu = False
    print("No GPU found (CUDA or MPS), running with CPU instead.")
elif not torch.cuda.is_available() and torch.backends.mps.is_available():
    print("Using Apple MPS backend (CLIP/loss on MPS, pydiffvg render on CPU).")
```

**G3** — Guard display pool call inside `if multiprocess:`:
```python
# Before:
if args.display:
    time.sleep(10)
    P.apply_async(...)

# After:
if args.display and multiprocess:
    time.sleep(10)
    P.apply_async(...)
```

---

## Step 8 — Notebook adjustments for M4

Open `CLIPasso-local-demo.ipynb` and note the following cell changes:

### Cell 3 — GPU setup (MPS-aware)

```python
import torch

gpunum = 0
if torch.backends.mps.is_available():
    device = "mps"
    print("GPU: Apple MPS (CLIP/loss on MPS, pydiffvg render on CPU)")
else:
    device = "cpu"
    print("GPU: not available, running on CPU")

print("=" * 50)
print(f"Processing [{target_image}] ...")
img_ = Image_colab(target_)
display(img_)
print("=" * 50)
```

### Cell 4 — Sketch command (f-string to fix `%run` variable substitution)

```python
mask_object = 0
fix_scale = 0
num_strokes = input("number of strokes (e.g. 8, 16, 32):")

# Build command as a single string — %run $var substitution breaks across multiline continuations
_cmd = f"run_object_sketching.py --target_file {target_image} --num_sketches 1 --mask_object {mask_object} --fix_scale {fix_scale} --num_strokes {num_strokes} --multiprocess 0 --num_iter 500 --gpunum {gpunum}"
%run $_cmd
```

**Why f-string?** Jupyter's `%run` magic expands `$varname` tokens in the command string.
With multiline `\` continuations, the substitution breaks silently and passes the literal
`$mask_object` string to argparse, which rejects it. Building the command as a Python
f-string first (which Python evaluates before `%run` sees it) avoids this entirely.

**Why `--multiprocess 0`?** On macOS, PyTorch triggers a fork-safety warning that can cause
hangs or crashes. Sequential mode (`--multiprocess 0`) avoids this entirely.

**Why `--num_sketches 1`?** Single trial — no multiprocess overhead.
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
  --use_gpu 1
```

On first run, `run_object_sketching.py` automatically downloads the U2Net segmentation
weights (~170 MB) to `U2Net_/saved_models/u2net.pth` via `gdown`.

---

## Expected performance (M4 Max, 500 iterations, 16 strokes)

| Mode | Time estimate |
|------|--------------|
| CPU only | ~10–15 min |
| MPS (CLIP on GPU, pydiffvg on CPU) | ~3–8 min |

The MPS speedup comes from CLIP's ViT-B/32 transformer running on the M4's GPU cores
instead of CPU cores.

---

## Summary of all changes

| File | Change | Reason |
|------|--------|--------|
| `painterly_rendering.py` | `os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")` early in file | Anti-aliased bilinear backward not implemented on MPS |
| `models/painter_params.py:10` | `scipy.ndimage.filters` → `scipy.ndimage` | Removed in scipy 1.8 |
| `config.py` | Guard `cuda.manual_seed`; add MPS device detection; pin pydiffvg to CPU | Non-CUDA builds + MPS support |
| `CLIP_/clip/auxilary.py` | `F._pad` → `F.pad` | Private API removed in torch 2.x |
| `models/loss.py` | `.float()` after CLIP model loads (CLIPLoss, CLIPConvLoss) | MPS BatchNorm requires float32 |
| `models/painter_params.py` | `.float()` for attention CLIP; CPU stroke points; `img.device` in compositing | MPS split-device pipeline |
| `sketch_utils.py` | Load U2Net with `map_location=args.device`; `img.device` in compositing | Model/input device mismatch on MPS |
| `run_object_sketching.py` | Guard `mp.Manager()`; treat MPS as GPU; guard display pool | macOS multiprocess safety |
| `CLIPasso-local-demo.ipynb` Cell 3 | MPS-aware device setup | No CUDA on Apple Silicon |
| `CLIPasso-local-demo.ipynb` Cell 4 | f-string command; `--num_sketches 1 --multiprocess 0` | Fix `%run` var substitution; macOS fork safety |
| `simonbohnen/diffvg` `setup.py` | `-D_VSTD=std` compile flag | `_VSTD` removed in AppleClang 17 libc++ |
| `simonbohnen/diffvg` `setup.py` | `-DPYTHON_EXECUTABLE=sys.executable` | Prevent CMake picking Homebrew Python 3.14 |
