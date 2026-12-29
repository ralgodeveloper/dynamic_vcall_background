# dynamic_vcall_background

Real-time pipeline that replaces your Zoom webcam feed with a composited scene:
your real person matte (like Zoom's background removal) with a physics
simulation layered around it. **First feature: flipping coins** that rain from
the top, land on your shoulders, and slide off.

> **Architecture rule #1 — the core pipeline knows nothing about coins.**
> Features are pluggable overlays behind a narrow interface. See
> `docs/ARCHITECTURE.md`.

> **There is no config file.** Every parameter is a command-line flag with a
> sensible default. Run `python -m dvcb -h` for the full list.

---

## Quick start

### 0 · Prerequisites

- **Windows 11**, 64-bit (developed there; Linux/macOS works for the preview window)
- **Python 3.10+** (64-bit) — check with `python --version`

### 1 · Get the project

Clone the repo to your PC, e.g. `C:\dev\dynamic_vcall_background`.

### 2 · Create a venv and install

```powershell
cd C:\dev\dynamic_vcall_background
python -m venv .venv
.venv\Scripts\Activate.ps1            # PowerShell
# cmd.exe instead:   .venv\Scripts\activate.bat

python -m pip install --upgrade pip
python -m pip install -e .
```

That installs MediaPipe (the person matte, runs on the CPU); its model is
downloaded to `models/` on first use.

### 3 · Virtual-camera driver (Zoom output only)

- **UnityCapture** (recommended, ~1 MB, MIT):
  https://github.com/schellingb/UnityCapture — run the installer in `Install/`
- or **OBS Studio** (use its virtual camera driver only)

### 4 · Check the setup

```powershell
python -m dvcb doctor
```

---

## Run — all parameters on the command line

Every new terminal starts outside the venv, so point it at the project venv first —
**activate** it:

```powershell
cd C:\dev\dynamic_vcall_background
.venv\Scripts\Activate.ps1          # PowerShell
# cmd.exe instead:   .venv\Scripts\activate.bat
```

or, without activating, call the venv's interpreter directly (and it also has a
`dvcb` console script installed):

```powershell
.venv\Scripts\python -m dvcb
.venv\Scripts\dvcb
```

With the venv active:

```powershell
# local preview window (no Zoom, no driver) - this is the default
python -m dvcb

# into Zoom through the virtual camera
python -m dvcb --virtualcam

# blurred background
python -m dvcb --background blur

# only the coin feature
python -m dvcb --effects coin_rain

# RVM matte at 640x480 (see the RVM section below)
python -m dvcb --segmenter rvm --width 640 --height 480

# list registered effects
python -m dvcb --list-effects
```

Zoom settings (once): **Camera** = `Unity Video Capture` (or `OBS Virtual
Camera`, picked automatically), **Virtual Background** = **None**.

`Ctrl+C` stops the pipeline.

Run from the project root: the model cache is `models/` relative to the current
directory (so the downloaded models stay put).

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--width` / `--height` | 1280 / 720 | frame size |
| `--camera` | 0 | webcam index |
| `--segmenter` | mediapipe | person matte backend: `mediapipe` (CPU, Apache-2.0) or `rvm` (ONNX Runtime, GPL-3.0 model) |
| `--matte-refine` | 1.0 | edge-aware matte refinement strength, 0–1 (0 = off) |
| `--virtualcam` | off | feed the virtual camera (UnityCapture, else OBS) instead of the preview window |
| `--background` | keep | keep / blur / replace |
| `--background-image` | none | image path for `replace` |
| `--blur-sigma` | 10 | blur strength |
| `--effects` | all registered | comma list to enable |
| `--list-effects` | — | print registered effect names and exit |

Everything else is a fixed default in code: frame pacing is the camera's own
frame rate, capture backend is auto, matte smoothing is 0.5, model cache is
`models/` with auto-download on, and per-effect knobs live in each effect's
`DEFAULTS` dict.

---

### Optional: Robust Video Matting (`--segmenter rvm`)

RVM is a video matting network: it carries recurrent state between frames
(temporally stable, soft hair edges). It is **opt-in** and needs two things
that are not installed by default:

```powershell
python -m pip install onnxruntime          # CPU; or onnxruntime-gpu for CUDA
python -m dvcb --segmenter rvm             # fetches models/rvm_mobilenetv3_fp32.onnx (~15 MB)
```

GPU works too: with `onnxruntime-gpu` (pinned `>=1.26,<1.27` for CUDA 12.8 +
cuDNN 9 on Windows) the CUDA provider is picked automatically, then DirectML,
then CPU.

**Licence note.** RVM's code and weights are **GPL-3.0** (unlike MediaPipe /
MODNet, which are Apache-2.0). dvcb does not bundle the weights: they are
downloaded from the RVM GitHub release on first use, and only when you pass
`--segmenter rvm`. If you distribute a build with RVM enabled, the GPL
applies to that distribution — use the default `mediapipe` backend to stay
Apache-2.0.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `python` not found | try `py -3`, or reinstall Python with "Add to PATH" |
| `No module named dvcb` | run from the project root after `pip install -e .` |
| `missing dependency 'mediapipe'` | `python -m pip install -e .` |
| No virtual camera in Zoom | install UnityCapture/OBS; `python -m dvcb doctor` shows which driver was found |
| Background still removed by Zoom | set Zoom Virtual Background to **None** |

---

## Layout

    src/dvcb/core/        CORE PIPELINE  (feature-agnostic; must not import features)
    src/dvcb/features/    FEATURES       (pluggable; coin_rain is one)
    src/dvcb/app.py       composition root: CLI parsing + wiring + doctor
    docs/ARCHITECTURE.md design rationale, layer contract, perf budget

## Status

Working end to end on the CPU: capture -> MediaPipe person mask -> coin
physics -> composite -> preview / virtual camera. RVM is available as an
optional backend (`--segmenter rvm`, needs `onnxruntime`), see above.
