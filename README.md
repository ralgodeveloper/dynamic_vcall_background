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

- **Windows 11**, 64-bit (developed there; Linux/macOS works for `--preview`)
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
.venv\Scripts\python -m dvcb --preview
.venv\Scripts\dvcb --preview
```

With the venv active:

```powershell
# local preview window (no Zoom, no driver)
python -m dvcb --preview

# into Zoom through the virtual camera
python -m dvcb --output virtualcam

# blurred background
python -m dvcb --preview --background blur --blur-sigma 10

# only the coin feature, tuned
python -m dvcb --preview --effects coin_rain --opt coin_rain.spawn_rate=10 --opt coin_rain.coin_radius=26

# list registered effects
python -m dvcb --list-effects
```

Zoom settings (once): **Camera** = `Unity Video Capture` (or `OBS Virtual
Camera`), **Virtual Background** = **None**.

`Ctrl+C` stops the pipeline.

Run from the project root: `--models-dir` defaults to `models`, which is resolved
relative to the current directory (so the downloaded model cache stays put).

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--width` / `--height` | 1280 / 720 | frame size |
| `--fps` | 60 | target frame rate |
| `--camera` | 0 | webcam index |
| `--capture-backend` | auto | auto / dshow / msmf |
| `--smoothing` | 0.5 | matte EMA smoothing, 0–1 |
| `--matte-refine` | 1.0 | edge-aware matte refinement strength, 0–1 (0 = off) |
| `--segmenter` | mediapipe | person matte backend: `mediapipe` (CPU, Apache-2.0) or `rvm` (ONNX Runtime, GPL-3.0 model) |
| `--models-dir` | models | model cache directory |
| `--no-auto-download` | off | never fetch a missing model |
| `--output` | preview | preview / virtualcam |
| `--preview` | — | alias for `--output preview` |
| `--driver` | unitycapture | unitycapture / obs |
| `--vcam-device` | Unity Video Capture | virtual camera device name |
| `--background` | keep | blur / keep / replace |
| `--background-image` | none | image path for `replace` |
| `--blur-sigma` | 10 | blur strength |
| `--effects` | all registered | comma list to enable |
| `--disable-effect` | — | disable one effect (repeatable) |
| `--opt EFFECT.KEY=VALUE` | — | override an effect config value (repeatable) |
| `--list-effects` | — | print registered effect names and exit |

---

### Optional: Robust Video Matting (`--segmenter rvm`)

RVM is a video matting network: it carries recurrent state between frames
(temporally stable, soft hair edges). It is **opt-in** and needs two things
that are not installed by default:

```powershell
python -m pip install onnxruntime          # CPU; or onnxruntime-gpu for CUDA
python -m dvcb --segmenter rvm --preview   # fetches models/rvm_mobilenetv3_fp32.onnx (~15 MB)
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
| No virtual camera in Zoom | install UnityCapture/OBS; check `--vcam-device` matches |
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
