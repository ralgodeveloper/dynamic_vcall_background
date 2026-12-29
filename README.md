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
| `--mask-hysteresis` | 0.06 | silhouette hysteresis half-band, 0 = plain threshold |
| `--no-mask-clean` | off | keep specks and small holes in the matte |
| `--no-motion-smoothing` | off | plain EMA instead of motion-adaptive smoothing |
| `--matte-max-dim` | 640 | long-side cap for matte refinement (0 = frame size) |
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
physics -> composite -> preview / virtual camera. GPU inference was removed:
on an Intel Arc iGPU the DirectML RVM path measured slower than MediaPipe's
CPU XNNPACK matte (34 ms vs 26 ms at 640x480, 53 ms vs 15 ms at 720p).
