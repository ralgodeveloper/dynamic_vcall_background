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

From the NAS: `\\192.168.31.166\Shared\Projects\dynamic_vcall_background`.
Copy it to your PC, e.g. `C:\dev\dynamic_vcall_background`.

### 2 · Create a venv and install

```powershell
cd C:\dev\dynamic_vcall_background
python -m venv .venv
.venv\Scripts\Activate.ps1            # PowerShell
# cmd.exe instead:   .venv\Scripts\activate.bat

python -m pip install --upgrade pip
python -m pip install -e .
```

That installs the default segmentation backend (MediaPipe); its model is
downloaded to `models/` on first use.

### 3 · Optional GPU backend

```powershell
python -m pip install -e ".[rvm]"            # NVIDIA + CUDA toolkit
python -m pip install -e ".[rvm-directml]"   # Windows, any DX12 GPU, no CUDA
python -m pip install -e ".[rvm-cpu]"        # CPU only
```

Pick the matching `--device`: `cuda` (NVIDIA), `directml` (Windows + any DX12 GPU,
including Intel Arc / AMD integrated), or `cpu`.

RVM is recurrent, so the matte is temporally stable and holds hair/soft edges
better than the default MediaPipe model. `--downsample` (default 0.25) trades
speed for detail.

### 4 · Virtual-camera driver (Zoom output only)

- **UnityCapture** (recommended, ~1 MB, MIT):
  https://github.com/schellingb/UnityCapture — run the installer in `Install/`
- or **OBS Studio** (use its virtual camera driver only)

### 5 · Check the setup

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

# GPU backend (NVIDIA -> cuda, Windows DX12 -> directml, no GPU -> cpu)
python -m dvcb --preview --backend rvm --device directml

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
| `--fps` | 30 | target frame rate |
| `--camera` | 0 | webcam index |
| `--capture-backend` | auto | auto / dshow / msmf |
| `--backend` | mediapipe | segmentation backend: mediapipe / rvm |
| `--device` | cuda | RVM provider: cuda / directml / cpu |
| `--downsample` | 0.25 | RVM downsample ratio |
| `--smoothing` | 0.5 | matte EMA smoothing, 0–1 |
| `--models-dir` | models | model cache directory |
| `--no-auto-download` | off | never fetch a missing model |
| `--output` | preview | preview / virtualcam |
| `--preview` | — | alias for `--output preview` |
| `--driver` | unitycapture | unitycapture / obs |
| `--vcam-device` | Unity Video Capture | virtual camera device name |
| `--background` | keep | keep / blur / replace |
| `--background-image` | none | image path for `replace` |
| `--blur-sigma` | 21 | blur strength |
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
| `missing dependency 'onnxruntime'` | `pip install -e ".[rvm]"` or `".[rvm-directml]"` |
| `--backend rvm` fails on GPU | `python -m dvcb doctor` to see the provider; try `--device directml` |
| No virtual camera in Zoom | install UnityCapture/OBS; check `--vcam-device` matches |
| Background still removed by Zoom | set Zoom Virtual Background to **None** |

---

## Layout

    src/dvcb/core/        CORE PIPELINE  (feature-agnostic; must not import features)
    src/dvcb/features/    FEATURES       (pluggable; coin_rain is one)
    src/dvcb/app.py       composition root: CLI parsing + wiring + doctor
    docs/ARCHITECTURE.md design rationale, layer contract, perf budget

## Status

Working end to end with the MediaPipe backend: capture -> person mask ->
coin physics -> composite -> preview / virtual camera. The RVM (GPU) backend
is still a stub; `--backend rvm` will report that.
