"""Preflight checks: backends importable, GPU present, virtual-camera driver
installed, model files cached.  Run with:  python -m dvcb doctor
"""
from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from . import models


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _onnx_providers() -> list[str]:
    if not _has_module("onnxruntime"):
        return []
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return []


def _gpu_names() -> list[str]:
    """Best-effort GPU detection with no extra packages."""
    names: list[str] = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=6,
            )
            names += [l.strip() for l in out.stdout.splitlines() if l.strip()]
        except Exception:
            pass
    if not names and platform.system() == "Windows":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-CimInstance Win32_VideoController | "
                 "Select-Object -ExpandProperty Name"],
                capture_output=True, text=True, timeout=10,
            )
            names += [l.strip() for l in out.stdout.splitlines() if l.strip()]
        except Exception:
            pass
    return names


def _probe_virtualcam() -> dict[str, tuple[bool, str]]:
    """Try opening each pyvirtualcam backend to see if a driver is installed.

    This is exactly what pyvirtualcam itself does first (it looks for the
    OBS registry CLSID / the UnityCapture DirectShow filter), so a failure
    here means the driver is genuinely absent.
    """
    results: dict[str, tuple[bool, str]] = {}
    if not _has_module("pyvirtualcam"):
        return results
    try:
        import pyvirtualcam
    except Exception as exc:               # pragma: no cover
        return {"import": (False, str(exc))}

    if platform.system() == "Windows":
        backends = ("unitycapture", "obs")
    elif platform.system() == "Darwin":
        backends = ("obs",)
    else:
        backends = ("v4l2loopback",)

    for b in backends:
        try:
            cam = pyvirtualcam.Camera(width=640, height=480, fps=30, backend=b)
            dev = cam.device
            cam.close()
            results[b] = (True, dev)
        except Exception as exc:
            lines = [l for l in str(exc).strip().splitlines() if l.strip()]
            results[b] = (False, lines[-1] if lines else type(exc).__name__)
    return results


def report(cfg: dict | None = None) -> int:
    cfg = cfg or {}
    print("== dvcb doctor ==")
    print(f"python {sys.version.split()[0]}  ({platform.system()})")

    print("\n-- segmentation backends --")
    mp = _has_module("mediapipe")
    print(f"  mediapipe           {'OK' if mp else 'MISSING  (default backend; run: pip install -e .)'}")
    ort = _has_module("onnxruntime")
    providers = _onnx_providers()
    print(f"  onnxruntime (RVM)   {'OK' if ort else 'MISSING  (pip install -e .[rvm] or .[rvm-directml])'}")
    if ort:
        print(f"    providers: {providers}")

    print("\n-- GPU --")
    names = _gpu_names()
    print("  detected: " + (", ".join(names) if names else "none (or could not be queried)"))
    gpu_provider = any(p in providers for p in
                       ("CUDAExecutionProvider", "DmlExecutionProvider"))
    nvidia = any("nvidia" in n.lower() for n in names) or "CUDAExecutionProvider" in providers
    has_gpu = bool(names) or gpu_provider
    if not has_gpu:
        print("  -> no GPU found; the default mediapipe backend is fine.")
    elif ort and gpu_provider:
        print("  -> GPU backend ready. Set segmentation.backend: rvm in config.")
    elif nvidia:
        print('  -> GPU found. Install RVM:  pip install -e ".[rvm]"  (CUDA toolkit)')
        print('     or without CUDA:        pip install -e ".[rvm-directml]"')
    else:
        print('  -> non-NVIDIA GPU. Install:  pip install -e ".[rvm-directml]" (Windows DX12)')

    print("\n-- virtual camera driver --")
    if not _has_module("pyvirtualcam"):
        print("  pyvirtualcam        MISSING  (pip install -e .)")
    else:
        res = _probe_virtualcam()
        for b, (ok, info) in res.items():
            if ok:
                print(f"  {b:12s} OK        device: {info!r}")
            else:
                print(f"  {b:12s} MISSING   {info}")
        if res and not any(ok for ok, _ in res.values()):
            print("  -> no virtual-camera driver installed. Install UnityCapture")
            print("     (recommended, ~1 MB, MIT): https://github.com/schellingb/UnityCapture")

    print("\n-- model files --")
    mdir = (cfg.get("models") or {}).get("dir", "models")
    for name, spec in models.MODELS.items():
        p = Path(mdir) / spec["filename"]
        state = "present" if p.exists() else "missing (auto-download on first use)"
        print(f"  {name:22s} {state}")

    print("\n-- next step --")
    if not mp and not ort:
        print("  pip install -e .")
    elif has_gpu and not (ort and gpu_provider):
        print('  pip install -e ".[rvm]"  (or ".[rvm-directml]")')
    else:
        print("  python -m dvcb --config config/default.yaml --preview")
    return 0
