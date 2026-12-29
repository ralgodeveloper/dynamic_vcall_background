"""Preflight checks: MediaPipe importable, virtual-camera driver installed,
model files cached.  Run with:  python -m dvcb doctor
"""
from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path

from . import models


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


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

    print("\n-- person matte --")
    mp = _has_module("mediapipe")
    print(f"  mediapipe           {'OK' if mp else 'MISSING  (run: pip install -e .)'}")
    ort = _has_module("onnxruntime")
    print(f"  onnxruntime         {'OK' if ort else 'not installed (only needed for --segmenter rvm)'}")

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
        lic = f"  [{spec['license']}]" if spec.get("license") else ""
        print(f"  {name:22s} {state}{lic}")

    print("\n-- next step --")
    if not mp:
        print("  pip install -e .")
    else:
        print("  python -m dvcb --preview")
    return 0
