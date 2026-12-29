"""Model asset fetching.

Models are downloaded and cached on first use (or by `python -m dvcb doctor`),
so the user never has to find and place a model file by hand.
"""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

# Verified upstream URLs (2026-12). Add entries here for new assets.
MODELS = {
    "mediapipe_selfie": {
        "url": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
        "filename": "selfie_segmenter.tflite",
        "sha256": "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b",
        "size_hint": 249_537,
    },
    "rvm_mobilenetv3": {
        "url": "https://github.com/PeterL1n/RobustVideoMatting/releases/download/"
               "v1.0.0/rvm_mobilenetv3_fp32.onnx",
        "filename": "rvm_mobilenetv3_fp32.onnx",
        "sha256": "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828",
        "size_hint": 14_975_696,
        "license": "GPL-3.0 (Robust Video Matting, PeterL1n) - opt-in only",
    },
}


def ensure_model(name: str, models_dir: str = "models",
                 auto_download: bool = True) -> Path:
    """Return a local path to the named model, downloading it if missing."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    spec = MODELS[name]
    dest = Path(models_dir) / spec["filename"]
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    if not auto_download:
        raise FileNotFoundError(
            f"model {name!r} is missing at {dest} and auto-download is off. "
            f"Enable models.auto_download in config, or run: python -m dvcb doctor"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    _download(spec["url"], dest)
    want = spec.get("sha256")
    if want:
        got = _sha256(dest)
        if got != want:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"checksum mismatch for {name!r}: {got} != {want}")
    return dest


def _download(url: str, dest: Path, timeout: int = 120) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[dvcb] downloading {dest.name} ...")
    with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 16)
    tmp.replace(dest)
    print(f"[dvcb] saved -> {dest} ({dest.stat().st_size} bytes)")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
