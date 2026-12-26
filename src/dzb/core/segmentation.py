"""Person-matte providers.

Backends are swappable; the rest of the pipeline only ever sees a PersonMask.
A missing dependency fails with an actionable message naming the pip command.
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod

import cv2
import numpy as np

from .mask import PersonMask
from .models import ensure_model


class BackendDependencyError(RuntimeError):
    """A configured backend's dependency is not installed."""


def _require(dep: str, hint: str):
    try:
        return importlib.import_module(dep)
    except ImportError as exc:
        raise BackendDependencyError(
            f"missing dependency '{dep}'.\n  fix: {hint}"
        ) from exc


class Segmenter(ABC):
    """Produces a PersonMask from a BGR frame."""

    @abstractmethod
    def infer(self, bgr: np.ndarray) -> PersonMask:
        """Return the person matte for this frame."""

    def close(self) -> None:
        """Release model resources."""


class MediaPipeSegmenter(Segmenter):
    """Default backend: MediaPipe Image Segmenter with the selfie model.

    Uses the Tasks API (mp.tasks.vision.ImageSegmenter). For the square
    selfie_segmenter.tflite the model emits a SINGLE person-confidence mask at
    confidence_masks[0] (1 = person, 0 = background).
    """

    def __init__(self, model_path: str | None = None,
                 models_dir: str = "models", auto_download: bool = True):
        self._mp = _require("mediapipe", "pip install -e .  (mediapipe is a core dependency)")
        if model_path is None:
            model_path = str(ensure_model("mediapipe_selfie", models_dir, auto_download))
        self.model_path = model_path

        mp = self._mp
        options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            output_category_mask=False,
            output_confidence_masks=True,
        )
        self._segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)

    def infer(self, bgr: np.ndarray) -> PersonMask:
        mp = self._mp
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb))
        result = self._segmenter.segment(mp_image)

        masks = result.confidence_masks
        if masks:
            m = masks[0]
            arr = m.numpy_view() if hasattr(m, "numpy_view") else np.asarray(m)
        else:  # fallback to category mask
            arr = result.category_mask.numpy_view() if hasattr(
                result.category_mask, "numpy_view") else np.asarray(result.category_mask)

        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.size and float(arr.max()) > 1.0:
            arr = arr / 255.0
        h, w = bgr.shape[:2]
        if arr.shape[0] != h or arr.shape[1] != w:
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
        return PersonMask(np.clip(arr, 0.0, 1.0))

    def close(self) -> None:
        try:
            self._segmenter.close()
        except Exception:
            pass


class RVMSegmenter(Segmenter):
    """GPU upgrade: Robust Video Matting (mobilenetv3 fp16, ONNX Runtime).

    Recurrent -> temporally stable alpha matte. Requires the optional extra:
        pip install -e ".[rvm]"          (NVIDIA/CUDA)
        pip install -e ".[rvm-directml]" (Windows DX12, no CUDA)

    TODO: implement with onnxruntime InferenceSession + IOBinding.
    """

    def __init__(self, model_path: str | None = None, downsample: float = 0.25,
                 device: str = "cuda", models_dir: str = "models",
                 auto_download: bool = True):
        self._ort = _require(
            "onnxruntime",
            'pip install -e ".[rvm]"  (CUDA)  or  pip install -e ".[rvm-directml]"  (Windows, no CUDA)',
        )
        if model_path is None:
            model_path = str(ensure_model("rvm_mobilenetv3_fp16", models_dir, auto_download))
        self.model_path = model_path
        raise NotImplementedError("RVMSegmenter is not implemented yet (use --backend mediapipe)")

    def infer(self, bgr: np.ndarray) -> PersonMask:
        raise NotImplementedError("RVMSegmenter.infer")


def build_segmenter(cfg: dict) -> Segmenter:
    """Factory used by the composition root."""
    s = cfg.get("segmentation", {})
    m = cfg.get("models", {})
    models_dir = m.get("dir", "models")
    auto_dl = m.get("auto_download", True)
    backend = s.get("backend", "mediapipe")
    if backend == "mediapipe":
        return MediaPipeSegmenter(
            (s.get("mediapipe") or {}).get("model_path"),
            models_dir=models_dir, auto_download=auto_dl,
        )
    if backend == "rvm":
        r = s.get("rvm", {})
        return RVMSegmenter(
            r.get("model_path"), r.get("downsample", 0.25),
            r.get("device", "cuda"), models_dir=models_dir, auto_download=auto_dl,
        )
    raise ValueError(f"unknown segmentation backend: {backend!r}")
