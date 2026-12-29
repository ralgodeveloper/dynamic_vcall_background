"""Person matte providers.

Default: MediaPipe selfie segmentation (CPU). Optional: Robust Video Matting
(RVM) on ONNX Runtime (CUDA / DirectML / CPU) for a better, temporally stable
matte - see RvmSegmenter. The rest of the pipeline only ever sees a PersonMask.
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import Sequence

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
    """MediaPipe Image Segmenter with the selfie model (CPU / XNNPACK).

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


class RvmSegmenter(Segmenter):
    """Robust Video Matting (ONNX Runtime) - recurrent video matting.

    Unlike the MediaPipe selfie model, RVM is a video matting network: it
    carries recurrent state from frame to frame, which is where its temporal
    stability and soft (hair-level) edges come from. Frames must therefore be
    fed in order; call reset() after a scene cut.

    Optional backend. Needs `onnxruntime` (or `onnxruntime-gpu` for CUDA) and
    the rvm_mobilenetv3 model, which is fetched from the upstream GitHub
    release on first use. RVM's code and weights are GPL-3.0: this backend is
    opt-in and the weights are not bundled with dvcb - see the README.

    `downsample_ratio` is RVM's internal working resolution multiplier
    (0 = auto: short side about 288 px of the network input). `max_dim` caps
    the input resolution handed to the network (default 640: at 1280x720
    feeding the raw frame more than doubles the time for no extra matte
    detail, since the network works at a fraction of the input anyway; 0 =
    the frame's own size).
    """

    def __init__(self, model_path: str | None = None,
                 models_dir: str = "models", auto_download: bool = True,
                 downsample_ratio: float = 0.0, max_dim: int = 640,
                 providers: Sequence[str] | None = None):
        self._ort = _require("onnxruntime",
                             "pip install onnxruntime  (or onnxruntime-gpu for CUDA)")
        if model_path is None:
            model_path = str(ensure_model("rvm_mobilenetv3", models_dir, auto_download))
        self.model_path = model_path
        avail = list(self._ort.get_available_providers())
        order = list(providers) if providers else [
            "CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        self.providers = [p for p in order if p in avail] or ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in self.providers:
            # onnxruntime-gpu lists the CUDA provider even when its CUDA/cuDNN
            # DLLs cannot be loaded; preload_dlls() (ORT >= 1.21) pulls them
            # from the nvidia-* pip wheels, otherwise the session silently
            # falls back to the CPU.
            preload = getattr(self._ort, "preload_dlls", None)
            if preload is not None:
                try:
                    preload()
                except Exception:
                    pass
        self._session = self._ort.InferenceSession(model_path, providers=self.providers)
        # the session tells the truth: a broken CUDA provider falls back to CPU
        if hasattr(self._session, "get_providers"):
            self.providers = list(self._session.get_providers())
            if self.providers and self.providers[0] != "CUDAExecutionProvider" \
                    and "CUDAExecutionProvider" in avail:
                print("[dvcb] warning: CUDAExecutionProvider did not initialise "
                      "(CUDA/cuDNN DLLs missing?) - RVM is running on "
                      f"{self.providers[0]}", flush=True)
        self.downsample_ratio = float(downsample_ratio or 0.0)
        self.max_dim = int(max_dim or 0)   # 0 = feed the frame at its own size
        self._rec: list | None = None

    @staticmethod
    def auto_downsample_ratio(h: int, w: int, target_short_side: float = 288.0) -> float:
        """Pick RVM's internal resolution so the short side is ~target px."""
        return float(np.clip(target_short_side / float(min(h, w)), 0.1, 1.0))

    def reset(self) -> None:
        """Forget the recurrent state (scene cut / after a pause)."""
        self._rec = None

    def infer(self, bgr: np.ndarray) -> PersonMask:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.max_dim and max(h, w) > self.max_dim:
            sc = self.max_dim / float(max(h, w))
            rgb = cv2.resize(rgb, (int(round(w * sc)), int(round(h * sc))),
                             interpolation=cv2.INTER_AREA)
        src = rgb.astype(np.float32)
        src *= np.float32(1.0 / 255.0)
        src = np.ascontiguousarray(src.transpose(2, 0, 1)[None])  # 1 x 3 x H x W

        if self._rec is None:
            self._rec = [np.zeros((1, 1, 1, 1), np.float32) for _ in range(4)]
        sh, sw = src.shape[2], src.shape[3]
        ratio = self.downsample_ratio or self.auto_downsample_ratio(sh, sw)
        feed = {
            "src": src,
            "r1i": self._rec[0], "r2i": self._rec[1],
            "r3i": self._rec[2], "r4i": self._rec[3],
            "downsample_ratio": np.array([ratio], np.float32),
        }
        out = self._session.run(None, feed)
        pha = np.asarray(out[1], dtype=np.float32)
        self._rec = [np.asarray(o, dtype=np.float32) for o in out[2:6]]
        alpha = np.squeeze(pha)
        if alpha.ndim != 2:
            alpha = alpha.reshape(alpha.shape[-2], alpha.shape[-1])
        if alpha.shape[:2] != (h, w):
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
        return PersonMask(np.clip(alpha, 0.0, 1.0))

    def close(self) -> None:
        self._rec = None
        session = getattr(self, "_session", None)
        if session is not None and hasattr(session, "release"):
            try:
                session.release()
            except Exception:
                pass


def build_segmenter(cfg: dict) -> Segmenter:
    """Factory used by the composition root."""
    s = cfg.get("segmentation", {})
    m = cfg.get("models", {})
    kind = s.get("segmenter", "mediapipe")
    if kind == "rvm":
        r = s.get("rvm") or {}
        return RvmSegmenter(
            r.get("model_path"),
            models_dir=m.get("dir", "models"),
            auto_download=m.get("auto_download", True),
            downsample_ratio=r.get("downsample_ratio", 0.0),
            max_dim=r.get("max_dim", 640),
        )
    if kind != "mediapipe":
        raise ValueError(f"unknown segmenter {kind!r}; known: mediapipe, rvm")
    return MediaPipeSegmenter(
        (s.get("mediapipe") or {}).get("model_path"),
        models_dir=m.get("dir", "models"),
        auto_download=m.get("auto_download", True),
    )
