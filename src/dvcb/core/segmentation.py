"""Person-matte providers.

Backends are swappable; the rest of the pipeline only ever sees a PersonMask.
A missing dependency fails with an actionable message naming the pip command.
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import Any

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


def _round32(n: int) -> int:
    """RVM downsamples 4x by 2; both sides must be a multiple of 32."""
    return max(32, int(np.ceil(n / 32.0)) * 32)


class RVMSegmenter(Segmenter):
    """GPU upgrade: Robust Video Matting (mobilenetv3 fp16, ONNX Runtime).

    Recurrent -> temporally stable alpha matte. Requires the optional extra:
        pip install -e ".[rvm]"          (NVIDIA/CUDA)
        pip install -e ".[rvm-directml]" (Windows DX12, no CUDA)
        pip install -e ".[rvm-cpu]"      (CPU fallback)

    The model is stateful: each frame consumes r1i..r4i and emits r1o..r4o, which
    become the next frame's inputs. That recurrence is what makes the matte
    steady instead of flickering.
    """

    _PROVIDERS = {
        "cuda": "CUDAExecutionProvider",
        "directml": "DmlExecutionProvider",
        "cpu": "CPUExecutionProvider",
    }
    _EXTRAS = {"cuda": "rvm", "directml": "rvm-directml", "cpu": "rvm-cpu"}
    _STATES = ("r1", "r2", "r3", "r4")

    def __init__(self, model_path: str | None = None, downsample: float = 0.25,
                 device: str = "cuda", models_dir: str = "models",
                 auto_download: bool = True):
        self._ort = _require(
            "onnxruntime",
            'pip install -e ".[rvm]"  (CUDA)  or  pip install -e ".[rvm-directml]"  (Windows, no CUDA)',
        )
        ort = self._ort
        device = (device or "cpu").lower()
        if device not in self._PROVIDERS:
            raise ValueError(
                f"unknown RVM device {device!r}; expected one of {sorted(self._PROVIDERS)}"
            )
        ep = self._PROVIDERS[device]
        available = ort.get_available_providers()
        if ep not in available:
            raise BackendDependencyError(
                f"onnxruntime has no {ep} (available: {available}).\n"
                f'  fix: pip install -e ".[{self._EXTRAS[device]}]"'
            )
        if model_path is None:
            model_path = str(ensure_model("rvm_mobilenetv3_fp16", models_dir, auto_download))
        self.model_path = model_path
        self.downsample = float(downsample)
        self.device = device
        self._ep_name = ep
        self._sess: Any = None
        self._io: Any = None
        self._shape: tuple[int, int] | None = None
        self._open()

    def _open(self) -> None:
        """(Re)create the session.

        RVM's recurrent states are shaped after the input resolution, so a
        different frame size needs a fresh session (the EP caches the shapes).
        """
        ort = self._ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        if self._ep_name == "DmlExecutionProvider":
            # DirectML cannot use the memory-pattern cache or parallel execution.
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = (["CPUExecutionProvider"] if self._ep_name == "CPUExecutionProvider"
                     else [(self._ep_name, {"device_id": 0}), "CPUExecutionProvider"])
        self._sess = ort.InferenceSession(self.model_path, sess_options=so, providers=providers)
        self._ep = self._sess.get_providers()[0]

        self._in_dtype = {
            i.name: (np.float16 if "float16" in i.type else np.float32)
            for i in self._sess.get_inputs()
        }
        self._out_names = [o.name for o in self._sess.get_outputs()]
        need_in = {"src", "downsample_ratio"} | {f"{s}i" for s in self._STATES}
        need_out = {"pha"} | {f"{s}o" for s in self._STATES}
        if not need_in <= set(self._in_dtype) or not need_out <= set(self._out_names):
            raise RuntimeError(
                f"unexpected RVM model I/O: in={sorted(self._in_dtype)} out={sorted(self._out_names)}"
            )
        # Only alpha + the next recurrent states are read back: copying the
        # 3-channel foreground out of the GPU costs ~7 ms/frame on DirectML.
        self._fetch = ["pha"] + [f"{s}o" for s in self._STATES]

        self._states = {
            f"{s}i": np.zeros((1, 1, 1, 1), self._in_dtype[f"{s}i"]) for s in self._STATES
        }
        # EP-backed runs go through IOBinding (DirectML requires it).
        self._io = self._sess.io_binding() if self._ep_name != "CPUExecutionProvider" else None
        self._shape = None

    def infer(self, bgr: np.ndarray) -> PersonMask:
        h, w = bgr.shape[:2]
        if self._shape is not None and self._shape != (h, w):
            self._open()
        self._shape = (h, w)

        rh, rw = _round32(h), _round32(w)
        img = bgr if (rh, rw) == (h, w) else cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        src = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=self._in_dtype["src"])
        feeds = {
            "src": src,
            "downsample_ratio": np.array([self.downsample], dtype=self._in_dtype["downsample_ratio"]),
        }
        feeds.update(self._states)

        if self._io is not None:
            io = self._io
            for name, arr in feeds.items():
                io.bind_cpu_input(name, arr)
            for name in self._fetch:
                io.bind_output(name)
            self._sess.run_with_iobinding(io)
            outs = dict(zip(self._fetch, io.copy_outputs_to_cpu()))
        else:
            outs = dict(zip(self._fetch, self._sess.run(self._fetch, feeds)))

        for s in self._STATES:
            self._states[f"{s}i"] = np.ascontiguousarray(
                outs[f"{s}o"], dtype=self._in_dtype[f"{s}i"]
            )

        pha = np.asarray(outs["pha"], dtype=np.float32)
        pha = pha.reshape(pha.shape[-2], pha.shape[-1])
        if pha.shape != (h, w):
            pha = cv2.resize(pha, (w, h), interpolation=cv2.INTER_LINEAR)
        return PersonMask(np.clip(pha, 0.0, 1.0))

    def close(self) -> None:
        self._io = None
        self._sess = None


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
