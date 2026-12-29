"""Webcam capture source (OpenCV)."""
from __future__ import annotations

import sys
from abc import ABC, abstractmethod

import cv2
import numpy as np


class FrameSource(ABC):
    """A source of BGR frames."""

    @abstractmethod
    def read(self) -> np.ndarray:
        """Return the latest frame as BGR uint8 (H, W, 3)."""

    def close(self) -> None:
        """Release the device."""


def _resolve_backend(name: str) -> int:
    if name == "dshow":
        return cv2.CAP_DSHOW
    if name == "msmf":
        return cv2.CAP_MSMF
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    if sys.platform.startswith("linux"):
        return cv2.CAP_V4L2
    return cv2.CAP_ANY


class WebcamSource(FrameSource):
    """cv2.VideoCapture wrapper."""

    def __init__(self, device: int = 0, width: int = 1280, height: int = 720,
                 fps: float | None = None, backend: str = "auto"):
        api = _resolve_backend(backend)
        cap = cv2.VideoCapture(device, api)
        if not cap.isOpened() and api != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(device)   # retry with the default backend
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {device} (backend={backend!r})")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self.device = device

    @property
    def fps(self) -> float:
        """The camera's own frame rate (the camera paces the loop, not a flag)."""
        try:
            v = float(self._cap.get(cv2.CAP_PROP_FPS))
        except Exception:
            v = 0.0
        return v if 1.0 < v < 240.0 else 30.0

    def read(self) -> np.ndarray:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError("failed to read a frame from the camera")
        return frame

    def close(self) -> None:
        try:
            self._cap.release()
        except Exception:
            pass


def build_source(cfg: dict) -> FrameSource:
    c = cfg.get("capture", {})
    return WebcamSource(
        device=c.get("device", 0),
        width=cfg["pipeline"]["width"],
        height=cfg["pipeline"]["height"],
        backend=c.get("backend", "auto"),
    )
