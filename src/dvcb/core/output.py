"""Frame sinks: virtual camera (for Zoom) or a local preview window."""
from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np


class FrameSink(ABC):
    """Consumes finished BGR frames."""

    closed = False

    @abstractmethod
    def send(self, frame: np.ndarray) -> None:
        """Publish one frame."""

    def close(self) -> None:
        """Release the sink."""


class VirtualCameraSink(FrameSink):
    """pyvirtualcam sink (UnityCapture or OBS virtual camera)."""

    def __init__(self, width: int, height: int, fps: float,
                 driver: str = "unitycapture",
                 device: str = "Unity Video Capture"):
        try:
            import pyvirtualcam
        except ImportError as exc:
            raise RuntimeError("pyvirtualcam is not installed; run: pip install -e .") from exc
        self._pvc = pyvirtualcam
        self._cam = pyvirtualcam.Camera(
            width=width, height=height, fps=fps,
            fmt=pyvirtualcam.PixelFormat.RGB,
            backend=driver, device=device,
        )
        self.device = getattr(self._cam, "device", device)

    def send(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._cam.send(rgb)
        self._cam.sleep_until_next_frame()

    def close(self) -> None:
        try:
            self._cam.close()
        except Exception:
            pass


class PreviewSink(FrameSink):
    """cv2.imshow preview window. Press q / ESC to stop."""

    def __init__(self, window: str = "dvcb"):
        self.window = window
        self.closed = False

    def send(self, frame: np.ndarray) -> None:
        cv2.imshow(self.window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            self.closed = True

    def close(self) -> None:
        try:
            cv2.destroyWindow(self.window)
            cv2.waitKey(1)
        except Exception:
            pass


def build_sink(cfg: dict, preview: bool = False) -> FrameSink:
    """Factory used by the composition root."""
    p = cfg["pipeline"]
    if preview or cfg.get("output", {}).get("backend") == "preview":
        return PreviewSink()
    vc = cfg.get("output", {}).get("virtualcam", {})
    driver = vc.get("driver", "unitycapture")
    device = vc.get("device") or (
        "OBS Virtual Camera" if driver == "obs" else "Unity Video Capture")
    return VirtualCameraSink(p["width"], p["height"], p["fps"], driver, device)
