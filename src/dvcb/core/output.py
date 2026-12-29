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

    # Tried in order when no driver is given: UnityCapture first (the
    # recommended install), then OBS's virtual camera.
    DRIVERS = (("unitycapture", "Unity Video Capture"),
               ("obs", "OBS Virtual Camera"))

    def __init__(self, width: int, height: int, fps: float,
                 driver: str | None = None, device: str | None = None):
        try:
            import pyvirtualcam
        except ImportError as exc:
            raise RuntimeError("pyvirtualcam is not installed; run: pip install -e .") from exc
        self._pvc = pyvirtualcam
        candidates = [(driver, device)] if driver else list(self.DRIVERS)
        errors = []
        for drv, dev in candidates:
            if dev is None:
                dev = next((d for k, d in self.DRIVERS if k == drv), None)
            try:
                self._cam = pyvirtualcam.Camera(
                    width=width, height=height, fps=fps,
                    fmt=pyvirtualcam.PixelFormat.RGB,
                    backend=drv, device=dev,
                )
                self.device = getattr(self._cam, "device", dev)
                self.driver = drv
                return
            except Exception as exc:            # backend not installed
                errors.append(f"{drv}: {exc}")
        raise RuntimeError("no virtual camera driver available ("
                           + "; ".join(errors) + "); install UnityCapture or "
                           "OBS, or drop --virtualcam to use the preview window")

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


def build_sink(cfg: dict, fps: float = 30.0) -> FrameSink:
    """Factory used by the composition root."""
    p = cfg["pipeline"]
    if cfg.get("output", {}).get("backend") != "virtualcam":
        return PreviewSink()
    # No driver/device flags: VirtualCameraSink picks UnityCapture, then OBS.
    return VirtualCameraSink(p["width"], p["height"], fps)
