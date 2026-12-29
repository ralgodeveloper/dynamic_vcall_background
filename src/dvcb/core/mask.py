"""PersonMask: the feature-facing view of segmentation.

A feature must depend only on this class, never on the segmentation
implementation (MediaPipe) that produced the alpha matte.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


class PersonMask:
    """Smoothed person matte plus geometry derived from it."""

    def __init__(self, alpha: np.ndarray, threshold: float = 0.5,
                 hysteresis: float = 0.0):
        self.alpha = np.asarray(alpha, dtype=np.float32)
        self.threshold = threshold
        # half-width of the hysteresis band around the threshold: pixels that
        # only clear `threshold - h` stay in the silhouette when connected to
        # one that clears `threshold + h`. 0 disables it (plain thresholding).
        self.hysteresis = max(0.0, float(hysteresis))
        self._binary = None
        self._grad = None

    @property
    def height(self) -> int:
        return int(self.alpha.shape[0])

    @property
    def width(self) -> int:
        return int(self.alpha.shape[1])

    def binary(self) -> np.ndarray:
        if self._binary is None:
            if self.hysteresis <= 0.0:
                self._binary = (self.alpha >= self.threshold).astype(np.uint8)
            else:
                # Hysteresis: a weak pixel (>= threshold - h) counts as person
                # only when its connected region contains a strong pixel
                # (>= threshold + h). Stops a one-pixel matte ripple from
                # flipping the outline that the physics rests on.
                high = min(1.0, self.threshold + self.hysteresis)
                low = max(0.0, self.threshold - self.hysteresis)
                strong = self.alpha >= high
                weak = (self.alpha >= low).astype(np.uint8)
                n, labels = cv2.connectedComponents(weak, connectivity=8)
                keep = np.zeros(n, dtype=bool)
                keep[np.unique(labels[strong])] = True
                keep[0] = False
                self._binary = keep[labels].astype(np.uint8)
        return self._binary

    def heightfield(self) -> np.ndarray:
        """Per-column topmost y of the silhouette, shape (W,).

        NaN for columns with no person. A 1-D profile, so it cannot describe
        a raised arm, the gap between arm and torso, or any underside;
        coin_rain uses the closed outline of the matte instead (see
        features/coin_rain/physics.py).
        """
        b = self.binary()
        has = b.any(axis=0)
        first = np.argmax(b, axis=0).astype(np.float32)
        hf = np.where(has, first, np.nan).astype(np.float32)
        return hf

    def contains(self, x: int, y: int) -> bool:
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        return bool(self.binary()[y, x])

    def normal_at(self, x: int, y: int) -> tuple[float, float]:
        """Outward unit normal of the silhouette at (x, y) (alpha gradient)."""
        if self._grad is None:
            gy, gx = np.gradient(self.alpha.astype(np.float32))
            self._grad = (gx, gy)
        gx, gy = self._grad
        if not (0 <= x < self.width and 0 <= y < self.height):
            return (0.0, -1.0)
        nx, ny = -float(gx[y, x]), -float(gy[y, x])
        n = math.hypot(nx, ny)
        if n < 1e-6:
            return (0.0, -1.0)
        return (nx / n, ny / n)


class MaskSmoother:
    """Temporal smoothing of the alpha matte (kills flicker and physics jitter).

    A plain EMA (`alpha` = weight on the past) trades flicker against lag: a
    high weight steadies a still edge but leaves a trail behind a moving hand.
    With `motion_adaptive` the weight becomes per-pixel and follows the frame:
    where the image changed since the last frame the weight drops to zero, so
    the new matte is used immediately, and where it did not the full EMA
    weight applies, so a still edge does not shimmer.
    """

    def __init__(self, alpha: float = 0.5, motion_adaptive: bool = True,
                 motion_scale: float = 16.0):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = alpha
        self.motion_adaptive = bool(motion_adaptive)
        # luminance difference (0..255) at which motion is fully trusted
        self.motion_scale = max(1.0, float(motion_scale))
        self._state: np.ndarray | None = None
        self._gray: np.ndarray | None = None

    def __call__(self, alpha: np.ndarray, frame: np.ndarray | None = None) -> np.ndarray:
        a = np.asarray(alpha, dtype=np.float32)
        gray = None
        if self.motion_adaptive and frame is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self._state is None or self._state.shape != a.shape:
            self._state = a.copy()
            self._gray = gray
            return self._state

        if gray is not None and self._gray is not None and self._gray.shape == gray.shape:
            diff = cv2.absdiff(gray, self._gray).astype(np.float32)
            motion = np.minimum(diff * (1.0 / self.motion_scale), 1.0)
            # grow the motion region a little so a moving contour does not
            # leave a thin trailing edge of the old matte
            motion = cv2.blur(motion, (9, 9))
            w = np.float32(self.alpha) * (1.0 - motion)
            self._state = w * self._state + (1.0 - w) * a
        else:
            self._state = np.float32(self.alpha) * self._state + np.float32(1.0 - self.alpha) * a
        self._gray = gray
        return self._state

    def reset(self) -> None:
        self._state = None
        self._gray = None
