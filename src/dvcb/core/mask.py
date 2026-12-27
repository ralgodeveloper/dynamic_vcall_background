"""PersonMask: the feature-facing view of segmentation.

A feature must depend only on this class, never on the segmentation backend
(RVM / MediaPipe / ...) that produced the alpha matte.
"""
from __future__ import annotations

import math

import numpy as np


class PersonMask:
    """Smoothed person matte plus geometry derived from it."""

    def __init__(self, alpha: np.ndarray, threshold: float = 0.5):
        self.alpha = np.asarray(alpha, dtype=np.float32)
        self.threshold = threshold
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
            self._binary = (self.alpha >= self.threshold).astype(np.uint8)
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
    """Exponential moving average over the alpha matte (kills physics jitter)."""

    def __init__(self, alpha: float = 0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = alpha
        self._state: np.ndarray | None = None

    def __call__(self, alpha: np.ndarray) -> np.ndarray:
        a = np.asarray(alpha, dtype=np.float32)
        if self._state is None or self._state.shape != a.shape:
            self._state = a.copy()
        else:
            self._state = self.alpha * self._state + (1.0 - self.alpha) * a
        return self._state

    def reset(self) -> None:
        self._state = None
