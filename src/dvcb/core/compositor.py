"""Layer ordering and alpha compositing. Feature-agnostic."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .effect import Effect
from .mask import PersonMask


class BackgroundPolicy:
    """How the non-person area is filled: keep, blur, or replace."""

    def __init__(self, mode: str = "keep", image: str | None = None,
                 blur_sigma: float = 21.0):
        self.mode = mode
        self.image = image
        self.blur_sigma = float(blur_sigma)
        self._img = None
        if mode == "replace":
            if not image:
                raise ValueError("background 'replace' needs --background-image")
            img = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"could not read background image: {image}")
            self._img = img

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Return the background layer (BGR uint8)."""
        if self.mode == "keep":
            return frame.copy()
        if self.mode == "blur":
            return cv2.GaussianBlur(frame, (0, 0), max(1.0, self.blur_sigma))
        if self.mode == "replace":
            h, w = frame.shape[:2]
            return cv2.resize(self._img, (w, h), interpolation=cv2.INTER_AREA)
        raise ValueError(f"unknown background mode {self.mode!r}")


class Compositor:
    """Composes background -> effects(behind) -> person -> effects(front)."""

    def __init__(self, background: BackgroundPolicy | None = None):
        self.background = background or BackgroundPolicy()

    def compose(self, frame: np.ndarray, mask: PersonMask,
                effects: Sequence[Effect]) -> np.ndarray:
        bg = self.background.render(frame)

        behind = bg.copy()
        for e in effects:
            e.render_behind(behind, mask)

        alpha = mask.alpha
        h, w = frame.shape[:2]
        if alpha.shape[0] != h or alpha.shape[1] != w:
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
        a = alpha[..., None].astype(np.float32)

        comp = (frame.astype(np.float32) * a
                + behind.astype(np.float32) * (1.0 - a))
        out = np.clip(comp, 0.0, 255.0).astype(np.uint8)

        for e in effects:
            e.render_front(out, mask)
        return out
