"""Coin rendering: procedurally generated coin sprite + rotation + alpha blend."""
from __future__ import annotations

import math

import cv2
import numpy as np


class CoinRenderer:
    """Draws coins onto a BGR frame."""

    def __init__(self, radius: float = 22, sprite_path: str | None = None):
        self.radius = max(2, int(round(radius)))
        if sprite_path:
            sprite = cv2.imread(sprite_path, cv2.IMREAD_UNCHANGED)
            if sprite is None:
                raise ValueError(f"cannot read coin sprite: {sprite_path}")
            if sprite.ndim == 2:
                sprite = cv2.cvtColor(sprite, cv2.COLOR_GRAY2BGRA)
            elif sprite.shape[2] == 3:
                sprite = cv2.cvtColor(sprite, cv2.COLOR_BGR2BGRA)
            self.sprite = sprite
        else:
            self.sprite = self._make_sprite(self.radius)

    @staticmethod
    def _make_sprite(r: int) -> np.ndarray:
        size = max(4, 2 * r)
        img = np.zeros((size, size, 4), np.uint8)
        cx = cy = size // 2
        cv2.circle(img, (cx, cy), r - 1, (60, 190, 250, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r - 1, (20, 130, 200, 255), 2, lineType=cv2.LINE_AA)
        cv2.circle(img, (int(cx + r * 0.28), int(cy - r * 0.30)),
                   max(1, int(r * 0.28)), (160, 235, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (cx, cy), max(1, int(r * 0.45)), (30, 150, 210, 255), 2,
                   lineType=cv2.LINE_AA)
        return img

    def draw(self, frame: np.ndarray, x: float, y: float, angle: float) -> None:
        h, w = self.sprite.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), math.degrees(angle), 1.0)
        rot = cv2.warpAffine(self.sprite, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0, 0, 0, 0))
        x0 = int(round(x - w / 2.0))
        y0 = int(round(y - h / 2.0))
        self._blit(frame, rot, x0, y0)

    @staticmethod
    def _blit(frame: np.ndarray, patch: np.ndarray, x0: int, y0: int) -> None:
        fh, fw = frame.shape[:2]
        ph, pw = patch.shape[:2]
        xs = max(0, x0)
        ys = max(0, y0)
        xe = min(fw, x0 + pw)
        ye = min(fh, y0 + ph)
        if xe <= xs or ye <= ys:
            return
        p = patch[ys - y0:ye - y0, xs - x0:xe - x0]
        a = p[..., 3:4].astype(np.float32) / 255.0
        dst = frame[ys:ye, xs:xe].astype(np.float32)
        frame[ys:ye, xs:xe] = (
            p[..., :3].astype(np.float32) * a + dst * (1.0 - a)
        ).astype(np.uint8)
