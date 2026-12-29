"""Matte post-processing: edge-aware refinement and mask cleanup.

The segmenter returns a coarse, soft matte (the selfie model works at
256x256 and is bilinearly upscaled to the frame). Two cheap compiled steps
(there is no per-pixel Python loop anywhere here) recover the detail:

* `refine_edges` - a guided filter with the frame itself as guide. The coarse
  matte is upsampled again, this time weighting each pixel by how well it
  agrees with the image's local structure, so the soft contour snaps onto
  real edges (hair, shoulders, glasses) instead of staying a blurry band.
* `clean_matte` - removes specks (connected components far smaller than a
  person) and fills small enclosed holes, so a stray alpha blob cannot become
  a surface the physics treats as solid.

Both work on alpha in float32 [0, 1] and cost a few milliseconds at 640x480
(see the timings in README / the commit message that introduced them).
"""
from __future__ import annotations

import cv2
import numpy as np


def _box(img: np.ndarray, radius: int) -> np.ndarray:
    k = 2 * int(radius) + 1
    return cv2.blur(img, (k, k), borderType=cv2.BORDER_REFLECT)


def refine_edges(alpha: np.ndarray, bgr: np.ndarray, strength: float = 1.0,
                 radius: int = 4, eps: float = 1e-3,
                 contrast: float = 2.0) -> np.ndarray:
    """Edge-aware refinement of a soft matte, guided by the frame.

    Implements the guided filter (He et al.) on the grayscale frame: every
    output pixel is a local linear function of the guide, so inside a region
    where the guide is smooth the matte is smoothed, and where the guide has
    an edge the matte transition becomes steep at that edge (a 10-px-wide
    soft band collapses to a 1-2 px anti-aliased edge, sitting on the image
    edge rather than on the coarse matte's 50% line).

    The guided filter alone leaves a faint skirt of low alpha on the
    background side of the edge (measured 7% at 10 px away on a step test),
    so `contrast` steepens the result around 0.5: `(q - 0.5) * contrast +
    0.5`. 1.0 keeps the guided-filter output untouched.

    `strength` (0..1) blends towards the refined matte; 0 returns the input
    unchanged. `radius` is the guided filter window in pixels of the frame and
    `eps` the regularisation of the local variance - small values follow the
    image more closely, large values fall back to a plain blur.
    """
    p = np.asarray(alpha, dtype=np.float32)
    k = float(strength)
    if k <= 0.0:
        return p
    guide = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    r = int(radius)
    mean_i = _box(guide, r)
    mean_p = _box(p, r)
    corr_ii = _box(guide * guide, r)
    corr_ip = _box(guide * p, r)
    var_i = corr_ii - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + np.float32(eps))
    b = mean_p - a * mean_i
    q = _box(a, r) * guide + _box(b, r)
    if contrast != 1.0:
        q = (q - 0.5) * np.float32(contrast) + 0.5
    np.clip(q, 0.0, 1.0, out=q)
    if k >= 1.0:
        return q
    return p + np.float32(k) * (q - p)


def clean_matte(alpha: np.ndarray, min_area_frac: float = 0.002,
                max_hole_frac: float = 0.0005, threshold: float = 0.5) -> np.ndarray:
    """Drop specks and fill small holes in the matte.

    A connected region of person smaller than `min_area_frac` of the frame is
    removed (its alpha is zeroed), and a background hole fully enclosed by the
    person smaller than `max_hole_frac` of the frame is filled to 1. A real
    raised hand or a gap between arm and torso is far above both limits at
    640x480 (min area ~600 px, max hole ~150 px).
    """
    a = np.asarray(alpha, dtype=np.float32).copy()
    h, w = a.shape[:2]
    frame_px = float(h * w)
    binary = (a >= threshold).astype(np.uint8)

    # specks: keep only components of at least min_area_frac of the frame
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n > 2:
        min_px = max(1.0, min_area_frac * frame_px)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_px
        keep[0] = False                      # label 0 is background
        if not keep.all():
            a *= keep[labels].astype(np.float32)

    # holes: enclosed background regions smaller than max_hole_frac
    holes = (a < threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    if n > 1:
        max_hole = max_hole_frac * frame_px
        fill = np.zeros(n, dtype=bool)
        for i in range(1, n):
            x, y, ww, hh, area = stats[i]
            touches_border = x == 0 or y == 0 or x + ww >= w or y + hh >= h
            if area <= max_hole and not touches_border:
                fill[i] = True
        if fill.any():
            a = np.maximum(a, fill[labels].astype(np.float32))
    return a
