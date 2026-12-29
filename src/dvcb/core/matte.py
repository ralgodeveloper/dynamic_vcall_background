"""Matte post-processing: edge-aware refinement and mask cleanup.

The segmenter returns a coarse, soft matte (the selfie model works at
256x256 and is bilinearly upscaled to the frame). Two cheap compiled steps
recover the detail:

* `refine_edges` - a guided filter with the frame itself as guide, run as a
  fast guided filter (compute the linear coefficients at 1/4 resolution,
  apply them at full resolution). The soft 10-px band of the upscaled matte
  collapses to a 1-2 px anti-aliased edge that sits on the image edge.
* `clean_matte` - removes specks (connected components far smaller than a
  person) and fills small enclosed holes, so a stray alpha blob cannot become
  a surface the physics treats as solid. The component search runs at half
  resolution: a speck threshold is 0.2% of the frame, far coarser than the
  2x reduction, so the result is identical and the cost is a quarter.

There is no per-pixel Python loop anywhere here; everything is OpenCV or an
in-place numpy expression. Timings at 640x480 on a laptop CPU are in
`scripts/matte_bench.py`.
"""
from __future__ import annotations

import cv2
import numpy as np


def _box(img: np.ndarray, radius: int) -> np.ndarray:
    k = 2 * int(radius) + 1
    return cv2.blur(img, (k, k), borderType=cv2.BORDER_REFLECT)


def refine_edges(alpha: np.ndarray, bgr: np.ndarray, strength: float = 1.0,
                 radius: int = 4, eps: float = 1e-3,
                 contrast: float = 2.0, subsample: int = 4,
                 blur_guide: bool = True) -> np.ndarray:
    """Edge-aware refinement of a soft matte, guided by the frame.

    Implements the guided filter (He et al.) on the grayscale frame: every
    output pixel is a local linear function of the guide, so inside a region
    where the guide is smooth the matte is smoothed, and where the guide has
    an edge the matte transition becomes steep at that edge (a 10-px-wide
    soft band collapses to a 1-2 px anti-aliased edge sitting on the image
    edge rather than on the coarse matte's 50% line).

    This is the "fast guided filter" variant: the coefficient fields a, b are
    computed from a `subsample`x downsampled guide and matte, then applied to
    the full-resolution guide (`q = a*I + b`), so the edge detail comes from
    the frame and the cost is 1/16 of the naive filter.

    The guided filter alone leaves a faint skirt of low alpha on the
    background side of the edge (measured 7% at 10 px away on a step test),
    so `contrast` steepens the result around 0.5: `(q - 0.5) * contrast +
    0.5`. The contrast is folded into the coefficients, so it costs nothing
    at full resolution. 1.0 keeps the guided-filter output untouched.

    `blur_guide` smooths the grayscale guide with a 3x3 box first: the full
    resolution `a*I` term otherwise injects per-pixel sensor noise straight
    into alpha (measured: +30% frame-to-frame matte flicker without it).

    `strength` (0..1) blends towards the refined matte; 0 returns the input
    unchanged. `radius` is the guided filter window in pixels of the frame and
    `eps` the regularisation of the local variance - small values follow the
    image more closely, large values fall back to a plain blur.
    """
    p = np.asarray(alpha, dtype=np.float32)
    k = float(strength)
    if k <= 0.0:
        return p
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if blur_guide:
        gray = cv2.blur(gray, (3, 3))
    guide = gray.astype(np.float32)
    guide *= np.float32(1.0 / 255.0)
    h, w = p.shape[:2]
    s = max(1, int(subsample))
    fast = s > 1 and radius >= 2
    if fast:
        sw, sh = max(1, (w + s - 1) // s), max(1, (h + s - 1) // s)
        g = cv2.resize(guide, (sw, sh), interpolation=cv2.INTER_AREA)
        q = cv2.resize(p, (sw, sh), interpolation=cv2.INTER_AREA)
        r = max(1, int(round(radius / s)))
    else:
        g, q, r = guide, p, int(radius)

    mean_i = _box(g, r)
    mean_p = _box(q, r)
    var_i = _box(g * g, r) - mean_i * mean_i
    cov_ip = _box(g * q, r) - mean_i * mean_p
    a = cov_ip / (var_i + np.float32(eps))
    b = mean_p - a * mean_i
    if contrast != 1.0:
        # (a*I + b - 0.5)*contrast + 0.5  ==  (a*contrast)*I + (b - 0.5)*contrast + 0.5
        a *= np.float32(contrast)
        b = (b - np.float32(0.5)) * np.float32(contrast) + np.float32(0.5)

    if fast:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.multiply(a, guide)
    cv2.add(out, b, dst=out)
    np.clip(out, 0.0, 1.0, out=out)
    if k >= 1.0:
        return out
    np.subtract(out, p, out=out)
    out *= np.float32(k)
    np.add(out, p, out=out)
    return out


def clean_matte(alpha: np.ndarray, min_area_frac: float = 0.002,
                max_hole_frac: float = 0.0005, threshold: float = 0.5,
                half_res: bool = True) -> np.ndarray:
    """Drop specks and fill small holes in the matte.

    A connected region of person smaller than `min_area_frac` of the frame is
    removed (its alpha is zeroed), and a background hole fully enclosed by the
    person smaller than `max_hole_frac` of the frame is filled to 1. A real
    raised hand or a gap between arm and torso is far above both limits at
    640x480 (min area ~600 px, max hole ~150 px).

    With `half_res` the component search runs on a 2x downsampled copy and the
    result is mapped back; only whole components are affected, so the outcome
    is the same and connectedComponents costs a quarter.
    """
    a = np.asarray(alpha, dtype=np.float32)
    h, w = a.shape[:2]
    binary = (a >= threshold).astype(np.uint8)
    half = bool(half_res) and min(h, w) >= 32
    if half:
        hw, hh = max(1, w // 2), max(1, h // 2)
        work = (cv2.resize(binary, (hw, hh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        fpx = float(hw * hh)
    else:
        work, fpx = binary, float(h * w)

    def _unresize(m: np.ndarray) -> np.ndarray:
        """Map a half-resolution boolean mask back to the frame size."""
        if not half:
            return m
        return cv2.resize(m.astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)

    # specks: keep only components of at least min_area_frac of the frame
    n, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    if n > 2:
        keep = stats[:, cv2.CC_STAT_AREA] >= max(1.0, min_area_frac * fpx)
        keep[0] = False                      # label 0 is background
        if not keep.all():
            drop = _unresize(~keep[labels])
            a = np.where(drop, np.float32(0.0), a)

    # holes: enclosed background regions smaller than max_hole_frac
    # (always at full resolution: a hole is small enough that the 2x
    # quantisation of the speck pass would inflate it past the limit)
    holes = (a < threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    if n > 1:
        x = stats[:, cv2.CC_STAT_LEFT]
        y = stats[:, cv2.CC_STAT_TOP]
        ww = stats[:, cv2.CC_STAT_WIDTH]
        hh_ = stats[:, cv2.CC_STAT_HEIGHT]
        fill = stats[:, cv2.CC_STAT_AREA] <= max_hole_frac * float(h * w)
        fill &= ~((x == 0) | (y == 0) | (x + ww >= w) | (y + hh_ >= h))
        fill[0] = False
        if fill.any():
            a = np.where(fill[labels], np.float32(1.0), a)
    return a
