"""Measure the matte post-processing on the live webcam.

    python scripts/matte_bench.py --width 640 --height 480 --frames 30

Runs the segmenter once per captured frame, then compares the raw matte with
the refined + cleaned one and reports per-stage timings and edge metrics:

    band      fraction of pixels with 0.05 < alpha < 0.95 (softer = wider)
    align     mean frame gradient magnitude (0-255) at the alpha = 0.5 contour
    flicker   mean |alpha_t - alpha_t-1| over the sequence, after smoothing
    area      std of the silhouette area over the sequence, after smoothing

Nothing is written; it is a read-only measurement.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dvcb.core.capture import WebcamSource  # noqa: E402
from dvcb.core.mask import MaskSmoother, PersonMask  # noqa: E402
from dvcb.core.matte import clean_matte, refine_edges  # noqa: E402
from dvcb.core.segmentation import build_segmenter  # noqa: E402


def band(alpha):
    return float(((alpha > 0.05) & (alpha < 0.95)).mean())


def align(alpha, frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    b = (alpha >= 0.5).astype(np.uint8)
    edge = (cv2.dilate(b, np.ones((3, 3), np.uint8)) - cv2.erode(b, np.ones((3, 3), np.uint8))) > 0
    return float(mag[edge].mean()) if edge.any() else 0.0


def sequence_stats(alphas, frames, smoothing, motion_adaptive):
    sm = MaskSmoother(smoothing, motion_adaptive=motion_adaptive)
    prev = None
    diffs, areas = [], []
    for a, f in zip(alphas, frames):
        cur = sm(a, f)
        areas.append(float((cur >= 0.5).mean()))
        if prev is not None:
            diffs.append(float(np.abs(cur - prev).mean()))
        prev = cur.copy()
    return float(np.mean(diffs)), float(np.std(areas))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--smoothing", type=float, default=0.5)
    ap.add_argument("--hysteresis", type=float, default=0.06)
    args = ap.parse_args(argv)

    src = WebcamSource(args.camera, args.width, args.height, 30.0)
    frames = []
    for _ in range(args.frames):
        frames.append(src.read())
    src.close()
    h, w = frames[0].shape[:2]
    print(f"captured {len(frames)} frames at {w}x{h}")

    seg = build_segmenter({"models": {"dir": args.models_dir, "auto_download": True},
                           "segmentation": {}})
    raw = []
    t = time.perf_counter()
    for f in frames:
        raw.append(seg.infer(f).alpha)
    t_infer = (time.perf_counter() - t) / len(frames) * 1000
    seg.close()

    refined, cleaned = [], []
    t_ref = t_clean = 0.0
    for a, f in zip(raw, frames):
        t0 = time.perf_counter()
        r = refine_edges(a, f, 1.0)
        t_ref += time.perf_counter() - t0
        t0 = time.perf_counter()
        c = clean_matte(r)
        t_clean += time.perf_counter() - t0
        refined.append(r)
        cleaned.append(c)
    n = len(frames)
    t_ref = t_ref / n * 1000
    t_clean = t_clean / n * 1000

    sm = MaskSmoother(args.smoothing, motion_adaptive=True)
    sm(cleaned[0], frames[0])
    t0 = time.perf_counter()
    for a, f in zip(cleaned[1:], frames[1:]):
        sm(a, f)
    t_smooth = (time.perf_counter() - t0) / max(1, len(cleaned) - 1) * 1000

    t0 = time.perf_counter()
    for a in cleaned:
        PersonMask(a, hysteresis=args.hysteresis).binary()
    t_hyst = (time.perf_counter() - t0) / n * 1000

    print(f"\nper-frame cost (ms): infer {t_infer:.2f}  refine {t_ref:.2f}  "
          f"clean {t_clean:.2f}  smooth {t_smooth:.2f}  "
          f"hysteresis-binary {t_hyst:.2f}")
    print(f"matte post-processing total: "
          f"{t_ref + t_clean + t_smooth + t_hyst:.2f} ms/frame")

    for name, alphas in (("raw", raw), ("refined+clean", cleaned)):
        bands = np.mean([band(a) for a in alphas])
        aligns = np.mean([align(a, f) for a, f in zip(alphas, frames)])
        flick_plain, area_plain = sequence_stats(alphas, frames, args.smoothing, False)
        flick_motion, area_motion = sequence_stats(alphas, frames, args.smoothing, True)
        print(f"\n{name:>14}: band {bands:.4f}  align {aligns:.1f}  "
              f"flicker(EMA) {flick_plain:.5f}  area-std(EMA) {area_plain:.5f}")
        print(f"{'':>14}  flicker(motion) {flick_motion:.5f}  "
              f"area-std(motion) {area_motion:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
