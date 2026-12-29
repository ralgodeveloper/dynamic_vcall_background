"""Matte post-processing: edge refinement, cleanup, hysteresis, smoothing."""
import cv2
import numpy as np
import pytest

from dvcb.core.mask import MaskSmoother, PersonMask
from dvcb.core.matte import clean_matte, refine_edges

H, W = 120, 160


def _step_frame():
    """Dark room with a bright vertical wall edge at x = 80."""
    frame = np.full((H, W, 3), 30, np.uint8)
    frame[:, 80:] = 220
    return frame


def _soft_box(edge_x=80, width=14):
    """Coarse matte: a soft step whose 50% line sits at `edge_x`."""
    x = np.arange(W, dtype=np.float32)
    a = np.clip(0.5 + (x - edge_x) / width, 0.0, 1.0)
    return np.tile(a, (H, 1))


def test_refine_strength_zero_returns_the_input():
    alpha = _soft_box()
    out = refine_edges(alpha, _step_frame(), strength=0.0)
    assert np.array_equal(out, alpha)


def _band_width(a):
    return float(((a > 0.1) & (a < 0.9)).sum()) / a.size


def test_refine_collapses_the_soft_band_onto_the_image_edge():
    # coarse matte: a 14-px-wide ramp whose 50% line sits 2 px off the wall
    alpha = _soft_box(edge_x=78)
    frame = _step_frame()
    out = refine_edges(alpha, frame, strength=1.0, radius=4)
    assert _band_width(out) < _band_width(alpha) * 0.5
    # the steep part of the transition now sits on the image edge at x = 80
    row = out[H // 2]
    steepest = int(np.argmax(np.diff(row)))
    assert abs(steepest - 80) <= 1
    assert np.abs(np.diff(row)).max() > 5.0 * np.abs(np.diff(alpha[H // 2])).max()


def test_fast_subsampled_refine_matches_the_full_resolution_filter():
    alpha = _soft_box(edge_x=78)
    frame = _step_frame()
    full = refine_edges(alpha, frame, strength=1.0, radius=4, subsample=1)
    fast = refine_edges(alpha, frame, strength=1.0, radius=4, subsample=4)
    assert float(np.abs(full - fast).mean()) < 0.02
    assert _band_width(fast) < _band_width(alpha) * 0.5


def test_refine_removes_the_skirt_the_guided_filter_leaves_behind():
    alpha = _soft_box(edge_x=78)
    out = refine_edges(alpha, _step_frame(), strength=1.0, radius=4)
    # 8 px into the background the refined matte is fully transparent
    assert out[H // 2, 72] == 0.0
    # 8 px into the person it is fully solid
    assert out[H // 2, 88] == 1.0


def test_refine_of_a_flat_frame_keeps_the_edge_in_place():
    # no image structure to guide by: the edge must not move, and the output
    # must stay a valid alpha matte
    alpha = _soft_box()
    flat = np.full((H, W, 3), 128, np.uint8)
    out = refine_edges(alpha, flat, strength=1.0, radius=4)
    assert out.min() >= 0.0 and out.max() <= 1.0
    cross_before = int(np.argmax(alpha[H // 2] >= 0.5))
    cross_after = int(np.argmax(out[H // 2] >= 0.5))
    assert abs(cross_after - cross_before) <= 1


def test_refine_does_not_change_a_hard_matte_on_a_flat_frame():
    alpha = np.zeros((H, W), np.float32)
    alpha[:, 80:] = 1.0
    flat = np.full((H, W, 3), 128, np.uint8)
    out = refine_edges(alpha, flat, strength=1.0)
    assert abs(int((out >= 0.5).sum()) - int((alpha >= 0.5).sum())) <= H * 2


def test_clean_matte_drops_specks_and_fills_small_holes():
    alpha = np.zeros((H, W), np.float32)
    alpha[20:100, 30:120] = 1.0            # the person
    alpha[5:8, 5:8] = 1.0                  # 9 px speck far away
    alpha[60:63, 70:73] = 0.0              # 9 px hole inside the body
    out = clean_matte(alpha)
    assert out[6, 6] == 0.0
    assert out[61, 71] == 1.0
    assert out[50, 60] == 1.0


def test_clean_matte_keeps_a_real_gap_and_a_small_hand():
    alpha = np.zeros((H, W), np.float32)
    alpha[20:100, 30:70] = 1.0             # torso
    alpha[20:100, 70:110] = 1.0            # raised arm
    alpha[:, 70:80] = 0.0                  # gap between them, 10 px wide
    alpha[5:30, 130:145] = 1.0             # hand: 375 px, above the speck limit
    out = clean_matte(alpha)
    assert out[60, 75] == 0.0
    assert out[15, 137] == 1.0


def test_hysteresis_zero_is_the_plain_threshold():
    alpha = np.zeros((H, W), np.float32)
    alpha[:, 80:] = 0.6
    m = PersonMask(alpha, hysteresis=0.0)
    np.testing.assert_array_equal(m.binary(), (alpha >= 0.5).astype(np.uint8))


def test_hysteresis_keeps_weak_pixels_only_when_connected():
    alpha = np.zeros((H, W), np.float32)
    alpha[40:80, 40:80] = 0.95             # strong core
    alpha[80:90, 40:60] = 0.47             # weak skirt attached to the core
    alpha[5:15, 130:150] = 0.47            # weak island, not connected
    m = PersonMask(alpha, threshold=0.5, hysteresis=0.06)
    b = m.binary()
    assert b[85, 50] == 1                  # attached weak pixels survive
    assert b[10, 140] == 0                 # isolated weak pixels do not
    # plain thresholding would drop the skirt too
    assert PersonMask(alpha).binary()[85, 50] == 0


def test_hysteresis_never_grows_past_the_weak_level():
    alpha = np.full((H, W), 0.30, np.float32)
    alpha[50:60, 50:60] = 0.9
    m = PersonMask(alpha, threshold=0.5, hysteresis=0.06)
    b = m.binary()
    assert b[55, 55] == 1
    assert b[0, 0] == 0


def _frame_with_box(cx):
    f = np.full((H, W, 3), 20, np.uint8)
    f[20:100, cx - 20:cx + 20] = 230
    return f


def test_motion_smoothing_holds_a_still_edge():
    sm = MaskSmoother(alpha=0.9, motion_adaptive=True)
    frame = _frame_with_box(80)
    a0 = np.zeros((H, W), np.float32)
    a0[:, 60:] = 1.0
    first = sm(a0, frame).copy()
    # same frame, matte jitters by 0.2 on one column: a still image must not move
    a1 = a0.copy()
    a1[:, 59] = 0.2
    second = sm(a1, frame)
    assert np.abs(second - first).max() < 0.05


def test_motion_smoothing_follows_a_moving_object():
    sm = MaskSmoother(alpha=0.9, motion_adaptive=True)
    f0 = _frame_with_box(80)
    a0 = np.zeros((H, W), np.float32)
    a0[:, 60:100] = 1.0
    sm(a0, f0)
    f1 = _frame_with_box(40)                # box moved 40 px left
    a1 = np.zeros((H, W), np.float32)
    a1[:, 20:60] = 1.0
    out = sm(a1, f1)
    # where the box now is, the matte must follow within one frame
    assert out[60, 40] > 0.8
    # where it was, the old matte must be gone too
    assert out[60, 90] < 0.2


def test_plain_ema_still_works_without_a_frame():
    sm = MaskSmoother(alpha=0.5, motion_adaptive=True)
    a = np.full((4, 4), 1.0, np.float32)
    sm(a)
    out = sm(np.zeros((4, 4), np.float32))
    np.testing.assert_allclose(out, np.full((4, 4), 0.5, np.float32))
