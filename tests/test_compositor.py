"""Compositor: alpha blend accuracy + layer order (feature-agnostic)."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from dvcb.core.compositor import BackgroundPolicy, Compositor
from dvcb.core.effect import Effect
from dvcb.core.mask import PersonMask


class _NoopEffect(Effect):
    def setup(self, ctx):
        pass

    def update(self, dt, mask, frame):
        pass

    def render_behind(self, frame, mask):
        pass

    def render_front(self, frame, mask):
        pass


def test_blend_matches_float_reference_within_one_lsb():
    rng = np.random.default_rng(3)
    h, w = 48, 64
    frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    behind = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    alpha = rng.random((h, w), dtype=np.float32)
    mask = PersonMask(alpha)

    class _PaintBehind(Effect):
        def setup(self, ctx):
            pass

        def update(self, dt, mask, frame):
            pass

        def render_behind(self, frame, mask):
            frame[:] = behind

        def render_front(self, frame, mask):
            pass

    out = Compositor(BackgroundPolicy("keep")).compose(frame, mask, [_PaintBehind()])

    # reference: the plain float blend (what the 16-bit cv2 path replaces)
    al = mask.alpha[..., None]
    ref = np.clip(frame.astype(np.float32) * al + behind.astype(np.float32) * (1.0 - al),
                  0.0, 255.0).astype(np.uint8)
    assert out.dtype == np.uint8 and out.shape == frame.shape
    assert int(np.abs(out.astype(int) - ref.astype(int)).max()) <= 1


def test_alpha_zero_is_background_and_alpha_one_is_person():
    h, w = 16, 16
    frame = np.full((h, w, 3), 200, np.uint8)
    bg = np.full((h, w, 3), 40, np.uint8)

    class _Paint(Effect):
        def setup(self, ctx):
            pass

        def update(self, dt, mask, frame):
            pass

        def render_behind(self, frame, mask):
            frame[:] = bg

        def render_front(self, frame, mask):
            pass

    mask = PersonMask(np.zeros((h, w), np.float32))
    out = Compositor(BackgroundPolicy("keep")).compose(frame, mask, [_Paint()])
    assert out.min() == 40 and out.max() == 40

    mask = PersonMask(np.ones((h, w), np.float32))
    out = Compositor(BackgroundPolicy("keep")).compose(frame, mask, [_Paint()])
    assert out.min() == 200 and out.max() == 200


def test_front_layer_is_drawn_after_the_person():
    h, w = 16, 16
    frame = np.zeros((h, w, 3), np.uint8)

    class _Front(Effect):
        def setup(self, ctx):
            pass

        def update(self, dt, mask, frame):
            pass

        def render_behind(self, frame, mask):
            frame[:] = 50

        def render_front(self, frame, mask):
            frame[:] = 250

    mask = PersonMask(np.ones((h, w), np.float32))     # fully person
    out = Compositor(BackgroundPolicy("keep")).compose(frame, mask, [_Front()])
    assert out.min() == 250, "render_front must draw over the person"


def test_background_defaults_to_keep_and_blur_matches_a_full_gaussian():
    from dvcb.app import build_parser

    args = build_parser().parse_args([])
    assert args.background == "keep" and args.blur_sigma == 10.0

    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    img = np.dstack([xx * 0.8, yy * 1.0, (xx + yy) * 0.5])
    img += np.random.default_rng(2).normal(0, 12, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    pol = BackgroundPolicy("blur", blur_sigma=21.0)
    fast = pol.render(img)
    ref = cv2.GaussianBlur(img, (0, 0), 21.0)
    mse = float(((ref.astype(np.float32) - fast.astype(np.float32)) ** 2).mean())
    psnr = 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-9))
    assert psnr > 40.0, f"downscaled blur differs from the reference: {psnr:.1f} dB"
    hi_in = cv2.Laplacian(img, cv2.CV_32F).std()
    hi_out = cv2.Laplacian(fast, cv2.CV_32F).std()
    assert hi_out < hi_in * 0.15, f"blur must remove the detail ({hi_in:.1f} -> {hi_out:.1f})"

    keep = BackgroundPolicy("keep").render(img)
    assert np.array_equal(keep, img) and keep is not img
