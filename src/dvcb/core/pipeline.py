"""Orchestration: capture -> segment -> effects -> composite -> output.

This is the ONLY module that wires the stages together. It knows the Effect
interface but no concrete feature.
"""
from __future__ import annotations

from typing import Sequence

import cv2

from .capture import FrameSource
from .clock import FrameClock
from .compositor import Compositor
from .effect import Effect, EffectContext
from .mask import MaskSmoother, PersonMask
from .matte import clean_matte, refine_edges
from .output import FrameSink
from .segmentation import Segmenter

# Fixed matte post-processing constants (not user-facing options: only the
# refinement strength is exposed, as --matte-refine).
MASK_HYSTERESIS = 0.06   # half-band around the 0.5 silhouette threshold
MATTE_MAX_DIM = 640      # long-side cap of the matte refinement working image


class Pipeline:
    """Drives one effect graph over a live frame source."""

    def __init__(self, source: FrameSource, segmenter: Segmenter,
                 effects: Sequence[Effect], compositor: Compositor,
                 sink: FrameSink, clock: FrameClock, smoothing: float = 0.5,
                 refine: float = 1.0, clean: bool = True,
                 hysteresis: float = MASK_HYSTERESIS, motion_adaptive: bool = True,
                 refine_radius: int = 4, refine_eps: float = 1e-3,
                 matte_max_dim: int | None = None):
        self.source = source
        self.segmenter = segmenter
        self.effects = list(effects)
        self.compositor = compositor
        self.sink = sink
        self.clock = clock
        self.smoother = MaskSmoother(smoothing, motion_adaptive=motion_adaptive)
        self.refine = float(refine)
        self.clean = bool(clean)
        self.hysteresis = float(hysteresis)
        self.refine_radius = int(refine_radius)
        self.refine_eps = float(refine_eps)
        # matte post-processing runs at most at this long-side resolution (0 =
        # the frame's own): refine/clean/smooth are full-frame float32 passes,
        # and at 1280x720 they would cost 3x the 640x480 price for detail the
        # 256x256 segmenter cannot supply.  The finished alpha is upscaled to
        # the frame size once.
        self.matte_max_dim = MATTE_MAX_DIM if matte_max_dim is None else int(matte_max_dim)
        self._running = False

    def setup(self) -> None:
        """Kept for API symmetry; effects are set up in run() once the frame
        size is known (the camera's actual resolution may differ from config)."""

    def run(self) -> None:
        frame = self.source.read()
        h, w = frame.shape[:2]
        ctx = EffectContext(width=w, height=h, fps=self.clock.fps)
        for e in self.effects:
            e.setup(ctx)

        self._running = True
        try:
            while self._running:
                dt = self.clock.tick()
                raw = self.segmenter.infer(frame)
                # matte post-processing: edge-aware refinement, then cleanup,
                # then the temporal filter (order matters - refine before
                # smoothing, otherwise the filter smears before edges snap)
                alpha = raw.alpha
                h, w = frame.shape[:2]
                work_frame = frame
                if self.matte_max_dim and max(h, w) > self.matte_max_dim:
                    sc = self.matte_max_dim / float(max(h, w))
                    tw, th = max(2, int(round(w * sc))), max(2, int(round(h * sc)))
                    work_frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
                    alpha = cv2.resize(alpha, (tw, th), interpolation=cv2.INTER_AREA)
                if self.refine > 0.0:
                    alpha = refine_edges(alpha, work_frame, self.refine,
                                         self.refine_radius, self.refine_eps)
                if self.clean:
                    alpha = clean_matte(alpha)
                alpha = self.smoother(alpha, work_frame)
                if alpha.shape[:2] != (h, w):
                    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
                mask = PersonMask(alpha, hysteresis=self.hysteresis)

                for e in self.effects:
                    e.update(dt, mask, frame)

                out = self.compositor.compose(frame, mask, self.effects)
                self.sink.send(out)

                if getattr(self.sink, "closed", False):
                    break
                frame = self.source.read()
        finally:
            self._running = False

    def stop(self) -> None:
        self._running = False

    def teardown(self) -> None:
        for e in self.effects:
            e.teardown()
        self.source.close()
        self.segmenter.close()
        self.sink.close()
