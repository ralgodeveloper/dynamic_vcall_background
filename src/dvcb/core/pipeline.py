"""Orchestration: capture -> segment -> effects -> composite -> output.

This is the ONLY module that wires the stages together. It knows the Effect
interface but no concrete feature.
"""
from __future__ import annotations

from typing import Sequence

from .capture import FrameSource
from .clock import FrameClock
from .compositor import Compositor
from .effect import Effect, EffectContext
from .mask import MaskSmoother, PersonMask
from .matte import clean_matte, refine_edges
from .output import FrameSink
from .segmentation import Segmenter


class Pipeline:
    """Drives one effect graph over a live frame source."""

    def __init__(self, source: FrameSource, segmenter: Segmenter,
                 effects: Sequence[Effect], compositor: Compositor,
                 sink: FrameSink, clock: FrameClock, smoothing: float = 0.5,
                 refine: float = 1.0, clean: bool = True,
                 hysteresis: float = 0.06, motion_adaptive: bool = True,
                 refine_radius: int = 4, refine_eps: float = 1e-3):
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
                if self.refine > 0.0:
                    alpha = refine_edges(alpha, frame, self.refine,
                                         self.refine_radius, self.refine_eps)
                if self.clean:
                    alpha = clean_matte(alpha)
                alpha = self.smoother(alpha, frame)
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
