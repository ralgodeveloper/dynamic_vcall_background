"""Fixed-timestep loop and decoupled output pacing.

The output sink must be fed on a steady cadence even if segmentation or
physics hiccup, otherwise Zoom sees stutter. In the full implementation the
output runs on its own thread and publishes the latest completed frame.
"""
from __future__ import annotations

import time


class FrameClock:
    """Yields a fixed dt each tick and reports measured fps."""

    def __init__(self, fps: float):
        self.fps = fps
        self.dt = 1.0 / fps
        self._next = time.perf_counter()
        self._frames = 0
        self._t0 = time.perf_counter()

    def tick(self) -> float:
        """Sleep until the next frame boundary; return the fixed dt."""
        self._next += self.dt
        now = time.perf_counter()
        if self._next > now:
            time.sleep(self._next - now)
        else:
            # We fell behind: reset the schedule instead of accumulating debt.
            self._next = now
        self._frames += 1
        return self.dt

    @property
    def measured_fps(self) -> float:
        elapsed = time.perf_counter() - self._t0
        return self._frames / elapsed if elapsed > 0 else 0.0
