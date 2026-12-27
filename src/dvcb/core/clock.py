"""Frame pacing: sleep to a steady cadence, report how much time elapsed.

The output sink must be fed on a steady cadence even if segmentation or
physics hiccup, otherwise Zoom sees stutter. In the full implementation the
output runs on its own thread and publishes the latest completed frame.

Time is reported honestly, because the frame rate is not something this class
controls: the *camera* is. A webcam that claims 60 fps but delivers 30 (most
laptops) would otherwise make every effect run at half speed -- the loop would
hand out dt = 1/60 for a frame that really took 1/30 s.
"""
from __future__ import annotations

import time


class FrameClock:
    """Paces the loop and yields each frame's dt.

    On schedule the dt is the fixed 1/fps, so behaviour is deterministic.
    When the loop runs behind -- the camera only delivers 30 fps, or a frame
    was slow -- the dt is the measured elapsed time instead, clamped to
    MAX_DT_MULTIPLE / fps, so physics stays in real time instead of sliding
    into slow motion (and a huge stall does not make one coin teleport).
    """

    MAX_DT_MULTIPLE = 3.0

    def __init__(self, fps: float):
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self._next = time.perf_counter()
        self._last = self._next
        self._frames = 0
        self._t0 = self._next

    def tick(self) -> float:
        """Wait for the next frame boundary; return this frame's dt."""
        now = time.perf_counter()
        self._next += self.dt
        if self._next > now:
            time.sleep(self._next - now)
            self._last = time.perf_counter()
            self._frames += 1
            return self.dt

        # Behind schedule: reset the cadence instead of accumulating debt,
        # and hand out the real elapsed time so effects keep wall-clock pace.
        self._next = now
        dt = now - self._last
        self._last = now
        self._frames += 1
        return min(max(dt, self.dt), self.dt * self.MAX_DT_MULTIPLE)

    @property
    def measured_fps(self) -> float:
        elapsed = time.perf_counter() - self._t0
        return self._frames / elapsed if elapsed > 0 else 0.0
