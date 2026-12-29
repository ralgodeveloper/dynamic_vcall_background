"""FrameClock: cadence when on schedule, real elapsed dt when behind."""
import time

import pytest

from dvcb.core.clock import FrameClock


def test_on_schedule_returns_the_fixed_dt():
    clock = FrameClock(60.0)
    clock.tick()                     # settle the schedule
    d = clock.tick()
    assert d == pytest.approx(1.0 / 60.0, abs=1e-6)


def test_behind_schedule_returns_measured_elapsed_time():
    """A 30 fps camera under a nominal 60 fps clock: the loop really takes
    ~1/30 s, so the
    effects must get ~1/30 s, not 1/60 s (otherwise everything runs at half
    speed). The first tick of a slow loop is clamped to MAX_DT_MULTIPLE."""
    clock = FrameClock(60.0)
    clock.tick()                      # establishes _last
    time.sleep(0.033)                 # a 30 fps frame
    d = clock.tick()
    assert d == pytest.approx(0.033, abs=0.006)

    time.sleep(0.033)
    d = clock.tick()
    assert d == pytest.approx(0.033, abs=0.006)


def test_a_huge_stall_is_clamped():
    clock = FrameClock(60.0)
    clock.tick()
    time.sleep(0.4)
    d = clock.tick()
    assert d == pytest.approx(3.0 / 60.0, abs=0.005)


def test_measured_fps_is_reported():
    clock = FrameClock(120.0)
    for _ in range(6):
        clock.tick()
    assert clock.measured_fps > 0.0
