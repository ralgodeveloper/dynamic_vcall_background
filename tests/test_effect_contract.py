"""The Effect contract every feature must satisfy."""
import numpy as np
import pytest

from dvcb.core.effect import Effect, EffectContext
from dvcb.core.mask import PersonMask


class DummyEffect(Effect):
    name = "dummy"

    def update(self, dt, mask, frame):
        self.last_dt = dt


def test_dummy_satisfies_contract():
    e = DummyEffect()
    e.setup(EffectContext(width=64, height=48, fps=30.0, config={}))
    frame = np.zeros((48, 64, 3), np.uint8)
    mask = PersonMask(np.zeros((48, 64), np.float32))
    e.update(1 / 30, mask, frame)
    e.render_behind(frame, mask)   # default no-op must not raise
    e.render_front(frame, mask)
    e.teardown()


def test_effect_requires_update():
    class Incomplete(Effect):
        pass

    with pytest.raises(TypeError):
        Incomplete()  # abstract update not implemented


def test_heightfield_reports_top_of_silhouette():
    alpha = np.zeros((10, 4), np.float32)
    alpha[3:, 1] = 1.0          # column 1 filled from row 3
    m = PersonMask(alpha)
    hf = m.heightfield()
    assert hf[1] == 3.0
    assert np.isnan(hf[0])
    assert m.contains(1, 5) and not m.contains(1, 1)
