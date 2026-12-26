"""Architectural guard: the core must stay feature-agnostic.

This is the test that protects the project's central rule. If it fails, a
concrete feature has leaked into the core pipeline.
"""
import inspect

from dvcb.core import capture, compositor, effect, mask, output, pipeline, segmentation


def test_core_does_not_import_features():
    for mod in (capture, compositor, effect, mask, output, pipeline, segmentation):
        src = inspect.getsource(mod)
        assert "dvcb.features" not in src, f"{mod.__name__} imports dvcb.features"
        assert "from ..features" not in src, f"{mod.__name__} imports features"


def test_coin_rain_is_registered_by_name():
    from dvcb.features import registry
    assert "coin_rain" in registry.available()
