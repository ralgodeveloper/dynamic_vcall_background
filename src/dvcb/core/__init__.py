"""Core pipeline. Feature-agnostic: this package must never import dvcb.features."""

from .effect import Effect, EffectContext
from .mask import PersonMask, MaskSmoother
from .pipeline import Pipeline
from .compositor import Compositor

__all__ = [
    "Effect", "EffectContext", "PersonMask", "MaskSmoother",
    "Pipeline", "Compositor",
]
