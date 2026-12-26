"""Effect contract: the ONLY thing the core knows about features.

The core must never import a concrete feature. Features are resolved by name
through dzb.features.registry and receive a PersonMask + frame each tick.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .mask import PersonMask


@dataclass(frozen=True)
class EffectContext:
    """Read-only environment handed to an effect at setup()."""

    width: int
    height: int
    fps: float
    config: Mapping[str, Any] = field(default_factory=dict)


class Effect(ABC):
    """A pluggable overlay/simulation that reacts to the person mask.

    Layer contract (see core.compositor):

      render_behind()  drawn UNDER the person cutout (things occluded by you)
      render_front()   drawn OVER the person cutout (things resting on you)

    An effect may use both. Example: coins render behind the person until they
    settle on the silhouette, then flip to the front layer.
    """

    name: str = "effect"

    def setup(self, ctx: EffectContext) -> None:
        """Allocate resources. Called once before the first frame."""

    @abstractmethod
    def update(self, dt: float, mask: PersonMask, frame: np.ndarray) -> None:
        """Advance any simulation by dt seconds given the current person mask.

        Parameters
        ----------
        dt : float
            Fixed timestep in seconds (do not accumulate variable dt).
        mask : PersonMask
            The smoothed person matte + derived geometry.
        frame : np.ndarray
            Current BGR frame (uint8, HxWx3). Read-only by convention.
        """

    def render_behind(self, frame: np.ndarray, mask: PersonMask) -> None:
        """Draw onto `frame` (BGR uint8) beneath the person cutout."""

    def render_front(self, frame: np.ndarray, mask: PersonMask) -> None:
        """Draw onto `frame` (BGR uint8) above the person cutout."""

    def teardown(self) -> None:
        """Release resources. Called once at shutdown."""
