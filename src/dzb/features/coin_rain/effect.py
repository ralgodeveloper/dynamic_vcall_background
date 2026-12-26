"""Flipping-coin rain.

Coins spawn above the frame, fall under gravity, collide with the person
silhouette (so they land on shoulders and slide off), and flip from the
behind layer to the front layer once they touch the body.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ...core.effect import Effect, EffectContext
from ...core.mask import PersonMask
from ..registry import register
from .physics import CoinWorld, Layer
from .render import CoinRenderer

DEFAULTS = {
    "coin_radius": 22,
    "gravity": 981,          # screen pixels/s^2, positive = downward
    "friction": 0.6,
    "elasticity": 0.2,
    "max_coins": 120,
    "spawn_rate": 6.0,       # coins per second
    "collision_model": "heightfield",
}


@register("coin_rain")
class CoinRainEffect(Effect):
    name = "coin_rain"

    def __init__(self, config: Mapping[str, Any] | None = None):
        self.config = dict(config or {})
        self.world: CoinWorld | None = None
        self.renderer: CoinRenderer | None = None

    def setup(self, ctx: EffectContext) -> None:
        c = {**DEFAULTS, **self.config}
        r = float(c["coin_radius"])
        self.world = CoinWorld(
            width=ctx.width, height=ctx.height, radius=r,
            gravity=c["gravity"], friction=c["friction"],
            elasticity=c["elasticity"], max_coins=c["max_coins"],
            spawn_rate=c["spawn_rate"], collision_model=c["collision_model"],
        )
        self.renderer = CoinRenderer(radius=r)

    def update(self, dt: float, mask: PersonMask, frame: np.ndarray) -> None:
        if self.world is None:
            return
        self.world.set_body_geometry(mask)
        self.world.spawn(dt)
        self.world.step(dt)
        self.world.flip_settled()

    def render_behind(self, frame: np.ndarray, mask: PersonMask) -> None:
        if self.world is None:
            return
        for c in self.world.coins():
            if c.layer is Layer.BEHIND:
                self.renderer.draw(frame, c.body.position.x, c.body.position.y,
                                   c.body.angle)

    def render_front(self, frame: np.ndarray, mask: PersonMask) -> None:
        if self.world is None:
            return
        for c in self.world.coins():
            if c.layer is Layer.FRONT:
                self.renderer.draw(frame, c.body.position.x, c.body.position.y,
                                   c.body.angle)
