"""Flipping-coin rain.

Coins spawn above the frame, fall under gravity, land on the person silhouette
(they lie flat on a shoulder, keep sliding and roll off the edge), and are drawn
over the person. There is no behind-the-body layer: an airborne coin that ends
up inside the silhouette is dropped, never shown in front of the body.

All knobs are optional and live in DEFAULTS below (no CLI flags, no config
file - edit the dict if you need to experiment):

  spin_rate / spin_jitter   tumble speed in rad/s (how fast a coin flips)
  precession                how fast the tumble axis wobbles
  thickness                 edge-on thickness as a fraction of the radius
  specular / rim_light      lighting strength on the baked coin faces
  variants                  how many baked coin types (light/tint/emblem)
  depth_shade               how much far coins are darkened
  radius_jitter             per-coin size variation, fraction of coin_radius
  surface_friction          grip of the person's surface (high = coins rest,
                            low = they slide off at once)
  slide_drag                how fast a resting coin's slide dies out (1/s)
  settle_rate               how fast a landing coin eases into the lying pose (1/s)
  release_delay             seconds a coin keeps lying flat after contact is
                            lost (hides frame-to-frame matte jitter)
  proximity                 how far from the outline, in coin radii, a lying
                            coin keeps lying flat (sliding / hopping on the body)
  lie_flatness              how thin a coin lying on a surface appears: the
                            minor/major axis ratio of the squashed disc (0 =
                            edge-on, 1 = a circle facing the camera)
  support_normal            how upward a surface must face to hold a coin: the
                            minimum upward component of the outline normal
                            0.2 = slopes up to ~78 deg from horizontal, i.e. anything but a wall)
  gamma_correct             blend in linear light (default off, ~4.7x cost)
"""
from __future__ import annotations

from typing import Any, Mapping

import math

import numpy as np

from ...core.effect import Effect, EffectContext
from ...core.mask import PersonMask
from ..registry import register
from .physics import CoinWorld
from .render import CoinRenderer

DEFAULTS = {
    "coin_radius": 19.8,     # 50% larger than the original 13.2
    "gravity": 981,          # screen pixels/s^2, positive = downward
    "friction": 0.6,
    "elasticity": 0.2,
    "max_coins": 120,
    "spawn_rate": 6.0,       # coins per second
    "collision_model": "contours",
    "surface_friction": 0.2,   # low: a coin landing on a slope slides off
    "slide_drag": 8.0,         # 1/s: residual sliding dies in ~0.15 s
    # --- Tier 1: a flip you can actually see
    "spin_rate": 14.0,       # rad/s, ~2.2 flips per second
    "spin_jitter": 6.0,
    "precession": 0.9,       # rad/s
    "settle_rate": 18.0,     # how fast a landing coin eases into the lying pose (1/s)
    "release_delay": 0.15,   # s a coin stays flat after losing contact (anti-flicker)
    "proximity": 1.6,        # coin radii from the outline that still count as "on the body"
    "lie_flatness": 0.32,    # how thin a coin lying on a surface looks (minor/major axis)
    "support_normal": 0.20,  # min upward component of the surface normal to hold a coin
    # --- Tier 2: metal, not plastic
    "thickness": 0.10,       # edge-on coin = 10% of its diameter tall
    "specular": 0.9,
    "rim_light": 0.6,
    "dome": 0.3,             # 0 = flat struck face, 1 = strongly ball-like
    # --- Tier 3: every coin is its own object
    "variants": 6,           # baked faces: light azimuth / tint / emblem rotation
    "radius_jitter": 0.18,   # +/-18% radius per coin
    "depth_shade": 0.18,     # far coins are up to 18% darker
    # accurate linear-light blending costs ~4.7x the blit time and only shows on
    # the 1-2px antialiased rim, so it is off by default (edit DEFAULTS to try)
    "gamma_correct": False,
}


def _as_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() not in ("0", "false", "no", "off", "")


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
        variants = max(1, int(c["variants"]))
        self.world = CoinWorld(
            width=ctx.width, height=ctx.height, radius=r,
            gravity=c["gravity"], friction=c["friction"],
            elasticity=c["elasticity"], max_coins=c["max_coins"],
            spawn_rate=c["spawn_rate"], collision_model=c["collision_model"],
            spin_rate=float(c["spin_rate"]), spin_jitter=float(c["spin_jitter"]),
            precession=float(c["precession"]), settle_rate=float(c["settle_rate"]),
            radius_jitter=float(c["radius_jitter"]), variants=variants,
            surface_friction=float(c["surface_friction"]),
            slide_drag=float(c["slide_drag"]),
            release_delay=float(c["release_delay"]),
            proximity=float(c["proximity"]),
            lie_flatness=float(c["lie_flatness"]),
            support_normal=float(c["support_normal"]),
        )
        self.renderer = CoinRenderer(
            radius=r,
            thickness=float(c["thickness"]),
            specular=float(c["specular"]),
            rim_light=float(c["rim_light"]),
            dome=float(c["dome"]),
            gamma_correct=_as_bool(c["gamma_correct"]),
            variants=variants,
            depth_shade=float(c["depth_shade"]),
        )

    def update(self, dt: float, mask: PersonMask, frame: np.ndarray) -> None:
        if self.world is None:
            return
        self.world.set_body_geometry(mask)
        self.world.spawn(dt)
        self.world.step(dt)

    def _draw(self, frame: np.ndarray) -> None:
        if self.world is None or self.renderer is None:
            return
        # painter's order: far coins first
        coins = sorted(self.world.coins(), key=lambda c: c.z)
        # Drawn position of each coin. The collision circle stands a full
        # radius off the outline while the flat disc is drawn only k*r tall, so
        # a lying coin is drawn resting ON its support: the outline itself for
        # layer 0, and for a stacked coin the disc it rests on (one coin
        # thickness higher). The physics circles of a pile stay 2r apart; the
        # drawn pile must not show that gap.
        drawn: dict = {}
        for c in sorted(coins, key=lambda c: c.stack_layer):
            x, y = c.body.position.x, c.body.position.y
            if c.lying:
                z = min(max(c.z, 0.0), 1.0)
                sup = [drawn[id(o)] for o in c.coin_contacts
                       if o is not c and o.lying and id(o) in drawn
                       and o.stack_layer == c.stack_layer - 1]
                if c.stack_layer > 0 and sup:
                    bx = sum(p[0] for p in sup) / len(sup)
                    by = sum(p[1] for p in sup) / len(sup)
                    step = 2.0 * max(abs(math.cos(c.flip)), self.renderer.thickness) * c.radius
                    x = bx - c.nx * step
                    y = by - c.ny * step
                else:
                    rest = c.radius * (1.0 - abs(math.cos(c.flip))) * (0.86 + 0.28 * z)
                    x -= c.nx * rest
                    y -= c.ny * rest
            drawn[id(c)] = (x, y)
        for c in coins:
            x, y = drawn[id(c)]
            self.renderer.draw(frame, x, y, c.angle, c.flip, c.flip_axis,
                               radius=c.radius, variant=c.variant, z=c.z)

    def render_front(self, frame: np.ndarray, mask: PersonMask) -> None:
        self._draw(frame)
