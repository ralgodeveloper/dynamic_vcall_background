"""2D coin physics (Pymunk / Chipmunk2D).

Coins are Circle bodies with mass + moment (so they rotate). The person
silhouette becomes STATIC collision geometry derived from the mask heightfield.

Coordinate system is screen pixels (y grows downward), so gravity is positive.

Tier 1 addition: alongside the 2D body angle (which spins the coin's FACE in
the picture plane), each coin carries a separate 3D-style tumble - `flip`
(phase about an axis lying in the coin's plane) and `flip_axis` (that axis'
orientation, which precesses). The renderer projects the pair into an ellipse
with minor/major = |cos(flip)|, so a coin now actually turns edge-on.

A settled coin eases its flip toward the nearest face-on pose, i.e. it lies
flat on the shoulder instead of frozen mid-tumble.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ...core.mask import PersonMask


class Layer(Enum):
    BEHIND = "behind"
    FRONT = "front"


@dataclass
class Coin:
    """A coin's simulation state."""

    body: object
    shape: object
    angle: float = 0.0
    layer: Layer = Layer.BEHIND
    settled: bool = False
    flip: float = 0.0          # tumble phase (radians), drives the projected squash
    flip_axis: float = 0.0     # orientation of the tumble axis (radians)
    spin: float = 0.0          # d(flip)/dt in rad/s
    precess: float = 0.0       # d(flip_axis)/dt in rad/s


COIN_TYPE = 1
BODY_TYPE = 2


class CoinWorld:
    """Wraps a pymunk.Space and the coin bodies."""

    def __init__(self, width: int, height: int, radius: float = 22,
                 gravity: float = 981, friction: float = 0.6,
                 elasticity: float = 0.2, max_coins: int = 120,
                 spawn_rate: float = 6.0,
                 collision_model: str = "heightfield",
                 spin_rate: float = 14.0, spin_jitter: float = 6.0,
                 precession: float = 0.9, settle_spin: float = 9.0):
        import pymunk

        self._pymunk = pymunk
        self.width = int(width)
        self.height = int(height)
        self.radius = float(radius)
        self.gravity = float(gravity)
        self.friction = float(friction)
        self.elasticity = float(elasticity)
        self.max_coins = int(max_coins)
        self.spawn_rate = float(spawn_rate)
        self.collision_model = collision_model
        self.spin_rate = float(spin_rate)
        self.spin_jitter = float(spin_jitter)
        self.precession = float(precession)
        self.settle_spin = float(settle_spin)
        # ~160 static segments across the frame width
        self.col_step = max(2, int(round(width / 160.0)))

        self.space = pymunk.Space()
        self.space.gravity = (0.0, self.gravity)
        self.space.damping = 0.999

        self._coins: list[Coin] = []
        self._by_body: dict = {}
        self._static: list = []
        self._acc = 0.0

        self._mass = 1.0
        self._moment = pymunk.moment_for_circle(self._mass, 0.0, self.radius)

        # pymunk 7+ uses on_collision(); pymunk 6 uses add_collision_handler()
        if hasattr(self.space, "on_collision"):
            self.space.on_collision(COIN_TYPE, BODY_TYPE, begin=self._begin_contact)
        else:
            handler = self.space.add_collision_handler(COIN_TYPE, BODY_TYPE)
            handler.begin = self._begin_contact

    def _begin_contact(self, arbiter, space, data):
        for shape in arbiter.shapes:
            if shape.collision_type == COIN_TYPE:
                coin = self._by_body.get(shape.body)
                if coin is not None:
                    coin.settled = True
        return True

    def set_body_geometry(self, mask: PersonMask) -> None:
        """Rebuild the static collision polyline from the mask heightfield."""
        for s in self._static:
            self.space.remove(s)
        self._static.clear()

        hf = mask.heightfield()
        step = self.col_step
        prev = None
        pymunk = self._pymunk
        for x in range(0, hf.shape[0], step):
            y = hf[x]
            if not np.isfinite(y):
                prev = None
                continue
            if prev is not None:
                seg = pymunk.Segment(self.space.static_body, prev,
                                     (float(x), float(y)), 0.0)
                seg.friction = 0.9
                seg.elasticity = 0.1
                seg.collision_type = BODY_TYPE
                self.space.add(seg)
                self._static.append(seg)
            prev = (float(x), float(y))

    def spawn(self, dt: float) -> None:
        self._acc += dt * self.spawn_rate
        while self._acc >= 1.0:
            self._acc -= 1.0
            if len(self._coins) >= self.max_coins:
                continue
            pymunk = self._pymunk
            x = random.uniform(self.radius,
                               max(self.radius + 1.0, self.width - self.radius))
            body = pymunk.Body(self._mass, self._moment)
            body.position = (x, -self.radius)
            body.velocity = (random.uniform(-40.0, 40.0), 0.0)
            shape = pymunk.Circle(body, self.radius)
            shape.friction = self.friction
            shape.elasticity = self.elasticity
            shape.collision_type = COIN_TYPE
            self.space.add(body, shape)
            coin = Coin(body=body, shape=shape)
            coin.flip = random.uniform(0.0, math.pi * 2.0)
            coin.flip_axis = random.uniform(0.0, math.pi)
            # signed spin, so coins do not tumble in lock-step
            speed = max(0.5, random.gauss(self.spin_rate, self.spin_jitter))
            coin.spin = speed if random.random() < 0.5 else -speed
            coin.precess = random.gauss(0.0, self.precession)
            self._coins.append(coin)
            self._by_body[body] = coin

    def step(self, dt: float) -> None:
        self.space.step(dt)
        margin = self.radius * 4
        for coin in list(self._coins):
            # advance the tumble, then ease it flat once the coin has landed
            coin.flip += coin.spin * dt
            coin.flip_axis += coin.precess * dt
            if coin.settled:
                target = round(coin.flip / math.pi) * math.pi
                coin.flip += (target - coin.flip) * min(1.0, self.settle_spin * dt)
                coin.spin *= max(0.0, 1.0 - self.settle_spin * dt)
                coin.precess *= max(0.0, 1.0 - self.settle_spin * dt)
            x, y = coin.body.position
            if y > self.height + margin or x < -margin or x > self.width + margin:
                self._remove(coin)

    def _remove(self, coin: Coin) -> None:
        try:
            self.space.remove(coin.shape, coin.body)
        except Exception:
            pass
        self._by_body.pop(coin.body, None)
        try:
            self._coins.remove(coin)
        except ValueError:
            pass

    def flip_settled(self) -> None:
        for coin in self._coins:
            coin.angle = coin.body.angle
            if coin.settled and coin.layer is Layer.BEHIND:
                coin.layer = Layer.FRONT

    def coins(self) -> list[Coin]:
        return list(self._coins)
