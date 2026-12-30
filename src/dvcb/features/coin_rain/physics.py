"""2D coin physics (Pymunk / Chipmunk2D).

Coins are Circle bodies with mass + moment (so they rotate). The person
silhouette becomes STATIC collision geometry: the closed outline(s) of the
person matte, as chains of zero-thickness segments.

Why the outline and not a heightfield: a per-column top contour (y = f(x)) can
only describe shapes that are monotonic in x. A real pose is not - a raised
arm, the gap between arm and torso, the underside of a chin are all invisible
to it. Contours give the whole silhouette, so a coin can roll along a forearm,
settle into an armpit notch or come to rest against the side of the neck.

A coin carries a 3D-style tumble: `flip` (phase about an axis lying in the coin
plane) and `flip_axis` (that axis' orientation, which precesses). The renderer
projects the pair into an ellipse with minor/major = |cos(flip)|, so a coin
turns edge-on.

Contact model
-------------
Touching the person is a per-frame fact, not a one-way latch: the collision
engine reports contacts every step (pre_solve), so:

* while a coin touches the surface it LIES ON IT - the disc is held in the
  surface's plane (see "Lying flat" below) and the in-plane spin is frozen;
* the surface grips (high friction), so a coin that lands on a shoulder rests
  there; only a slope steeper than the friction angle slides it off the edge,
  and any residual slide dies out quickly (`slide_drag`);
* once it has really left the silhouette - it is airborne again - it resumes
  tumbling.

Coins are drawn OVER the person only: there is no behind-the-body layer. An
airborne coin that ends up inside the silhouette (the person moved over it)
is dropped instead of being shown in front of the body - a coin that is not
touching the outline must not be visible over it.

Lying flat
----------
A coin lying on a surface is seen at that surface's angle: the disc lies in the
surface plane, so the camera sees it foreshortened - a wide, thin ellipse on a
shoulder top, aligned with the slope. That is a POSE from the outline, not
"stop tumbling": the tumble phase is eased to the angle whose squash is
`lie_flatness`, and the squash axis is set to the outward normal of the nearest
outline segment (`_outward_normal`). A coin that merely held its face to the
camera read as a coin pasted on the lens, not one lying on a shoulder.

Only a surface that faces up enough holds a coin (`support_normal`): on a
near-vertical flank the disc would stand on edge against the body, so there
the coin keeps sliding and tumbling.

Contact HYSTERESIS: the matte is re-segmented every frame, so a coin resting
on the shoulder loses contact for a frame whenever the outline jitters under
it. Reacting to that literally made a resting coin flip to edge-on and back
several times a second - the flicker the live camera showed.

Lying is therefore sticky in two ways: a coin that has touched keeps the pose
for `release_delay` seconds after its last contact, and it keeps it as long as
it is within `proximity` coin radii of the silhouette (`|distance to outline|`).
A real contact is still the only way IN: a coin falling past the head never
lies without touching something. This is what keeps a coin flat while it slides
down a shoulder and hops over its bumps - with a contact-only rule a live-camera
trace showed coins flat 0.47 s, airborne 0.45 s, flat again, i.e. flip-flopping
down the body.

Coins stack: a coin that rests on another lying coin is supported by it, so it
lies flat too and the pile grows upward instead of coins merging into the same
spot (coins are solid to each other, and a lying coin does not stop being a
collision body).

Coordinate system is screen pixels (y grows downward), so gravity is positive.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ...core.mask import PersonMask


@dataclass
class Coin:
    """A coin's simulation state."""

    body: Any
    shape: Any
    radius: float = 19.8
    angle: float = 0.0
    touching: bool = False        # in contact with the person THIS step
    touching_prev: bool = False   # contact state one step ago (edge detection)
    lying: bool = False           # touching, or within release_delay of touching
    since_contact: float = 0.0    # seconds since the last touching step
    coin_contacts: list = field(default_factory=list)  # other coins touched this step
    resting_on_coin: bool = False  # in contact with a LYING coin (stacked)
    stack_layer: int = 0           # 0 = on the body, 1+ = stacked on coins
    nx: float = 0.0               # outward surface normal at the coin (screen)
    ny: float = -1.0
    flip: float = 0.0             # tumble phase (radians), drives the projected squash
    flip_axis: float = 0.0        # orientation of the squash axis (radians)
    spin: float = 0.0             # d(flip)/dt in rad/s
    precess: float = 0.0          # d(flip_axis)/dt in rad/s
    spin_hold: float = 0.0        # tumble speed remembered while lying
    precess_hold: float = 0.0
    variant: int = 0              # which baked face/size/light variant to draw
    z: float = 0.5                # depth 0..1 (1 = nearest the camera)


COIN_TYPE = 1
BODY_TYPE = 2
COIN_CAT = 0x2      # collision category bit for coins (the person uses all bits)
ALL_CATS = 0xFFFFFFFF


class CoinWorld:
    """Wraps a pymunk.Space and the coin bodies."""

    # substepping: per-step travel allowed before the step is split, in radii,
    # and the most steps one frame may take (a 0.05 s stall at 10 r/s is ~2)
    _SUBSTEP_TRAVEL = 0.4
    _MAX_SUBSTEPS = 8
    # below this speed (px/s) a lying coin counts as at rest: its pose (the
    # surface normal it lies on) is frozen instead of following matte noise
    _REST_SPEED = 6.0

    def __init__(self, width: int, height: int, radius: float = 19.8,
                 gravity: float = 981, friction: float = 0.6,
                 elasticity: float = 0.2, max_coins: int = 120,
                 spawn_rate: float = 6.0,
                 collision_model: str = "contours",
                 spin_rate: float = 14.0, spin_jitter: float = 6.0,
                 precession: float = 0.9, settle_rate: float = 18.0,
                 radius_jitter: float = 0.18, variants: int = 6,
                 surface_friction: float = 0.2, slide_drag: float = 8.0,
                 release_delay: float = 0.15,
                 proximity: float = 1.6,
                 lie_flatness: float = 0.32,
                 support_normal: float = 0.20):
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
        self.settle_rate = float(settle_rate)
        self.radius_jitter = float(min(max(radius_jitter, 0.0), 0.6))
        self.variants = int(max(1, variants))
        self.surface_friction = float(surface_friction)
        self.slide_drag = max(0.0, float(slide_drag))
        self.release_delay = max(0.0, float(release_delay))
        self.proximity = max(1.0, float(proximity))
        # how thin a coin lying on a surface looks: |minor axis| / |major axis|
        self.lie_flatness = min(1.0, max(0.05, float(lie_flatness)))
        # minimum upward component of the outward normal for a surface to hold a
        # coin (-ny = cos of the steepest slope that still supports one)
        self.support_normal = min(1.0, max(0.0, float(support_normal)))
        self._outline_pts: np.ndarray | None = None
        self._seg_a: np.ndarray | None = None
        self._seg_b: np.ndarray | None = None

        # contour simplification, in pixels
        self.contour_eps = 1.2
        self.min_contour_area = 120.0
        self.min_edge = 2.0
        # rebuild the static outline only if a vertex moved more than this
        self.geometry_eps = 1.5
        self._outline: list[np.ndarray] = []

        self.space = pymunk.Space()
        self.space.gravity = (0.0, self.gravity)
        self.space.damping = 0.999

        self._coins: list[Coin] = []
        self._by_body: dict = {}
        self._static: list = []
        self._polygons: list[np.ndarray] = []
        self._acc = 0.0
        self._mass = 1.0

        # pymunk 7+ uses on_collision(); pymunk 6 uses add_collision_handler().
        # pre_solve fires on EVERY step a contact exists, so it is a per-frame
        # "is this coin touching the person" flag that cannot leak when the
        # geometry is rebuilt (removing a shape never fires `separate`).
        if hasattr(self.space, "on_collision"):
            self.space.on_collision(COIN_TYPE, BODY_TYPE, pre_solve=self._pre_solve)
            self.space.on_collision(COIN_TYPE, COIN_TYPE, pre_solve=self._pre_solve_coins)
        else:
            handler = self.space.add_collision_handler(COIN_TYPE, BODY_TYPE)
            handler.pre_solve = self._pre_solve
            coin_handler = self.space.add_collision_handler(COIN_TYPE, COIN_TYPE)
            coin_handler.pre_solve = self._pre_solve_coins

    # ------------------------------------------------------------ contacts
    def _pre_solve(self, arbiter, space, data):
        for shape in arbiter.shapes:
            if shape.collision_type == COIN_TYPE:
                coin = self._by_body.get(shape.body)
                if coin is not None:
                    coin.touching = True
        return True

    def _pre_solve_coins(self, arbiter, space, data):
        """Record coin-coin contacts: a coin touching a LYING coin is supported
        by the pile and lies flat on it too."""
        coins = [self._by_body.get(s.body) for s in arbiter.shapes
                 if s.collision_type == COIN_TYPE]
        a, b = coins[0], coins[1]
        if a is None or b is None:
            return True
        a.coin_contacts.append(b)
        b.coin_contacts.append(a)
        if b.lying:
            a.resting_on_coin = True
        if a.lying:
            b.resting_on_coin = True
        return True

    # ------------------------------------------------------------ geometry
    def set_body_geometry(self, mask: PersonMask) -> None:
        """Rebuild the static collision outline from the person matte.

        Skipped when no vertex of the simplified outline moved more than
        `geometry_eps`: the matte is re-segmented every frame and a pixel of
        jitter is not worth tearing down every contact the coins hold.
        """
        contours, _ = cv2.findContours(mask.binary(), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        outlines: list[np.ndarray] = []
        for cnt in contours:
            if cv2.contourArea(cnt) < self.min_contour_area:
                continue
            poly = cv2.approxPolyDP(cnt, self.contour_eps, True).reshape(-1, 2)
            if len(poly) >= 3:
                outlines.append(poly.astype(np.float32))
        if self._same_outline(outlines):
            return
        self._outline = outlines
        # flat point list for the nearest-point lookup done every frame
        self._outline_pts = (np.concatenate(outlines, axis=0)
                             if outlines else np.zeros((0, 2), np.float32))
        # segment endpoints (closed loops) for the surface-normal lookup
        self._seg_a = (np.concatenate([p for p in outlines], axis=0) if outlines
                       else np.zeros((0, 2), np.float32))
        self._seg_b = (np.concatenate([np.roll(p, -1, axis=0) for p in outlines], axis=0)
                       if outlines else np.zeros((0, 2), np.float32))

        for s in self._static:
            self.space.remove(s)
        self._static.clear()
        self._polygons.clear()

        pymunk = self._pymunk
        for poly in outlines:
            self._polygons.append(poly.reshape(-1, 1, 2))
            pts = [(float(p[0]), float(p[1])) for p in poly]
            for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
                if math.hypot(x2 - x1, y2 - y1) < self.min_edge:
                    continue
                # where the matte is cut off by the frame the closed contour
                # runs ALONG the border; that is an artefact, not a surface.
                # Without this a coin falling past the person lands on the
                # bottom of the screen.
                if self._on_border(x1, y1) and self._on_border(x2, y2):
                    continue
                seg = pymunk.Segment(self.space.static_body, (x1, y1), (x2, y2), 0.0)
                seg.friction = self.surface_friction
                seg.elasticity = 0.1
                seg.collision_type = BODY_TYPE
                self.space.add(seg)
                self._static.append(seg)

    def _on_border(self, x: float, y: float) -> bool:
        """True for a point sitting on the frame edge (where the matte is cut
        off by the image boundary)."""
        e = 1.5
        return x <= e or y <= e or x >= self.width - 1 - e or y >= self.height - 1 - e

    def _same_outline(self, outlines: list[np.ndarray]) -> bool:
        if len(outlines) != len(self._outline):
            return False
        eps = self.geometry_eps
        for new, old in zip(outlines, self._outline):
            if new.shape != old.shape:
                return False
            if float(np.abs(new - old).max()) > eps:
                return False
        return True

    def _inside_depth(self, x: float, y: float) -> float:
        """Signed distance to the silhouette; >0 means inside the person."""
        depth = -1e9
        for poly in self._polygons:
            d = cv2.pointPolygonTest(poly, (float(x), float(y)), True)
            if d > depth:
                depth = d
        return depth

    # ------------------------------------------------------------ spawning
    def spawn(self, dt: float, camera_depth: bool = True) -> None:
        self._acc += dt * self.spawn_rate
        while self._acc >= 1.0:
            self._acc -= 1.0
            if len(self._coins) >= self.max_coins:
                continue
            pymunk = self._pymunk
            j = self.radius_jitter
            r = self.radius * random.uniform(1.0 - j, 1.0 + j)
            x = random.uniform(r, max(r + 1.0, self.width - r))
            body = pymunk.Body(self._mass, pymunk.moment_for_circle(self._mass, 0.0, r))
            body.position = (x, -r)
            body.velocity = (random.uniform(-40.0, 40.0), 0.0)
            shape = pymunk.Circle(body, r)
            shape.friction = self.friction
            shape.elasticity = self.elasticity
            shape.collision_type = COIN_TYPE
            # coins collide with the person and with each other in the air
            shape.filter = pymunk.ShapeFilter(categories=COIN_CAT, mask=ALL_CATS)
            self.space.add(body, shape)
            coin = Coin(body=body, shape=shape, radius=r,
                        variant=random.randrange(self.variants),
                        z=random.random() if camera_depth else 1.0)
            coin.flip = random.uniform(0.0, math.pi * 2.0)
            coin.flip_axis = random.uniform(0.0, math.pi)
            # signed spin, so coins do not tumble in lock-step
            speed = max(0.5, random.gauss(self.spin_rate, self.spin_jitter))
            coin.spin = speed if random.random() < 0.5 else -speed
            coin.precess = random.gauss(0.0, self.precession)
            self._coins.append(coin)
            self._by_body[body] = coin

    # ------------------------------------------------------------ stepping
    def step(self, dt: float) -> None:
        for coin in self._coins:
            coin.touching = False
            coin.coin_contacts.clear()
            coin.resting_on_coin = False
        # The person's outline is zero-thickness segments, so a coin that moves
        # more than its radius in one step jumps clean over a segment: the
        # discrete overlap test never sees a contact and the coin falls straight
        # through the body (measured on a flat shelf: 14 of 38 drops through at
        # dt=1/30, 38 of 38 at 1/24, none at 1/60). Split the step so the
        # fastest coin travels at most `_SUBSTEP_TRAVEL` of a radius.
        n = 1
        if self._coins:
            v = max((c.body.velocity.length for c in self._coins), default=0.0)
            if v > 0.0:
                n = int(math.ceil(v * dt / (self._SUBSTEP_TRAVEL * self.radius)))
                n = min(max(n, 1), self._MAX_SUBSTEPS)
        h = dt / n
        for _ in range(n):
            self.space.step(h)

        for coin in list(self._coins):
            touching = coin.touching
            on_coin = coin.resting_on_coin
            x, y = coin.body.position
            depth = self._inside_depth(x, y)     # signed: >0 inside the person
            near = abs(depth) <= coin.radius * self.proximity

            if touching:
                lying = True
                coin.since_contact = 0.0
            elif on_coin:
                # resting on another lying coin: the pile supports it
                lying = True
                coin.since_contact = 0.0
            elif coin.lying and near:
                # still at the body (sliding down it, hopping a bump): keep the
                # face flat - only a real contact may start the lying state, so
                # a coin falling past the head never becomes flat
                lying = True
                coin.since_contact = 0.0
            else:
                coin.since_contact += dt
                lying = coin.lying and coin.since_contact <= self.release_delay

            if lying:
                # the surface it lies on: outward normal of the nearest edge
                nx, ny = self._outward_normal(x, y, depth)
                if coin.lying:
                    if coin.body.velocity.length > self._REST_SPEED:
                        # sliding: the nearest segment changes as it moves
                        nx, ny = 0.55 * nx + 0.45 * coin.nx, 0.55 * ny + 0.45 * coin.ny
                    else:
                        # at rest: keep the pose. A live matte jitters a pixel
                        # or two every frame and the nearest segment flips
                        # between neighbours, which used to swing the resting
                        # normal (and with it the drawn lie) by 60 deg+/frame
                        nx, ny = coin.nx, coin.ny
                norm = math.hypot(nx, ny) or 1.0
                nx, ny = nx / norm, ny / norm
                if -ny < self.support_normal:
                    # a flank is not a shelf: a coin cannot lie flat on a
                    # near-vertical side, it slides down it and tumbles again
                    lying = False
                else:
                    coin.nx, coin.ny = nx, ny

            if lying:
                if not coin.lying:
                    # landed: remember the tumble so it can resume later
                    coin.spin_hold = coin.spin
                    coin.precess_hold = coin.precess
                coin.spin = 0.0
                coin.precess = 0.0
                # lying = sliding; a disc does not roll like a wheel
                coin.body.angular_velocity = 0.0
                # a coin lying flat does not bounce. The solver can reflect a
                # coin that landed with a few px of penetration straight back
                # out at its impact speed (measured: 310 px/s in -> -323 px/s
                # out on the next step), so drop the velocity component along
                # the surface normal; the tangential (sliding) part stays.
                vx, vy_ = coin.body.velocity
                out = vx * coin.nx + vy_ * coin.ny
                if out > 0.0:
                    vx, vy_ = vx - coin.nx * out, vy_ - coin.ny * out
                # rolling friction: the slide of a lying coin dies out, so it
                # comes to rest on the surface instead of drifting along it
                damp = max(0.0, 1.0 - self.slide_drag * dt)
                coin.body.velocity = (vx * damp, vy_ * damp)
                # hold the disc in the surface's plane: along its squash axis
                # (the surface normal) it shrinks to lie_flatness, keeping the
                # face it already shows
                rest_angle = math.acos(self.lie_flatness)
                target = rest_angle if math.cos(coin.flip) >= 0.0 else math.pi - rest_angle
                coin.flip += (target - coin.flip) * min(1.0, self.settle_rate * dt)
                # transform() squashes along (-sin axis, cos axis): align that
                # with the outward surface normal
                coin.flip_axis = math.atan2(-coin.nx, coin.ny)
            else:
                if coin.lying:
                    # rolled off the edge: tumble again. flip is still at the
                    # lying pose, so the tumble just carries on
                    coin.spin = coin.spin_hold
                    coin.precess = coin.precess_hold
                coin.flip += coin.spin * dt
                coin.flip_axis += coin.precess * dt

            coin.lying = lying
            coin.touching_prev = touching
            coin.angle = coin.body.angle

            margin = coin.radius * 4
            if y > self.height + margin or x < -margin or x > self.width + margin:
                self._remove(coin)
            elif not touching and not on_coin and depth > coin.radius * 0.6:
                # coins only exist on or in front of the person, never behind:
                # an airborne coin the outline moved over is dropped rather
                # than drawn over the body. A touching coin is at the boundary
                # by definition, so a resting coin is never dropped.
                self._remove(coin)

        self._resolve_stack_layers()

    def _resolve_stack_layers(self) -> None:
        """Layer index of each lying coin: 0 on the body, 1+ on other coins.

        A coin only counts the coins BELOW it (on the side opposite the
        surface normal) as supporters, so two coins touching each other cannot
        both claim the other is underneath.
        """
        for c in self._coins:
            c.stack_layer = 0
        for _ in range(len(self._coins) + 1):
            changed = False
            for c in self._coins:
                if not c.lying or c.touching:
                    continue
                px, py = c.body.position
                best = 0
                for o in c.coin_contacts:
                    if o is c or not o.lying:
                        continue
                    ox, oy = o.body.position
                    if (ox - px) * c.nx + (oy - py) * c.ny < 0.0:   # o sits below c
                        best = max(best, o.stack_layer + 1)
                if best != c.stack_layer:
                    c.stack_layer = best
                    changed = True
            if not changed:
                break

    def _outward_normal(self, x: float, y: float, depth: float) -> tuple[float, float]:
        """Unit normal of the outline at the point nearest to (x, y), pointing
        away from the person. This is the direction a coin lying there is
        squashed along (the surface it rests on, seen from the camera).

        Nearest point on a SEGMENT, not nearest vertex: simplified contours have
        very few vertices (a rectangle has four), so the nearest vertex of a
        coin resting mid-edge is a corner and its normal is a diagonal.
        """
        a, b = self._seg_a, self._seg_b
        if a is None or b is None or not len(a):
            return 0.0, -1.0
        dx, dy = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
        l2 = np.maximum(dx * dx + dy * dy, 1e-9)
        t = np.clip(((x - a[:, 0]) * dx + (y - a[:, 1]) * dy) / l2, 0.0, 1.0)
        cx, cy = a[:, 0] + t * dx, a[:, 1] + t * dy
        i = int(np.argmin((cx - x) ** 2 + (cy - y) ** 2))
        L = math.sqrt(float(l2[i]))
        nx, ny = -float(dy[i]) / L, float(dx[i]) / L
        sx, sy = x - float(cx[i]), y - float(cy[i])
        if depth > 0.0:                 # inside the silhouette: flip to outward
            sx, sy = -sx, -sy
        if sx * nx + sy * ny < 0.0:
            nx, ny = -nx, -ny
        return nx, ny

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

    def coins(self) -> list[Coin]:
        return list(self._coins)
