"""coin_rain physics: contour collision, per-frame contact, behaviour tests."""
import math

import numpy as np
import pytest

pymunk = pytest.importorskip("pymunk")
cv2 = pytest.importorskip("cv2")

from dvcb.core.mask import PersonMask
from dvcb.features.coin_rain.physics import CoinWorld

W, H = 320, 240
DT = 1.0 / 60.0


def _world(**kw) -> CoinWorld:
    base = dict(radius=10, spawn_rate=0.0, max_coins=8, spin_rate=12.0)
    base.update(kw)
    return CoinWorld(W, H, **base)


def _one_coin(world: CoinWorld, x: float = 160, y: float = 40):
    world.spawn_rate = 1.0
    world._acc = 1.0
    world.spawn(DT)
    world.spawn_rate = 0.0
    return world.coins()[0]


def test_outline_geometry_reaches_inside_a_concave_pocket():
    """A roofed pocket is invisible to a per-column heightfield (every column
    reports the roof) but must exist in the contour collision geometry."""
    a = np.zeros((H, W), np.float32)
    cv2.rectangle(a, (100, 90), (140, 100), 1.0, -1)    # roof / overhang
    cv2.rectangle(a, (100, 90), (110, 170), 1.0, -1)    # left wall
    cv2.rectangle(a, (180, 100), (190, 170), 1.0, -1)   # right wall
    cv2.rectangle(a, (100, 160), (190, 170), 1.0, -1)   # floor
    mask = PersonMask(a)

    hf = mask.heightfield()
    # over the roofed columns the heightfield can only report the roof: the
    # pocket floor underneath is invisible to it
    assert np.allclose(hf[115:140], 90.0), "heightfield over roofed columns"
    assert np.allclose(hf[145:175], 160.0), "heightfield over the open side = floor"

    world = _world(radius=9)
    world.set_body_geometry(mask)
    inner = [s for s in world._static
             if s.a.y >= 158 and s.b.y >= 158 and 110 <= s.a.x <= 180 and 110 <= s.b.x <= 180]
    assert inner, "the pocket floor must be part of the collision outline"


def test_coin_rolls_into_the_pocket_instead_of_sitting_on_the_roof():
    a = np.zeros((H, W), np.float32)
    cv2.rectangle(a, (100, 90), (140, 100), 1.0, -1)
    cv2.rectangle(a, (100, 90), (110, 170), 1.0, -1)
    cv2.rectangle(a, (180, 100), (190, 170), 1.0, -1)
    cv2.rectangle(a, (100, 160), (190, 170), 1.0, -1)
    mask = PersonMask(a)

    world = _world(radius=9)
    coin = _one_coin(world, 160, 60)
    # already inside the pocket, in the open side, rolling left under the roof
    coin.body.position = (155, 120)
    coin.body.velocity = (-110.0, 0.0)
    for _ in range(int(2.0 / DT)):
        world.set_body_geometry(mask)
        world.step(DT)
    assert world.coins(), "coin should still be alive"
    c = world.coins()[0]
    assert c.body.position.y > 130, (
        f"coin ended at y={c.body.position.y:.0f}: a heightfield would hold it on the roof at y~81")
    assert c.body.position.x < 150, "coin should have travelled under the overhang"


def test_coin_lies_flat_while_touching_then_tumbles_again_after_leaving():
    a = np.zeros((H, W), np.float32)
    a[120:240, 40:280] = 1.0                      # a flat shoulder
    mask = PersonMask(a)

    world = _world()
    coin = _one_coin(world)
    coin.body.position = (160, 60)
    coin.flip = 1.1
    coin.spin = 12.0

    for _ in range(int(1.0 / DT)):
        world.set_body_geometry(mask)
        world.step(DT)
        if coin.touching:
            break
    assert coin.touching

    for _ in range(int(0.3 / DT)):
        world.set_body_geometry(mask)
        world.step(DT)
    k = world.lie_flatness
    assert abs(abs(math.cos(coin.flip)) - k) < 0.02, "a touching coin lies in the surface plane"
    assert coin.spin == 0.0 and coin.body.angular_velocity == 0.0

    # the person moves away: the coin is briefly still lying (hysteresis hides
    # the 1-frame contact gaps a jittering matte produces), then it tumbles
    empty = PersonMask(np.zeros((H, W), np.float32))
    for _ in range(3):                      # 50 ms gap < release_delay (150 ms)
        world.set_body_geometry(empty)
        world.step(DT)
    assert not coin.touching
    assert coin.lying, "a short contact gap must not end the lying state"
    assert abs(abs(math.cos(coin.flip)) - k) < 0.02, "still lying during the grace period"

    for _ in range(int(0.3 / DT)):
        world.set_body_geometry(empty)
        world.step(DT)
    assert not coin.lying
    assert abs(coin.spin) > 1.0, "tumble must resume"


def test_a_hop_off_the_surface_keeps_the_coin_flat_while_it_is_still_at_the_body():
    """Coins sliding down a shoulder hop off it and land again 1-2 frames later.
    They must stay flat through the hop; only a coin that really leaves the
    silhouette may tumble again."""
    def shelf_at(y0):
        a = np.zeros((H, W), np.float32)
        a[y0:240, 40:280] = 1.0
        return PersonMask(a)

    world = _world()
    coin = _one_coin(world)
    coin.body.position = (160, 60)
    coin.flip = 1.0
    coin.spin = 14.0
    for _ in range(int(1.0 / DT)):
        world.set_body_geometry(shelf_at(120))
        world.step(DT)
        if coin.touching:
            break
    for _ in range(int(0.25 / DT)):
        world.set_body_geometry(shelf_at(120))
        world.step(DT)
    assert coin.lying and abs(abs(math.cos(coin.flip)) - world.lie_flatness) < 0.02

    # the surface drops 6 px under the coin: it is airborne, within 1.6 radii
    for _ in range(int(0.2 / DT)):
        world.set_body_geometry(shelf_at(126))
        world.step(DT)
        assert coin.lying, "the hop must not end the lying state"
        assert abs(abs(math.cos(coin.flip)) - world.lie_flatness) < 0.02, "must stay lying through the hop"
        assert coin.spin == 0.0

    # now the body is gone: the coin is clear of the silhouette and tumbles
    for _ in range(int(0.4 / DT)):
        world.set_body_geometry(PersonMask(np.zeros((H, W), np.float32)))
        world.step(DT)
    assert not coin.lying and abs(coin.spin) > 1.0


def test_one_frame_contact_gaps_do_not_make_a_resting_coin_tumble():
    """Live-camera regression: the matte jitters every frame, so a coin on the
    shoulder loses contact for a frame at a time. Before hysteresis that made
    it flip edge-on and back several times a second."""
    a = np.zeros((H, W), np.float32)
    a[120:240, 40:280] = 1.0
    shelf = PersonMask(a)
    empty = PersonMask(np.zeros((H, W), np.float32))
    shifted = np.zeros((H, W), np.float32)
    shifted[122:240, 40:280] = 1.0          # outline moved 2 px
    shelf2 = PersonMask(shifted)

    world = _world()
    coin = _one_coin(world)
    coin.body.position = (160, 60)
    coin.flip = 1.2
    coin.spin = 14.0

    for _ in range(int(1.0 / DT)):          # let it land
        world.set_body_geometry(shelf)
        world.step(DT)
        if coin.touching:
            break
    assert coin.touching

    for _ in range(int(0.25 / DT)):         # settle flat first
        world.set_body_geometry(shelf)
        world.step(DT)
    assert abs(abs(math.cos(coin.flip)) - world.lie_flatness) < 0.02

    toggles = 0
    for i in range(int(1.0 / DT)):
        # the matte flickers: contact disappears for single frames
        world.set_body_geometry(empty if i % 2 else shelf2)
        world.step(DT)
        if not coin.lying:
            toggles += 1
        assert abs(abs(math.cos(coin.flip)) - world.lie_flatness) < 0.03, "must stay lying through the flicker"
        assert coin.spin == 0.0
    assert toggles == 0


def test_the_bottom_of_the_frame_is_not_a_floor():
    """The closed contour runs along the frame border where the matte is cut
    off; those border edges must not become collision geometry, or a coin
    falling beside the person lands on the bottom of the screen."""
    a = np.zeros((H, W), np.float32)
    a[150:240, 60:260] = 1.0                 # torso that runs off the bottom edge
    mask = PersonMask(a)

    world = _world(radius=8)
    world.set_body_geometry(mask)
    assert world._static, "the torso should still have a real outline"
    for s in world._static:
        assert not (s.a.y >= H - 2 and s.b.y >= H - 2), "bottom border became a floor"
        assert not (s.a.x <= 2 and s.b.x <= 2), "left border became a wall"

    # a coin falling beside the torso goes straight past the bottom
    coin = _one_coin(world)
    coin.body.position = (300, 60)
    coin.body.velocity = (0.0, 0.0)
    touched = False
    for _ in range(int(2.0 / DT)):
        world.step(DT)
        if coin.touching:
            touched = True
        if coin not in world.coins():
            break
    assert not touched, "coin touched something while falling beside the body"
    assert coin not in world.coins(), "coin must leave through the bottom, not stop on it"


def test_a_lying_coin_records_the_surface_normal_it_rests_on():
    """The pose drawn for a lying coin is squashed along the outward normal of
    the outline: straight up on a shoulder top, sideways against a flank."""
    a = np.zeros((H, W), np.float32)
    a[120:240, 40:280] = 1.0
    box = PersonMask(a)
    world = _world()
    coin = _one_coin(world)
    coin.body.position = (160, 100)
    coin.body.velocity = (0.0, 0.0)
    for _ in range(int(1.0 / DT)):
        world.set_body_geometry(box)
        world.step(DT)
        if coin.lying:
            break
    assert coin.lying
    for _ in range(20):                   # let the pose ease in (~settle_rate)
        world.set_body_geometry(box)
        world.step(DT)
    assert coin.ny < -0.95 and abs(coin.nx) < 0.2, f"top of a box should be an up normal, got {coin.nx, coin.ny}"
    assert abs(abs(math.cos(coin.flip)) - world.lie_flatness) < 0.02, "the lying pose must be eased in"

    nx, ny = world._outward_normal(295.0, 180.0, -5.0)   # beside the right flank
    assert nx > 0.9 and abs(ny) < 0.3, f"a flank normal should point sideways: {nx, ny}"
    nx, ny = world._outward_normal(20.0, 180.0, -5.0)    # beside the left flank
    assert nx < -0.9


def test_the_tumble_carries_on_from_the_lying_pose_without_a_pop():
    """A coin leaving the surface keeps its tumble phase: it must not pop
    from the thin lying ellipse back to a face-on circle."""
    a = np.zeros((H, W), np.float32)
    a[120:240, 40:280] = 1.0
    box = PersonMask(a)
    world = _world()
    coin = _one_coin(world)
    coin.body.position = (160, 60)
    for _ in range(int(1.0 / DT)):
        world.set_body_geometry(box)
        world.step(DT)
        if coin.lying:
            break
    for _ in range(int(0.2 / DT)):
        world.set_body_geometry(box)
        world.step(DT)
    coin.spin_hold = 2.0                  # slow tumble so one frame is measurable
    coin.precess_hold = 0.0
    k = world.lie_flatness
    empty = PersonMask(np.zeros((H, W), np.float32))
    for _ in range(int(0.4 / DT)):
        world.set_body_geometry(empty)
        world.step(DT)
        if not coin.lying:
            break
    assert not coin.lying
    assert abs(abs(math.cos(coin.flip)) - k) < 0.05, \
        f"tumble should start near the lying squash k={k}, got |cos|={abs(math.cos(coin.flip)):.2f}"


def test_a_coin_against_a_vertical_flank_does_not_lie_flat():
    """A flank is not a shelf: a coin touching a near-vertical side slides down
    it and tumbles, it does not lie flat on it."""
    a = np.zeros((H, W), np.float32)
    a[80:300, 200:240] = 1.0             # tall pillar, vertical right flank
    pillar = PersonMask(a)
    world = _world()
    coin = _one_coin(world)
    coin.body.position = (240.0 + coin.radius + 1.0, 120.0)
    coin.body.velocity = (-25.0, 0.0)     # drifts into the flank on the way down
    touched, lied = False, False
    for _ in range(int(1.0 / DT)):
        world.set_body_geometry(pillar)
        world.step(DT)
        touched = touched or coin.touching
        lied = lied or coin.lying
    assert touched, "the coin should brush the flank while falling"
    assert not lied, "a vertical flank must not hold a coin flat"


def test_a_coin_dropped_onto_a_lying_coin_stacks_instead_of_overlapping():
    """Coins are solid to each other: a coin dropped onto a lying coin rests on
    top of it (a stack), it does not pass through or merge into the same spot,
    and the lying coin under it is not knocked away."""
    a = np.zeros((H, W), np.float32)
    a[120:240, 40:280] = 1.0
    shelf = PersonMask(a)
    world = _world(radius=10)
    world.set_body_geometry(shelf)
    world.spawn_rate = 2.0
    world._acc = 2.0
    world.spawn(DT)
    world.spawn_rate = 0.0
    rest, drop = world.coins()[:2]
    rest.body.position = (160, 100)
    rest.body.velocity = (0.0, 0.0)
    for _ in range(int(1.0 / DT)):
        world.set_body_geometry(shelf)
        world.step(DT)
        if rest.lying:
            break
    for _ in range(20):                   # let the pose ease in
        world.step(DT)
    assert rest.lying
    x0, y0 = rest.body.position
    drop.body.position = (x0, 30)
    drop.body.velocity = (0.0, 0.0)
    for _ in range(20):                   # let it fall freely first
        world.set_body_geometry(shelf)
        world.step(DT)
    for _ in range(int(1.0 / DT)):
        world.set_body_geometry(shelf)
        world.step(DT)
    assert drop in world.coins() and drop.lying, "the dropped coin must land on the pile"
    assert drop.body.position.y < y0 - 1.5 * rest.radius, (
        f"the dropped coin did not stop on top of the lying one: y={drop.body.position.y:.1f}, "
        f"lying at {y0:.1f}")
    assert drop.stack_layer == 1, "the upper coin of a pile is layer 1"
    assert (drop.body.position - rest.body.position).length >= 0.95 * (rest.radius + drop.radius), \
        "coins of a pile must not overlap"
    assert abs(rest.body.position.x - x0) < 2.0 and abs(rest.body.position.y - y0) < 2.0, \
        "the lying coin was knocked by the coin stacking on it"


def test_an_airborne_coin_inside_the_silhouette_is_dropped():
    """Coins are drawn over the person only and there is no behind-the-body
    layer, so an airborne coin the outline moved over is removed instead of
    being shown in front of the body."""
    a = np.zeros((H, W), np.float32)
    a[40:235, 40:280] = 1.0
    mask = PersonMask(a)

    world = _world()
    coin = _one_coin(world)
    coin.body.position = (160, 120)          # deep inside the body
    coin.body.velocity = (0.0, 0.0)
    world.set_body_geometry(mask)
    world.step(DT)
    assert coin not in world.coins(), "an airborne coin inside the outline must be dropped"


def test_a_lying_coin_on_the_surface_is_not_dropped():
    """The drop applies to airborne coins inside the silhouette only; a coin
    touching the outline lies on it and must stay."""
    a = np.zeros((H, W), np.float32)
    a[120:240, 40:280] = 1.0
    mask = PersonMask(a)

    world = _world()
    world.set_body_geometry(mask)
    coin = _one_coin(world)
    coin.body.position = (160, 60)
    coin.body.velocity = (0.0, 0.0)
    for _ in range(int(1.0 / DT)):
        world.set_body_geometry(mask)
        world.step(DT)
    assert coin in world.coins() and coin.lying, "a coin resting on the surface stays"
    for _ in range(int(0.5 / DT)):
        world.set_body_geometry(mask)
        world.step(DT)
        assert coin in world.coins(), "a lying coin must not be dropped as 'inside'"


@pytest.mark.parametrize("dt", [DT, 1 / 30, 1 / 24, 1 / 20])
def test_a_fast_coin_does_not_tunnel_through_the_outline(dt):
    """The webcam delivers ~30 fps, so a falling coin travels further in one
    step than its radius and the discrete overlap test never saw the outline:
    14 of 38 drops went straight through a flat shelf at 1/30, 38 of 38 at
    1/24. The step is substepped so the fastest coin moves < 0.4 radius."""
    a = np.zeros((H, W), np.float32)
    a[120:240, 40:280] = 1.0
    mask = PersonMask(a)
    for x0 in (100.0, 160.0, 220.0):
        world = CoinWorld(W, H, radius=10.0, spawn_rate=0.0, max_coins=4)
        world.set_body_geometry(mask)
        world.spawn_rate = 1.0
        world._acc = 1.0
        world.spawn(dt)
        world.spawn_rate = 0.0
        coin = world.coins()[0]
        coin.body.position = (x0, -coin.radius)
        coin.body.velocity = (0.0, 0.0)
        for _ in range(int(2.5 / dt)):
            world.set_body_geometry(mask)
            world.step(dt)
            assert coin in world.coins(), "coin vanished (fell out of the frame)"
        assert coin.body.position.y < 120.0, "coin fell through the shelf"
        assert coin.lying and abs(math.cos(coin.flip)) - world.lie_flatness < 0.02, \
            "coin landed but was bounced off instead of lying flat"


def test_a_landing_coin_does_not_bounce_back_out():
    """A coin landing with a couple of px of penetration used to be reflected
    straight back out at its impact speed (310 px/s in, -323 px/s out)."""
    a = np.zeros((H, W), np.float32)
    a[120:240, 40:280] = 1.0
    mask = PersonMask(a)
    world = _world()
    world.set_body_geometry(mask)
    coin = _one_coin(world)
    coin.body.position = (160, 60)
    for _ in range(int(1.0 / DT)):
        world.set_body_geometry(mask)
        world.step(DT)
        if coin.touching:
            break
    assert coin.touching
    for _ in range(int(0.2 / DT)):
        world.set_body_geometry(mask)
        world.step(DT)
        assert coin.body.velocity.y < 50.0, "a lying coin must not be launched upward"
        assert coin.lying


def test_a_coin_landing_on_the_person_comes_to_rest():
    """With the gripping surface it rests instead of sliding off."""
    a = np.zeros((H, W), np.float32)
    a[120:240, 40:280] = 1.0
    mask = PersonMask(a)
    world = _world()
    world.set_body_geometry(mask)
    coin = _one_coin(world)
    coin.body.position = (160, 60)
    for _ in range(int(1.5 / DT)):
        world.set_body_geometry(mask)
        world.step(DT)
    assert coin.lying
    assert coin.body.velocity.length < 3.0, "a landed coin must settle, not slide"
    x0 = coin.body.position.x
    for _ in range(int(1.0 / DT)):
        world.set_body_geometry(mask)
        world.step(DT)
    assert abs(coin.body.position.x - x0) < 2.0, "a resting coin must stay put"


def test_a_resting_coin_keeps_its_pose_when_the_matte_jitters():
    """A live matte jitters a pixel or two every frame; the nearest outline
    segment under a resting coin flips between neighbours and used to swing the
    resting normal (and the drawn lie) by tens of degrees per frame."""
    def mask(dy, dx=0):
        a = np.zeros((H, W), np.float32)
        a[120 + dy:240, 40 + dx:280 + dx] = 1.0
        return PersonMask(a)

    world = _world()
    world.set_body_geometry(mask(0))
    coin = _one_coin(world)
    coin.body.position = (160, 60)
    for _ in range(int(1.5 / DT)):
        world.set_body_geometry(mask(0))
        world.step(DT)
    assert coin.lying and coin.body.velocity.length < 3.0
    nx, ny = coin.nx, coin.ny

    worst = 0.0
    for i in range(120):
        dy = 3 if (i // 3) % 2 else -3          # > geometry_eps: outline rebuilt
        world.set_body_geometry(mask(dy, dx=3 if (i // 2) % 2 else -3))
        world.step(DT)
        assert coin in world.coins()
        if coin.lying:
            worst = max(worst, math.hypot(coin.nx - nx, coin.ny - ny))
    assert worst < 0.05, f"resting normal drifted by {worst:.2f} under matte jitter"
