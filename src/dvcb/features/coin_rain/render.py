"""Coin rendering: tumbling, lit coins.

Tier 1 + 2 of the vividness work.

Tier 1 - the coin is a TUMBLING DISC, not a rotating picture of a disc. A disc
spun about an in-plane axis projects to an ellipse whose major axis lies along
the spin axis with minor/major = |cos(flip)|; as |cos(flip)| -> 0 the coin
turns edge-on and only its milled thickness remains. Concentric-circle art
cannot show this (a rotated disc is the same disc), which is why the old coins
looked static while their bodies were spinning.

Tier 2 - both faces are procedurally baked with a real light model: a domed
normal, a diffuse term, a specular lobe, a rim light and engraved relief. The
specular lobe is also baked into a separate additive layer that is warped with
the coin, so highlights travel across the face as the coin turns and are
allowed to blow out to white.

Blending: gamma_correct=False (the default) uses the classic sRGB-space blend.
The linear-light path is implemented and available, but it measured ~4.7x the
blit cost for a difference visible only on the 1-2 px antialiased rim, so it is
opt-in rather than the default.

Everything here is feature-local: the core pipeline is untouched.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# sprite supersampling factor: bake large, downscale with INTER_AREA -> clean AA
_SS = 4

# sRGB <-> linear (pure gamma 2.2 approximation - close enough, and cheap)
_S2L = np.round((np.arange(256, dtype=np.float64) / 255.0) ** 2.2 * 65535.0).astype(np.uint16)
_L2S = np.round((np.arange(65536, dtype=np.float64) / 65535.0) ** (1.0 / 2.2) * 255.0).astype(np.uint8)

# light direction in the coin's local frame (upper-left, slightly toward camera)
_LIGHT = np.array([-0.42, -0.50, 0.76], dtype=np.float64)
_LIGHT /= np.linalg.norm(_LIGHT)
_VIEW = np.array([0.0, 0.0, 1.0])


class CoinRenderer:
    """Draws tumbling coins onto a BGR frame.

    Parameters
    ----------
    radius : float
        Coin radius in frame pixels.
    sprite_path : str | None
        Optional custom coin face (BGRA/BGR/gray). When given, both faces use
        it and the procedural shading is skipped - geometry still applies.
    thickness : float
        Coin thickness as a fraction of the radius: the floor on the projected
        minor axis, so an edge-on coin is a thin bar rather than nothing.
    dome : float
        0 = perfectly flat face (a struck coin), 1 = strong ball-like dome.
    specular, rim_light : float
        Strength of the specular lobe and the rim light.
    glint : float
        Additive highlight bleed, 0..1. 0 disables the extra layer entirely.
    gamma_correct : bool
        Blend in linear light instead of raw sRGB values (accurate, ~4.7x cost).
    base_rgb : tuple
        Face colour in RGB.
    """

    def __init__(self, radius: float = 22, sprite_path: str | None = None,
                 thickness: float = 0.10, specular: float = 0.9,
                 rim_light: float = 0.6, glint: float = 0.35,
                 gamma_correct: bool = False, dome: float = 0.3,
                 base_rgb: tuple[float, float, float] = (232, 168, 62)):
        self.radius = max(2.0, float(radius))
        self.thickness = float(min(max(thickness, 0.01), 0.6))
        self.specular = float(max(0.0, specular))
        self.rim_light = float(max(0.0, rim_light))
        self.glint = float(min(max(glint, 0.0), 1.0))
        self.gamma_correct = bool(gamma_correct)
        # 0 = perfectly flat face (a real struck coin), 1 = strong dome/ball look
        self.dome = float(min(max(dome, 0.0), 1.0))

        if sprite_path:
            sprite = cv2.imread(sprite_path, cv2.IMREAD_UNCHANGED)
            if sprite is None:
                raise ValueError(f"cannot read coin sprite: {sprite_path}")
            if sprite.ndim == 2:
                sprite = cv2.cvtColor(sprite, cv2.COLOR_GRAY2BGRA)
            elif sprite.shape[2] == 3:
                sprite = cv2.cvtColor(sprite, cv2.COLOR_BGR2BGRA)
            spec = self._spec_of(sprite)
            self._faces = {f: (sprite, self._glint_layer(spec)) for f in ("heads", "tails")}
        else:
            self._faces = {}
            for face in ("heads", "tails"):
                colour, spec = self._bake_face(base_rgb, face)
                self._faces[face] = (colour, self._glint_layer(spec))
        self._sprite_r = max(1.0, self._faces["heads"][0].shape[0] / 2.0)

    @staticmethod
    def _spec_of(sprite: np.ndarray) -> np.ndarray:
        """Specular map for a user-supplied sprite: its own highlights."""
        lum = sprite[..., :3].max(axis=2).astype(np.float32)
        return np.clip((lum - 205.0) / 50.0, 0.0, 1.0)

    def _glint_layer(self, spec: np.ndarray) -> np.ndarray:
        """Turn a 0..1 specular map into an additive uint8 layer."""
        if self.glint <= 0.0:
            return np.zeros(spec.shape, np.uint8)
        mask = np.clip((spec - 0.12) / 0.88, 0.0, 1.0) ** 0.75
        return np.clip(mask * 255.0 * self.glint * 1.9, 0, 255).astype(np.uint8)

    # ----------------------------------------------------------------- bake
    def _bake_face(self, base_rgb: tuple[float, float, float], face: str):
        """Render one coin face: (BGRA uint8, specular map 0..1)."""
        r = int(round(self.radius))
        R = r * _SS
        S = 2 * R
        # normalized disc coordinates
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float64)
        ux = (xx - (S - 1) / 2.0) / R
        uy = (yy - (S - 1) / 2.0) / R
        rad = np.hypot(ux, uy)

        relief = self._emblem(ux, uy, rad, face) + self._reeding(ux, uy, rad)

        # face normal: `dome` 0 = flat disc, 1 = strongly domed (ball-like)
        z = np.sqrt(np.clip(1.0 - self.dome * np.clip(rad, 0, 1) ** 2, 1e-6, 1.0))
        n = np.stack([ux, uy, z], axis=-1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        # relief tilts the surface normal along its gradient
        gy, gx = np.gradient(relief)
        n[..., 0] -= gx * 3.0
        n[..., 1] -= gy * 3.0
        n /= np.linalg.norm(n, axis=-1, keepdims=True)

        lam = np.clip(n @ _LIGHT, 0.0, 1.0)                       # diffuse
        half = _LIGHT + _VIEW
        half /= np.linalg.norm(half)
        spec = np.clip(n @ half, 0.0, 1.0) ** 42.0                # specular lobe

        base = np.array(base_rgb, dtype=np.float64)[::-1]         # -> BGR
        lit = base * (0.30 + 0.78 * lam[..., None])
        # engraved marks catch light: bright on the lit side, dark away from it
        lit *= (1.0 + 0.42 * relief * (0.35 + 0.65 * lam))[..., None]

        # rim light: a bright arc on the outer edge toward the light
        rim = np.clip((rad - 0.80) / 0.20, 0.0, 1.0) ** 1.6
        light_side = np.clip((ux * _LIGHT[0] + uy * _LIGHT[1]) / 0.7 * 0.5 + 0.5, 0.0, 1.0)
        lit += (rim * light_side * self.rim_light * 255.0)[..., None] * np.array([0.55, 0.80, 1.0])

        # the outer ring is the coin's milled edge: darker metal
        edge = np.clip((rad - 0.93) / 0.07, 0.0, 1.0)
        lit = (lit * (1.0 - 0.45 * edge)[..., None]
               + (edge * 26.0)[..., None] * np.array([0.35, 0.62, 1.0]))

        lit += (spec * self.specular * 255.0)[..., None] * np.array([0.72, 0.88, 1.0])

        alpha = np.clip((1.0 - rad) * R + 0.5, 0.0, 1.0)          # AA coverage
        rgba = np.clip(np.dstack([lit, alpha * 255.0]), 0, 255).astype(np.uint8)
        small = cv2.resize(rgba, (S // _SS, S // _SS), interpolation=cv2.INTER_AREA)
        spec_small = cv2.resize(np.clip(spec * self.specular, 0.0, 1.0).astype(np.float32),
                                (S // _SS, S // _SS), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(small), spec_small

    @staticmethod
    def _emblem(ux, uy, rad, face: str) -> np.ndarray:
        """Engraved face marks. Distinct per side so a flip is unmistakable."""
        out = np.zeros_like(rad)
        ang = np.arctan2(uy, ux)
        if face == "heads":
            # rosette: 8 spokes between 0.42 and 0.70 of the radius
            spokes = np.clip(1.0 - np.abs(rad - 0.56) / 0.15, 0.0, 1.0)
            teeth = np.clip(1.0 - np.abs(np.sin(4.0 * ang)) / 0.45, 0.0, 1.0)
            out += 0.55 * spokes * teeth
            out += 0.45 * np.clip(1.0 - np.abs(rad - 0.24) / 0.09, 0.0, 1.0)
        else:
            # tails: a ring of 12 studs plus an incised bar
            studs = np.clip(1.0 - np.abs(np.sin(6.0 * ang)) / 0.55, 0.0, 1.0)
            out += 0.55 * np.clip(1.0 - np.abs(rad - 0.58) / 0.10, 0.0, 1.0) * studs
            out -= 0.42 * (np.abs(uy) < 0.055) * (rad < 0.34)
            out += 0.30 * np.clip(1.0 - np.abs(rad - 0.26) / 0.05, 0.0, 1.0)
        return out

    @staticmethod
    def _reeding(ux, uy, rad) -> np.ndarray:
        """Milled edge ticks - they also make an in-plane spin legible."""
        ring = (rad > 0.955) & (rad <= 1.0)
        ang = np.arctan2(uy, ux)
        ticks = np.clip(1.0 - np.abs(np.sin(20.0 * ang)) / 0.5, 0.0, 1.0)
        return (ring * ticks * 0.55).astype(np.float64)

    # ----------------------------------------------------------------- draw
    def transform(self, flip: float, flip_axis: float, inplane: float) -> np.ndarray:
        """2x2 matrix mapping sprite pixels -> frame pixels for one coin.

        Rotation by `inplane` (the physics body angle), then the tumble squash
        about `flip_axis`: the disc's diameter along the axis is untouched, the
        perpendicular diameter scales by |cos(flip)| floored at `thickness`.
        """
        k = abs(math.cos(flip))
        m = max(k, self.thickness)
        a = flip_axis
        ca, sa = math.cos(a), math.sin(a)
        ct, st = math.cos(inplane), math.sin(inplane)
        rot_t = np.array([[ct, -st], [st, ct]])
        rot_a = np.array([[ca, -sa], [sa, ca]])
        squash = np.array([[1.0, 0.0], [0.0, m]])
        rot_b = np.array([[ca, sa], [-sa, ca]])
        # scale sprite pixels -> frame pixels
        scale = self.radius / self._sprite_r
        return (rot_a @ squash @ rot_b @ rot_t) * scale

    def draw(self, frame: np.ndarray, x: float, y: float,
             angle: float = 0.0, flip: float = 0.0, flip_axis: float = 0.0) -> None:
        """Draw one coin centred at (x, y)."""
        colour, glint_layer = self._faces["heads" if math.cos(flip) >= 0.0 else "tails"]
        A = self.transform(flip, flip_axis, angle)

        sh, sw = colour.shape[:2]
        # exact bounding box of the transformed sprite disc
        r = self._sprite_r
        hw = r * math.hypot(A[0, 0], A[0, 1])
        hh = r * math.hypot(A[1, 0], A[1, 1])
        pw = int(math.ceil(2.0 * hw)) + 2
        ph = int(math.ceil(2.0 * hh)) + 2
        if pw < 1 or ph < 1:
            return

        # patch-local matrix: sprite centre -> patch centre, then place at (x, y)
        centre = A @ np.array([sw / 2.0, sh / 2.0])
        local = np.array([[A[0, 0], A[0, 1], pw / 2.0 - centre[0]],
                          [A[1, 0], A[1, 1], ph / 2.0 - centre[1]]])
        patch = cv2.warpAffine(colour, local, (pw, ph), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        x0, y0 = int(round(x - pw / 2.0)), int(round(y - ph / 2.0))
        self._blit(frame, patch, x0, y0)

        if self.glint > 0.0:
            glint = cv2.warpAffine(glint_layer, local, (pw, ph), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            self._add_glint(frame, glint, x0, y0)

    # ---------------------------------------------------------------- blend
    @staticmethod
    def _roi(shape, patch, x0, y0):
        fh, fw = shape[:2]
        ph, pw = patch.shape[:2]
        xs, ys = max(0, x0), max(0, y0)
        xe, ye = min(fw, x0 + pw), min(fh, y0 + ph)
        if xe <= xs or ye <= ys:
            return None
        return (slice(ys, ye), slice(xs, xe),
                slice(ys - y0, ye - y0), slice(xs - x0, xe - x0))

    def _add_glint(self, frame: np.ndarray, glint: np.ndarray, x0: int, y0: int) -> None:
        """Additive highlight pass. Saturates to white, which is the point."""
        roi = self._roi(frame.shape, glint, x0, y0)
        if roi is None:
            return
        ys, xs, pys, pxs = roi
        g = glint[pys, pxs]
        if not g.any():
            return
        dst = frame[ys, xs]
        cv2.add(dst, cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), dst)

    def _blit(self, frame: np.ndarray, patch: np.ndarray, x0: int, y0: int) -> None:
        """Alpha-composite one sprite patch onto the frame."""
        roi = self._roi(frame.shape, patch, x0, y0)
        if roi is None:
            return
        ys, xs, pys, pxs = roi
        p = patch[pys, pxs]
        dst = frame[ys, xs]

        if not self.gamma_correct:
            # classic sRGB-space blend: ~29 us per 52x52 patch
            a = p[..., 3:4].astype(np.float32) / 255.0
            dst[:] = (p[..., :3].astype(np.float32) * a
                      + dst.astype(np.float32) * (1.0 - a)).astype(np.uint8)
            return

        # linear-light blend: accurate, ~4.7x the cost, opt-in
        ai = p[..., 3:4].astype(np.uint32)
        src_lin = _S2L[p[..., :3]].astype(np.uint32)
        dst_lin = _S2L[dst].astype(np.uint32)
        out = (src_lin * ai + dst_lin * (255 - ai)) // 255
        dst[:] = _L2S[np.clip(out, 0, 65535).astype(np.uint16)]
