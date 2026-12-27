"""Coin rendering: per-coin variant, depth, contact shadow, milled edge.

Tier 1 + 2 built a tumble you can see and a metal you can read. Both were
properties of ONE pair of sprites, so a dense rain was a grid of identical
stamps: same size, same highlight, same brightness, nothing holding the coins
off the shirt.

Tier 3 - every coin is now a slightly different object:

  * variants   an atlas of baked faces (per-variant light azimuth, metal tint
               and emblem rotation), chosen per coin at spawn;
  * size       the coin's own radius drives the transform (physics varies it);
  * depth      z in 0..1 -> a little scale + a little darkening, and the effect
               draws far coins first;
  * shadow     a soft contact shadow offset away from the light, which is what
               makes a coin sitting on a shoulder read as being ON the shirt;
  * edge       a coin turned past edge-on shows a milled rim sprite (capsule
               with reeding and a specular streak) instead of a squashed face.

Sprites are premultiplied alpha so they can be resampled with INTER_LINEAR and
composited as dst = src + dst * (1 - a) without dark halos.

Blending: gamma_correct=False (default) uses the classic sRGB-space blend; the
linear-light path is opt-in because it measured ~4.7x the blit cost for a
difference visible only on the 1-2 px antialiased rim.

Everything here is feature-local: the core pipeline is untouched.
"""
from __future__ import annotations

import math
import random

import cv2
import numpy as np

# sprite supersampling factor: bake large, downscale with INTER_AREA -> clean AA
_SS = 4

# sRGB <-> linear (pure gamma 2.2 approximation - close enough, and cheap)
_S2L = np.round((np.arange(256, dtype=np.float64) / 255.0) ** 2.2 * 65535.0).astype(np.uint16)
_L2S = np.round((np.arange(65536, dtype=np.float64) / 65535.0) ** (1.0 / 2.2) * 255.0).astype(np.uint8)

# direction towards the light, screen coords (x right, y down, z out of screen)
_LIGHT = np.array([-0.42, -0.50, 0.76], dtype=np.float64)
_LIGHT /= np.linalg.norm(_LIGHT)
_VIEW = np.array([0.0, 0.0, 1.0])


class CoinRenderer:
    """Draws coins onto a BGR frame.

    Parameters
    ----------
    radius : float
        Nominal coin radius in frame pixels (per-coin radius comes from physics).
    thickness : float
        Coin thickness as a fraction of the radius: floor on the projected minor
        axis and the height of the milled-edge sprite.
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
    variants : int
        How many baked coin "types" to choose from.
    shadow : float
        Contact-shadow strength, 0 disables it.
    depth_shade : float
        How much a far coin (z=0) is darkened relative to a near one (z=1).
    """

    def __init__(self, radius: float = 22, thickness: float = 0.10,
                 specular: float = 0.9, rim_light: float = 0.6,
                 glint: float = 0.35, gamma_correct: bool = False,
                 dome: float = 0.3,
                 base_rgb: tuple[float, float, float] = (232, 168, 62),
                 variants: int = 6, shadow: float = 0.45,
                 depth_shade: float = 0.18, edge_highlight: float = 0.6):
        self.radius = max(2.0, float(radius))
        self.thickness = float(min(max(thickness, 0.02), 0.6))
        self.specular = float(max(0.0, specular))
        self.rim_light = float(max(0.0, rim_light))
        self.glint = float(min(max(glint, 0.0), 1.0))
        self.gamma_correct = bool(gamma_correct)
        self.dome = float(min(max(dome, 0.0), 1.0))
        self.base_rgb = tuple(float(c) for c in base_rgb)
        self.variants = int(max(1, variants))
        self.shadow = float(min(max(shadow, 0.0), 1.0))
        self.depth_shade = float(min(max(depth_shade, 0.0), 0.8))
        self.edge_highlight = float(max(0.0, edge_highlight))

        # Sprite pixels are baked slightly larger than the nominal radius so
        # every coin is drawn with a DOWNscale (crisp), never an upscale.
        self._sprite_r = self.radius * 1.25
        self._sprite_px = int(round(2.0 * self._sprite_r))

        self._tables = [self._bake_variant(k) for k in range(self.variants)]
        self._edge = self._bake_edge()
        self._shadow = self._bake_shadow()

    # ----------------------------------------------------------------- bake
    def _bake_face(self, bgr, face: str, light: np.ndarray, rot: float) -> dict:
        """Render one coin face: premultiplied BGRA + additive glint layer."""
        R = self._sprite_r
        n = int(round(2.0 * R * _SS))
        n += n % 2
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
        c = (n - 1) / 2.0
        ux = (xx - c) / (R * _SS)
        uy = (yy - c) / (R * _SS)
        rad = np.hypot(ux, uy)

        relief = self._emblem(ux, uy, rad, face, rot) + self._reeding(ux, uy, rad)

        z = np.sqrt(np.clip(1.0 - self.dome * np.clip(rad, 0.0, 1.0) ** 2, 1e-6, 1.0))
        nrm = np.stack([ux, uy, z], axis=-1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        gy, gx = np.gradient(relief)
        nrm[..., 0] -= gx * 3.0
        nrm[..., 1] -= gy * 3.0
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)

        lam = np.clip(nrm @ light, 0.0, 1.0)
        half = light + _VIEW
        half /= np.linalg.norm(half)
        spec = np.clip(nrm @ half, 0.0, 1.0) ** 42.0

        base = np.array(bgr, dtype=np.float64)
        lit = base * (0.30 + 0.78 * lam[..., None])
        # engraved marks catch light: bright on the lit side, dark away from it
        lit *= (1.0 + 0.42 * relief * (0.35 + 0.65 * lam))[..., None]

        # rim light: a bright arc on the outer edge toward the light
        rim = np.clip((rad - 0.80) / 0.20, 0.0, 1.0) ** 1.6
        light_side = np.clip((ux * light[0] + uy * light[1]) / 0.7 * 0.5 + 0.5, 0.0, 1.0)
        lit += (rim * light_side * self.rim_light * 255.0)[..., None] * np.array([0.55, 0.80, 1.0])

        # outer ring is the coin's milled edge: darker metal
        edge = np.clip((rad - 0.93) / 0.07, 0.0, 1.0)
        lit = (lit * (1.0 - 0.45 * edge)[..., None]
               + (edge * 26.0)[..., None] * np.array([0.35, 0.62, 1.0]))

        lit += (spec * self.specular * 255.0)[..., None] * np.array([0.72, 0.88, 1.0])
        lit = np.clip(lit, 0.0, 255.0)

        alpha = np.clip((1.0 - rad) * R * _SS + 0.5, 0.0, 1.0)
        tw = self._sprite_px
        pm = cv2.resize(lit * alpha[..., None], (tw, tw), interpolation=cv2.INTER_AREA)
        a = cv2.resize(alpha, (tw, tw), interpolation=cv2.INTER_AREA)
        bgra = np.ascontiguousarray(np.clip(np.dstack([pm, a * 255.0]), 0.0, 255.0).astype(np.uint8))

        glint = None
        if self.glint > 0.0:
            g = (spec * self.specular).astype(np.float32)
            mask = np.clip((g - 0.12) / 0.88, 0.0, 1.0) ** 0.75 * self.glint * 1.9
            # never leak past the rim: spec is defined over the whole square,
            # and an unmasked glint leaves a visible square halo around a coin
            mask *= np.clip((1.12 - rad) * 5.0, 0.0, 1.0)
            g_ds = cv2.resize(np.clip(mask, 0.0, 1.0), (tw, tw), interpolation=cv2.INTER_AREA)
            glint = np.clip(g_ds * 255.0, 0.0, 255.0).astype(np.uint8)
        return {"bgra": bgra, "glint": glint}

    def _bake_variant(self, k: int) -> dict:
        """One coin 'type': light azimuth, metal tint and emblem rotation."""
        rng = random.Random(0x5EED + 7919 * k)
        az = rng.uniform(-0.32, 0.32)
        ca, sa = math.cos(az), math.sin(az)
        light = np.array([_LIGHT[0] * ca - _LIGHT[1] * sa,
                          _LIGHT[0] * sa + _LIGHT[1] * ca,
                          _LIGHT[2]], dtype=np.float64)
        light /= np.linalg.norm(light)

        gain = rng.uniform(0.90, 1.08)
        warm = rng.uniform(-0.10, 0.12)            # + = warmer (more R, less B)
        r, g, b = self.base_rgb
        bgr = (b * gain * (1.0 - warm), g * gain, r * gain * (1.0 + warm))

        rot = rng.uniform(0.0, math.pi * 2.0)
        return {"heads": self._bake_face(bgr, "heads", light, rot),
                "tails": self._bake_face(bgr, "tails", light, rot)}

    def _bake_edge(self) -> dict:
        """Milled rim seen edge-on: a capsule with reeding, lit from above."""
        R = self._sprite_r
        n = int(round(2.0 * R * _SS))
        n += n % 2
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
        c = (n - 1) / 2.0
        ux = (xx - c) / (R * _SS)
        uy = (yy - c) / (R * _SS)

        th = self.thickness                       # half-height, radius units
        qx = np.abs(ux) - (1.0 - th)
        qy = np.abs(uy)
        d = np.hypot(np.maximum(qx, 0.0), qy) + np.minimum(np.maximum(qx, qy), 0.0) - th
        cov = np.clip(0.5 - d * (R * _SS), 0.0, 1.0)

        teeth = 0.5 + 0.5 * np.cos(ux * 2.0 * math.pi * 18.0)
        v = np.clip(uy / th, -1.0, 1.0)           # -1 = top, +1 = bottom
        k = 0.55 + 0.45 * (1.0 - (v + 1.0) * 0.5)

        base = np.array(self.base_rgb[::-1], dtype=np.float64)
        col = base[None, None, :] * (0.45 + 0.55 * k)[..., None] * (0.86 + 0.14 * teeth)[..., None]
        streak = np.exp(-((v + 0.72) ** 2) / 0.02) * self.edge_highlight
        col += (base * 0.6 + 150.0)[None, None, :] * (streak * 0.5)[..., None]
        col = np.clip(col, 0.0, 255.0)

        tw = self._sprite_px
        pm = cv2.resize(col * cov[..., None], (tw, tw), interpolation=cv2.INTER_AREA)
        a = cv2.resize(cov, (tw, tw), interpolation=cv2.INTER_AREA)
        return {"bgra": np.ascontiguousarray(np.clip(np.dstack([pm, a * 255.0]), 0.0, 255.0).astype(np.uint8)),
                "glint": None}

    def _bake_shadow(self) -> np.ndarray:
        n = max(8, self._sprite_px)
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        c = (n - 1) * 0.5
        ux = (xx - c) / (n * 0.5)
        uy = (yy - c) / (n * 0.5)
        a = np.clip(1.0 - np.hypot(ux, uy), 0.0, 1.0) ** 1.7
        return (a * 255.0).astype(np.uint8)

    @staticmethod
    def _emblem(ux, uy, rad, face: str, rot: float = 0.0) -> np.ndarray:
        """Engraved face marks. Distinct per side so a flip is unmistakable."""
        out = np.zeros_like(rad)
        c, s = math.cos(rot), math.sin(rot)
        px = ux * c + uy * s
        py = -ux * s + uy * c
        ang = np.arctan2(py, px)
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
            out -= 0.42 * (np.abs(py) < 0.055) * (rad < 0.34)
            out += 0.30 * np.clip(1.0 - np.abs(rad - 0.26) / 0.05, 0.0, 1.0)
        return out

    @staticmethod
    def _reeding(ux, uy, rad) -> np.ndarray:
        """Milled edge ticks - they also make an in-plane spin legible."""
        ring = (rad > 0.955) & (rad <= 1.0)
        ang = np.arctan2(uy, ux)
        ticks = np.clip(1.0 - np.abs(np.sin(20.0 * ang)) / 0.5, 0.0, 1.0)
        return (ring * ticks * 0.55).astype(np.float64)

    # ------------------------------------------------------------ transforms
    def transform(self, flip: float, flip_axis: float, inplane: float,
                  radius: float | None = None, depth: float = 1.0) -> np.ndarray:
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
        r = self.radius if radius is None else float(radius)
        scale = (r / self._sprite_r) * depth
        return (rot_a @ squash @ rot_b @ rot_t) * scale

    def edge_transform(self, flip_axis: float, radius: float | None = None,
                       depth: float = 1.0) -> np.ndarray:
        """The edge sprite is already a thin bar: only orient it (and rotate
        it about its centre the same way the squashed face would be)."""
        a = flip_axis
        ca, sa = math.cos(a), math.sin(a)
        r = self.radius if radius is None else float(radius)
        return np.array([[ca, -sa], [sa, ca]]) * ((r / self._sprite_r) * depth)

    @staticmethod
    def _warp(img: np.ndarray, A: np.ndarray, x: float, y: float):
        """Warp a sprite by A (sprite px -> frame px) centred at (x, y)."""
        sh, sw = img.shape[:2]
        cx, cy = sw * 0.5, sh * 0.5
        corners = np.array([[-cx, -cy], [sw - cx, -cy], [sw - cx, sh - cy], [-cx, sh - cy]],
                           dtype=np.float64)
        t = corners @ A.T + np.array([x, y])
        x0 = int(math.floor(t[:, 0].min()))
        y0 = int(math.floor(t[:, 1].min()))
        pw = int(math.ceil(t[:, 0].max())) - x0
        ph = int(math.ceil(t[:, 1].max())) - y0
        if pw < 1 or ph < 1:
            return None, 0, 0
        M = np.array([[A[0, 0], A[0, 1], x - (A[0, 0] * cx + A[0, 1] * cy) - x0],
                      [A[1, 0], A[1, 1], y - (A[1, 0] * cx + A[1, 1] * cy) - y0]],
                     dtype=np.float32)
        border = 0 if img.ndim == 2 else ((0, 0, 0, 0) if img.shape[2] == 4 else (0, 0, 0))
        patch = cv2.warpAffine(img, M, (pw, ph), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=border)
        return patch, x0, y0

    # ---------------------------------------------------------------- curves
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

    def _blit(self, frame: np.ndarray, patch: np.ndarray, x0: int, y0: int,
              shade: float = 1.0) -> None:
        """Composite one premultiplied sprite patch onto the frame."""
        roi = self._roi(frame.shape, patch, x0, y0)
        if roi is None:
            return
        ys, xs, pys, pxs = roi
        p = patch[pys, pxs]
        dst = frame[ys, xs]

        if not self.gamma_correct:
            a = p[..., 3:4].astype(np.float32) * (1.0 / 255.0)
            src = p[..., :3].astype(np.float32)
            if shade != 1.0:
                src = src * shade
            dst[:] = np.clip(src + dst.astype(np.float32) * (1.0 - a), 0.0, 255.0).astype(np.uint8)
            return

        # linear-light blend: accurate, ~4.7x the cost, opt-in
        ai = p[..., 3:4].astype(np.uint32)
        src_lin = _S2L[p[..., :3]].astype(np.uint32)
        dst_lin = _S2L[dst].astype(np.uint32)
        out = src_lin + (dst_lin * (255 - ai)) // 255
        dst[:] = _L2S[np.clip(out, 0, 65535).astype(np.uint16)]

    def _add_glint(self, frame: np.ndarray, glint: np.ndarray, x0: int, y0: int,
                   shade: float = 1.0) -> None:
        """Additive highlight pass. Saturates to white, which is the point."""
        roi = self._roi(frame.shape, glint, x0, y0)
        if roi is None:
            return
        ys, xs, pys, pxs = roi
        g = glint[pys, pxs]
        if not g.any():
            return
        dst = frame[ys, xs]
        if shade != 1.0:
            g = np.clip(g.astype(np.float32) * shade, 0.0, 255.0).astype(np.uint8)
        cv2.add(dst, cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), dst)

    def _draw_shadow(self, frame: np.ndarray, x: float, y: float,
                     radius: float, depth: float) -> None:
        scale = (radius * 1.55 * depth) / (self._shadow.shape[0] * 0.5)
        ox = -_LIGHT[0] * radius * 0.55 * depth
        oy = -_LIGHT[1] * radius * 0.55 * depth
        A = np.array([[scale, 0.0], [0.0, scale]], dtype=np.float64)
        patch, x0, y0 = self._warp(self._shadow, A, x + ox, y + oy)
        if patch is None:
            return
        roi = self._roi(frame.shape, patch, x0, y0)
        if roi is None:
            return
        ys, xs, pys, pxs = roi
        a = patch[pys, pxs].astype(np.float32) * (self.shadow / 255.0)
        dst = frame[ys, xs]
        dst[:] = (dst.astype(np.float32) * (1.0 - a[..., None])).astype(np.uint8)

    # ----------------------------------------------------------------- draw
    def draw(self, frame: np.ndarray, x: float, y: float,
             angle: float = 0.0, flip: float = 0.0, flip_axis: float = 0.0,
             radius: float | None = None, variant: int = 0, z: float = 1.0) -> None:
        """Draw one coin centred at (x, y)."""
        r = self.radius if radius is None else float(radius)
        z = float(min(max(z, 0.0), 1.0))
        depth = 0.86 + 0.28 * z
        shade = 1.0 - self.depth_shade * (1.0 - z)

        if self.shadow > 0.0:
            self._draw_shadow(frame, x, y, r, depth)

        if abs(math.cos(flip)) <= self.thickness:
            sprite = self._edge
            A = self.edge_transform(flip_axis, r, depth)
        else:
            tables = self._tables[int(variant) % self.variants]
            sprite = tables["heads"] if math.cos(flip) >= 0.0 else tables["tails"]
            A = self.transform(flip, flip_axis, angle, r, depth)

        patch, x0, y0 = self._warp(sprite["bgra"], A, x, y)
        if patch is not None:
            self._blit(frame, patch, x0, y0, shade)
        glint = sprite.get("glint")
        if glint is not None and self.glint > 0.0:
            gp, gx0, gy0 = self._warp(glint, A, x, y)
            if gp is not None:
                self._add_glint(frame, gp, gx0, gy0, shade)
