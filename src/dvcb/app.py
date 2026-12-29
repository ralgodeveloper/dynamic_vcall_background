"""Composition root. There is NO config file — every parameter is a CLI flag.

This is the ONLY module that imports both dvcb.core and dvcb.features. It parses
the command line, builds the stages, resolves effects by name, and runs.

    python -m dvcb --preview
    python -m dvcb --output virtualcam --background blur --blur-sigma 10
    python -m dvcb --effects coin_rain --opt coin_rain.spawn_rate=10
    python -m dvcb doctor
"""
from __future__ import annotations

import argparse
import sys

from .core.capture import build_source
from .core.clock import FrameClock
from .core.compositor import BackgroundPolicy, Compositor
from .core.output import build_sink
from .core.pipeline import Pipeline
from .core.segmentation import build_segmenter
from .features import registry


def _coerce(value: str):
    """Turn a CLI string into int/float/bool/None where it clearly is one."""
    low = value.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dvcb", description="dynamic vcall background")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=60.0)

    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--capture-backend", default="auto",
                   choices=["auto", "dshow", "msmf"])

    p.add_argument("--smoothing", type=float, default=0.5,
                   help="alpha-matte EMA smoothing, 0-1")
    p.add_argument("--matte-refine", type=float, default=1.0,
                   help="edge-aware matte refinement strength, 0-1 (0 = off)")
    p.add_argument("--mask-hysteresis", type=float, default=0.06,
                   help="silhouette hysteresis half-band, 0 = plain threshold")
    p.add_argument("--no-mask-clean", action="store_true",
                   help="keep specks and small holes in the matte")
    p.add_argument("--no-motion-smoothing", action="store_true",
                   help="use the plain EMA instead of motion-adaptive smoothing")
    p.add_argument("--matte-max-dim", type=int, default=640,
                   help="long-side resolution cap for matte refinement (0 = frame)")

    p.add_argument("--models-dir", default="models", help="model cache directory")
    p.add_argument("--no-auto-download", action="store_true",
                   help="never fetch a missing model automatically")

    p.add_argument("--output", default="preview", choices=["preview", "virtualcam"])
    p.add_argument("--preview", action="store_true",
                   help="alias for --output preview")
    p.add_argument("--driver", default="unitycapture",
                   choices=["unitycapture", "obs"])
    p.add_argument("--vcam-device", default=None,
                   help="virtual camera device name (default: driver-specific)")

    p.add_argument("--background", default="keep",
                   choices=["keep", "blur", "replace"],
                   help="background mode (default: keep)")
    p.add_argument("--background-image", default=None)
    p.add_argument("--blur-sigma", type=float, default=10.0)

    p.add_argument("--effects", default=None,
                   help="comma list of effect names to enable (default: all registered)")
    p.add_argument("--disable-effect", action="append", default=[],
                   metavar="NAME", help="disable one effect (repeatable)")
    p.add_argument("--opt", action="append", default=[],
                   metavar="EFFECT.KEY=VALUE",
                   help="override an effect config value (repeatable)")
    p.add_argument("--list-effects", action="store_true",
                   help="print registered effect names and exit")
    return p


def build_cfg(args) -> dict:
    """Translate CLI args into the nested dict the core builders expect."""
    return {
        "pipeline": {"width": args.width, "height": args.height, "fps": args.fps},
        "capture": {"device": args.camera, "backend": args.capture_backend},
        "models": {"dir": args.models_dir,
                   "auto_download": not args.no_auto_download},
        "segmentation": {
            "smoothing": args.smoothing,
            "refine": args.matte_refine,
            "hysteresis": args.mask_hysteresis,
            "clean": not args.no_mask_clean,
            "motion_adaptive": not args.no_motion_smoothing,
            "max_dim": args.matte_max_dim,
            "mediapipe": {"model_path": None, "model": "mediapipe_selfie"},
        },
        "output": {
            "backend": "preview" if args.preview else args.output,
            "virtualcam": {"driver": args.driver, "device": args.vcam_device},
        },
        "compositor": {
            "background": args.background,
            "background_image": args.background_image,
            "blur_sigma": args.blur_sigma,
        },
    }


def build_effects(args):
    """Resolve effects by name from the CLI and merge --opt overrides."""
    available = registry.available()
    if args.effects:
        names = [n.strip() for n in args.effects.split(",") if n.strip()]
        unknown = [n for n in names if n not in available]
        if unknown:
            raise SystemExit(f"unknown effect(s): {unknown}; available: {available}")
    else:
        names = available

    disabled = set(args.disable_effect or [])
    opt_map: dict[str, dict] = {}
    for item in args.opt:
        key, sep, value = item.partition("=")
        if not sep or "." not in key:
            raise SystemExit(f"--opt expects EFFECT.KEY=VALUE, got {item!r}")
        eff, _, name = key.partition(".")
        opt_map.setdefault(eff, {})[name] = _coerce(value)

    out = []
    for name in names:
        if name in disabled:
            continue
        out.append(registry.build(name, opt_map.get(name, {})))
    return out


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # Subcommand: doctor (preflight, no camera needed)
    if argv and argv[0] == "doctor":
        from .core import diagnostics
        p = argparse.ArgumentParser(prog="dvcb doctor")
        p.add_argument("--models-dir", default="models")
        dargs, _ = p.parse_known_args(argv[1:])
        return diagnostics.report({"models": {"dir": dargs.models_dir}})

    args = build_parser().parse_args(argv)

    if args.list_effects:
        print("\n".join(registry.available()))
        return 0

    cfg = build_cfg(args)
    comp = cfg["compositor"]
    compositor = Compositor(BackgroundPolicy(
        mode=comp["background"], image=comp["background_image"],
        blur_sigma=comp["blur_sigma"],
    ))

    pipeline = Pipeline(
        source=build_source(cfg),
        segmenter=build_segmenter(cfg),
        effects=build_effects(args),
        compositor=compositor,
        sink=build_sink(cfg, preview=args.preview),
        clock=FrameClock(cfg["pipeline"]["fps"]),
        smoothing=cfg["segmentation"]["smoothing"],
        refine=cfg["segmentation"]["refine"],
        clean=cfg["segmentation"]["clean"],
        hysteresis=cfg["segmentation"]["hysteresis"],
        motion_adaptive=cfg["segmentation"]["motion_adaptive"],
        matte_max_dim=cfg["segmentation"]["max_dim"],
    )
    try:
        pipeline.setup()
        pipeline.run()
    finally:
        pipeline.teardown()
    return 0
