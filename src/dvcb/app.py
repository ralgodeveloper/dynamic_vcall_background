"""Composition root. There is NO config file — every parameter is a CLI flag.

This is the ONLY module that imports both dvcb.core and dvcb.features. It parses
the command line, builds the stages, resolves effects by name, and runs.

    python -m dvcb                              # preview window
    python -m dvcb --virtualcam --background blur
    python -m dvcb --segmenter rvm --effects coin_rain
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

MODELS_DIR = "models"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dvcb", description="dynamic vcall background")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--camera", type=int, default=0, help="webcam index")

    p.add_argument("--segmenter", default="mediapipe",
                   choices=["mediapipe", "rvm"],
                   help="person matte backend; rvm needs onnxruntime (GPL-3.0 model)")
    p.add_argument("--matte-refine", type=float, default=1.0,
                   help="edge-aware matte refinement strength, 0-1 (0 = off)")

    p.add_argument("--virtualcam", action="store_true",
                   help="feed the virtual camera instead of a preview window")

    p.add_argument("--background", default="keep",
                   choices=["keep", "blur", "replace"],
                   help="background mode (default: keep)")
    p.add_argument("--background-image", default=None)
    p.add_argument("--blur-sigma", type=float, default=10.0)

    p.add_argument("--effects", default=None,
                   help="comma list of effect names to enable (default: all registered)")
    p.add_argument("--list-effects", action="store_true",
                   help="print registered effect names and exit")
    return p


def build_cfg(args) -> dict:
    """Translate CLI args into the nested dict the core builders expect."""
    return {
        "pipeline": {"width": args.width, "height": args.height},
        "capture": {"device": args.camera, "backend": "auto"},
        "models": {"dir": MODELS_DIR, "auto_download": True},
        "segmentation": {
            "segmenter": args.segmenter,
            "refine": args.matte_refine,
            "mediapipe": {"model_path": None, "model": "mediapipe_selfie"},
            "rvm": {"model_path": None, "downsample_ratio": 0.0, "max_dim": 640},
        },
        "output": {
            "backend": "virtualcam" if args.virtualcam else "preview",
        },
        "compositor": {
            "background": args.background,
            "background_image": args.background_image,
            "blur_sigma": args.blur_sigma,
        },
    }


def build_effects(args):
    """Resolve effects by name from the CLI."""
    available = registry.available()
    if args.effects:
        names = [n.strip() for n in args.effects.split(",") if n.strip()]
        unknown = [n for n in names if n not in available]
        if unknown:
            raise SystemExit(f"unknown effect(s): {unknown}; available: {available}")
    else:
        names = available
    return [registry.build(name, {}) for name in names]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # Subcommand: doctor (preflight, no camera needed)
    if argv and argv[0] == "doctor":
        from .core import diagnostics
        return diagnostics.report({"models": {"dir": MODELS_DIR}})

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

    source = build_source(cfg)
    fps = getattr(source, "fps", 30.0)

    pipeline = Pipeline(
        source=source,
        segmenter=build_segmenter(cfg),
        effects=build_effects(args),
        compositor=compositor,
        sink=build_sink(cfg, fps),
        clock=FrameClock(fps),
        refine=cfg["segmentation"]["refine"],
    )
    try:
        pipeline.setup()
        pipeline.run()
    finally:
        pipeline.teardown()
    return 0
