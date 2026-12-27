# Architecture

## The one fact that decides the design

Zoom does **not** expose its person-segmentation mask to third parties, and a
Zoom "virtual background" is a static image or looping video that has no
knowledge of your body. You cannot inject a live simulation into Zoom.

Therefore we build the entire composited frame ourselves and present it to
Zoom through a **virtual camera** (pyvirtualcam -> UnityCapture or OBS).
Zoom sees an ordinary webcam.

## Stage graph

    FrameSource      (capture.py)      webcam -> BGR frame
        |
    Segmenter        (segmentation.py) BGR -> PersonMask   [swappable backend]
        |
    MaskSmoother     (mask.py)         EMA to remove frame-to-frame jitter
        |
    Effect[]         (features/*)      update(dt, mask, frame); draw layers
        |
    Compositor       (compositor.py)   background -> behind -> person -> front
        |
    FrameSink        (output.py)       virtual camera / preview window

## The core / feature boundary

`dvcb.core` is feature-agnostic and **must not import `dvcb.features`**.
This is enforced by `tests/test_architecture.py`.

The core exposes exactly two things to a feature:

1. `EffectContext` — width, height, fps, and the effect's own config block.
2. `PersonMask`    — the smoothed alpha matte plus derived geometry
   (`heightfield()`, `contains()`, `normal_at()`).

A feature implements `core.effect.Effect`:

    setup(ctx)                       allocate resources once
    update(dt, mask, frame)          advance the simulation
    render_behind(frame, mask)       draw UNDER the person cutout
    render_front(frame, mask)        draw OVER the person cutout
    teardown()                       release resources

### The layer contract (why both behind and front exist)

Coins fall *behind* you but *land on* you, so naive ordering breaks:

- background -> coins -> person  hides every coin that touches you
- background -> person -> coins  draws coins over your face even when behind

A feature may therefore draw into **both** layers and move an object between
them at runtime. The coin feature renders falling coins in `render_behind` and
moves a coin to `render_front` only while it is *in contact* with the mask
(a coin resting on your shoulder is physically touching your front surface, so
drawing it over the person is correct). Contact is re-evaluated every step, so
a coin that merely brushes the silhouette mid-fall keeps tumbling behind you
and a coin that slides off goes back behind the person.

The person silhouette handed to collision is the **outline** of the matte
(`cv2.findContours` -> `approxPolyDP` -> a chain of `pymunk.Segment`), not a
per-column heightfield: a heightfield is a function y = f(x) and cannot
describe a raised arm, the gap between arm and torso, or any underside.

## Configuration: command line only

There is no config file. Every parameter is a `python -m dvcb` flag with a
default; see `python -m dvcb -h` and the README flag table.

## Features are resolved by name

`dvcb.features.registry` maps a name -> class. The CLI (`--effects`,
`--disable-effect`, `--opt`) selects and configures effects by name. `app.py`
(the composition root) imports the feature packages and builds them. The core
never sees a feature class.

To add a feature:

1. Create `src/dvcb/features/<name>/` with an `Effect` subclass.
2. Decorate it with `@register("<name>")`.
3. Import it from `src/dvcb/features/<name>/__init__.py`.
4. Done — the effect is registered and selectable via `--effects`.

No core file changes.

## Real-time budget (720p30 -> 33 ms/frame)

    capture + segmentation (RVM fp16, CUDA)   8-12 ms
    mask smoothing + geometry                 3-5  ms
    effect update (physics, ~100 coins)       1-3  ms
    render + composite                        5-10 ms
    ---------------------------------------------------
    total                                    ~20-30 ms

Rules that protect it:

- **Fixed physics timestep.** `space.step(dt)` with constant dt; never a
  variable dt. This is the #1 cause of unstable 2D physics.
- **Decouple the output clock.** A dedicated output thread pushes the latest
  completed frame on a steady cadence, so a physics/segmentation hiccup does
  not turn into Zoom stutter.
- **Downscale before matting.** Run the matte at 0.25-0.5 downsample; mask
  resolution barely affects physics quality but dominates cost.

## Virtual camera choice

See the comparison in the project discussion. Summary: prefer **UnityCapture**
(small, RGBA, multiple instances, MIT) over **OBS Virtual Camera** (bundled
with a ~500 MB suite, single instance, YUV 4:2:0). `pyvirtualcam` speaks both;
only the `--driver` flag changes. Windows 11 also has a first-party
`MFCreateVirtualCamera` API, but it requires a C++/COM media source.

## Persistence note

This project lives on the NAS at `Shared/Projects/dynamic_vcall_background`.
The agent container has no SMB mount; access is via the pysmb helper.
