"""The slimmed-down CLI: what is exposed, what was cut, and driver auto-pick."""
import sys
import types

import pytest

from dvcb.app import build_cfg, build_effects, build_parser
from dvcb.core import output


def parse(*argv):
    return build_parser().parse_args(list(argv))


def test_parser_defaults():
    a = parse()
    assert (a.width, a.height, a.camera) == (1280, 720, 0)
    assert a.segmenter == "mediapipe"
    assert a.matte_refine == 1.0
    assert a.virtualcam is False
    assert a.background == "keep"
    assert a.background_image is None
    assert a.blur_sigma == 10.0
    assert a.effects is None and a.list_effects is False


@pytest.mark.parametrize("flag", [
    "--preview", "--output", "--driver", "--vcam-device", "--fps",
    "--capture-backend", "--smoothing", "--models-dir", "--no-auto-download",
    "--opt", "--disable-effect",
])
def test_cut_flags_are_gone(flag):
    with pytest.raises(SystemExit):
        parse(flag)


def test_defaults_to_the_preview_window_and_virtualcam_switches_it():
    assert build_cfg(parse())["output"]["backend"] == "preview"
    assert build_cfg(parse("--virtualcam"))["output"]["backend"] == "virtualcam"


def test_build_cfg_has_no_fps_smoothing_or_model_overrides():
    cfg = build_cfg(parse("--segmenter", "rvm", "--matte-refine", "0.25"))
    assert cfg["pipeline"] == {"width": 1280, "height": 720}
    assert cfg["capture"] == {"device": 0, "backend": "auto"}
    assert cfg["models"] == {"dir": "models", "auto_download": True}
    seg = cfg["segmentation"]
    assert seg["segmenter"] == "rvm" and seg["refine"] == 0.25
    assert "smoothing" not in seg
    assert cfg["compositor"] == {"background": "keep",
                                 "background_image": None,
                                 "blur_sigma": 10.0}


def test_build_effects_resolves_names_and_rejects_unknown():
    effs = build_effects(parse("--effects", "coin_rain"))
    assert [type(e).__name__ for e in effs] == ["CoinRainEffect"]
    assert build_effects(parse("--effects", "coin_rain,coin_rain"))
    with pytest.raises(SystemExit):
        build_effects(parse("--effects", "nope"))


class _FakeCamera:
    def __init__(self):
        self.sent = []
        self.closed = False

    def send(self, frame):
        self.sent.append(frame)

    def sleep_until_next_frame(self):
        pass

    def close(self):
        self.closed = True


def fake_pyvirtualcam(monkeypatch, working_backends):
    class PixelFormat:
        RGB = "RGB"

    class Camera:
        def __init__(self, **kw):
            if kw["backend"] not in working_backends:
                raise RuntimeError(f"backend {kw['backend']} not available")
            self.device = kw.get("device") or kw["backend"]

        def close(self):
            pass

    mod = types.ModuleType("pyvirtualcam")
    mod.Camera = Camera
    mod.PixelFormat = PixelFormat
    monkeypatch.setitem(sys.modules, "pyvirtualcam", mod)


def test_virtualcam_picks_unitycapture_first(monkeypatch):
    fake_pyvirtualcam(monkeypatch, {"unitycapture", "obs"})
    sink = output.VirtualCameraSink(640, 480, 30.0)
    assert sink.driver == "unitycapture" and sink.device == "Unity Video Capture"


def test_virtualcam_falls_back_to_obs(monkeypatch):
    fake_pyvirtualcam(monkeypatch, {"obs"})
    sink = output.VirtualCameraSink(640, 480, 30.0)
    assert sink.driver == "obs" and sink.device == "OBS Virtual Camera"


def test_virtualcam_errors_when_no_driver(monkeypatch):
    fake_pyvirtualcam(monkeypatch, set())
    with pytest.raises(RuntimeError) as exc:
        output.VirtualCameraSink(640, 480, 30.0)
    assert "unitycapture" in str(exc.value) and "obs" in str(exc.value)


def test_build_sink_preview_by_default(monkeypatch):
    fake_pyvirtualcam(monkeypatch, {"unitycapture"})
    cfg = build_cfg(parse())
    assert isinstance(output.build_sink(cfg), output.PreviewSink)
    cfg = build_cfg(parse("--virtualcam", "--width", "640", "--height", "480"))
    sink = output.build_sink(cfg, fps=30.0)
    assert isinstance(sink, output.VirtualCameraSink)
