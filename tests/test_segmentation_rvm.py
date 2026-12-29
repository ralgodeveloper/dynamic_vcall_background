"""RVM (Robust Video Matting) backend: ONNX Runtime plumbing and recurrence.

The real model is ~15 MB and ONNX Runtime is an optional dependency, so these
tests drive RvmSegmenter with a stand-in `onnxruntime` module.
"""
import sys
import types

import numpy as np
import pytest

from dvcb.core import segmentation
from dvcb.core.mask import PersonMask


class FakeSession:
    def __init__(self, path, providers=None):
        self.path = path
        self.providers = providers
        self.feeds = []
        self.released = False

    def run(self, outs, feed):
        self.feeds.append(feed)
        h, w = feed["src"].shape[2], feed["src"].shape[3]
        fgr = np.zeros((1, 3, h, w), np.float32)
        pha = np.full((1, 1, h, w), 0.25, np.float32)
        rec = [np.full((1, 1, 1, 1), float(i + 1), np.float32) for i in range(4)]
        return [fgr, pha, *rec]

    def get_providers(self):
        return list(self.providers or ["CPUExecutionProvider"])

    def release(self):
        self.released = True


def fake_ort(monkeypatch, providers=("CPUExecutionProvider",)):
    mod = types.ModuleType("onnxruntime")
    mod.get_available_providers = lambda: list(providers)
    mod.InferenceSession = FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", mod)
    return mod


def make(monkeypatch, tmp_path, **kw):
    fake_ort(monkeypatch)
    model = tmp_path / "rvm.onnx"
    model.write_bytes(b"x")
    return segmentation.RvmSegmenter(model_path=str(model), **kw)


def frame(h=48, w=64):
    return np.full((h, w, 3), 128, np.uint8)


def test_infer_returns_person_mask_of_frame_shape(monkeypatch, tmp_path):
    seg = make(monkeypatch, tmp_path)
    mask = seg.infer(frame())
    assert isinstance(mask, PersonMask)
    assert mask.alpha.shape == (48, 64)
    assert np.allclose(mask.alpha, 0.25)


def test_src_is_normalised_rgb_nchw(monkeypatch, tmp_path):
    seg = make(monkeypatch, tmp_path)
    bgr = np.zeros((48, 64, 3), np.uint8)
    bgr[..., 0] = 30   # B
    bgr[..., 1] = 20   # G
    bgr[..., 2] = 10   # R
    seg.infer(bgr)
    src = seg._session.feeds[0]["src"]
    assert src.shape == (1, 3, 48, 64)
    assert src.dtype == np.float32
    # RGB channel order: R first
    assert np.isclose(src[0, 0, 0, 0], 10 / 255.0)
    assert np.isclose(src[0, 2, 0, 0], 30 / 255.0)


def test_recurrent_state_is_fed_back_on_the_next_frame(monkeypatch, tmp_path):
    seg = make(monkeypatch, tmp_path)
    seg.infer(frame())
    first = seg._session.feeds[0]
    for name in ("r1i", "r2i", "r3i", "r4i"):
        assert np.allclose(first[name], 0.0)         # zero state on the first frame
    seg.infer(frame())
    second = seg._session.feeds[1]
    for i, name in enumerate(("r1i", "r2i", "r3i", "r4i")):
        assert np.allclose(second[name], float(i + 1))  # previous outputs


def test_reset_clears_the_recurrent_state(monkeypatch, tmp_path):
    seg = make(monkeypatch, tmp_path)
    seg.infer(frame())
    seg.reset()
    seg.infer(frame())
    assert np.allclose(seg._session.feeds[1]["r1i"], 0.0)
    seg.close()
    assert seg._session.released


def test_auto_downsample_ratio_keeps_short_side_near_288():
    assert pytest.approx(segmentation.RvmSegmenter.auto_downsample_ratio(480, 640), abs=1e-3) == 0.6
    assert pytest.approx(segmentation.RvmSegmenter.auto_downsample_ratio(720, 1280), abs=1e-3) == 0.4
    assert segmentation.RvmSegmenter.auto_downsample_ratio(120, 160) == 1.0
    assert segmentation.RvmSegmenter.auto_downsample_ratio(4320, 7680) == 0.1


def test_downsample_ratio_is_passed_to_the_model(monkeypatch, tmp_path):
    seg = make(monkeypatch, tmp_path)
    seg.infer(frame(480, 640))
    assert np.isclose(seg._session.feeds[0]["downsample_ratio"][0], 0.6)
    seg2 = make(monkeypatch, tmp_path, downsample_ratio=0.3)
    seg2.infer(frame(480, 640))
    assert np.isclose(seg2._session.feeds[0]["downsample_ratio"][0], 0.3)


def test_provider_order_prefers_cuda_then_falls_back(monkeypatch, tmp_path):
    fake_ort(monkeypatch, providers=("CUDAExecutionProvider", "CPUExecutionProvider"))
    model = tmp_path / "rvm.onnx"
    model.write_bytes(b"x")
    seg = segmentation.RvmSegmenter(model_path=str(model))
    assert seg.providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_build_segmenter_dispatches_and_rejects_unknown(monkeypatch, tmp_path):
    fake_ort(monkeypatch)
    model = tmp_path / "rvm.onnx"
    model.write_bytes(b"x")
    cfg = {"segmentation": {"segmenter": "rvm", "rvm": {"model_path": str(model)}},
           "models": {"dir": str(tmp_path), "auto_download": False}}
    assert isinstance(segmentation.build_segmenter(cfg), segmentation.RvmSegmenter)
    with pytest.raises(ValueError):
        segmentation.build_segmenter({"segmentation": {"segmenter": "nope"}})
