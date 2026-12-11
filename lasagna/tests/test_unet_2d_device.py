"""The 2D UNet CLIs (tiled_infer, batch_unet_tiled_infer, review_tiffs) pick cuda, else mps, else cpu."""
import os
import sys

import numpy as np
import pytest
import torch
from vc_reader import images

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import batch_unet_tiled_infer  # noqa: E402
import common  # noqa: E402
import tiled_infer  # noqa: E402

HAS_MPS = torch.backends.mps.is_available()


@pytest.mark.parametrize(
    "cuda, mps, want",
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_default_inference_device_order(monkeypatch, cuda, mps, want):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert common.default_inference_device().type == want


def _checkpoint(tmp_path):
    torch.manual_seed(0)
    model = common.load_unet(
        device="cpu", in_channels=1, out_channels=4, base_channels=32, num_levels=6, max_channels=1024
    )
    path = tmp_path / "unet.pt"
    torch.save(model.state_dict(), path)
    return str(path)


def _image(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "in" / "layer.tif"
    path.parent.mkdir()
    images.write_tiff(str(path), rng.integers(0, 65535, (200, 260), dtype=np.uint16))
    return path


def _record_devices(monkeypatch, module):
    seen = []
    real = module.load_unet

    def wrapped(*args, **kwargs):
        seen.append(torch.device(kwargs["device"]).type)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "load_unet", wrapped)
    return seen


@pytest.mark.skipif(not HAS_MPS, reason="needs an Apple GPU")
def test_tiled_infer_defaults_to_mps_and_matches_cpu(tmp_path, monkeypatch):
    ckpt, img = _checkpoint(tmp_path), _image(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen = _record_devices(monkeypatch, tiled_infer)
    kw = dict(image_path=str(img), unet_checkpoint=ckpt, tile_size=128, overlap=32)
    tiled_infer.tiled_unet_infer(out_dir=str(tmp_path / "auto"), **kw)
    tiled_infer.tiled_unet_infer(out_dir=str(tmp_path / "cpu"), device="cpu", **kw)
    assert seen == ["mps", "cpu"]
    for name in ("cos", "mag", "dir0", "dir1"):
        got = images.read(str(tmp_path / "auto" / f"layer_{name}.tif"))
        want = images.read(str(tmp_path / "cpu" / f"layer_{name}.tif"))
        assert got.shape == (200, 260)
        np.testing.assert_allclose(got, want, atol=1e-4)


@pytest.mark.skipif(not HAS_MPS, reason="needs an Apple GPU")
def test_batch_unet_tiled_infer_defaults_to_mps(tmp_path, monkeypatch):
    ckpt, img = _checkpoint(tmp_path), _image(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen = _record_devices(monkeypatch, batch_unet_tiled_infer)
    batch_unet_tiled_infer.batch_unet_tiled_infer(
        in_dir=img.parent, out_dir=tmp_path / "out", unet_checkpoint=ckpt, tile_size=128, overlap=32
    )
    assert seen == ["mps"]
    assert sorted(p.name for p in (tmp_path / "out").glob("*.tif"))


def test_explicit_cpu_still_wins(tmp_path, monkeypatch):
    ckpt, img = _checkpoint(tmp_path), _image(tmp_path)
    seen = _record_devices(monkeypatch, tiled_infer)
    tiled_infer.tiled_unet_infer(
        image_path=str(img), out_dir=str(tmp_path / "o"), unet_checkpoint=ckpt, device="cpu", tile_size=128, overlap=32
    )
    assert seen == ["cpu"]
