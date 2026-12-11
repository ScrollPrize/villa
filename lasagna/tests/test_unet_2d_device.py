"""The 2D UNet CLIs (tiled_infer, batch_unet_tiled_infer, review_tiffs, preprocess_cos_omezarr, train_unet) pick cuda, else mps, else cpu."""
import copy
import inspect
import os
import sys

import numpy as np
import pytest
import torch
from vc_reader import images
from vc_reader.reader import ZarrWriter, open_zarr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import batch_unet_tiled_infer  # noqa: E402
import common  # noqa: E402
import preprocess_cos_omezarr  # noqa: E402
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


def _volume(tmp_path):
    rng = np.random.default_rng(1)
    path = tmp_path / "vol.zarr"
    ZarrWriter.create(str(path), shape=(4, 80, 100), chunks=(4, 64, 64), dtype="uint8", overwrite=True)[:] = (
        rng.integers(0, 255, (4, 80, 100), dtype=np.uint8)
    )
    return str(path)


def _preprocess(ckpt, vol, out, device):
    preprocess_cos_omezarr.run_preprocess(
        input_path=vol, output_path=str(out), unet_checkpoint=ckpt, device=device, crop_xyzwhd=None,
        tile_size=64, overlap=16, border=4, scaledown=2, chunk_z=4, chunk_yx=32,
    )
    return np.asarray(open_zarr(str(out))[:])


@pytest.mark.skipif(not HAS_MPS, reason="needs an Apple GPU")
def test_preprocess_defaults_to_mps_and_matches_cpu(tmp_path, monkeypatch):
    ckpt, vol = _checkpoint(tmp_path), _volume(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen = _record_devices(monkeypatch, preprocess_cos_omezarr)
    got = _preprocess(ckpt, vol, tmp_path / "auto.zarr", None)
    want = _preprocess(ckpt, vol, tmp_path / "cpu.zarr", "cpu")
    assert seen == ["mps", "cpu"]
    assert got.shape == want.shape == (5, 2, 40, 50)
    # mps autocasts to fp16, the cpu run to bf16; outputs are uint8
    assert np.abs(got.astype(np.int16) - want.astype(np.int16)).max() <= 3


def test_preprocess_explicit_cpu_still_wins(tmp_path, monkeypatch):
    ckpt, vol = _checkpoint(tmp_path), _volume(tmp_path)
    seen = _record_devices(monkeypatch, preprocess_cos_omezarr)
    _preprocess(ckpt, vol, tmp_path / "o.zarr", "cpu")
    assert seen == ["cpu"]


def _train_unet():
    for module in ("monotone_norm", "kornia", "tensorboard"):
        pytest.importorskip(module, reason=f"train_unet needs {module}")
    import train_unet

    return train_unet


def test_train_unet_defaults_to_mps(monkeypatch):
    train_unet = _train_unet()
    assert inspect.signature(train_unet.train).parameters["device"].default is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    seen = []
    monkeypatch.setattr(train_unet, "train", lambda **kwargs: seen.append(str(kwargs["device"])))
    argv = ["train_unet.py", "--images-dir", "i", "--labels-dir", "l", "--run-name", "r"]
    monkeypatch.setattr(sys, "argv", argv)
    train_unet.main()
    monkeypatch.setattr(sys, "argv", argv + ["--device", "cpu"])
    train_unet.main()
    assert seen == ["mps", "cpu"]


@pytest.mark.skipif(not HAS_MPS, reason="needs an Apple GPU")
def test_train_unet_step_on_mps_matches_cpu():
    train_unet = _train_unet()
    n, size = 2, 64
    rows = torch.arange(size, dtype=torch.float32).view(1, size, 1).expand(n, size, size)
    mono = (rows % 16) / 15
    frac = rows / size
    outer = torch.zeros(n, size, size, dtype=torch.uint8)
    outer[:, 4:-4, 4:-4] = 1
    images = torch.rand(n, 1, size, size, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    reference = common.load_unet(device="cpu", in_channels=1, out_channels=4, base_channels=8, num_levels=4, max_channels=64)

    def step(device):
        model = copy.deepcopy(reference).to(device)
        cos_gt, frac_norm, frac_mask = train_unet.compute_geom_targets(frac.to(device), outer.to(device), mono.to(device))
        mse = torch.nn.MSELoss()
        loss, *_ = train_unet.compute_geom_losses(
            model(images.to(device)), cos_gt, frac_norm, frac_mask, outer.to(device),
            train_unet.ScaleSpaceLoss(mse, num_scales=3), train_unet.ScaleSpaceLoss(mse, num_scales=6), 1.0, 100.0, 1.0,
        )
        loss.backward()
        return loss.item(), torch.cat([p.grad.flatten().cpu() for p in model.parameters() if p.grad is not None])

    loss_cpu, grad_cpu = step("cpu")
    loss_mps, grad_mps = step("mps")
    assert loss_cpu > 0
    assert abs(loss_mps - loss_cpu) <= 1e-4 * loss_cpu
    assert (grad_mps - grad_cpu).norm() <= 1e-3 * grad_cpu.norm()
