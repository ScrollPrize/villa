"""eval_unet_3d picks cuda, else mps, else cpu when --device is not given, and on MPS
runs the 3D convolutions through vesuvius' 2D-kernel path."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

LASAGNA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LASAGNA_ROOT))

import eval_unet_3d as E  # noqa: E402
from vesuvius.models.utilities.mps_conv3d import speed_up_3d_convs_on_mps  # noqa: E402

needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


@pytest.mark.parametrize(
    "cuda, mps, expected",
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_default_device_order(cuda, mps, expected):
    with mock.patch.object(torch.cuda, "is_available", return_value=cuda), \
         mock.patch.object(torch.backends.mps, "is_available", return_value=mps):
        assert E.default_device() == expected


def _run_main(tmp_path, argv, cuda=False, mps=True):
    """Run eval main with no samples; return the device build_model got and the model."""
    seen = {}
    real_build = E.build_model

    def build_model(patch_size, device, weights=None, **kw):
        seen["device"] = device
        out = real_build(32, "cpu")
        out[0].to(device)
        seen["model"] = out[0]
        return out

    empty = SimpleNamespace(samples=[], step=4)
    args = ["eval_unet_3d.py", "--checkpoint", "unused.pt", "--images-dir", str(tmp_path),
            "--label-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")] + argv
    with mock.patch.object(torch.cuda, "is_available", return_value=cuda), \
         mock.patch.object(torch.backends.mps, "is_available", return_value=mps), \
         mock.patch.object(E, "build_model", build_model), \
         mock.patch.object(E, "FittedZarrDataset", return_value=empty), \
         mock.patch.object(sys, "argv", args):
        E.main()
    return seen


def _conv3d_count(model):
    """Plain ``nn.Conv3d`` modules left (the MPS path swaps them to a subclass)."""
    return sum(type(m) is torch.nn.Conv3d for m in model.modules())


@needs_mps
def test_main_without_device_uses_mps_and_swaps_convs(tmp_path, monkeypatch):
    monkeypatch.delenv("VESUVIUS_MPS_NATIVE_CONV3D", raising=False)
    seen = _run_main(tmp_path, [])
    assert seen["device"] == "mps"
    assert _conv3d_count(seen["model"]) == 0


def test_explicit_device_wins(tmp_path):
    seen = _run_main(tmp_path, ["--device", "cpu"])
    assert seen["device"] == "cpu"
    assert _conv3d_count(seen["model"]) > 0


def test_cpu_only_machine_stays_on_cpu(tmp_path):
    seen = _run_main(tmp_path, [], cuda=False, mps=False)
    assert seen["device"] == "cpu"
    assert _conv3d_count(seen["model"]) > 0


@needs_mps
def test_native_conv3d_env_keeps_conv3d(tmp_path, monkeypatch):
    monkeypatch.setenv("VESUVIUS_MPS_NATIVE_CONV3D", "1")
    seen = _run_main(tmp_path, [])
    assert seen["device"] == "mps"
    assert _conv3d_count(seen["model"]) > 0


@needs_mps
@pytest.mark.parametrize("use_autocast, atol", [(False, 1e-4), (True, 2e-2)])
def test_tiled_infer_on_mps_matches_cpu(use_autocast, atol):
    torch.manual_seed(0)
    model, *_ = E.build_model(32, "cpu")
    model.eval()
    x = torch.rand(1, 1, 48, 40, 40, generator=torch.Generator().manual_seed(1))
    ref = E.tiled_infer_3d(model, x, tile_size=32, overlap=16, device="cpu", use_autocast=False)
    model.to("mps")
    assert speed_up_3d_convs_on_mps(model, "mps") > 0
    got = E.tiled_infer_3d(model, x.to("mps"), tile_size=32, overlap=16, device="mps",
                           amp_dtype=torch.bfloat16, use_autocast=use_autocast).cpu()
    assert got.shape == ref.shape == (1, 8, 48, 40, 40)
    assert torch.allclose(got, ref, atol=atol, rtol=0)
