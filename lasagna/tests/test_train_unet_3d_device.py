"""train_unet_3d picks cuda, else mps, else cpu when --device is not given, trains on MPS
(bf16 and fp16), and on MPS runs the 3D convolutions through vesuvius' 2D-kernel path."""
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch
from torch.utils.data import Dataset

LASAGNA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LASAGNA_ROOT))

import train_unet_3d as T  # noqa: E402
from vesuvius.models.utilities.mps_conv3d import speed_up_3d_convs_on_mps  # noqa: E402

needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


@pytest.mark.parametrize(
    "cuda, mps, expected",
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_default_device_order(cuda, mps, expected):
    with mock.patch.object(torch.cuda, "is_available", return_value=cuda), \
         mock.patch.object(torch.backends.mps, "is_available", return_value=mps):
        assert T.default_device() == expected


def _main_device(argv, cuda=False, mps=True):
    """The device main() hands to train()."""
    args = ["train_unet_3d.py", "--images-dir", "i", "--label-dir", "l", "--log-dir", "o"] + argv
    with mock.patch.object(torch.cuda, "is_available", return_value=cuda), \
         mock.patch.object(torch.backends.mps, "is_available", return_value=mps), \
         mock.patch.object(T, "train") as train, \
         mock.patch.object(sys, "argv", args):
        T.main()
    return train.call_args.kwargs["device"]


def test_main_without_device_uses_mps():
    assert _main_device([]) == "mps"


def test_main_cpu_only_machine_stays_on_cpu():
    assert _main_device([], mps=False) == "cpu"


def test_main_explicit_device_wins():
    assert _main_device(["--device", "cpu"]) == "cpu"


class _Synthetic(Dataset):
    """FittedZarrDataset stand-in: 32^3 CT patches with step-4 (8^3) labels."""

    step = 4

    def __init__(self, *args, patch_size=32, **kwargs):
        self.ps = patch_size

    def __len__(self):
        return 4

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        d = self.ps // self.step
        normal = torch.randn(3, d, d, d, generator=g)
        return {
            "image": torch.rand(1, self.ps, self.ps, self.ps, generator=g),
            "normal": normal / normal.norm(dim=0, keepdim=True),
            "winding": torch.rand(1, d, d, d, generator=g) * 4,
            "validity": torch.ones(1, d, d, d),
            "density": torch.rand(1, d, d, d, generator=g),
            "name": f"s{i}",
        }


def _train(tmp_path, device, precision):
    """One epoch of train() on synthetic data; returns the model train() used."""
    seen = {}
    real_build = T.build_model

    def build_model(*args, **kw):
        out = real_build(*args, **kw)
        seen["model"] = out[0]
        return out

    with mock.patch.object(T, "FittedZarrDataset", _Synthetic), \
         mock.patch.object(T, "build_model", build_model):
        T.train(images_dir="i", label_dir="l", log_dir=str(tmp_path), run_name="t", epochs=1,
                batch_size=1, patch_size=32, num_workers=0, device=device, precision=precision)
    run_dir, = tmp_path.iterdir()
    assert (run_dir / "model_current.pt").is_file()
    return seen["model"]


def _conv3d_count(model):
    """Plain ``nn.Conv3d`` modules left (the MPS path swaps them to a subclass)."""
    return sum(type(m) is torch.nn.Conv3d for m in model.modules())


@needs_mps
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_train_runs_on_mps_with_swapped_convs(tmp_path, monkeypatch, precision):
    monkeypatch.delenv("VESUVIUS_MPS_NATIVE_CONV3D", raising=False)
    model = _train(tmp_path, "mps", precision)
    assert _conv3d_count(model) == 0
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_train_on_cpu_keeps_conv3d(tmp_path):
    model = _train(tmp_path, "cpu", "fp32")
    assert _conv3d_count(model) > 0


@needs_mps
def test_swapped_mps_gradients_match_cpu():
    """One fp32 loss/backward on MPS through the swapped convolutions matches the CPU's."""
    torch.manual_seed(0)
    model, *_ = T.build_model(32, "cpu")
    x = torch.rand(2, 1, 32, 32, 32, generator=torch.Generator().manual_seed(1))

    def grads(m, xx):
        m.zero_grad(set_to_none=True)
        m(xx)["output"].square().mean().backward()
        return [p.grad.detach().cpu() for p in m.parameters()]

    ref = grads(model, x)
    model.to("mps")
    assert speed_up_3d_convs_on_mps(model, "mps") > 0
    got = grads(model, x.to("mps"))
    for r, g in zip(ref, got):
        assert torch.allclose(g, r, atol=1e-5 + 1e-3 * r.abs().max().item(), rtol=1e-3)
