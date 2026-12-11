from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vesuvius.fiber_spline_generator import cli
from vesuvius.fiber_spline_generator.predict import FIBER_LABELS, predict_fibers
from vesuvius.models.utilities.mps_conv3d import ENV_KEEP_NATIVE, MPSConv3d, MPSConvTranspose3d
from vesuvius.utils.models import load_nnunet_model


needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")


def small_unet():
    """A down/up path with the layer kinds of an nnU-Net fiber model."""
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv3d(1, 8, 3, padding=1),
        torch.nn.InstanceNorm3d(8, affine=True),
        torch.nn.LeakyReLU(),
        torch.nn.Conv3d(8, 16, 3, stride=2, padding=1),
        torch.nn.LeakyReLU(),
        torch.nn.ConvTranspose3d(16, 8, 2, stride=2),
        torch.nn.Conv3d(8, 4, 1),
    ).eval()


@pytest.fixture
def loaded(monkeypatch):
    """load_network with the nnU-Net loader returning ``small_unet`` on the requested device."""

    def fake_load_model(folder, device):
        return {
            "network": small_unet().to(device),
            "dataset_json": {"labels": dict(FIBER_LABELS)},
            "configuration_manager": SimpleNamespace(normalization_schemes=["ZScoreNormalization"]),
            "plans_manager": SimpleNamespace(transpose_forward=[0, 1, 2]),
            "patch_size": [16, 16, 16],
        }

    monkeypatch.setattr(load_nnunet_model, "load_model", fake_load_model)
    monkeypatch.delenv(ENV_KEEP_NATIVE, raising=False)
    return lambda device: cli.load_network("unused", torch.device(device))


def conv_classes(network):
    return [type(m) for m in network.modules() if isinstance(m, (torch.nn.Conv3d, torch.nn.ConvTranspose3d))]


def test_cpu_keeps_the_native_convolutions(loaded):
    network, patch = loaded("cpu")
    assert patch == (16, 16, 16)
    assert conv_classes(network) == [torch.nn.Conv3d, torch.nn.Conv3d, torch.nn.ConvTranspose3d, torch.nn.Conv3d]


@needs_mps
def test_mps_swaps_every_eligible_convolution(loaded):
    network, _ = loaded("mps")
    assert conv_classes(network) == [MPSConv3d, MPSConv3d, MPSConvTranspose3d, MPSConv3d]


@needs_mps
def test_native_convolutions_can_be_kept_on_mps(loaded, monkeypatch):
    monkeypatch.setenv(ENV_KEEP_NATIVE, "1")
    network, _ = loaded("mps")
    assert MPSConv3d not in conv_classes(network)


@needs_mps
def test_a_compiled_network_is_not_swapped(monkeypatch, loaded):
    compiled = torch.compile(small_unet().to("mps"))
    original = load_nnunet_model.load_model

    def compiled_load_model(folder, device):
        return {**original(folder, device), "network": compiled}

    monkeypatch.setattr(load_nnunet_model, "load_model", compiled_load_model)
    network, _ = loaded("mps")
    assert network is compiled
    assert MPSConv3d not in conv_classes(network)


@needs_mps
def test_swapped_network_predicts_the_cpu_fibers(loaded):
    rng = np.random.default_rng(1)
    ct = rng.integers(0, 255, size=(24, 20, 28), dtype=np.uint8)
    cpu_network, _ = loaded("cpu")
    mps_network, _ = loaded("mps")
    cpu = predict_fibers(cpu_network, ct, (16, 16, 16), device=torch.device("cpu"), mirror=True)
    mps = predict_fibers(mps_network, ct, (16, 16, 16), device=torch.device("mps"), mirror=True)
    assert cpu.shape == mps.shape == ct.shape + (3,)
    assert np.abs(cpu.astype(int) - mps.astype(int)).max() <= 1
