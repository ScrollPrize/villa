"""Numerical and dispatch checks for ROCm depth slabs in ink detection."""

import copy
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vesuvius.models.utilities import rocm_conv3d
from vesuvius.models.utilities.rocm_conv3d import (
    ENV_KEEP_NATIVE,
    ROCmConv3d,
    conv3d_by_depth_slabs,
    speed_up_3d_convs,
    speed_up_3d_convs_on_rocm,
)

requires_rocm = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="requires a ROCm GPU"
)

CONV_CASES = [
    dict(in_channels=3, out_channels=5, kernel_size=3, padding=1),
    dict(in_channels=4, out_channels=6, kernel_size=3, stride=(1, 2, 2), padding=1),
    dict(in_channels=2, out_channels=3, kernel_size=(5, 1, 3), padding=(2, 0, 1)),
    dict(in_channels=4, out_channels=4, kernel_size=3, dilation=(1, 2, 2), padding=(1, 2, 2), bias=False),
    dict(in_channels=6, out_channels=6, kernel_size=3, padding=1, groups=3),
    dict(in_channels=5, out_channels=7, kernel_size=1),
    dict(in_channels=3, out_channels=4, kernel_size=(2, 3, 3), padding=(0, 1, 1)),  # even depth kernel
    dict(in_channels=3, out_channels=4, kernel_size=(3, 3, 3), padding=(0, 1, 1)),  # valid in depth
]


@pytest.mark.parametrize("kwargs", CONV_CASES)
def test_depth_slabs_equal_conv3d(kwargs):
    torch.manual_seed(0)
    conv = nn.Conv3d(**kwargs).double()
    x = torch.randn(2, kwargs["in_channels"], 9, 10, 11, dtype=torch.float64)
    for slabs in (1, 2, 3, 4, 100):
        torch.testing.assert_close(conv3d_by_depth_slabs(conv, x, slabs=slabs), conv(x), rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(conv3d_by_depth_slabs(conv, x[0], slabs=slabs), conv(x[0]), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kwargs", CONV_CASES)
def test_slabs_sized_from_sample_limit(kwargs):
    torch.manual_seed(0)
    conv = nn.Conv3d(**kwargs).double()
    x = torch.randn(2, kwargs["in_channels"], 9, 10, 11, dtype=torch.float64)
    plane = max(conv.in_channels, conv.out_channels) * 10 * 11
    for depth in (1, 2, 4):  # output planes per slab
        limit = plane * (depth + conv.kernel_size[0] - 1)
        torch.testing.assert_close(conv3d_by_depth_slabs(conv, x, limit), conv(x), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kwargs", CONV_CASES)
@pytest.mark.parametrize("unbatched", (False, True))
def test_depth_slabs_gradients_equal_conv3d(kwargs, unbatched):
    torch.manual_seed(0)
    conv = nn.Conv3d(**kwargs).double()
    x = torch.randn(2, kwargs["in_channels"], 9, 6, 7, dtype=torch.float64).transpose(-1, -2)
    if unbatched:
        x = x[0]
    x.requires_grad_()
    expected = conv(x)
    grad = torch.randn_like(expected)
    inputs = (x, *conv.parameters())
    baseline = torch.autograd.grad(expected, inputs, grad)
    # Different gradients on either side of a boundary catch missing halo contributions.
    for slabs in (2, 4, 9):
        actual = conv3d_by_depth_slabs(conv, x, slabs=slabs)
        for a, b in zip(torch.autograd.grad(actual, inputs, grad), baseline, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


def test_tutorial_decoder_cutoff_is_per_sample(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.2")
    conv = nn.Conv3d(64, 32, 3, padding=1)
    # Exercise the actual dispatch on CPU without allocating the multi-GiB feature map.
    x = Mock(device=torch.device("cuda"))
    x.dim.return_value = 5

    def handles(batch, depth, width=256):
        x.shape = (batch, 64, depth, width, width)
        return rocm_conv3d._handles(conv, x, ROCmConv3d.max_sample_elements, ROCmConv3d.slab_sample_elements)

    assert not handles(8, 32)
    assert handles(1, 33)
    assert handles(2, 64)
    assert rocm_conv3d._slab_depth(conv, x, ROCmConv3d.slab_sample_elements) == 6
    assert not handles(1, 64, 512)  # a single plane plus its halo no longer fits


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv3d(2, 4, 3, padding=1), nn.LeakyReLU(), nn.Conv3d(4, 4, 3, padding=1))
        self.down = nn.Conv3d(4, 4, 3, stride=2, padding=1)
        self.circular = nn.Conv3d(4, 4, 3, padding=1, padding_mode="circular")
        self.same = nn.Conv3d(4, 4, 3, padding="same")
        self.head = nn.Conv3d(4, 1, 1)
        self.pad_only = nn.Conv3d(1, 1, 1, padding=(1, 0, 0))  # edge planes read only padding: not swapped

    def forward(self, x):
        x = self.enc(x)
        y = self.head(self.same(self.circular(x))) + self.head(self.down(x)).mean()
        return self.pad_only(y)[:, :, 1:-1]


def test_swap_keeps_modules_and_results():
    torch.manual_seed(0)
    net = _Net()
    x = torch.randn(1, 2, 8, 8, 8)
    before = net(x)
    params, keys = [id(p) for p in net.parameters()], list(net.state_dict())
    assert speed_up_3d_convs(net) == 3
    assert all(type(m) is ROCmConv3d for m in (net.enc[0], net.enc[2], net.head))
    assert all(type(m) is nn.Conv3d for m in (net.down, net.circular, net.same, net.pad_only))
    assert [id(p) for p in net.parameters()] == params
    assert list(net.state_dict()) == keys
    torch.testing.assert_close(net(x), before)  # off ROCm the swapped modules run PyTorch's kernels
    assert speed_up_3d_convs(net) == 0  # idempotent
    fresh = _Net()
    fresh.load_state_dict(net.state_dict())
    copy.deepcopy(net)


def test_swap_only_on_rocm(monkeypatch):
    net = _Net()
    assert speed_up_3d_convs_on_rocm(net, "cpu") == 0
    monkeypatch.setattr(rocm_conv3d.torch.version, "hip", None)
    assert speed_up_3d_convs_on_rocm(net, "cuda") == 0
    monkeypatch.setattr(rocm_conv3d.torch.version, "hip", "7.2")
    monkeypatch.setenv(ENV_KEEP_NATIVE, "1")
    assert speed_up_3d_convs_on_rocm(net, "cuda") == 0
    monkeypatch.delenv(ENV_KEEP_NATIVE)
    assert speed_up_3d_convs_on_rocm(net, "cuda") == 3
    assert type(net.enc[0]) is ROCmConv3d


@requires_rocm
def test_swapped_conv_on_rocm_matches_native(monkeypatch):
    torch.manual_seed(0)
    conv = nn.Conv3d(8, 8, 3, padding=1).cuda()
    x = torch.randn(1, 8, 40, 96, 96, device="cuda")
    expected = conv(x)
    monkeypatch.delenv(ENV_KEEP_NATIVE, raising=False)
    assert speed_up_3d_convs_on_rocm(conv, x.device) == 1
    conv.max_sample_elements = 100_000  # take the slab path on this small input,
    conv.slab_sample_elements = 8 * 12 * 96 * 96  # in four slabs
    torch.testing.assert_close(conv(x), expected, rtol=1e-4, atol=1e-4)
