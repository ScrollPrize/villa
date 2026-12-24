"""Numerical and dispatch checks for ROCm depth slabs in ink detection."""

import copy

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
@pytest.mark.parametrize("unbatched", (False, True))
def test_depth_slabs_outputs_and_gradients(kwargs, unbatched):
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
    plane = max(conv.in_channels, conv.out_channels) * x.size(-2) * x.size(-1)
    for depth in (1, 4, 9):
        limit = plane * (depth + conv.kernel_size[0] - 1)
        actual = conv3d_by_depth_slabs(conv, x, limit)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        for a, b in zip(torch.autograd.grad(actual, inputs, grad), baseline, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


def test_tutorial_decoder_cutoff_is_per_sample(monkeypatch):
    # Use real tensor shapes without allocating multi-GiB feature maps.
    monkeypatch.setattr(rocm_conv3d, "_on_rocm_gpu", lambda device: device.type == "meta")
    conv = ROCmConv3d(64, 32, 3, padding=1, device="meta")
    x = torch.empty(8, 64, 64, 256, 256, device="meta")

    def handles(tensor):
        return rocm_conv3d._handles(conv, tensor, conv.max_sample_elements, conv.slab_sample_elements)

    assert not handles(x[:, :, :32])
    assert handles(x[:1, :, :33])
    assert handles(x[:2])
    assert rocm_conv3d._slab_depth(conv, x, conv.slab_sample_elements) == 6
    assert not handles(torch.empty(1, 64, 64, 512, 512, device="meta"))  # no room for a halo


def test_only_dense_shape_preserving_3x3_layers_are_swapped():
    class CustomConv(nn.Conv3d):
        pass

    net = nn.ModuleList([
        nn.Conv3d(4, 8, 3, padding=1),
        nn.Conv3d(4, 1, 1),
        nn.Conv3d(4, 8, (1, 3, 3), padding=(0, 1, 1)),
        nn.Conv3d(4, 4, 3, padding=1, stride=(1, 2, 2)),
        nn.Conv3d(4, 4, 3, padding=1, dilation=(1, 2, 2)),
        nn.Conv3d(4, 4, 3, padding=1, groups=2),
        nn.Conv3d(4, 4, 3, padding=1, padding_mode="reflect"),
        nn.Conv3d(4, 4, 3, padding="same"),
        nn.Conv3d(4, 4, 3, padding=0),
        CustomConv(4, 4, 3, padding=1),
    ])
    original_types = [type(m) for m in net]
    assert speed_up_3d_convs(net) == 1
    assert type(net[0]) is ROCmConv3d
    assert [type(m) for m in net][1:] == original_types[1:]
    assert speed_up_3d_convs(net) == 0


def test_swap_only_on_rocm(monkeypatch):
    net = nn.Sequential(nn.Conv3d(2, 4, 3, padding=1))
    monkeypatch.delenv(ENV_KEEP_NATIVE, raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    assert speed_up_3d_convs_on_rocm(net, "cuda") == 0
    monkeypatch.setattr(torch.version, "hip", "7.2")
    for device in ("cpu", "mps"):
        assert speed_up_3d_convs_on_rocm(net, device) == 0
    monkeypatch.setenv(ENV_KEEP_NATIVE, "1")
    assert speed_up_3d_convs_on_rocm(net, "cuda") == 0
    monkeypatch.delenv(ENV_KEEP_NATIVE)
    assert speed_up_3d_convs_on_rocm(net, torch.device("cuda:0")) == 1
    assert type(net[0]) is ROCmConv3d


def test_preserves_keyword_input_and_optimizer_references():
    torch.manual_seed(0)
    conv = nn.Conv3d(3, 5, 3, padding=1)
    original = copy.deepcopy(conv)
    optimizer = torch.optim.SGD(conv.parameters(), lr=0.1)
    assert speed_up_3d_convs(conv) == 1
    x = torch.randn(2, 3, 5, 6, 7)
    before = conv(input=x)
    torch.testing.assert_close(before, original(input=x))
    before.square().mean().backward()
    optimizer.step()
    assert not torch.equal(conv.weight, original.weight)
    original.load_state_dict(conv.state_dict(), strict=True)
    torch.testing.assert_close(conv(input=x), original(input=x))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_rocm)])
def test_slab_dispatch_and_backpropagation(monkeypatch, device):
    torch.manual_seed(0)
    conv = nn.Conv3d(8, 8, 3, padding=1).to(device)
    ref = copy.deepcopy(conv)
    x = torch.randn(2, 8, 13, 16, 16, device=device, requires_grad=True)
    expected = ref(x)
    grad = torch.randn_like(expected)
    baseline = torch.autograd.grad(expected, (x, *ref.parameters()), grad)
    monkeypatch.delenv(ENV_KEEP_NATIVE, raising=False)
    if device == "cpu":
        # Exercise the complete path in CPU-only CI. ROCm uses the real device check.
        monkeypatch.setattr(rocm_conv3d, "_on_rocm_gpu", lambda _: True)
    assert speed_up_3d_convs_on_rocm(conv, x.device) == 1
    conv.max_sample_elements = 8 * 12 * 16 * 16
    conv.slab_sample_elements = 8 * 6 * 16 * 16
    depths = []
    native = rocm_conv3d.F.conv3d

    def record(slab, *args, **kwargs):
        depths.append(slab.shape[-3])
        return native(slab, *args, **kwargs)

    monkeypatch.setattr(rocm_conv3d.F, "conv3d", record)
    actual = conv(input=x)
    assert depths == [5, 6, 6, 2]  # 4, 4, 4, 1 output planes plus neighbours
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    for a, b in zip(torch.autograd.grad(actual, (x, *conv.parameters()), grad), baseline, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-3)
    depths.clear()
    conv(x[:, :, :12])
    assert depths == [12]  # exactly at the cutoff, a single native call
