"""Streamed execution must compute the same function as a plain forward pass."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vesuvius.ink_detection.inference import infer_full3d_tifxyz as native
from vesuvius.ink_detection.inference.streamed_execution import (
    HostAwareNorm,
    StreamedConv3d,
    stream_large_activations,
)


class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, stride, 1)
        self.norm1 = nn.InstanceNorm3d(cout, affine=True)
        self.conv2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False)
        self.norm2 = nn.InstanceNorm3d(cout, affine=True)
        self.act = nn.LeakyReLU(0.01)
        if stride > 1:
            self.skip = nn.Sequential(nn.AvgPool3d(stride, stride), nn.Conv3d(cin, cout, 1))
        else:
            self.skip = nn.Conv3d(cin, cout, 1)

    def forward(self, x):
        y = self.norm2(self.conv2(self.act(self.norm1(self.conv1(x)))))
        return self.act(y + self.skip(x))


class _TinyUNet(nn.Module):
    """Residual encoder, transposed-conv decoder and skip concatenation, like the ink U-Nets."""

    def __init__(self):
        super().__init__()
        self.e0 = _Block(1, 4, 1)
        self.e1 = _Block(4, 8, 2)
        self.e2 = _Block(8, 8, 2)
        self.up1 = nn.ConvTranspose3d(8, 8, 2, 2)
        self.d1 = _Block(16, 8, 1)
        self.up0 = nn.ConvTranspose3d(8, 4, 2, 2)
        self.d0 = _Block(8, 4, 1)
        self.head = nn.Conv3d(4, 1, 1)

    def forward(self, x):
        s0 = self.e0(x)
        s1 = self.e1(s0)
        b = self.e2(s1)
        x = self.d1(torch.cat([self.up1(b), s1], 1))
        x = self.d0(torch.cat([self.up0(x), s0], 1))
        return self.head(x)


def _net(seed=0):
    torch.manual_seed(seed)
    net = _TinyUNet().eval()
    for module in net.modules():
        if isinstance(module, nn.InstanceNorm3d):
            nn.init.normal_(module.weight, 1.0, 0.3)
            nn.init.normal_(module.bias, 0.0, 0.3)
    return net


@pytest.mark.parametrize("threshold", [0, 8**3, 16**3, 10**9])
@pytest.mark.parametrize("slab", [1, 3, 16])
def test_streamed_forward_matches_plain_forward(threshold, slab):
    net = _net()
    x = torch.randn(1, 1, 32, 24, 20)
    with torch.inference_mode():
        expected = net(x)
        streamed = stream_large_activations(
            copy.deepcopy(net), torch.device("cpu"), threshold_voxels=threshold, slab=slab
        )
        actual = streamed(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_strided_odd_depth_and_dilated_convolutions_keep_their_halo():
    torch.manual_seed(1)
    net = nn.Sequential(nn.Conv3d(2, 3, 3, 2, 1), nn.Conv3d(3, 3, 3, 1, 2, dilation=2)).eval()
    x = torch.randn(1, 2, 17, 9, 9)
    with torch.inference_mode():
        expected = net(x)
        actual = stream_large_activations(
            copy.deepcopy(net), torch.device("cpu"), threshold_voxels=0, slab=2
        )(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_wrapping_keeps_parameters_once_and_rejects_bad_settings():
    net = _net()
    before = sum(p.numel() for p in net.parameters())
    wrapped = stream_large_activations(copy.deepcopy(net), torch.device("cpu"), threshold_voxels=0)
    assert sum(p.numel() for p in wrapped.parameters()) == before
    assert isinstance(wrapped.e0.conv1, StreamedConv3d)
    assert isinstance(wrapped.e0.norm1, HostAwareNorm)
    with pytest.raises(ValueError):
        stream_large_activations(_net(), torch.device("cpu"), threshold_voxels=-1)
    with pytest.raises(ValueError):
        stream_large_activations(_net(), torch.device("cpu"), threshold_voxels=0, slab=0)
    unsupported = nn.Sequential(nn.Conv3d(1, 1, 3, padding=1, padding_mode="reflect"))
    with pytest.raises(NotImplementedError):
        stream_large_activations(unsupported, torch.device("cpu"), threshold_voxels=0)(
            torch.randn(1, 1, 4, 4, 4)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_streamed_cuda_matches_plain_float32():
    net = _net()
    x = torch.randn(1, 1, 32, 24, 20)
    with torch.inference_mode():
        expected = net(x)
        streamed = stream_large_activations(
            copy.deepcopy(net).cuda(), torch.device("cuda"), threshold_voxels=12**3, slab=5
        )
        actual = streamed(x)
    assert actual.device.type == "cpu"
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_cli_option_is_optional_and_positive():
    common = ["tifxyz", "model.pth", "out.zarr"]
    assert native.parse_args(common).stream_activations_above is None
    assert native.parse_args([*common, "--stream-activations-above", "128"]).stream_activations_above == 128
    with pytest.raises(SystemExit):
        native.parse_args([*common, "--stream-activations-above", "0"])


def test_streaming_requires_a_single_gpu(monkeypatch):
    monkeypatch.setattr(native, "make_model", lambda config: _net())
    monkeypatch.setattr(native, "load_model_state", lambda model, state: None)
    config = SimpleNamespace(model=SimpleNamespace(input_pad_depth_to=None))
    args = native.parse_args(
        ["tifxyz", "m.pth", "o.zarr", "--device", "cpu", "--stream-activations-above", "8"]
    )
    with pytest.raises(ValueError, match="needs a GPU"):
        native._load_native_model({"model": {}}, config, args)
    args.gpu_ids = (0, 1)
    with pytest.raises(ValueError, match="single GPU"):
        native._load_native_model({"model": {}}, config, args)
