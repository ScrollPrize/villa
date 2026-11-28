"""Streamed execution must compute the same function as a plain forward pass."""

from __future__ import annotations

import copy
import itertools
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.inference import infer_full3d_tifxyz as native
from vesuvius.models.utilities.streamed_execution import (
    HostAwareModule,
    StreamedConv3d,
    StreamedConvTranspose3d,
    StreamedModel,
    stream_large_activations,
    unsupported_modules,
)
from vesuvius.ink_detection.models.model import make_model
from vesuvius.models.build.mednext.blocks import (
    MedNeXtBlock3D,
    MedNeXtDownBlock3D,
    MedNeXtUpBlock3D,
)

from .helpers import config_mapping

CPU = torch.device("cpu")


def _streamed(net, *, threshold=0, slab=3, device=CPU):
    return stream_large_activations(copy.deepcopy(net), device, threshold_voxels=threshold, slab=slab)


def _assert_same(net, x, **kwargs):
    with torch.inference_mode():
        expected = net(x)
        actual = _streamed(net, **kwargs)(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


# ---- single layers: every stride / padding / dilation / groups / output_padding combination ----

CONV_CASES = [
    dict(kernel_size=k, stride=s, padding=p, dilation=d, groups=g)
    for k, s, p, d, g in itertools.product((1, 2, 3), (1, 2, 3), (0, 1, 2), (1, 2), (1, 2))
] + [
    dict(kernel_size=3, padding="same", dilation=2),
    dict(kernel_size=4, padding="same"),  # even kernel: torch pads one extra plane on the right
    dict(kernel_size=3, padding="valid", stride=2),
    dict(kernel_size=(3, 1, 5), stride=(2, 1, 3), padding=(1, 0, 2), dilation=(2, 1, 1)),
]


@pytest.mark.parametrize("case", CONV_CASES, ids=lambda c: "-".join(f"{k}{v}" for k, v in c.items()))
@pytest.mark.parametrize("slab", [1, 4])
def test_conv3d_matches_torch_for_all_geometries(case, slab):
    torch.manual_seed(0)
    conv = nn.Conv3d(4, 6, bias=case.get("groups", 1) == 1, **case).eval()
    x = torch.randn(2, 4, 13, 11, 9)  # odd sizes, batch of 2
    _assert_same(nn.Sequential(conv), x, slab=slab)


TRANSPOSE_CASES = [
    dict(kernel_size=k, stride=s, padding=p, output_padding=op, dilation=d, groups=g)
    for k, s, p, op, d, g in itertools.product((1, 2, 3, 7), (1, 2, 3), (0, 1, 3), (0, 1, 2), (1, 2), (1, 2))
    if op < max(s, d) and p <= d * (k - 1)  # torch's own validity rules
] + [dict(kernel_size=(3, 2, 1), stride=(2, 2, 1), padding=(1, 0, 0), output_padding=(1, 0, 0))]


@pytest.mark.parametrize("case", TRANSPOSE_CASES, ids=lambda c: "-".join(f"{k}{v}" for k, v in c.items()))
def test_conv_transpose3d_matches_torch_for_all_geometries(case):
    torch.manual_seed(1)
    conv = nn.ConvTranspose3d(4, 6, **case).eval()
    x = torch.randn(1, 4, 7, 5, 6)
    _assert_same(nn.Sequential(conv), x, slab=2)


def test_stride_larger_than_kernel_leaves_bias_only_planes():
    torch.manual_seed(2)
    conv = nn.ConvTranspose3d(3, 2, kernel_size=1, stride=3, output_padding=2).eval()
    x = torch.randn(1, 3, 5, 4, 4)
    for slab in (1, 2, 5):
        _assert_same(nn.Sequential(conv), x, slab=slab)


# ---- whole networks: residual additions, skip concatenation, whole-patch normalisation ----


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


def _tiny_unet():
    torch.manual_seed(0)
    net = _TinyUNet().eval()
    for module in net.modules():
        if isinstance(module, nn.InstanceNorm3d):
            nn.init.normal_(module.weight, 1.0, 0.3)
            nn.init.normal_(module.bias, 0.0, 0.3)
    return net


@pytest.mark.parametrize("threshold", [0, 8**3, 16**3, 10**9])
@pytest.mark.parametrize("slab", [1, 3, 16])
def test_unet_with_residuals_and_skip_concatenation(threshold, slab):
    _assert_same(_tiny_unet(), torch.randn(1, 1, 32, 24, 20), threshold=threshold, slab=slab)


def test_whole_patch_instance_norm_is_not_tiled():
    # A tiled InstanceNorm would normalise each slab by its own statistics; a strong
    # depth gradient makes that visible.
    net = nn.Sequential(nn.Conv3d(1, 2, 3, padding=1), nn.InstanceNorm3d(2)).eval()
    x = torch.linspace(0, 50, 16).view(1, 1, 16, 1, 1).expand(1, 1, 16, 6, 6).contiguous()
    _assert_same(net, x, slab=2)


def test_real_vesuvius_residual_unet():
    torch.manual_seed(3)
    config = InkConfig.from_mapping(config_mapping("vesuvius_unet", depth=16, side=16))
    net = make_model(config).eval()
    x = torch.randn(1, 1, 16, 16, 16)
    with torch.inference_mode():
        expected = net(x)["ink"]
        actual = _streamed(net, threshold=0, slab=3)(x)["ink"]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("norm_type", ["layer", "group", "instance"])
def test_mednext_blocks_with_strided_transposed_convs(norm_type):
    torch.manual_seed(4)

    class _Med(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = MedNeXtBlock3D(4, 4, exp_r=2, kernel_size=3, norm_type=norm_type)
            self.down = MedNeXtDownBlock3D(4, 8, exp_r=2, kernel_size=3, do_res=True, norm_type=norm_type)
            self.up = MedNeXtUpBlock3D(8, 4, exp_r=2, kernel_size=3, do_res=True, norm_type=norm_type)

        def forward(self, x):
            return self.up(self.down(self.block(x)))

    net = _Med().eval()
    _assert_same(net, torch.randn(1, 4, 9, 8, 8), slab=2)


# ---- guard rails ----


def test_wrapping_keeps_parameters_once_and_validates_settings():
    net = _tiny_unet()
    before = sum(p.numel() for p in net.parameters())
    wrapped = _streamed(net)
    assert isinstance(wrapped, StreamedModel)
    assert sum(p.numel() for p in wrapped.parameters()) == before
    assert isinstance(wrapped.model.e0.conv1, StreamedConv3d)
    assert isinstance(wrapped.model.up0, StreamedConvTranspose3d)
    assert isinstance(wrapped.model.e0.norm1, HostAwareModule)
    with pytest.raises(ValueError):
        stream_large_activations(_tiny_unet(), CPU, threshold_voxels=-1)
    with pytest.raises(ValueError):
        stream_large_activations(_tiny_unet(), CPU, threshold_voxels=0, slab=0)


def test_non_zero_padding_mode_is_refused_when_streamed():
    net = nn.Sequential(nn.Conv3d(1, 1, 3, padding=1, padding_mode="reflect"))
    with pytest.raises(NotImplementedError, match="zero padding"):
        _streamed(net)(torch.randn(1, 1, 4, 4, 4))


def test_modules_owning_tensors_and_children_are_rejected():
    mednext_grn = MedNeXtBlock3D(4, 4, exp_r=2, kernel_size=3, grn=True)
    assert unsupported_modules(mednext_grn) == [""]
    with pytest.raises(ValueError, match="own parameters or buffers"):
        stream_large_activations(nn.Sequential(mednext_grn), CPU, threshold_voxels=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_tensors_created_inside_forward_get_an_explanatory_error():
    class _MakesItsOwn(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv3d(1, 1, 1)

        def forward(self, x):
            y = self.conv(x)
            return y + torch.ones(1, device=self.conv.weight.device)

    net = _MakesItsOwn().cuda().eval()
    streamed = stream_large_activations(net, torch.device("cuda"), threshold_voxels=0)
    with pytest.raises(RuntimeError, match="Run without --stream-activations-above"):
        streamed(torch.randn(1, 1, 4, 4, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("amp", [None, torch.float16])
def test_streamed_cuda_matches_plain(amp):
    net = _tiny_unet()
    x = torch.randn(1, 1, 32, 24, 20)
    with torch.inference_mode():
        expected = net(x)
        streamed = stream_large_activations(copy.deepcopy(net).cuda(), torch.device("cuda"), threshold_voxels=12**3, slab=5)
        with torch.autocast("cuda", dtype=amp or torch.float16, enabled=amp is not None):
            actual = streamed(x)
    assert actual.device.type == "cpu"
    tolerance = 1e-4 if amp is None else 5e-2
    torch.testing.assert_close(actual.float(), expected, rtol=tolerance, atol=tolerance)


# ---- the native CLI ----


def test_cli_option_is_optional_and_positive():
    common = ["tifxyz", "model.pth", "out.zarr"]
    assert native.parse_args(common).stream_activations_above is None
    assert native.parse_args([*common, "--stream-activations-above", "128"]).stream_activations_above == 128
    with pytest.raises(SystemExit):
        native.parse_args([*common, "--stream-activations-above", "0"])


def test_streaming_requires_a_single_gpu(monkeypatch):
    monkeypatch.setattr(native, "make_model", lambda config: _tiny_unet())
    monkeypatch.setattr(native, "load_model_state", lambda model, state: None)
    config = SimpleNamespace(model=SimpleNamespace(input_pad_depth_to=None))
    args = native.parse_args(["tifxyz", "m.pth", "o.zarr", "--device", "cpu", "--stream-activations-above", "8"])
    with pytest.raises(ValueError, match="needs a GPU"):
        native._load_native_model({"model": {}}, config, args)
    args.gpu_ids = (0, 1)
    with pytest.raises(ValueError, match="single GPU"):
        native._load_native_model({"model": {}}, config, args)


def test_interrupted_forward_leaves_the_model_reusable(monkeypatch):
    import vesuvius.models.utilities.streamed_execution as streamed_module

    net = _tiny_unet()
    x = torch.randn(1, 1, 16, 16, 16)
    streamed = _streamed(net, threshold=0, slab=2)
    real_conv3d = streamed_module.F.conv3d
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 5:
            raise KeyboardInterrupt  # e.g. Ctrl+C in the middle of a patch
        return real_conv3d(*args, **kwargs)

    monkeypatch.setattr(streamed_module.F, "conv3d", flaky)
    with torch.inference_mode():
        with pytest.raises(KeyboardInterrupt):
            streamed(x)
        # no state survives the interruption: the next call is a clean, correct forward
        torch.testing.assert_close(streamed(x), net(x), rtol=1e-5, atol=1e-5)
