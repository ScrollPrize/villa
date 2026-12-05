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
@pytest.mark.parametrize("host_precision", ["compute", "float32"])
def test_streamed_cuda_matches_plain(amp, host_precision):
    net = _tiny_unet()
    x = torch.randn(1, 1, 32, 24, 20)
    with torch.inference_mode():
        expected = net(x)
        streamed = stream_large_activations(
            copy.deepcopy(net).cuda(), torch.device("cuda"), threshold_voxels=12**3, slab=5,
            host_precision=host_precision,
        )
        with torch.autocast("cuda", dtype=amp or torch.float16, enabled=amp is not None):
            actual = streamed(x)
    assert actual.device.type == "cpu"
    stored = torch.float16 if amp is not None and host_precision == "compute" else torch.float32
    assert actual.dtype == stored
    tolerance = 1e-4 if amp is None else 5e-2
    torch.testing.assert_close(actual.float(), expected, rtol=tolerance, atol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_compute_precision_stores_what_plain_autocast_stores():
    """Under fp16 autocast every host activation is float16, like the plain pass's tensors."""
    net = _tiny_unet()
    x = torch.randn(1, 1, 32, 24, 20)
    seen = []
    streamed = stream_large_activations(copy.deepcopy(net).cuda(), torch.device("cuda"), threshold_voxels=12**3, slab=5)
    for module in streamed.modules():
        if isinstance(module, (StreamedConv3d, StreamedConvTranspose3d, HostAwareModule)):
            module.register_forward_hook(lambda _m, _i, out: seen.append((out.device.type, out.dtype)))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        streamed(x)
    host = [dtype for device, dtype in seen if device == "cpu"]
    assert host and all(dtype == torch.float16 for dtype in host)


@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("track", [False, True])
def test_channel_chunked_instance_norm_is_bitwise_identical(monkeypatch, affine, track):
    import vesuvius.models.utilities.streamed_execution as streamed_module

    norm = nn.InstanceNorm3d(7, affine=affine, track_running_stats=track).eval()
    if affine:
        nn.init.normal_(norm.weight)
        nn.init.normal_(norm.bias)
    if track:
        norm.running_mean.normal_()
        norm.running_var.uniform_(0.5, 2.0)
    x = torch.randn(2, 7, 9, 10, 11) * 3 + 1
    monkeypatch.setattr(streamed_module, "_NORM_CHUNK_ELEMENTS", 2 * 2 * 990)  # two channels per step
    wrapped = HostAwareModule(norm)
    with torch.inference_mode():
        assert torch.equal(wrapped(x), norm(x))
        half = wrapped(x.half())
    assert half.dtype == torch.float16
    assert torch.equal(half, norm(x.half().float()).half())


def test_other_host_modules_return_their_input_dtype():
    norm = nn.GroupNorm(2, 4)
    x = torch.randn(1, 4, 5, 5, 5).half()
    with torch.inference_mode():
        out = HostAwareModule(norm)(x)
    assert out.dtype == torch.float16
    torch.testing.assert_close(out, norm(x.float()).half())


def test_pooling_without_a_half_cpu_kernel_falls_back_to_float32(monkeypatch):
    import vesuvius.models.utilities.streamed_execution as streamed_module

    monkeypatch.setattr(streamed_module, "_NORM_CHUNK_ELEMENTS", 3 * 8 * 8 * 8)  # three channels per step
    pool = nn.AvgPool3d(2, 2)
    x = torch.randn(1, 7, 8, 8, 8).half()
    wrapped = streamed_module.HostPrecisionFallback(pool)
    with torch.inference_mode():
        out = wrapped(x)
        expected = pool(x.float()).half()
    assert out.dtype == torch.float16
    assert torch.equal(out, expected)
    with torch.inference_mode():
        assert torch.equal(wrapped(x.float()), pool(x.float()))  # float32 input: untouched


def test_pooling_to_accelerator_size_moves_to_the_accelerator():
    # A pool-only residual skip must meet its strided conv branch on the same device.
    meta = torch.device("meta")
    pool = stream_large_activations(nn.Sequential(nn.AvgPool3d(2, 2)), meta, threshold_voxels=4**3)
    with torch.inference_mode():
        assert pool(torch.randn(1, 2, 8, 8, 8)).device == meta
        assert pool(torch.randn(1, 2, 16, 16, 16)).device == CPU


def test_empty_containers_are_not_wrapped():
    class _WithEmptyDict(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv3d(1, 1, 1)
            self.activations = nn.ModuleDict()

        def forward(self, x):
            return self.conv(x) if "ink" not in self.activations else x

    streamed = stream_large_activations(_WithEmptyDict(), CPU, threshold_voxels=0)
    assert isinstance(streamed.model.activations, nn.ModuleDict)


def test_unknown_host_precision_is_refused():
    with pytest.raises(ValueError, match="host_precision"):
        stream_large_activations(_tiny_unet(), CPU, threshold_voxels=0, host_precision="float16")


# ---- the native CLI ----


def test_cli_option_is_optional_and_positive():
    common = ["tifxyz", "model.pth", "out.zarr"]
    assert native.parse_args(common).stream_activations_above is None
    assert native.parse_args([*common, "--stream-activations-above", "128"]).stream_activations_above == 128
    assert native.parse_args(common).stream_host_precision == "compute"
    assert native.parse_args([*common, "--stream-host-precision", "float32"]).stream_host_precision == "float32"
    with pytest.raises(SystemExit):
        native.parse_args([*common, "--stream-host-precision", "float16"])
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
