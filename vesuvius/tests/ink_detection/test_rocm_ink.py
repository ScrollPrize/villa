"""Dispatch and numerical checks for the optional Radeon ink kernels."""

from copy import deepcopy
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vesuvius.ink_detection import models
from vesuvius.ink_detection.models import rocm_ink as rocm


@pytest.fixture(autouse=True)
def reset_overrides(monkeypatch):
    monkeypatch.delenv("VESUVIUS_ROCM_NATIVE_CONV3D", raising=False)
    monkeypatch.delenv("VESUVIUS_ROCM_TRITON", raising=False)


def test_disabled_and_native_override_do_not_probe_gpu(monkeypatch):
    def unexpected(*args):
        pytest.fail("the GPU was queried")

    monkeypatch.setattr(rocm, "_gfx1100", unexpected)
    model = nn.Conv3d(32, 32, 3, padding=1)
    assert rocm.enable_rocm_ink_kernels(model, "cuda") == 0
    monkeypatch.setenv("VESUVIUS_ROCM_TRITON", "1")
    monkeypatch.setenv("VESUVIUS_ROCM_NATIVE_CONV3D", "1")
    assert rocm.enable_rocm_ink_kernels(model, "cuda") == 0
    assert type(model) is nn.Conv3d


def test_backend_and_architecture_gate(monkeypatch):
    monkeypatch.setenv("VESUVIUS_ROCM_TRITON", "1")
    model = nn.Conv3d(32, 32, 3, padding=1)
    monkeypatch.setattr(torch.version, "hip", None)
    assert rocm.enable_rocm_ink_kernels(model, "cuda") == 0
    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    props = SimpleNamespace(gcnArchName="gfx942")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    for device in ("cpu", "mps", "cuda"):
        assert rocm.enable_rocm_ink_kernels(model, device) == 0
    props.gcnArchName = "gfx1100:sramecc-:xnack-"
    assert rocm._gfx1100(torch.device("cuda"))


def test_missing_triton_keeps_pytorch_layers(monkeypatch, caplog):
    monkeypatch.setenv("VESUVIUS_ROCM_TRITON", "1")
    monkeypatch.setattr(rocm, "_gfx1100", lambda device: True)
    monkeypatch.delattr(models, "_rocm_kernels", raising=False)
    monkeypatch.setitem(sys.modules, models.__name__ + "._rocm_kernels", None)
    model = nn.Conv3d(32, 32, 3, padding=1)
    assert rocm.enable_rocm_ink_kernels(model, "cuda") == 0
    assert type(model) is nn.Conv3d
    assert "ROCm ink kernels unavailable" in caplog.text


def test_selection_preserves_parameters_and_native_cpu_forward(monkeypatch):
    class Custom(nn.Conv3d):
        pass

    monkeypatch.setenv("VESUVIUS_ROCM_TRITON", "1")
    monkeypatch.setattr(rocm, "_gfx1100", lambda device: device.type == "cuda")
    monkeypatch.setattr(models, "_rocm_kernels", object(), raising=False)
    model = nn.ModuleList([
        nn.Conv3d(32, 32, 3, padding=1), nn.Conv3d(32, 64, 3, stride=2, padding=1),
        nn.Conv3d(32, 1, 1), nn.Conv3d(32, 32, 3, padding=1, groups=2),
        nn.Conv3d(32, 32, 3, padding=1, dilation=2), nn.Conv3d(32, 32, 3, padding=0),
        nn.Conv3d(32, 32, 3, padding=1, stride=(1, 2, 2)), nn.Conv3d(1, 32, 3, padding=1),
        nn.Conv3d(32, 32, 3, padding=1, padding_mode="replicate"), Custom(32, 32, 3, padding=1),
    ])
    ref = deepcopy(model)
    parameters = list(model.parameters())
    assert rocm.enable_rocm_ink_kernels(model, "cuda") == 3
    assert rocm.enable_rocm_ink_kernels(model, "cuda") == 0
    assert all(type(m) is rocm.ROCmInkConv3d for m in model[:3])
    assert all(type(m) is type(r) for m, r in zip(model[3:], ref[3:], strict=True))
    assert all(a is b for a, b in zip(parameters, model.parameters(), strict=True))
    model.load_state_dict(ref.state_dict(), strict=True)
    ref.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(1, 32, 3, 5, 7)
    for m, original in zip(model[:3], ref[:3], strict=True):
        torch.testing.assert_close(m(input=x), original(x), atol=0, rtol=0)


def test_shape_and_precision_limits_without_a_gpu(monkeypatch):
    monkeypatch.setattr(rocm, "_gfx1100", lambda device: True)
    m = nn.Conv3d(64, 32, 3, padding=1, device="meta", dtype=torch.float16)
    x = torch.empty(4, 64, 64, 256, 256, device="meta", dtype=torch.float16)
    assert rocm._supports(m, x[:2])
    assert not rocm._supports(m, x)
    with torch.no_grad():
        assert rocm._supports(m, x)
        for unsupported in (x[:0], x[0], x[:, :-1], x[:, :, :-1], x[..., :-1], x.float(), x.bfloat16()):
            assert not rocm._supports(m, unsupported)
        m.padding = (0, 0, 0)
        assert not rocm._supports(m, x)


def test_compile_does_not_enter_custom_op(monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    m = rocm.ROCmInkConv3d(32, 32, 3, padding=1)
    x = torch.randn(1, 32, 3, 5, 7)
    torch.testing.assert_close(m(x), nn.Conv3d.forward(m, x))


def test_all_selected_volumes_have_whole_tiles_and_safe_indices():
    for (k, stride, ci, co), (d, h, w) in rocm._SHAPES.items():
        assert 4 * max(ci, co) * d * h * w <= 2**30
        if k == 1:
            assert ci == 32 and co == 1 and d * h * w % 256 == 0
            continue
        assert ci % 32 == co % 32 == d % stride == h % stride == w % (stride * 32) == 0
        points = d * h * w // stride**3
        assert points % 4096 == 0
        assert 2 * (points // 4096) * 27 * ci * co < 2**30


@pytest.mark.skipif(not rocm._gfx1100(torch.device("cuda")), reason="requires gfx1100 on ROCm")
@pytest.mark.parametrize("kernel,stride,ci,co,bias", [
    (3, 1, 32, 32, False), (3, 1, 64, 32, True), (3, 2, 32, 64, True), (1, 1, 32, 1, True),
])
def test_amp_forward_and_first_derivatives(monkeypatch, kernel, stride, ci, co, bias):
    pytest.importorskip("triton")
    torch.manual_seed(42)
    m = nn.Conv3d(ci, co, kernel, stride=stride, padding=kernel // 2, bias=bias).cuda()
    ref = deepcopy(m).cpu().half().double()
    # Two 4096-position weight-gradient chunks per sample, including both ends.
    shape = (4 * stride, 16 * stride, 128 * stride)
    monkeypatch.setitem(rocm._SHAPES, rocm._key(m), shape)
    monkeypatch.setenv("VESUVIUS_ROCM_TRITON", "1")
    assert rocm.enable_rocm_ink_kernels(m, "cuda") == 1
    x = torch.randn(2, ci, *shape).transpose(-1, -2).contiguous().transpose(-1, -2)
    ref_x = x.half().double().requires_grad_()
    expected = ref(ref_x)
    grad = torch.randn_like(expected).half()
    expected_grads = torch.autograd.grad(expected, (ref_x, *ref.parameters()), grad.double())
    x = x.cuda().requires_grad_()

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("the supported AMP call fell back to nn.Conv3d.forward")

    monkeypatch.setattr(nn.Conv3d, "forward", unexpected_fallback)
    with torch.autocast("cuda", dtype=torch.float16):
        out = m(input=x)
    assert out.dtype == torch.float16
    actual_grads = torch.autograd.grad(out, (x, *m.parameters()), grad.cuda())
    for actual, control in zip((out, *actual_grads), (expected, *expected_grads), strict=True):
        delta = actual.detach().cpu().double() - control.detach()
        assert delta.norm() <= 0.001 * control.detach().norm().clamp(min=1e-6)


@pytest.mark.skipif(not rocm._gfx1100(torch.device("cuda")), reason="requires gfx1100 on ROCm")
def test_inference_tail_batches_and_native_fallback(monkeypatch):
    pytest.importorskip("triton")
    torch.manual_seed(42)
    model = nn.Conv3d(64, 32, 3, padding=1).cuda().half().eval()
    shape = (4, 16, 64)
    x = torch.randn(4, 64, *shape, device="cuda", dtype=torch.float16)
    monkeypatch.setitem(rocm._SHAPES, rocm._key(model), shape)
    monkeypatch.setenv("VESUVIUS_ROCM_TRITON", "1")
    assert rocm.enable_rocm_ink_kernels(model, "cuda") == 1
    with torch.inference_mode():
        for batch in (4, 1):
            assert rocm._supports(model, x[:batch])
            expected = nn.Conv3d.forward(model, x[:batch])
            actual = model(x[:batch])
            assert (actual.float() - expected.float()).norm() <= 0.002 * expected.float().norm()

        # The same layer on a smaller patch must call native PyTorch.
        cropped = x[..., :-1]
        assert not rocm._supports(model, cropped)
        torch.testing.assert_close(model(cropped), nn.Conv3d.forward(model, cropped), rtol=0, atol=0)
