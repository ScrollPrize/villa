"""Fast eager-only unit tests for active Triton kernels and CPU fallbacks (no torch.compile)."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface import losses as L
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    SheetSnapHead,
    sample_grouped_3d,
)
from vesuvius.neural_tracing.winding_models.kernels._triton import HAS_TRITON
from vesuvius.neural_tracing.winding_models.kernels.group_norm import group_norm_3d
from vesuvius.neural_tracing.winding_models.kernels.huber import solve_huber_offset_masked_fast
from vesuvius.neural_tracing.winding_models.kernels.phasor import phasor_demod_pool_3d
from vesuvius.neural_tracing.winding_models.kernels.sampling import sample_grouped_3d_fast
from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d


def test_trilinear_upsample_2x_cpu_and_cuda():
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        torch.manual_seed(0)
        x_ref = torch.randn((1, 16, 4, 4, 4), device=dev, requires_grad=True)
        x_op = x_ref.detach().to(memory_format=torch.channels_last_3d).requires_grad_(True)
        y_ref = F.interpolate(x_ref, size=(8, 8, 8), mode="trilinear", align_corners=False)
        y_op = trilinear_upsample_3d(x_op, (8, 8, 8))
        torch.testing.assert_close(y_op, y_ref, atol=1e-5, rtol=1e-5)

        go = torch.randn((1, 24, 8, 8, 8), device=dev).to(memory_format=torch.channels_last_3d)[:, :16]
        y_ref.backward(go)
        y_op.backward(go)
        torch.testing.assert_close(x_op.grad, x_ref.grad, atol=1e-5, rtol=1e-5)


def test_sample_grouped_3d_fast_equivalence():
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        torch.manual_seed(1)
        vol = torch.randn((2, 3, 12, 12, 12), device=dev, requires_grad=True)
        pts = torch.rand((5, 32, 3), device=dev) * 11.0
        cidx = torch.tensor([0, 1, 0, 1, 0], device=dev, dtype=torch.long)

        vol_cpu = vol.detach().cpu().requires_grad_(True)
        ref = sample_grouped_3d(vol_cpu, cidx.cpu(), pts.cpu(), coord_shape=(12, 12, 12))
        out = sample_grouped_3d(vol, cidx, pts, coord_shape=(12, 12, 12))
        torch.testing.assert_close(out.cpu(), ref, atol=1e-4, rtol=1e-4)

        go = torch.randn_like(ref)
        ref.backward(go)
        out.backward(go.to(dev))
        torch.testing.assert_close(vol.grad.cpu(), vol_cpu.grad, atol=1e-4, rtol=1e-4)
        if dev == "cpu":
            assert sample_grouped_3d_fast(vol, cidx, pts, coord_shape=(12, 12, 12)) is None


def test_solve_huber_offset_masked_equivalence():
    torch.manual_seed(2)
    ph = torch.randn((8, 128), dtype=torch.float32) * 3.0
    mk = torch.rand((8, 128)) > 0.2
    mk[:, :4] = True
    ids = torch.arange(8, dtype=torch.float32)
    sw = torch.rand(8, dtype=torch.float32) + 0.1

    ref = L._solve_huber_offset_masked(ph, mk, ids, +1.0, beta=0.10, n_steps=24, sheet_weights=sw)
    assert solve_huber_offset_masked_fast(ph, mk, ids, +1.0, sheet_weights=sw) is None
    if torch.cuda.is_available() and HAS_TRITON:
        tri = solve_huber_offset_masked_fast(ph.cuda(), mk.cuda(), ids.cuda(), +1.0, beta=0.10, n_steps=24, sheet_weights=sw.cuda())
        assert tri is not None and abs(float(ref) - float(tri.cpu())) < 1e-5


def test_group_norm_3d_fwd_bwd():
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        torch.manual_seed(3)
        x_ref = torch.randn((2, 16, 4, 4, 4), device=dev, requires_grad=True)
        w_ref = torch.randn(16, device=dev, requires_grad=True)
        b_ref = torch.randn(16, device=dev, requires_grad=True)
        x_op = x_ref.detach().to(memory_format=torch.channels_last_3d).requires_grad_(True)
        w_op = w_ref.detach().clone().requires_grad_(True)
        b_op = b_ref.detach().clone().requires_grad_(True)

        y_ref = F.silu(F.group_norm(x_ref, 4, w_ref, b_ref, 1e-5))
        y_op = group_norm_3d(x_op, 4, w_op, b_op, 1e-5, apply_silu=True)
        torch.testing.assert_close(y_op, y_ref, atol=1e-4, rtol=1e-4)

        go = torch.randn_like(y_ref)
        y_ref.backward(go)
        y_op.backward(go.to(memory_format=torch.channels_last_3d))
        torch.testing.assert_close(x_op.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


def test_phasor_demod_pool_3d_fallback_and_cuda():
    torch.manual_seed(4)
    feat = torch.randn((1, 32, 32, 32, 32), requires_grad=True)
    ct_std = torch.randn((1, 1, 32, 32, 32))
    ct_raw = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
    base = torch.randn((1, 1, 32, 32, 32))
    bp = torch.rand((1, 1, 32, 32, 32))
    assert phasor_demod_pool_3d(feat, ct_std, ct_raw, base, bp, grid=8) is None
    if torch.cuda.is_available() and HAS_TRITON:
        f_cu = feat.detach().cuda().to(memory_format=torch.channels_last_3d).requires_grad_(True)
        out = phasor_demod_pool_3d(f_cu, ct_std.cuda(), ct_raw.cuda(), base.cuda(), bp.cuda(), grid=8)
        assert out is not None and out[4].shape == (1, 32, 8, 8, 8)
        (out[4].sum() + out[5].sum()).backward()
        assert f_cu.grad is not None and torch.isfinite(f_cu.grad).all()


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="needs CUDA + Triton")
def test_snap_head_triton_matches_cudnn():
    torch.manual_seed(0)
    cl = torch.channels_last_3d
    ref = SheetSnapHead(32, width=16, max_turns=0.3, extra_dilations=(8, 16)).cuda()
    torch.nn.init.normal_(ref.out_proj.weight, std=0.05)
    new = SheetSnapHead(32, width=16, max_turns=0.3, extra_dilations=(8, 16), triton=True).cuda()
    new.load_state_dict(ref.state_dict())
    feat = torch.randn(1, 32, 24, 24, 24, device="cuda", dtype=torch.bfloat16).contiguous(memory_format=cl)
    phi = torch.rand(1, 1, 24, 24, 24, device="cuda")
    bp = torch.rand(1, 1, 24, 24, 24, device="cuda")
    outs = []
    for head in (ref, new):
        f = feat.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = head(f, phi, bp)
        o.float().square().mean().backward()
        outs.append((o.float(), f.grad.float(), head.far.weight.grad.float()))
    for a, b in zip(*outs):
        assert ((a - b).abs().max() / b.abs().max()).item() < 3e-2


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON and torch.cuda.get_device_capability() in ((8, 0), (12, 0))),
    reason="needs SM80 or SM120 + Triton",
)
def test_attention48_matches_sdpa():
    from vesuvius.neural_tracing.winding_models.kernels.attention48 import _attn48

    torch.manual_seed(11)
    packed = torch.randn(2, 128, 3, 4, 48, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q, k, v = packed.unbind(2)
    grad = torch.randn_like(packed)[:, :, 0]
    actual, lse = _attn48(q.contiguous(), k.contiguous(), v.contiguous())
    qh, kh, vh = (t.transpose(1, 2).float() for t in (q, k, v))
    logits = (qh @ kh.transpose(-1, -2)) / 48**0.5
    expected = (logits.softmax(-1) @ vh).transpose(1, 2)
    torch.testing.assert_close(lse, logits.logsumexp(-1), atol=2e-4, rtol=1e-4)
    got, = torch.autograd.grad(actual, packed, grad)
    ref, = torch.autograd.grad(expected, packed, grad.float())
    for a, b in [(actual, expected), *zip(got.unbind(2), ref.unbind(2))]:
        assert (a.float() - b.float()).norm() < 0.01 * b.float().norm()


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="needs CUDA + Triton")
def test_head_projection_gradients():
    from vesuvius.neural_tracing.winding_models.kernels.head_projection import _head_project

    torch.manual_seed(44)
    x = torch.randn(2, 17, 33, 35, 32, device="cuda", dtype=torch.bfloat16).movedim(-1, 1)
    w = torch.randn(5, 32, 1, 1, 1, device="cuda", dtype=torch.float32)
    bias = torch.randn(5, device="cuda", dtype=torch.float32)
    inputs = tuple(t.requires_grad_() for t in (x, w, bias))
    y = _head_project(*inputs)
    assert y.dtype == torch.float32 and y.is_contiguous(memory_format=torch.channels_last_3d)
    grad = torch.randn(*y.shape, device="cuda", dtype=torch.float32)
    ref = ((x.movedim(1, -1).double() @ w.flatten(1).double().T).float() + bias).movedim(-1, 1)
    for a, b in [(y, ref), *zip(torch.autograd.grad(y, inputs, grad), torch.autograd.grad(ref, inputs, grad))]:
        assert (a.float() - b.float()).norm() < 1e-4 * b.float().norm()
