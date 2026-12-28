"""Unit tests for Triton kernels, zero-sync losses, and fast 3D ViT attention modes.

Runs cleanly on CPU/macOS (verifying pure-PyTorch fallbacks and invariants) and
additionally checks exact numerical equivalence against PyTorch references on CUDA.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface import losses as L
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    AtlasV9Model,
    sample_grouped_3d,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.train import load_v9_config
from vesuvius.neural_tracing.winding_models.triton_kernels import (
    HAS_TRITON,
    VALID_VIT_ATTENTION_MODES,
    conv333_cl,
    group_norm_3d,
    phasor_demod_pool_3d,
    sample_grouped_3d_fast,
    solve_huber_offset_masked_fast,
    trilinear_upsample_3d,
)


def test_trilinear_upsample_2x_cpu_and_cuda():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(0)
        x_ref = torch.randn((1, 16, 4, 4, 4), device=dev, dtype=torch.float32, requires_grad=True)
        x_op = x_ref.detach().to(memory_format=torch.channels_last_3d).requires_grad_(True)
        y_ref = F.interpolate(x_ref, size=(8, 8, 8), mode="trilinear", align_corners=False)
        y_op = trilinear_upsample_3d(x_op, (8, 8, 8))
        assert torch.allclose(y_ref, y_op, atol=1e-5, rtol=1e-5)

        # Split-cat NDHWC non-contiguous grad_out (matches decoder backward)
        go_full = torch.randn((1, 24, 8, 8, 8), device=dev, dtype=torch.float32).to(
            memory_format=torch.channels_last_3d
        )
        go_split = go_full[:, :16]
        y_ref.backward(go_split)
        y_op.backward(go_split)
        assert torch.allclose(x_ref.grad, x_op.grad, atol=1e-5, rtol=1e-5)


def test_sample_grouped_3d_fast_equivalence():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(1)
        vol = torch.randn((2, 3, 12, 12, 12), device=dev, dtype=torch.float32, requires_grad=True)
        pts = torch.rand((5, 32, 3), device=dev, dtype=torch.float32) * 11.0
        cidx = torch.tensor([0, 1, 0, 1, 0], device=dev, dtype=torch.long)

        # Reference via grid_sample on CPU
        vol_cpu = vol.detach().cpu().requires_grad_(True)
        ref = sample_grouped_3d(vol_cpu, cidx.cpu(), pts.cpu(), coord_shape=(12, 12, 12))
        out = sample_grouped_3d(vol, cidx, pts, coord_shape=(12, 12, 12))
        assert torch.allclose(ref, out.cpu(), atol=1e-4, rtol=1e-4)

        go = torch.randn_like(ref)
        ref.backward(go)
        out.backward(go.to(dev))
        assert torch.allclose(vol_cpu.grad, vol.grad.cpu(), atol=1e-4, rtol=1e-4)
        if dev == "cpu":
            assert sample_grouped_3d_fast(vol, cidx, pts, coord_shape=(12, 12, 12)) is None


def test_solve_huber_offset_masked_equivalence():
    for k_sh, n_pts, use_w in (
        (1, 128, False),
        (1, 1024, False),
        (8, 128, True),
        (16, 1024, True),
        (8, 2048, True),
    ):
        torch.manual_seed(2 + n_pts + k_sh)
        ph = torch.randn((k_sh, n_pts), dtype=torch.float32) * 3.0
        mk = torch.rand((k_sh, n_pts)) > 0.2
        mk[:, :4] = True
        ids = torch.arange(k_sh, dtype=torch.float32)
        sw = (torch.rand(k_sh, dtype=torch.float32) + 0.1) if use_w else None

        ref = L._solve_huber_offset_masked(ph, mk, ids, +1.0, beta=0.10, n_steps=24, sheet_weights=sw)
        assert solve_huber_offset_masked_fast(ph, mk, ids, +1.0, sheet_weights=sw) is None
        if torch.cuda.is_available() and HAS_TRITON:
            tri = solve_huber_offset_masked_fast(
                ph.cuda(), mk.cuda(), ids.cuda(), +1.0, beta=0.10, n_steps=24,
                sheet_weights=sw.cuda() if sw is not None else None,
            )
            assert tri is not None, f"Expected Triton path (not fallback) for K={k_sh}, N={n_pts}"
            assert abs(float(ref) - float(tri.cpu())) < 1e-5


def test_group_norm_3d_fwd_bwd():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(3)
        x_ref = torch.randn((2, 16, 4, 4, 4), device=dev, dtype=torch.float32, requires_grad=True)
        w_ref = torch.randn(16, device=dev, dtype=torch.float32, requires_grad=True)
        b_ref = torch.randn(16, device=dev, dtype=torch.float32, requires_grad=True)
        x_op = x_ref.detach().to(memory_format=torch.channels_last_3d).requires_grad_(True)
        w_op = w_ref.detach().clone().requires_grad_(True)
        b_op = b_ref.detach().clone().requires_grad_(True)

        y_ref = F.silu(F.group_norm(x_ref, 4, w_ref, b_ref, 1e-5))
        y_op = group_norm_3d(x_op, 4, w_op, b_op, 1e-5, apply_silu=True)
        assert torch.allclose(y_ref, y_op, atol=1e-4, rtol=1e-4)

        go = torch.randn_like(y_ref)
        y_ref.backward(go)
        y_op.backward(go.to(memory_format=torch.channels_last_3d))
        assert torch.allclose(x_ref.grad, x_op.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(w_ref.grad, w_op.grad, atol=1e-3, rtol=1e-3)
        assert torch.allclose(b_ref.grad, b_op.grad, atol=1e-3, rtol=1e-3)


def test_phasor_demod_pool_3d_fallback_and_cuda():
    torch.manual_seed(4)
    feat = torch.randn((1, 32, 32, 32, 32), dtype=torch.float32, requires_grad=True)
    ct_std = torch.randn((1, 1, 32, 32, 32), dtype=torch.float32)
    ct_raw = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
    base = torch.randn((1, 1, 32, 32, 32), dtype=torch.float32)
    bp = torch.rand((1, 1, 32, 32, 32), dtype=torch.float32)
    assert phasor_demod_pool_3d(feat, ct_std, ct_raw, base, bp, grid=8) is None
    if torch.cuda.is_available() and HAS_TRITON:
        f_cu = feat.detach().cuda().to(memory_format=torch.channels_last_3d).requires_grad_(True)
        out = phasor_demod_pool_3d(f_cu, ct_std.cuda(), ct_raw.cuda(), base.cuda(), bp.cuda(), grid=8)
        assert out is not None and len(out) == 6
        assert out[4].shape == (1, 32, 8, 8, 8)
        (out[4].sum() + out[5].sum()).backward()
        assert f_cu.grad is not None and torch.isfinite(f_cu.grad).all()


@pytest.mark.parametrize(
    "mode",
    [
        "full",
        "plane_axial",
        "plane_axial_g2",
        "plane_axial_g3",
        "plane_axial_g3_369",
        "plane_axial_g3_369_pkv2",
        "win8_g2",
        "win8_shift",
        "axial1d",
    ],
)
def test_fast_vit_attention_modes_and_state_dict_compat(mode: str):
    base = AtlasV9Model(init_backbone="none", pooled_phasor_grid=4, vit_attention_mode="full")
    fast = AtlasV9Model(init_backbone="none", pooled_phasor_grid=4, vit_attention_mode=mode)
    # 100% state_dict key compatibility (zero new parameters)
    fast.load_state_dict(base.state_dict(), strict=True)
    x = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
    out = fast(x)
    assert out["phi_192"].shape == (1, 1, 32, 32, 32)
    loss = out["phi_192"].mean() + out["band"].mean() + out["Q"].mean()
    loss.backward()
    has_bb_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in fast.backbone.blocks.parameters())
    assert has_bb_grad


def test_freeze_down_projection_parameter_groups():
    m = AtlasV9Model(init_backbone="none", pooled_phasor_grid=4, freeze_down_projection=True)
    assert not any(p.requires_grad for p in m.backbone.down_projection.parameters())
    groups = m.parameter_groups()
    assert all(g["name"] != "down_projection" for g in groups)
    assert all(len(g["params"]) > 0 for g in groups)
    cfg = load_v9_config(None)
    assert cfg["vit_attention_mode"] in VALID_VIT_ATTENTION_MODES
    assert cfg["freeze_down_projection"] is False
    assert cfg["decoder_96_only"] is False


def test_plane_axial_g3_369_global_blocks():
    m = AtlasV9Model(init_backbone="none", pooled_phasor_grid=4, vit_attention_mode="plane_axial_g3_369")
    # Global blocks must be exactly {3, 6, 9} (unpatched _attention method); the other 7 are patched closures.
    unpatched = [i for i, blk in enumerate(m.backbone.blocks) if blk.attn._attention.__name__ != "_plane_attn"]
    assert unpatched == [3, 6, 9]

    mp = AtlasV9Model(init_backbone="none", pooled_phasor_grid=4, vit_attention_mode="plane_axial_g3_369_pkv2")
    pooled = [i for i, blk in enumerate(mp.backbone.blocks) if blk.attn.forward.__name__ == "_pooled_global_fwd"]
    plane = [i for i, blk in enumerate(mp.backbone.blocks) if blk.attn._attention.__name__ == "_plane_attn"]
    assert pooled == [3, 6, 9]
    assert plane == [0, 1, 2, 4, 5, 7, 8]


def test_pkv2_exact_log8_prefix_and_compile():
    import math
    import torch.nn.functional as F
    from dinovol_2.model.rope import apply_rotary_embedding

    torch.manual_seed(11)
    mp = AtlasV9Model(init_backbone="none", pooled_phasor_grid=4, vit_attention_mode="plane_axial_g3_369_pkv2").eval()
    blk = mp.backbone.blocks[3]
    attn = blk.attn
    p = int(attn.num_prefix_tokens)
    d, h, w = 4, 4, 4
    x = torch.randn(1, p + d * h * w, attn.qkv.in_features, dtype=torch.float32)
    rope = blk.rope_embed.get_embed((d, h, w))
    got = attn(x, rope=rope, rope_shape=(d, h, w))

    # Explicit reference: pre-norm avg_pool3d on spatial K/V + midpoint RoPE + exact -log(8) prefix logit bias
    qkv_bias = torch.cat((attn.q_bias, attn.k_bias, attn.v_bias)) if attn.q_bias is not None else None
    qkv = F.linear(x, attn.qkv.weight, qkv_bias).reshape(1, x.shape[1], 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    nh, hd = q.shape[1], q.shape[3]
    kp_s = F.avg_pool3d(k[:, :, p:].reshape(nh, d, h, w, hd).permute(0, 4, 1, 2, 3), 2, 2).permute(0, 2, 3, 4, 1).reshape(1, nh, -1, hd)
    vp_s = F.avg_pool3d(v[:, :, p:].reshape(nh, d, h, w, hd).permute(0, 4, 1, 2, 3), 2, 2).permute(0, 2, 3, 4, 1).reshape(1, nh, -1, hd)
    q = attn.q_norm(q)
    kp = attn.k_norm(torch.cat((k[:, :, :p], kp_s), dim=-2))
    vp = torch.cat((v[:, :, :p], vp_s), dim=-2)
    q = apply_rotary_embedding(q, rope, prefix_tokens=p)
    kp = apply_rotary_embedding(kp, blk.rope_embed.get_embed((d // 2, h // 2, w // 2)), prefix_tokens=p)
    logits = torch.matmul(q, kp.transpose(-2, -1)) * attn.scale
    logits[..., :p] = logits[..., :p] - math.log(8.0)
    ref = torch.matmul(logits.softmax(dim=-1), vp).transpose(1, 2).reshape(1, x.shape[1], -1)
    ref = attn.proj(attn.norm(ref))
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4)

    if torch.cuda.is_available():
        blk_cu = blk.cuda()
        x_cu = x.cuda().to(torch.bfloat16)
        rope_cu = blk_cu.rope_embed.get_embed((d, h, w))
        fn = torch.compile(lambda inp: blk_cu.attn(inp, rope=rope_cu, rope_shape=(d, h, w)), fullgraph=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_c = fn(x_cu)
        assert out_c.shape == x_cu.shape and torch.isfinite(out_c).all()


def test_huber_bisect_tensor_sign_no_graph_break():
    from vesuvius.neural_tracing.winding_models.triton_kernels import solve_huber_offset_masked_fast

    if not (torch.cuda.is_available() and HAS_TRITON):
        pytest.skip("CUDA + Triton required")
    torch.manual_seed(7)
    ph = torch.randn((8, 64), device="cuda", dtype=torch.float32)
    mk = torch.rand((8, 64), device="cuda") > 0.2
    ids = torch.arange(8, device="cuda", dtype=torch.float32)
    w = torch.rand((8,), device="cuda", dtype=torch.float32) + 0.1
    for sgn in (1.0, -1.0):
        ref = solve_huber_offset_masked_fast(ph, mk, ids, sgn, beta=0.1, sheet_weights=w)
        st = torch.tensor(sgn, device="cuda", dtype=torch.float32)
        got = solve_huber_offset_masked_fast(ph, mk, ids, st, beta=0.1, sheet_weights=w)
        assert ref is not None and got is not None
        assert torch.allclose(ref, got, atol=1e-6)

    # Verify fullgraph=True compiles with ZERO graph breaks when sign is a 0-d CUDA tensor
    fn = torch.compile(
        lambda a, b, c, s, sw: solve_huber_offset_masked_fast(a, b, c, s, beta=0.1, sheet_weights=sw),
        fullgraph=True,
    )
    out_c = fn(ph, mk, ids, torch.tensor(-1.0, device="cuda", dtype=torch.float32), w)
    ref_c = solve_huber_offset_masked_fast(ph, mk, ids, -1.0, beta=0.1, sheet_weights=w)
    assert torch.allclose(out_c, ref_c, atol=1e-6)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="needs CUDA + Triton")
@pytest.mark.parametrize("cin,cout,dil", [(35, 16, 1), (16, 16, 2), (16, 16, 16), (32, 32, 1)])
def test_conv333_cl_matches_conv3d(cin, cout, dil):
    """Forward, input, weight and bias gradients of the channels-last Triton 3x3x3 convolution against cuDNN under
    bf16 autocast, on a non-cubic crop (bf16 rounding is the only expected difference)."""
    torch.manual_seed(0)
    cl = torch.channels_last_3d
    shape = (2, cin, 20, 24, 28)
    conv_ref = torch.nn.Conv3d(cin, cout, 3, padding=dil, dilation=dil).cuda()
    conv_new = torch.nn.Conv3d(cin, cout, 3, padding=dil, dilation=dil).cuda()
    conv_new.load_state_dict(conv_ref.state_dict())
    x0 = torch.randn(shape, device="cuda", dtype=torch.bfloat16).contiguous(memory_format=cl)
    g = torch.randn((2, cout, 20, 24, 28), device="cuda", dtype=torch.bfloat16).contiguous(memory_format=cl)
    out = {}
    for name, conv, fn in (("ref", conv_ref, lambda x: conv_ref(x)), ("new", conv_new, lambda x: conv333_cl(x, conv_new))):
        x = x0.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = fn(x)
        y.backward(g)
        out[name] = (y.float(), x.grad.float(), conv.weight.grad.float(), conv.bias.grad.float())
    for a, b in zip(out["new"], out["ref"]):
        assert a.shape == b.shape
        assert ((a - b).abs().max() / b.abs().max()).item() < 2e-2


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="needs CUDA + Triton")
@pytest.mark.parametrize("cin,dilation", [(16, 4), (16, 16), (64, 1)])
def test_snap_weight_gradient_strips(cin, dilation):
    from vesuvius.neural_tracing.winding_models.triton_kernels import _conv333_weight_grad

    torch.manual_seed(28)
    x, g = [torch.randn(2, 8, 12, 64, c, device="cuda", dtype=torch.bfloat16).movedim(-1, 1)
            for c in (cin, 16)]
    got = _conv333_weight_grad(x, g, dilation)
    weight = torch.zeros(16, cin, 3, 3, 3, device="cuda", requires_grad=True)
    ref, = torch.autograd.grad(F.conv3d(x.float(), weight, padding=dilation, dilation=dilation), weight, g.float())
    torch.testing.assert_close(got, ref, atol=0.002, rtol=2.e-5)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="needs CUDA + Triton")
def test_snap_split_input_matches_concatenation():
    """The three detached channels still contribute to the first convolution's weight gradient."""
    torch.manual_seed(42)
    conv = torch.nn.Conv3d(67, 16, 3, padding=1).cuda()
    x = torch.randn(2, 64, 7, 9, 13, device="cuda", dtype=torch.bfloat16)
    x = x.contiguous(memory_format=torch.channels_last_3d).requires_grad_()
    aux = torch.randn_like(x[:, :3]).contiguous()
    ref = conv333_cl(torch.cat((x, aux), dim=1), conv)
    actual = conv333_cl(x, conv, aux=aux)
    grad = torch.randn_like(ref)
    inputs = (x, conv.weight, conv.bias)
    expected = torch.autograd.grad(ref, inputs, grad)
    got = torch.autograd.grad(actual, inputs, grad)
    torch.testing.assert_close(actual, ref)
    for a, b in zip(got, expected):
        torch.testing.assert_close(a, b)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="needs CUDA + Triton")
def test_snap_head_triton_matches_cudnn():
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import SheetSnapHead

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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("use_triton_attention,projections", [
    (False, "none"), (True, "none"), (False, "outputs"), (True, "mlp"),
])
def test_compiled_checkpoint_rope_grads_match_eager(use_triton_attention, projections):
    """Regression: torch.compile + checkpoint(use_reentrant=False) must preserve exact RoPE radii/angles grads."""
    from torch.utils.checkpoint import checkpoint

    from dinovol_2.model.backbone import build_backbone
    from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import BACKBONE

    torch.manual_seed(0)
    bb = build_backbone(dict(BACKBONE, depth=1, grad_checkpointing=True)).cuda().eval()
    blk = bb.blocks[0]
    # Exercise both residual branches at unit scale so the MLP and attention
    # gradients are large enough to compare against eager execution.
    with torch.no_grad():
        for gamma in (blk.gamma_1, blk.gamma_2):
            if gamma is not None:
                gamma.fill_(1.0)
    coords = bb._get_shared_per_block_rope_coords((8, 8, 8))
    x0 = torch.randn(2, 512 + bb.num_prefix_tokens, 480, device="cuda", dtype=torch.bfloat16) * 2.0 + 1.0

    def grads(fn):
        blk.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = fn(x)
        y.float().square().mean().backward()
        return (
            blk.rope_embed.radii.grad.float().clone(),
            blk.rope_embed.angles.grad.float().clone(),
            blk.attn.qkv.weight.grad.float().clone(),
            blk.mlp.fc1.weight.grad.float().clone(),
            blk.mlp.fc2.weight.grad.float().clone(),
        )

    ref = grads(lambda x: blk(x, rope_coords=coords))
    if use_triton_attention:
        from vesuvius.neural_tracing.winding_models.atlas_surface._attention import patch_attention48

        patch_attention48(bb)
    bb.checkpoint_save_attention = True
    if projections != "none":
        from vesuvius.neural_tracing.winding_models.atlas_surface._attention import patch_projection_checkpointing

        patch_projection_checkpointing(bb, projections)
    compiled_fn = torch.compile(
        lambda x: checkpoint(blk, x, rope_coords=coords, use_reentrant=False, **bb._attention_checkpoint_kwargs())
    )
    got = grads(compiled_fn)
    for name, a, b in zip(("radii", "angles", "qkv", "fc1", "fc2"), got, ref):
        assert b.norm().item() > 1e-4, f"{name} ref grad unexpectedly tiny: {b.norm().item()}"
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        rel_norm = abs(a.norm().item() - b.norm().item()) / max(b.norm().item(), 1e-8)
        assert cos > 0.999 and rel_norm < 0.02, f"{name}: cos={cos:.5f}, rel_norm={rel_norm:.4f}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON and torch.cuda.get_device_capability() == (12, 0)),
                    reason="needs SM120 + Triton")
@pytest.mark.parametrize("tokens", [63, 128, 389])
def test_attention48_matches_sdpa(tokens):
    """Include prefix tails, batched heads, noncontiguous qkv slices and upstream gradient."""
    from vesuvius.neural_tracing.winding_models.atlas_surface._attention import _attn48

    torch.manual_seed(11)
    packed = torch.randn(2, tokens, 3, 4, 48, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q, k, v = packed.unbind(2)
    grad = torch.randn_like(packed)[:, :, 0]
    actual, lse = _attn48(q.contiguous(), k.contiguous(), v.contiguous())
    assert not lse.requires_grad
    qh, kh, vh = (t.transpose(1, 2).float() for t in (q, k, v))
    logits = (qh @ kh.transpose(-1, -2)) / 48**0.5
    expected = (logits.softmax(-1) @ vh).transpose(1, 2)
    torch.testing.assert_close(lse, logits.logsumexp(-1), atol=2.e-4, rtol=1.e-4)
    got, = torch.autograd.grad(actual, packed, grad)
    ref, = torch.autograd.grad(expected, packed, grad.float())
    for a, b in [(actual, expected), *zip(got.unbind(2), ref.unbind(2))]:
        assert (a.float() - b.float()).norm() < 0.01 * b.float().norm()


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="needs CUDA + Triton")
def test_stem_weight_gradient():
    from vesuvius.neural_tracing.winding_models.triton_kernels import patch_stem_grad

    torch.manual_seed(17)
    model = AtlasV9Model(init_backbone="none").cuda()
    stem = model.backbone.down_projection.stem
    conv = stem.convs[0].conv
    x = torch.randn(2, 1, 11, 13, 71, device="cuda")
    grad = torch.randn(2, 11, 13, 71, 32, device="cuda", dtype=torch.bfloat16).movedim(-1, 1)
    params = (conv.weight, conv.bias)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = conv(x)
        patch_stem_grad(stem)
        actual = conv(x)
    torch.testing.assert_close(actual, expected)
    for a, b in zip(torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad)):
        assert (a - b).norm() < 0.01 * b.norm()
    # Attribution and other uses that require CT gradients must use the ordinary convolution.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = conv(x.requires_grad_())
    assert torch.isfinite(torch.autograd.grad(y, x, grad)[0]).all()
