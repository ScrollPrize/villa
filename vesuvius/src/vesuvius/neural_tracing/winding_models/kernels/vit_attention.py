"""Spatial attention modes for the 3D transformer."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
#    Replaces EvaAttention._attention on selected blocks with:
#      - "full"            : original all-to-all 3D FlashAttention (baseline)
#      - "plane_axial"     : all blocks alternate 2D planes (XY -> XZ -> YZ, 24x24 tokens) + global prefix relay
#      - "plane_axial_g1"  : 9 plane-axial blocks + 1 full global block (block 4)
#      - "plane_axial_g2"  : 8 plane-axial blocks + 2 full global blocks (blocks 4, 9)
#      - "plane_axial_g3"  : 7 plane-axial blocks + 3 full global blocks (blocks 4, 7, 9; preserves g2 axes)
#      - "plane_axial_g3_369" : 7 plane-axial blocks + 3 full global blocks (blocks 3, 6, 9)
#      - "plane_axial_g3_369_pkv2" : 7 plane-axial blocks + 3 2x2x2 avg-pooled-KV global blocks (blocks 3, 6, 9)
#      - "win8_g2"         : 8 3D 8^3-window blocks + 2 full global blocks (blocks 4, 9)
#      - "win8_shift"      : 10 alternating regular / half-shifted 3D 8^3-window blocks + global prefix relay
#      - "win8_shift_g2"   : 8 alternating regular / shifted 8^3-window blocks + 2 global blocks (blocks 4, 9)
#      - "axial1d"         : 10 alternating 1D axial line blocks (Z -> Y -> X, 24 tokens) + global prefix relay
#      - "axial1d_g2"      : 8 alternating 1D axial line blocks + 2 full global blocks (blocks 4, 9)
# ---------------------------------------------------------------------------

VALID_VIT_ATTENTION_MODES = (
    "full",
    "plane_axial",
    "plane_axial_g1",
    "plane_axial_g2",
    "plane_axial_g3",
    "plane_axial_g3_369",
    "plane_axial_g3_369_pkv2",
    "win8_g2",
    "win8_shift",
    "win8_shift_g2",
    "axial1d",
    "axial1d_g2",
)


def _sdpa_with_prefix_groups(
    attn_mod: nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_fn,
    ungroup_fn,
    n_groups: int,
    spatial_shape: tuple[int, int, int],
) -> torch.Tensor:
    """Run Flash SDPA on grouped 3D patch tokens with global prefix relay tokens."""
    b, h, _, c = q.shape
    p = int(getattr(attn_mod, "num_prefix_tokens", 0))
    dropout_p = attn_mod.attn_drop.p if attn_mod.training else 0.0
    sdpa_pri = getattr(attn_mod, "attention_priority", None)

    def _call_sdpa(qq, kk, vv):
        if sdpa_pri is None:
            return F.scaled_dot_product_attention(qq, kk, vv, dropout_p=dropout_p)
        from torch.nn.attention import sdpa_kernel
        with sdpa_kernel(sdpa_pri, set_priority=True):
            return F.scaled_dot_product_attention(qq, kk, vv, dropout_p=dropout_p)

    qg = group_fn(q[:, :, p:])
    kg = group_fn(k[:, :, p:])
    vg = group_fn(v[:, :, p:])
    if p > 0:
        pk = k[:, :, :p].unsqueeze(1).expand(b, n_groups, h, p, c).reshape(b * n_groups, h, p, c)
        pv = v[:, :, :p].unsqueeze(1).expand(b, n_groups, h, p, c).reshape(b * n_groups, h, p, c)
        kg = torch.cat((pk, kg), dim=-2)
        vg = torch.cat((pv, vg), dim=-2)

    out_g = _call_sdpa(qg, kg, vg)
    patches = ungroup_fn(out_g).reshape(b, h, spatial_shape[0] * spatial_shape[1] * spatial_shape[2], c)
    if p <= 0:
        return patches
    prefix = _call_sdpa(q[:, :, :p], k, v)
    return torch.cat((prefix, patches), dim=-2)


def _make_plane_axial_attn_fn(attn_mod: nn.Module, slice_axis: int):
    orig_attn = attn_mod._attention

    def _plane_attn(q, k, v, *, attn_mask=None, spatial_shape=None):
        if attn_mask is not None or spatial_shape is None or len(spatial_shape) != 3:
            return orig_attn(q, k, v, attn_mask=attn_mask, spatial_shape=spatial_shape)
        d, hs, ws = int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2])
        b, h, _, c = q.shape
        if slice_axis == 0:
            # XY planes: (B*D, H, Hs*Ws, C)
            n_grp = d
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 2, 1, 3, 4, 5).reshape(b * d, h, hs * ws, c)
            def ungrp(t):
                return t.reshape(b, d, h, hs, ws, c).permute(0, 2, 1, 3, 4, 5)
        elif slice_axis == 1:
            # XZ planes: (B*Hs, H, D*Ws, C)
            n_grp = hs
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 3, 1, 2, 4, 5).reshape(b * hs, h, d * ws, c)
            def ungrp(t):
                return t.reshape(b, hs, h, d, ws, c).permute(0, 2, 3, 1, 4, 5)
        else:
            # YZ planes: (B*Ws, H, D*Hs, C)
            n_grp = ws
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 4, 1, 2, 3, 5).reshape(b * ws, h, d * hs, c)
            def ungrp(t):
                return t.reshape(b, ws, h, d, hs, c).permute(0, 2, 3, 4, 1, 5)
        return _sdpa_with_prefix_groups(attn_mod, q, k, v, grp, ungrp, n_grp, (d, hs, ws))

    return _plane_attn


def _make_window3d_attn_fn(attn_mod: nn.Module, win_size: int = 8, shifted: bool = False):
    orig_attn = attn_mod._attention

    def _win_attn(q, k, v, *, attn_mask=None, spatial_shape=None):
        if attn_mask is not None or spatial_shape is None or len(spatial_shape) != 3:
            return orig_attn(q, k, v, attn_mask=attn_mask, spatial_shape=spatial_shape)
        d, hs, ws = int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2])
        wd = win_size if d % win_size == 0 else d
        wh = win_size if hs % win_size == 0 else hs
        ww = win_size if ws % win_size == 0 else ws
        if wd == d and wh == hs and ww == ws:
            return orig_attn(q, k, v, attn_mask=attn_mask, spatial_shape=spatial_shape)
        b, h, _, c = q.shape
        gd, gh, gw = d // wd, hs // wh, ws // ww
        n_grp = gd * gh * gw
        sh = (-(wd // 2), -(wh // 2), -(ww // 2)) if shifted else None
        inv_sh = (wd // 2, wh // 2, ww // 2) if shifted else None

        def grp(t):
            x = t.reshape(b, h, d, hs, ws, c)
            if sh is not None:
                x = torch.roll(x, shifts=sh, dims=(2, 3, 4))
            x = x.reshape(b, h, gd, wd, gh, wh, gw, ww, c)
            return x.permute(0, 2, 4, 6, 1, 3, 5, 7, 8).reshape(b * n_grp, h, wd * wh * ww, c)

        def ungrp(t):
            x = t.reshape(b, gd, gh, gw, h, wd, wh, ww, c).permute(0, 4, 1, 5, 2, 6, 3, 7, 8).reshape(b, h, d, hs, ws, c)
            if inv_sh is not None:
                x = torch.roll(x, shifts=inv_sh, dims=(2, 3, 4))
            return x

        return _sdpa_with_prefix_groups(attn_mod, q, k, v, grp, ungrp, n_grp, (d, hs, ws))

    return _win_attn


def _make_axial1d_attn_fn(attn_mod: nn.Module, axis: int):
    orig_attn = attn_mod._attention

    def _ax_attn(q, k, v, *, attn_mask=None, spatial_shape=None):
        if attn_mask is not None or spatial_shape is None or len(spatial_shape) != 3:
            return orig_attn(q, k, v, attn_mask=attn_mask, spatial_shape=spatial_shape)
        d, hs, ws = int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2])
        b, h, _, c = q.shape
        if axis == 0:
            n_grp = hs * ws
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 3, 4, 1, 2, 5).reshape(b * n_grp, h, d, c)
            def ungrp(t):
                return t.reshape(b, hs, ws, h, d, c).permute(0, 3, 4, 1, 2, 5)
        elif axis == 1:
            n_grp = d * ws
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 2, 4, 1, 3, 5).reshape(b * n_grp, h, hs, c)
            def ungrp(t):
                return t.reshape(b, d, ws, h, hs, c).permute(0, 3, 1, 4, 2, 5)
        else:
            n_grp = d * hs
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 2, 3, 1, 4, 5).reshape(b * n_grp, h, ws, c)
            def ungrp(t):
                return t.reshape(b, d, hs, h, ws, c).permute(0, 3, 1, 2, 4, 5)
        return _sdpa_with_prefix_groups(attn_mod, q, k, v, grp, ungrp, n_grp, (d, hs, ws))

    return _ax_attn


def _pool_rope_midpoint(
    rope: tuple[torch.Tensor, torch.Tensor],
    spatial_shape: tuple[int, int, int],
    pool_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact unit-circle midpoint RoPE `(sin, cos)` for `pool_k^3` spatial pooling."""
    sin, cos = rope
    d, hs, ws = spatial_shape
    c = sin.shape[-1]
    lead = sin.shape[:-2]
    b_lead = 1
    for v in lead:
        b_lead *= int(v)
    s_p = (
        F.avg_pool3d(
            sin.float().reshape(b_lead, d, hs, ws, c).permute(0, 4, 1, 2, 3),
            pool_k,
            pool_k,
        )
        .permute(0, 2, 3, 4, 1)
        .reshape(*lead, -1, c)
    )
    c_p = (
        F.avg_pool3d(
            cos.float().reshape(b_lead, d, hs, ws, c).permute(0, 4, 1, 2, 3),
            pool_k,
            pool_k,
        )
        .permute(0, 2, 3, 4, 1)
        .reshape(*lead, -1, c)
    )
    norm = (s_p.square() + c_p.square()).sqrt().clamp_min(1e-6)
    return (s_p / norm).to(dtype=sin.dtype), (c_p / norm).to(dtype=cos.dtype)


def _make_pooled_kv_global_fwd_fn(blk: nn.Module, attn_mod: nn.Module, pool_k: int = 2):
    """Global 3D attention with exact `pool_k^3` pre-norm/pre-RoPE avg-pooled K & V.

    Fixes three distortions of naive post-RoPE key pooling (100% O_h equivariant, zero new params):
      1. Pools spatial K & V BEFORE `k_norm` so pooled keys keep exact unit RMS norm.
      2. Applies exact cell-center midpoint RoPE to pooled K (no high-frequency RoPE phase damping).
      3. Adds exact `-log(pool_k^3)` count-correction to prefix key logits via 8 padded head dims
         (keeps FlashAttention active on the same headdim=64 kernel, zero graph breaks).
    """
    from dinovol_2.model.rope import apply_rotary_embedding

    orig_fwd = attn_mod.forward
    p = int(getattr(attn_mod, "num_prefix_tokens", 0))
    sdpa_pri = getattr(attn_mod, "attention_priority", None)
    scale = float(attn_mod.scale)
    pad_dim = 8
    prefix_bias_val = -math.log(float(pool_k**3)) / (float(pad_dim) * scale)

    def _pooled_global_fwd(x, rope=None, attn_mask=None, rope_shape=None):
        if attn_mask is not None or rope_shape is None or len(rope_shape) != 3:
            return orig_fwd(x, rope=rope, attn_mask=attn_mask, rope_shape=rope_shape)
        d, hs, ws = int(rope_shape[0]), int(rope_shape[1]), int(rope_shape[2])
        if d % pool_k or hs % pool_k or ws % pool_k:
            return orig_fwd(x, rope=rope, attn_mask=attn_mask, rope_shape=rope_shape)

        b, n, _ = x.shape
        if attn_mod.qkv is not None:
            if attn_mod.q_bias is None:
                qkv = attn_mod.qkv(x)
            else:
                qkv_bias = torch.cat((attn_mod.q_bias, attn_mod.k_bias, attn_mod.v_bias))
                if attn_mod.qkv_bias_separate:
                    qkv = attn_mod.qkv(x) + qkv_bias
                else:
                    qkv = F.linear(x, weight=attn_mod.qkv.weight, bias=qkv_bias)
            qkv = qkv.reshape(b, n, 3, attn_mod.num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
        else:
            q = attn_mod.q_proj(x).reshape(b, n, attn_mod.num_heads, -1).transpose(1, 2)
            k = attn_mod.k_proj(x).reshape(b, n, attn_mod.num_heads, -1).transpose(1, 2)
            v = attn_mod.v_proj(x).reshape(b, n, attn_mod.num_heads, -1).transpose(1, 2)

        h, c = q.shape[1], q.shape[3]
        kp_s = (
            F.avg_pool3d(
                k[:, :, p:].reshape(b * h, d, hs, ws, c).permute(0, 4, 1, 2, 3),
                pool_k,
                pool_k,
            )
            .permute(0, 2, 3, 4, 1)
            .reshape(b, h, -1, c)
        )
        vp_s = (
            F.avg_pool3d(
                v[:, :, p:].reshape(b * h, d, hs, ws, c).permute(0, 4, 1, 2, 3),
                pool_k,
                pool_k,
            )
            .permute(0, 2, 3, 4, 1)
            .reshape(b, h, -1, c)
        )
        if p > 0:
            kp = torch.cat((k[:, :, :p], kp_s), dim=-2)
            vp = torch.cat((v[:, :, :p], vp_s), dim=-2)
        else:
            kp, vp = kp_s, vp_s

        q = attn_mod.q_norm(q).type_as(v)
        kp = attn_mod.k_norm(kp).type_as(v)

        if rope is not None:
            q = apply_rotary_embedding(q, rope, prefix_tokens=p).type_as(v)
            rope_embed = getattr(blk, "rope_embed", None)
            if rope_embed is not None and not rope_embed.training:
                rope_p = rope_embed.get_embed((d // pool_k, hs // pool_k, ws // pool_k))
            else:
                rope_p = _pool_rope_midpoint(rope, (d, hs, ws), pool_k)
            kp = apply_rotary_embedding(kp, rope_p, prefix_tokens=p).type_as(v)

        dropout_p = attn_mod.attn_drop.p if attn_mod.training else 0.0
        if p > 0:
            n_sp = kp.shape[2] - p
            q_in = torch.cat((q, torch.ones((b, h, n, pad_dim), dtype=q.dtype, device=q.device)), dim=-1)
            k_pad = torch.cat(
                (
                    torch.full((b, h, p, pad_dim), prefix_bias_val, dtype=kp.dtype, device=kp.device),
                    torch.zeros((b, h, n_sp, pad_dim), dtype=kp.dtype, device=kp.device),
                ),
                dim=-2,
            )
            k_in = torch.cat((kp, k_pad), dim=-1)
            v_in = torch.cat((vp, torch.zeros((b, h, p + n_sp, pad_dim), dtype=vp.dtype, device=vp.device)), dim=-1)
            if sdpa_pri is None:
                out = F.scaled_dot_product_attention(q_in, k_in, v_in, dropout_p=dropout_p, scale=scale)[..., :c]
            else:
                from torch.nn.attention import sdpa_kernel
                with sdpa_kernel(sdpa_pri, set_priority=True):
                    out = F.scaled_dot_product_attention(q_in, k_in, v_in, dropout_p=dropout_p, scale=scale)[..., :c]
        else:
            if sdpa_pri is None:
                out = F.scaled_dot_product_attention(q, kp, vp, dropout_p=dropout_p, scale=scale)
            else:
                from torch.nn.attention import sdpa_kernel
                with sdpa_kernel(sdpa_pri, set_priority=True):
                    out = F.scaled_dot_product_attention(q, kp, vp, dropout_p=dropout_p, scale=scale)

        out = out.transpose(1, 2).reshape(b, n, -1)
        out = attn_mod.norm(out)
        out = attn_mod.proj(out)
        out = attn_mod.proj_drop(out)
        return out

    return _pooled_global_fwd


def patch_fast_vit_attention(backbone: nn.Module, mode: str = "full") -> int:
    """Patch `backbone.blocks[i].attn` in-place to a fast 3D attention pattern.

    Preserves 100% of pretrained parameters and state_dict keys (zero new parameters).
    """
    mode = str(mode).lower().strip()
    if mode not in VALID_VIT_ATTENTION_MODES:
        raise ValueError(f"Unknown vit_attention_mode={mode!r}; expected one of {VALID_VIT_ATTENTION_MODES}")
    if mode == "full" or not hasattr(backbone, "blocks"):
        return 0

    blocks = list(backbone.blocks)
    n_blk = len(blocks)
    pooled_kv_k = 0
    base_mode = mode
    if base_mode.endswith("_pkv2"):
        pooled_kv_k = 2
        base_mode = base_mode[:-5]

    global_set: set[int] = set()
    # Base g2 global indices used to keep remaining plane-axial axes identical when promoting g2 -> g3
    base_g2_set = {n_blk // 2 - 1, n_blk - 1} if n_blk >= 2 else set()
    preserve_g2_axes = False
    if base_mode.endswith("_g3_369"):
        global_set = {3, 6, 9} if n_blk >= 10 else {n_blk // 3, (2 * n_blk) // 3, n_blk - 1}
    elif base_mode.endswith("_g3"):
        global_set = {n_blk // 2 - 1, (3 * n_blk) // 4, n_blk - 1} if n_blk >= 3 else set()
        preserve_g2_axes = True
    elif base_mode.endswith("_g2"):
        global_set = set(base_g2_set)
    elif base_mode.endswith("_g1"):
        global_set = {n_blk // 2 - 1} if n_blk >= 2 else set()

    patched = 0
    local_idx = 0
    for bi, blk in enumerate(blocks):
        attn = getattr(blk, "attn", None)
        if attn is None or not hasattr(attn, "_attention"):
            continue
        if bi in global_set:
            if pooled_kv_k > 1:
                attn.forward = _make_pooled_kv_global_fwd_fn(blk, attn, pool_k=pooled_kv_k)
                patched += 1
            if preserve_g2_axes and bi not in base_g2_set:
                local_idx += 1
            continue
        if base_mode.startswith("plane_axial"):
            attn._attention = _make_plane_axial_attn_fn(attn, slice_axis=local_idx % 3)
        elif base_mode.startswith("win8_shift"):
            attn._attention = _make_window3d_attn_fn(attn, win_size=8, shifted=(local_idx % 2 == 1))
        elif base_mode.startswith("win8"):
            attn._attention = _make_window3d_attn_fn(attn, win_size=8, shifted=False)
        elif base_mode.startswith("axial1d"):
            attn._attention = _make_axial1d_attn_fn(attn, axis=local_idx % 3)
        local_idx += 1
        patched += 1
    return patched
