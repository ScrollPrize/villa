from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _resample_crop_kernel(
        raw_ptr,
        holds_ptr,
        theta_ptr,
        ct_out_ptr,
        valid_out_ptr,
        D,
        H,
        W,
        NTY,
        NTX,
        SIDE,
        inv_scale,
        TILE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        total = SIDE * SIDE * SIDE
        mask = idx < total

        t00 = tl.load(theta_ptr + 0)
        t01 = tl.load(theta_ptr + 1)
        t02 = tl.load(theta_ptr + 2)
        t03 = tl.load(theta_ptr + 3)
        t10 = tl.load(theta_ptr + 4)
        t11 = tl.load(theta_ptr + 5)
        t12 = tl.load(theta_ptr + 6)
        t13 = tl.load(theta_ptr + 7)
        t20 = tl.load(theta_ptr + 8)
        t21 = tl.load(theta_ptr + 9)
        t22 = tl.load(theta_ptr + 10)
        t23 = tl.load(theta_ptr + 11)

        inv_s = 2.0 / (SIDE - 1.0)
        sx = 0.5 * (W - 1.0)
        sy = 0.5 * (H - 1.0)
        sz = 0.5 * (D - 1.0)

        mx_x = sx * t00 * inv_s
        mx_y = sx * t01 * inv_s
        mx_z = sx * t02 * inv_s
        mx_c = sx * (t03 - t00 - t01 - t02 + 1.0)

        my_x = sy * t10 * inv_s
        my_y = sy * t11 * inv_s
        my_z = sy * t12 * inv_s
        my_c = sy * (t13 - t10 - t11 - t12 + 1.0)

        mz_x = sz * t20 * inv_s
        mz_y = sz * t21 * inv_s
        mz_z = sz * t22 * inv_s
        mz_c = sz * (t23 - t20 - t21 - t22 + 1.0)

        ox = (idx % SIDE).to(tl.float32)
        oy = ((idx // SIDE) % SIDE).to(tl.float32)
        oz = (idx // (SIDE * SIDE)).to(tl.float32)

        fx = mx_x * ox + mx_y * oy + mx_z * oz + mx_c
        fy = my_x * ox + my_y * oy + my_z * oz + my_c
        fz = mz_x * ox + mz_y * oy + mz_z * oz + mz_c

        z0 = tl.floor(fz).to(tl.int32)
        y0 = tl.floor(fy).to(tl.int32)
        x0 = tl.floor(fx).to(tl.int32)

        wz1 = fz - z0.to(tl.float32)
        wz0 = 1.0 - wz1
        wy1 = fy - y0.to(tl.float32)
        wy0 = 1.0 - wy1
        wx1 = fx - x0.to(tl.float32)
        wx0 = 1.0 - wx1

        z1 = z0 + 1
        y1 = y0 + 1
        x1 = x0 + 1

        z0_ok = (z0 >= 0) & (z0 < D)
        z1_ok = (z1 >= 0) & (z1 < D)
        y0_ok = (y0 >= 0) & (y0 < H)
        y1_ok = (y1 >= 0) & (y1 < H)
        x0_ok = (x0 >= 0) & (x0 < W)
        x1_ok = (x1 >= 0) & (x1 < W)

        ty0 = y0 // TILE
        ty1 = y1 // TILE
        tx0 = x0 // TILE
        tx1 = x1 // TILE

        ct_acc = tl.zeros([BLOCK], dtype=tl.float32)
        v_acc = tl.zeros([BLOCK], dtype=tl.float32)

        m000 = mask & z0_ok & y0_ok & x0_ok
        w000 = wz0 * wy0 * wx0
        ct_acc += w000 * tl.load(raw_ptr + (z0 * H + y0) * W + x0, mask=m000, other=0).to(tl.float32)
        v_acc += w000 * tl.load(holds_ptr + (z0 * NTY + ty0) * NTX + tx0, mask=m000, other=0).to(tl.float32)

        m001 = mask & z0_ok & y0_ok & x1_ok
        w001 = wz0 * wy0 * wx1
        ct_acc += w001 * tl.load(raw_ptr + (z0 * H + y0) * W + x1, mask=m001, other=0).to(tl.float32)
        v_acc += w001 * tl.load(holds_ptr + (z0 * NTY + ty0) * NTX + tx1, mask=m001, other=0).to(tl.float32)

        m010 = mask & z0_ok & y1_ok & x0_ok
        w010 = wz0 * wy1 * wx0
        ct_acc += w010 * tl.load(raw_ptr + (z0 * H + y1) * W + x0, mask=m010, other=0).to(tl.float32)
        v_acc += w010 * tl.load(holds_ptr + (z0 * NTY + ty1) * NTX + tx0, mask=m010, other=0).to(tl.float32)

        m011 = mask & z0_ok & y1_ok & x1_ok
        w011 = wz0 * wy1 * wx1
        ct_acc += w011 * tl.load(raw_ptr + (z0 * H + y1) * W + x1, mask=m011, other=0).to(tl.float32)
        v_acc += w011 * tl.load(holds_ptr + (z0 * NTY + ty1) * NTX + tx1, mask=m011, other=0).to(tl.float32)

        m100 = mask & z1_ok & y0_ok & x0_ok
        w100 = wz1 * wy0 * wx0
        ct_acc += w100 * tl.load(raw_ptr + (z1 * H + y0) * W + x0, mask=m100, other=0).to(tl.float32)
        v_acc += w100 * tl.load(holds_ptr + (z1 * NTY + ty0) * NTX + tx0, mask=m100, other=0).to(tl.float32)

        m101 = mask & z1_ok & y0_ok & x1_ok
        w101 = wz1 * wy0 * wx1
        ct_acc += w101 * tl.load(raw_ptr + (z1 * H + y0) * W + x1, mask=m101, other=0).to(tl.float32)
        v_acc += w101 * tl.load(holds_ptr + (z1 * NTY + ty0) * NTX + tx1, mask=m101, other=0).to(tl.float32)

        m110 = mask & z1_ok & y1_ok & x0_ok
        w110 = wz1 * wy1 * wx0
        ct_acc += w110 * tl.load(raw_ptr + (z1 * H + y1) * W + x0, mask=m110, other=0).to(tl.float32)
        v_acc += w110 * tl.load(holds_ptr + (z1 * NTY + ty1) * NTX + tx0, mask=m110, other=0).to(tl.float32)

        m111 = mask & z1_ok & y1_ok & x1_ok
        w111 = wz1 * wy1 * wx1
        ct_acc += w111 * tl.load(raw_ptr + (z1 * H + y1) * W + x1, mask=m111, other=0).to(tl.float32)
        v_acc += w111 * tl.load(holds_ptr + (z1 * NTY + ty1) * NTX + tx1, mask=m111, other=0).to(tl.float32)

        is_valid = v_acc > 0.999
        ct_val = tl.where(is_valid, ct_acc * inv_scale, 0.0)
        tl.store(ct_out_ptr + idx, ct_val, mask=mask)
        tl.store(valid_out_ptr + idx, is_valid, mask=mask)

    @triton.jit
    def _trilinear_knots(knots_ptr, base_off, oz, oy, ox, inv_d, inv_h, inv_w, K: tl.constexpr):
        k_max = K - 1
        k_max_f = (K - 1) * 1.0
        uz = tl.minimum(tl.maximum(oz * inv_d, 0.0), k_max_f)
        uy = tl.minimum(tl.maximum(oy * inv_h, 0.0), k_max_f)
        ux = tl.minimum(tl.maximum(ox * inv_w, 0.0), k_max_f)

        z0 = tl.minimum(tl.floor(uz).to(tl.int32), k_max - 1)
        y0 = tl.minimum(tl.floor(uy).to(tl.int32), k_max - 1)
        x0 = tl.minimum(tl.floor(ux).to(tl.int32), k_max - 1)

        wz1 = uz - z0.to(tl.float32)
        wz0 = 1.0 - wz1
        wy1 = uy - y0.to(tl.float32)
        wy0 = 1.0 - wy1
        wx1 = ux - x0.to(tl.float32)
        wx0 = 1.0 - wx1

        z1 = z0 + 1
        y1 = y0 + 1
        x1 = x0 + 1

        k2 = K * K
        c000 = tl.load(knots_ptr + base_off + z0 * k2 + y0 * K + x0)
        c001 = tl.load(knots_ptr + base_off + z0 * k2 + y0 * K + x1)
        c010 = tl.load(knots_ptr + base_off + z0 * k2 + y1 * K + x0)
        c011 = tl.load(knots_ptr + base_off + z0 * k2 + y1 * K + x1)
        c100 = tl.load(knots_ptr + base_off + z1 * k2 + y0 * K + x0)
        c101 = tl.load(knots_ptr + base_off + z1 * k2 + y0 * K + x1)
        c110 = tl.load(knots_ptr + base_off + z1 * k2 + y1 * K + x0)
        c111 = tl.load(knots_ptr + base_off + z1 * k2 + y1 * K + x1)

        c00 = c000 * wx0 + c001 * wx1
        c01 = c010 * wx0 + c011 * wx1
        c10 = c100 * wx0 + c101 * wx1
        c11 = c110 * wx0 + c111 * wx1
        c0 = c00 * wy0 + c01 * wy1
        c1 = c10 * wy0 + c11 * wy1
        return c0 * wz0 + c1 * wz1

    @triton.jit
    def _before_stats_kernel(
        ct_ptr,
        valid_ptr,
        stats_ptr,
        N,
        CHUNKS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        v = tl.program_id(0)
        bid = tl.program_id(1)
        stride = CHUNKS * BLOCK
        acc_c = 0.0
        acc_d = 0.0
        acc_d2 = 0.0
        acc_out = 0.0
        base = v * N
        for start in range(bid * BLOCK, N, stride):
            idx = start + tl.arange(0, BLOCK)
            mask = idx < N
            off = base + idx
            x = tl.load(ct_ptr + off, mask=mask, other=0.0)
            val = (tl.load(valid_ptr + off, mask=mask, other=0) != 0) & mask
            d = x - 0.25
            is_out = val & ((x < 0.0) | (x > 1.0))
            acc_c += tl.sum(val.to(tl.float32), axis=0)
            acc_d += tl.sum(tl.where(val, d, 0.0), axis=0)
            acc_d2 += tl.sum(tl.where(val, d * d, 0.0), axis=0)
            acc_out += tl.sum(is_out.to(tl.float32), axis=0)
        tl.atomic_add(stats_ptr + v * 4 + 0, acc_c)
        tl.atomic_add(stats_ptr + v * 4 + 1, acc_d)
        tl.atomic_add(stats_ptr + v * 4 + 2, acc_d2)
        tl.atomic_add(stats_ptr + v * 4 + 3, acc_out)

    @triton.jit
    def _remap_pre_mean_kernel(
        ct_ptr,
        valid_ptr,
        done_ptr,
        params_ptr,
        gknots_ptr,
        oknots_ptr,
        mean_sum_ptr,
        attempt,
        V,
        D,
        H,
        W,
        N,
        KNOTS: tl.constexpr,
        CHUNKS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        v = tl.program_id(0)
        if tl.load(done_ptr + v) != 0:
            return
        bid = tl.program_id(1)

        slot = attempt * V + v
        p_off = slot * 7
        gain = tl.load(params_ptr + p_off + 0)
        offset = tl.load(params_ptr + p_off + 1)
        gain_field = tl.load(params_ptr + p_off + 2)
        offset_field = tl.load(params_ptr + p_off + 3)

        inv_d = ((KNOTS - 1) * 1.0) / (D - 1.0)
        inv_h = ((KNOTS - 1) * 1.0) / (H - 1.0)
        inv_w = ((KNOTS - 1) * 1.0) / (W - 1.0)
        k_base = slot * (KNOTS * KNOTS * KNOTS)

        stride = CHUNKS * BLOCK
        base = v * N
        hw = H * W
        acc = 0.0
        for start in range(bid * BLOCK, N, stride):
            idx = start + tl.arange(0, BLOCK)
            mask = idx < N
            off = base + idx
            ox = (idx % W).to(tl.float32)
            oy = ((idx // W) % H).to(tl.float32)
            oz = (idx // hw).to(tl.float32)
            gfield = _trilinear_knots(gknots_ptr, k_base, oz, oy, ox, inv_d, inv_h, inv_w, KNOTS)
            ofield = _trilinear_knots(oknots_ptr, k_base, oz, oy, ox, inv_d, inv_h, inv_w, KNOTS)
            x = tl.load(ct_ptr + off, mask=mask, other=0.0)
            val = (tl.load(valid_ptr + off, mask=mask, other=0) != 0) & mask
            pre = gain * (1.0 + gain_field * gfield) * x + offset + offset_field * ofield
            acc += tl.sum(tl.where(val, pre, 0.0), axis=0)
        tl.atomic_add(mean_sum_ptr + v, acc)

    @triton.jit
    def _remap_apply_kernel(
        ct_ptr,
        valid_ptr,
        done_ptr,
        params_ptr,
        seeds_ptr,
        gknots_ptr,
        oknots_ptr,
        safe_count_ptr,
        before_mean_ptr,
        mean_sum_ptr,
        cand_ptr,
        after_stats_ptr,
        attempt,
        V,
        D,
        H,
        W,
        N,
        KNOTS: tl.constexpr,
        CHUNKS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        v = tl.program_id(0)
        if tl.load(done_ptr + v) != 0:
            return
        bid = tl.program_id(1)

        slot = attempt * V + v
        p_off = slot * 7
        gain = tl.load(params_ptr + p_off + 0)
        offset = tl.load(params_ptr + p_off + 1)
        gain_field = tl.load(params_ptr + p_off + 2)
        offset_field = tl.load(params_ptr + p_off + 3)
        contrast = tl.load(params_ptr + p_off + 4)
        gamma = tl.load(params_ptr + p_off + 5)
        noise = tl.load(params_ptr + p_off + 6)
        seed = tl.load(seeds_ptr + slot)

        safe_count = tl.load(safe_count_ptr + v)
        m0 = tl.load(before_mean_ptr + v)
        pre_mean = tl.load(mean_sum_ptr + v) / safe_count

        inv_d = ((KNOTS - 1) * 1.0) / (D - 1.0)
        inv_h = ((KNOTS - 1) * 1.0) / (H - 1.0)
        inv_w = ((KNOTS - 1) * 1.0) / (W - 1.0)
        k_base = slot * (KNOTS * KNOTS * KNOTS)

        stride = CHUNKS * BLOCK
        base = v * N
        hw = H * W
        acc_d = 0.0
        acc_d2 = 0.0
        acc_out = 0.0
        for start in range(bid * BLOCK, N, stride):
            idx = start + tl.arange(0, BLOCK)
            mask = idx < N
            off = base + idx
            ox = (idx % W).to(tl.float32)
            oy = ((idx // W) % H).to(tl.float32)
            oz = (idx // hw).to(tl.float32)
            gfield = _trilinear_knots(gknots_ptr, k_base, oz, oy, ox, inv_d, inv_h, inv_w, KNOTS)
            ofield = _trilinear_knots(oknots_ptr, k_base, oz, oy, ox, inv_d, inv_h, inv_w, KNOTS)

            x = tl.load(ct_ptr + off, mask=mask, other=0.0)
            val = (tl.load(valid_ptr + off, mask=mask, other=0) != 0) & mask

            pre = gain * (1.0 + gain_field * gfield) * x + offset + offset_field * ofield
            changed = (pre - pre_mean) * contrast + pre_mean
            sign = tl.where(changed > 0.0, 1.0, tl.where(changed < 0.0, -1.0, 0.0))
            changed = sign * tl.exp(gamma * tl.log(tl.maximum(tl.abs(changed), 1e-12)))
            changed = changed + noise * tl.randn(seed, idx)

            tl.store(cand_ptr + off, tl.where(val, changed, 0.0), mask=mask)

            d = changed - m0
            is_out = val & ((changed < 0.0) | (changed > 1.0))
            acc_d += tl.sum(tl.where(val, d, 0.0), axis=0)
            acc_d2 += tl.sum(tl.where(val, d * d, 0.0), axis=0)
            acc_out += tl.sum(is_out.to(tl.float32), axis=0)

        tl.atomic_add(after_stats_ptr + v * 3 + 0, acc_d)
        tl.atomic_add(after_stats_ptr + v * 3 + 1, acc_d2)
        tl.atomic_add(after_stats_ptr + v * 3 + 2, acc_out)

    @triton.jit
    def _remap_check_kernel(
        done_ptr,
        accept_ptr,
        safe_count_ptr,
        before_mean_ptr,
        before_std_ptr,
        before_out_ptr,
        mean_sum_ptr,
        after_stats_ptr,
        kept_outside,
        kept_mean,
        kept_spread,
        V,
        V_PAD: tl.constexpr,
    ):
        v = tl.arange(0, V_PAD)
        mask = v < V
        done = tl.load(done_ptr + v, mask=mask, other=1)
        safe_count = tl.load(safe_count_ptr + v, mask=mask, other=1.0)
        m0 = tl.load(before_mean_ptr + v, mask=mask, other=0.0)
        s0 = tl.load(before_std_ptr + v, mask=mask, other=0.0)
        o0 = tl.load(before_out_ptr + v, mask=mask, other=0.0)

        sum_d = tl.load(after_stats_ptr + v * 3 + 0, mask=mask, other=0.0)
        sum_d2 = tl.load(after_stats_ptr + v * 3 + 1, mask=mask, other=0.0)
        sum_out = tl.load(after_stats_ptr + v * 3 + 2, mask=mask, other=0.0)

        mean_d = sum_d / safe_count
        after_mean = m0 + mean_d
        after_var = tl.maximum(sum_d2 / safe_count - mean_d * mean_d, 0.0)
        after_std = tl.sqrt(after_var)
        after_out = sum_out / safe_count

        ok = (
            (after_out <= o0 + kept_outside)
            & (tl.abs(after_mean - m0) <= kept_mean)
            & (after_std >= kept_spread * s0)
        )
        accept = (done == 0) & ok
        new_done = tl.where(accept, 1, done)
        tl.store(accept_ptr + v, accept.to(tl.int32), mask=mask)
        tl.store(done_ptr + v, new_done, mask=mask)
        tl.store(mean_sum_ptr + v, 0.0, mask=mask)
        tl.store(after_stats_ptr + v * 3 + 0, 0.0, mask=mask)
        tl.store(after_stats_ptr + v * 3 + 1, 0.0, mask=mask)
        tl.store(after_stats_ptr + v * 3 + 2, 0.0, mask=mask)

    @triton.jit
    def _remap_commit_kernel(
        accept_ptr,
        cand_ptr,
        result_ptr,
        N,
        CHUNKS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        v = tl.program_id(0)
        if tl.load(accept_ptr + v) == 0:
            return
        bid = tl.program_id(1)
        stride = CHUNKS * BLOCK
        base = v * N
        for start in range(bid * BLOCK, N, stride):
            idx = start + tl.arange(0, BLOCK)
            mask = idx < N
            off = base + idx
            tl.store(result_ptr + off, tl.load(cand_ptr + off, mask=mask), mask=mask)


def resample_raw_crop_triton(
    raw_DHW: torch.Tensor,
    theta_34: torch.Tensor,
    side: int,
    *,
    tile: int = 8,
    ct_out_DHW: torch.Tensor | None = None,
    valid_out_DHW: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not TRITON_AVAILABLE or not raw_DHW.is_cuda:
        raise RuntimeError("resample_raw_crop_triton requires CUDA and triton")
    if raw_DHW.dtype == torch.uint8:
        inv_scale = 1.0 / 255.0
    elif raw_DHW.dtype in (torch.float32, torch.float16, torch.bfloat16):
        inv_scale = 1.0
    else:
        raise TypeError(f"unsupported dtype for triton resample: {raw_DHW.dtype}")

    raw_c_DHW = raw_DHW.contiguous()
    D, H, W = raw_c_DHW.shape
    if H % tile != 0 or W % tile != 0:
        raise ValueError(f"raw shape {(D, H, W)}: H and W must be multiples of tile={tile}")
    nty = H // tile
    ntx = W // tile
    holds_DIJ = (raw_c_DHW.reshape(D, nty, tile, ntx, tile).amax(dim=(2, 4)) != 0).to(torch.uint8).contiguous()
    theta_c_34 = theta_34.to(device=raw_c_DHW.device, dtype=torch.float32, non_blocking=True).contiguous()

    if ct_out_DHW is None:
        ct_out_DHW = torch.empty((side, side, side), dtype=torch.float32, device=raw_c_DHW.device)
    if valid_out_DHW is None:
        valid_out_DHW = torch.empty((side, side, side), dtype=torch.bool, device=raw_c_DHW.device)

    block = 512
    grid = (triton.cdiv(side * side * side, block),)
    _resample_crop_kernel[grid](
        raw_c_DHW,
        holds_DIJ,
        theta_c_34,
        ct_out_DHW,
        valid_out_DHW,
        D,
        H,
        W,
        nty,
        ntx,
        side,
        inv_scale,
        TILE=tile,
        BLOCK=block,
    )
    return ct_out_DHW, valid_out_DHW


def _draw_step_grid(
    step: tuple[float, float, float],
    otherwise: float,
    shape: tuple[int, int],
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    prob, low, high = step
    u_2AV = torch.rand((2, shape[0], shape[1]), generator=generator, dtype=torch.float32, device=device)
    return torch.where(u_2AV[0] < prob, low + u_2AV[1] * (high - low), otherwise)


def remap_intensity_batch_triton(
    ct_VDHW: torch.Tensor,
    valid_VDHW: torch.Tensor,
    generator: torch.Generator,
    *,
    remaps: dict[str, tuple[float, float, float]],
    field_knots: int,
    kept_attempts: int,
    kept_outside: float,
    kept_mean: float,
    kept_spread: float,
) -> torch.Tensor:
    if not TRITON_AVAILABLE or not ct_VDHW.is_cuda:
        raise RuntimeError("remap_intensity_batch_triton requires CUDA and triton")
    ct_c_VDHW = ct_VDHW.to(torch.float32).contiguous()
    valid_c_VDHW = valid_VDHW.to(torch.uint8).contiguous()
    V, D, H, W = ct_c_VDHW.shape
    N = D * H * W
    device = ct_c_VDHW.device

    chunks = 32
    block = 1024
    grid_vc = (V, chunks)
    stats_V4 = torch.zeros((V, 4), dtype=torch.float32, device=device)
    _before_stats_kernel[grid_vc](ct_c_VDHW, valid_c_VDHW, stats_V4, N, CHUNKS=chunks, BLOCK=block)

    count_V = stats_V4[:, 0]
    safe_count_V = count_V.clamp(min=1.0).contiguous()
    mean_d_V = stats_V4[:, 1] / safe_count_V
    before_mean_V = (0.25 + mean_d_V).contiguous()
    before_std_V = (stats_V4[:, 2] / safe_count_V - mean_d_V * mean_d_V).clamp(min=0.0).sqrt().contiguous()
    before_out_V = (stats_V4[:, 3] / safe_count_V).contiguous()
    done_V = (count_V == 0).to(torch.int32).contiguous()

    shape_av = (kept_attempts, V)
    prob_g, low_g, high_g = remaps["gamma"]
    log_gamma = (prob_g, math.log(low_g), math.log(high_g))
    params_AV7 = torch.stack(
        [
            _draw_step_grid(remaps["gain"], 1.0, shape_av, device, generator),
            _draw_step_grid(remaps["offset"], 0.0, shape_av, device, generator),
            _draw_step_grid(remaps["gain_field"], 0.0, shape_av, device, generator),
            _draw_step_grid(remaps["offset_field"], 0.0, shape_av, device, generator),
            _draw_step_grid(remaps["contrast"], 1.0, shape_av, device, generator),
            torch.exp(_draw_step_grid(log_gamma, 0.0, shape_av, device, generator)),
            _draw_step_grid(remaps["noise"], 0.0, shape_av, device, generator),
        ],
        dim=-1,
    ).contiguous()
    knot_count = field_knots * field_knots * field_knots
    gknots_AVK = (2.0 * torch.rand((kept_attempts, V, knot_count), generator=generator, dtype=torch.float32, device=device) - 1.0).contiguous()
    oknots_AVK = (2.0 * torch.rand((kept_attempts, V, knot_count), generator=generator, dtype=torch.float32, device=device) - 1.0).contiguous()
    seeds_AV = torch.randint(0, 2**31 - 1, shape_av, generator=generator, dtype=torch.int32, device=device).contiguous()

    result_VDHW = ct_c_VDHW.clone()
    cand_VDHW = torch.empty_like(ct_c_VDHW)
    mean_sum_V = torch.zeros((V,), dtype=torch.float32, device=device)
    after_stats_V3 = torch.zeros((V, 3), dtype=torch.float32, device=device)
    accept_V = torch.empty((V,), dtype=torch.int32, device=device)
    v_pad = triton.next_power_of_2(max(V, 1))

    for attempt in range(kept_attempts):
        _remap_pre_mean_kernel[grid_vc](
            ct_c_VDHW,
            valid_c_VDHW,
            done_V,
            params_AV7,
            gknots_AVK,
            oknots_AVK,
            mean_sum_V,
            attempt,
            V,
            D,
            H,
            W,
            N,
            KNOTS=field_knots,
            CHUNKS=chunks,
            BLOCK=block,
        )
        _remap_apply_kernel[grid_vc](
            ct_c_VDHW,
            valid_c_VDHW,
            done_V,
            params_AV7,
            seeds_AV,
            gknots_AVK,
            oknots_AVK,
            safe_count_V,
            before_mean_V,
            mean_sum_V,
            cand_VDHW,
            after_stats_V3,
            attempt,
            V,
            D,
            H,
            W,
            N,
            KNOTS=field_knots,
            CHUNKS=chunks,
            BLOCK=block,
        )
        _remap_check_kernel[(1,)](
            done_V,
            accept_V,
            safe_count_V,
            before_mean_V,
            before_std_V,
            before_out_V,
            mean_sum_V,
            after_stats_V3,
            kept_outside,
            kept_mean,
            kept_spread,
            V,
            V_PAD=v_pad,
        )
        _remap_commit_kernel[grid_vc](
            accept_V,
            cand_VDHW,
            result_VDHW,
            N,
            CHUNKS=chunks,
            BLOCK=block,
        )
    return result_VDHW.to(ct_VDHW.dtype)
