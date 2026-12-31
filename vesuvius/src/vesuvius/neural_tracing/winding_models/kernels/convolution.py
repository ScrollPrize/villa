"""Channels-last 3D convolution and specialized training gradients."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ._triton import HAS_TRITON, tl, triton


def convert_conv3d_to_channels_last_3d(module: nn.Module) -> None:
    """Convert all 5D parameters inside `module` (Conv3d/ConvTranspose3d weights) to channels_last_3d."""
    for p in module.parameters():
        if p.ndim == 5:
            p.data = p.data.to(memory_format=torch.channels_last_3d)


# ---------------------------------------------------------------------------
# Channels-last 3x3x3 convolution for few channels (dilated, stride 1, "same" padding)
#    cuDNN runs these 16-channel 192³ layers (SheetSnapHead) far below tensor-core speed. Forward: one tl.dot per tap
#    and 16-channel input chunk over a tile of voxels; input gradient: the same kernel with flipped, transposed weights;
#    weight gradient: per-tap reductions over voxel chunks. bf16 in, fp32 accumulation, bf16 out (as cuDNN under
#    autocast); only the summation order differs from F.conv3d.
# ---------------------------------------------------------------------------

_CONV_CK = 16  # channel chunk = tl.dot K / N granularity

if HAS_TRITON:

    @triton.jit
    def _conv333_cl_fwd_kernel(
        X_ptr, W_ptr, B_ptr, Y_ptr, Aux_ptr,
        NV, D, H, Wd,
        CIN: tl.constexpr, AUX: tl.constexpr, NCK: tl.constexpr, COUT: tl.constexpr, COUT_P: tl.constexpr,
        DIL: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        CK: tl.constexpr = 16
        pid = tl.program_id(0)
        v = pid.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        vm = v < NV
        xi = v % Wd
        t = v // Wd
        yi = t % H
        zi = (t // H) % D
        co = tl.arange(0, COUT_P)
        ck = tl.arange(0, CK)
        acc = tl.zeros((BLOCK_M, COUT_P), dtype=tl.float32)
        for kz in tl.static_range(3):
            zz = zi + (kz - 1) * DIL
            mz = vm & (zz >= 0) & (zz < D)
            for ky in tl.static_range(3):
                yy = yi + (ky - 1) * DIL
                myz = mz & (yy >= 0) & (yy < H)
                for kx in tl.static_range(3):
                    xx = xi + (kx - 1) * DIL
                    m = myz & (xx >= 0) & (xx < Wd)
                    nb = v + ((kz - 1) * DIL * H + (ky - 1) * DIL) * Wd + (kx - 1) * DIL
                    tap = (kz * 3 + ky) * 3 + kx
                    for c in tl.static_range(NCK):
                        ci = c * CK + ck
                        if AUX and c == NCK - 1:
                            a = tl.load(Aux_ptr + nb[:, None] * AUX + ck[None, :],
                                        mask=m[:, None] & (ck[None, :] < AUX), other=0.0)
                        else:
                            a = tl.load(X_ptr + nb[:, None] * CIN + ci[None, :],
                                        mask=m[:, None] & (ci[None, :] < CIN), other=0.0)
                        w = tl.load(W_ptr + ((tap * NCK + c) * CK + ck)[:, None] * COUT_P + co[None, :])
                        acc += tl.dot(a, w)
        if HAS_BIAS:
            acc += tl.load(B_ptr + co, mask=co < COUT, other=0.0).to(tl.float32)[None, :]
        tl.store(Y_ptr + v[:, None] * COUT + co[None, :], acc.to(Y_ptr.dtype.element_ty),
                 mask=vm[:, None] & (co[None, :] < COUT))

    @triton.jit
    def _conv333_rows_kernel(
        X, Weight, Bias, Y, Aux, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
        C: tl.constexpr, O: tl.constexpr, DIL: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
    ):
        # Interleave rows by dilation. Four output rows need only six distinct
        # input rows at each (z, x) offset, instead of loading twelve.
        pid = tl.program_id(0)
        tile = pid // (W // BLOCK)
        row = tile // DIL * (ROWS * DIL) + tile % DIL
        x = pid % (W // BLOCK) * BLOCK + tl.arange(0, BLOCK)
        y = row % H
        z = row // H % D
        ci = tl.arange(0, C)
        co = tl.arange(0, O)
        K: tl.constexpr = C if Aux is None else C + 16
        acc = ()
        for j in tl.static_range(ROWS):
            acc += (tl.full((BLOCK, O), 0., tl.float32),)
        for dz in tl.static_range(-1, 2):
            zz = z + dz * DIL
            for dy in tl.static_range(-1, ROWS + 1):
                src = row + (dz * H + dy) * DIL
                yy = y + dy * DIL
                for dx in tl.static_range(-1, 2):
                    xx = x + dx * DIL
                    valid = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H) & (zz >= 0) & (zz < D)
                    a = tl.load(X + (src * W + xx[:, None]) * C + ci[None, :], mask=valid[:, None], other=0.)
                    updated = ()
                    for j in tl.static_range(ROWS):
                        if j - 1 <= dy and dy <= j + 1:
                            tap = (dz + 1) * 9 + (dy - j + 1) * 3 + dx + 1
                            w = tl.load(Weight + (tap * K + ci[:, None]) * O + co[None, :])
                            updated += (tl.dot(a, w, acc[j]),)
                        else:
                            updated += (acc[j],)
                    acc = updated
                if Aux is not None:
                    # Pack all three x taps of the three auxiliary channels into one dot.
                    q = tl.arange(0, 16)
                    ax = x[:, None] + (q[None, :] // 3 - 1) * DIL
                    ok = (ax >= 0) & (ax < W) & (q[None, :] < 9) & (yy >= 0) & (yy < H) & (zz >= 0) & (zz < D)
                    aux = tl.load(Aux + (src * W + ax) * 3 + (q[None, :] % 3), mask=ok, other=0.)
                    next_acc = ()
                    for j in tl.static_range(ROWS):
                        if j - 1 <= dy and dy <= j + 1:
                            t = (dz + 1) * 9 + (dy - j + 1) * 3
                            w = tl.load(Weight + ((t + q[:, None] // 3) * K + C + q[:, None] % 3) * O + co[None, :],
                                        mask=q[:, None] < 9, other=0.)
                            next_acc += (tl.dot(aux, w, acc[j]),)
                        else:
                            next_acc += (acc[j],)
                    acc = next_acc
        for j in tl.static_range(ROWS):
            val = acc[j]
            if Bias is not None:
                val += tl.load(Bias + co).to(tl.float32)[None, :]
            tl.store(Y + ((row + j * DIL) * W + x[:, None]) * O + co[None, :], val)

    @triton.jit
    def _conv333_rolling_wgrad_kernel(
        X, G, Part, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
        CIN: tl.constexpr, COUT: tl.constexpr, DIL: tl.constexpr,
        BLOCK_X: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        # Scan one (batch, z, x tile, y residue) for a fixed (dz, dx).
        # Each input row contributes to three y taps. Slide the corresponding
        # gradient rows through registers so only one new row is read per step.
        pid = tl.program_id(0)
        ci = pid % (CIN // BLOCK_C) * BLOCK_C + tl.arange(0, BLOCK_C)
        pid = pid // (CIN // BLOCK_C)
        tap = pid % 9
        tile = pid // 9
        dz = (tap // 3 - 1) * DIL
        dx = (tap % 3 - 1) * DIL
        plane = tile // (W // BLOCK_X)
        z = plane // DIL
        y = plane % DIL
        x = tile % (W // BLOCK_X) * BLOCK_X + tl.arange(0, BLOCK_X)
        co = tl.arange(0, COUT)
        valid = (z % D + dz >= 0) & (z % D + dz < D) & (x + dx >= 0) & (x + dx < W)
        src = X + (((z + dz) * H + y) * W + x[:, None] + dx) * CIN + ci[None, :]
        grad = G + ((z * H + y) * W + x[:, None]) * COUT + co[None, :]
        lo = tl.zeros((COUT, BLOCK_C), tl.float32)
        mid = tl.zeros((COUT, BLOCK_C), tl.float32)
        hi = tl.zeros((COUT, BLOCK_C), tl.float32)
        prev = tl.full((BLOCK_X, COUT), 0., G.dtype.element_ty)
        cur = tl.load(grad)
        for i in range(H // DIL):
            a = tl.load(src + i * DIL * W * CIN, mask=valid[:, None], other=0.)
            nxt = tl.load(grad + (i + 1) * DIL * W * COUT, mask=i + 1 < H // DIL, other=0.)
            # Weight offsets are relative to the output, so y-DIL in G
            # pairs with the positive y tap in X.
            hi = tl.dot(tl.trans(prev), a, hi)
            mid = tl.dot(tl.trans(cur), a, mid)
            lo = tl.dot(tl.trans(nxt), a, lo)
            prev = cur
            cur = nxt
        base = (tile * 27 + (tap // 3) * 9 + tap % 3) * COUT * CIN
        p = Part + base + co[:, None] * CIN + ci[None, :]
        tl.store(p, lo)
        tl.store(p + 3 * COUT * CIN, mid)
        tl.store(p + 6 * COUT * CIN, hi)

    @triton.jit
    def _conv333_strip_wgrad_kernel(
        X, G, Part, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
        CIN: tl.constexpr, COUT: tl.constexpr, DIL: tl.constexpr, ROWS: tl.constexpr, BLOCK_X: tl.constexpr,
    ):
        """One (dz, dy) strip per program. Reuse G across all input channels and three x taps."""
        pid = tl.program_id(0)
        tap = pid % 9
        dz = (tap // 3 - 1) * DIL
        dy = (tap % 3 - 1) * DIL
        ci = tl.arange(0, CIN)
        co = tl.arange(0, COUT)
        left = tl.zeros((COUT, CIN), tl.float32)
        center = tl.zeros((COUT, CIN), tl.float32)
        right = tl.zeros((COUT, CIN), tl.float32)
        for i in range(0, ROWS * (W // BLOCK_X)):
            r = pid // 9 * ROWS + i // (W // BLOCK_X)
            y = r % H + dy
            z = (r // H) % D + dz
            valid = (z >= 0) & (z < D) & (y >= 0) & (y < H)
            x = (i % (W // BLOCK_X)) * BLOCK_X + tl.arange(0, BLOCK_X)
            g = tl.load(G + (r * W + x[:, None]) * COUT + co[None, :])
            a = X + ((r + dz * H + dy) * W + x[:, None]) * CIN + ci[None, :]
            lo = tl.load(a - DIL * CIN, mask=valid & (x[:, None] >= DIL), other=0.)
            mid = tl.load(a, mask=valid, other=0.)
            hi = tl.load(a + DIL * CIN, mask=valid & (x[:, None] < W - DIL), other=0.)
            left = tl.dot(tl.trans(g), lo, left)
            center = tl.dot(tl.trans(g), mid, center)
            right = tl.dot(tl.trans(g), hi, right)
        p = Part + pid * 3 * COUT * CIN + co[:, None] * CIN + ci[None, :]
        tl.store(p, left)
        tl.store(p + COUT * CIN, center)
        tl.store(p + 2 * COUT * CIN, right)

    @triton.jit
    def _conv333_cl_wgrad_kernel(
        X_ptr, G_ptr, P_ptr,
        NROWS, D: tl.constexpr, H: tl.constexpr, Wd: tl.constexpr, ROWS,
        CIN: tl.constexpr, NCK: tl.constexpr, COUT: tl.constexpr, COUT_P: tl.constexpr,
        DIL: tl.constexpr, BLOCK_X: tl.constexpr, TAPS: tl.constexpr, CK: tl.constexpr,
    ):
        """P[chunk, tap, c, co, k] = sum over the voxels of `ROWS` x-rows of G[v, co] * X[v + offset(tap), c*CK + k],
        for `TAPS` taps per program: one load of G per tile feeds a (COUT_P x CK*TAPS) tensor-core product. Rows are
        walked in contiguous x-runs, so z/y bounds are per-row scalars and addresses 32-bit offsets from the row."""
        NCOL: tl.constexpr = CK * TAPS
        # Schedule taps and channels of the same rows together to reuse X and G in cache.
        # Triton 3.6 lowers tl.cdiv to a tensor even for constexpr arguments.
        groups: tl.constexpr = (27 + TAPS - 1) // TAPS
        pid = tl.program_id(0)
        pid_r = pid // (groups * NCK)
        grp = pid % groups
        c = (pid // groups) % NCK
        j = tl.arange(0, NCOL)
        tap = grp * TAPS + j // CK
        tap_ok = tap < 27
        kk = j % CK
        ci = c * CK + kk
        col_ok = tap_ok & (ci < CIN)
        dz = (tap // 9 - 1) * DIL
        dy = ((tap // 3) % 3 - 1) * DIL
        dx = (tap % 3 - 1) * DIL
        col_off = ((dz * H + dy) * Wd + dx) * CIN + ci
        co = tl.arange(0, COUT_P)
        xs0 = tl.arange(0, BLOCK_X)
        acc = tl.zeros((COUT_P, NCOL), dtype=tl.float32)
        for rr in range(0, ROWS):
            r = pid_r * ROWS + rr
            r_ok = r < NROWS
            yi = r % H
            zi = (r // H) % D
            zz = zi + dz
            yy = yi + dy
            colv = col_ok & r_ok & (zz >= 0) & (zz < D) & (yy >= 0) & (yy < H)
            x_row = X_ptr + r.to(tl.int64) * Wd * CIN
            g_row = G_ptr + r.to(tl.int64) * Wd * COUT
            for x0 in range(0, Wd, BLOCK_X):
                xs = x0 + xs0
                xm = (xs < Wd) & r_ok
                xn = xs[:, None] + dx[None, :]
                m = colv[None, :] & xm[:, None] & (xn >= 0) & (xn < Wd)
                a = tl.load(x_row + xs[:, None] * CIN + col_off[None, :], mask=m, other=0.0)
                g = tl.load(g_row + xs[:, None] * COUT + co[None, :], mask=xm[:, None] & (co[None, :] < COUT),
                            other=0.0)
                acc += tl.dot(tl.trans(g), a)
        out = P_ptr + (pid_r.to(tl.int64) * 27 + tap[None, :]) * (NCK * COUT_P * CK) + c * (COUT_P * CK)
        tl.store(out + co[:, None] * CK + kk[None, :], acc, mask=tap_ok[None, :] & (co[:, None] < COUT_P))


def _conv333_pack(weight: torch.Tensor, cin: int, cout: int) -> torch.Tensor:
    """(Cout, Cin, 3, 3, 3) -> (27, NCK*16, Cout_p) bf16, zero padded, tap-major, as the forward kernel reads it."""
    nck = -(-cin // _CONV_CK)
    cout_p = max(16, triton.next_power_of_2(cout))
    w = weight.to(torch.bfloat16).permute(2, 3, 4, 1, 0).reshape(27, cin, cout)
    packed = torch.zeros((27, nck * _CONV_CK, cout_p), device=weight.device, dtype=torch.bfloat16)
    packed[:, :cin, :cout] = w
    return packed


def _conv333_launch(x: torch.Tensor, w_packed: torch.Tensor, bias: torch.Tensor | None, cin: int, cout: int,
                    dilation: int, aux: torch.Tensor | None = None) -> torch.Tensor:
    n, _, d, h, wd = x.shape
    nv = n * d * h * wd
    y = torch.empty((n, cout, d, h, wd), device=x.device, dtype=torch.bfloat16, memory_format=torch.channels_last_3d)
    cout_p = w_packed.shape[2]
    # Only the feature channels need an input gradient. Wider snap inputs
    # benefit from a narrower x tile, while dX needs fewer rows per tile.
    sm = torch.cuda.get_device_capability(x.device) if not torch.version.hip else None
    widths = (32, 64) if sm in ((8, 0), (12, 0)) else (32,)
    snap_input = cin in widths and cout == 16 and aux is not None and aux.shape[1] == 3 and dilation == 1
    snap_dx = cin == 16 and cout in widths and aux is None and dilation == 1
    if (snap_input and cin == 32) or (snap_dx and cout == 32):
        rows, block, warps = 3, 32, 2
    elif snap_input:
        rows, block, warps = 4, 32, 2
    elif snap_dx:
        rows, block, warps = 2, 64, 2
    else:
        rows, block, warps = 4, 64, 2 if cin == 16 else 4
    # These SM-specific tile choices tune throughput. The general convolution
    # below also runs on Ampere, including the 32-channel case.
    if sm == (8, 0) and cin == cout == 16:
        rows = 3
    if ((snap_input or snap_dx or (aux is None and cin == cout and cin in (16, 32)))
            and wd % block == 0 and h % (rows * dilation) == 0
            and (nv + dilation * (h * wd + wd + 1)) * max(cin, cout) < 2**31
            and (sm == (12, 0) or (sm == (8, 0) and min(cin, cout) == 16))):
        _conv333_rows_kernel[(nv // (rows * block),)](
            x, w_packed, bias, y, aux, d, h, wd, cin, cout, dilation, block, rows, num_warps=warps,
        )
        return y
    block_m = 128
    _conv333_cl_fwd_kernel[(triton.cdiv(nv, block_m),)](
        x, w_packed, bias if bias is not None else w_packed, y, aux, nv, d, h, wd,
        CIN=cin, AUX=0 if aux is None else aux.shape[1], NCK=w_packed.shape[1] // _CONV_CK,
        COUT=cout, COUT_P=cout_p, DIL=int(dilation), HAS_BIAS=bias is not None,
        BLOCK_M=block_m, num_warps=4, num_stages=2,
    )
    return y


def _conv333_cl_input(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).contiguous(memory_format=torch.channels_last_3d)


@torch.library.custom_op("winding_atlas::conv333_cl_fwd", mutates_args=())
def _conv333_cl_fwd_op(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, dilation: int,
                       aux: torch.Tensor | None) -> torch.Tensor:
    cout, cin = int(weight.shape[0]), int(weight.shape[1])
    return _conv333_launch(_conv333_cl_input(x), _conv333_pack(weight, cin, cout), bias.float(), x.shape[1], cout,
                           dilation, None if aux is None else _conv333_cl_input(aux))


@_conv333_cl_fwd_op.register_fake
def _conv333_cl_fwd_fake(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, dilation: int,
                        aux: torch.Tensor | None) -> torch.Tensor:
    n, _, d, h, w = x.shape
    return torch.empty((n, int(weight.shape[0]), d, h, w), device=x.device, dtype=torch.bfloat16,
                       memory_format=torch.channels_last_3d)


def _conv333_input_grad(g: torch.Tensor, weight: torch.Tensor, dilation: int) -> torch.Tensor:
    # Convolve grad_y with the flipped kernel, input and output channels swapped.
    cout, cin = weight.shape[:2]
    wt = weight.flip(2, 3, 4).transpose(0, 1)
    return _conv333_launch(g, _conv333_pack(wt, cout, cin), None, cout, cin, dilation)


@torch.library.custom_op("winding_atlas::conv333_cl_bwd", mutates_args=())
def _conv333_cl_bwd_op(
    grad_y: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, dilation: int, n_grad_in: int,
    aux: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(grad of the first `n_grad_in` input channels, grad weight, grad bias)."""
    g = _conv333_cl_input(grad_y)
    xb = _conv333_cl_input(x)
    gx = _conv333_input_grad(g, weight[:, :n_grad_in], dilation)
    gw = _conv333_weight_grad(xb, g, dilation)
    if aux is not None:
        gw = torch.cat((gw, _conv333_weight_grad(_conv333_cl_input(aux), g, dilation)), dim=1)
    gb = g.sum(dim=(0, 2, 3, 4), dtype=torch.float32)
    return gx, torch.empty_like(weight).copy_(gw), gb


def _conv333_weight_grad(xb: torch.Tensor, g: torch.Tensor, dilation: int) -> torch.Tensor:
    n, cin, d, h, wd = xb.shape
    cout = g.shape[1]
    # Pack all 27 taps of a single-channel stem in one 32-column dot.
    # The snap head's three detached channels need just four columns per tap.
    ck = 1 if cin == 1 else (4 if cin == 3 else _CONV_CK)
    nck = -(-cin // ck)
    cout_p = max(16, triton.next_power_of_2(cout))
    nrows = n * d * h
    rows = 32
    nchunks = triton.cdiv(nrows, rows)
    # The rolling reduction trades a partial tensor per x tile and dilation
    # residue for fewer reads. Keep short or highly dilated strips on the
    # original path, bounding the extra storage for the final reduction.
    shape = cin, cout
    sm = torch.cuda.get_device_capability(xb.device) if not torch.version.hip else None
    if (shape in ((16, 16), (32, 16), (64, 16), (32, 32), (64, 32), (64, 64), (128, 64))
            and wd % 32 == 0 and nrows % rows == 0
            and (nrows * wd + dilation * (h * wd + wd + 1)) * cin < 2**31
            and (sm == (12, 0) or (sm == (8, 0) and (cout == 16 or shape == (64, 32))))):
        bx = 64 if wd % 64 == 0 and cout < 64 else 32
        if h % dilation == 0 and (h // dilation) * bx >= 48 * cout:
            # At least 48*COUT voxels per partial keeps all element offsets
            # within the same signed 32-bit bound as X, even for 27 taps.
            bc = min(cin, 64)
            tiles = n * d * dilation * (wd // bx)
            part = torch.empty((tiles, 27, cout, cin), device=xb.device, dtype=torch.float32)
            _conv333_rolling_wgrad_kernel[(tiles * 9 * (cin // bc),)](
                xb, g, part, d, h, wd, cin, cout, int(dilation), bx, bc,
                num_warps=1 if bc * cout <= 512 else (2 if bc * cout <= 1024 else 4), num_stages=3,
            )
            return part.sum(0).permute(1, 2, 0).reshape(cout, cin, 3, 3, 3)
        if shape in ((16, 16), (64, 16), (32, 32)) and wd % 64 == 0:
            part = torch.empty((nchunks, 27, cout, cin), device=xb.device, dtype=torch.float32)
            _conv333_strip_wgrad_kernel[(nchunks * 9,)](
                xb, g, part, d, h, wd, cin, cout, int(dilation), rows, 64 if cin == 16 else 32,
                num_warps=1 if cin == 16 else 2, num_stages=3,
            )
            return part.sum(0).permute(1, 2, 0).reshape(cout, cin, 3, 3, 3)
    part = torch.empty((nchunks, 27, nck, cout_p, ck), device=xb.device, dtype=torch.float32)
    taps = 32 if ck == 1 else 8
    _conv333_cl_wgrad_kernel[(triton.cdiv(27, taps) * nck * nchunks,)](
        xb, g, part, nrows, d, h, wd, rows,
        CIN=cin, NCK=nck, COUT=cout, COUT_P=cout_p, DIL=int(dilation), BLOCK_X=64, TAPS=taps, CK=ck,
        num_warps=4 if ck == 16 else 1, num_stages=2,
    )
    gw = part.sum(0)  # (27, nck, cout_p, ck)
    gw = gw.permute(2, 1, 3, 0).reshape(cout_p, nck * ck, 27)[:cout, :cin]
    return gw.reshape(cout, cin, 3, 3, 3)


@_conv333_cl_bwd_op.register_fake
def _conv333_cl_bwd_fake(grad_y, x, weight, dilation, n_grad_in, aux):
    n, _, d, h, w = x.shape
    gx = torch.empty((n, int(n_grad_in), d, h, w), device=x.device, dtype=torch.bfloat16,
                     memory_format=torch.channels_last_3d)
    return gx, torch.empty_like(weight), torch.empty((int(weight.shape[0]),), device=x.device, dtype=torch.float32)


def _conv333_setup_ctx(ctx, inputs, output):
    x, weight, bias, dilation, aux = inputs
    ctx.save_for_backward(x, weight, aux)
    ctx.dilation = int(dilation)
    ctx.x_dtype = x.dtype
    ctx.bias_dtype = bias.dtype


def _conv333_bwd_dispatch(ctx, grad_y):
    x, weight, aux = ctx.saved_tensors
    n_grad = int(x.shape[1]) if ctx.needs_input_grad[0] else 0
    if n_grad == 0:
        n_grad = 1  # keeps shapes static; the result is dropped
    gx, gw, gb = _conv333_cl_bwd_op(grad_y, x, weight, ctx.dilation, n_grad, aux)
    gx = gx.to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
    return gx, gw, gb.to(ctx.bias_dtype), None, None


_conv333_cl_fwd_op.register_autograd(_conv333_bwd_dispatch, setup_context=_conv333_setup_ctx)


def conv333_cl(x: torch.Tensor, conv: nn.Conv3d, *, aux: torch.Tensor | None = None) -> torch.Tensor:
    """Apply a stride-1, same-padded 3³ convolution to x with optional trailing channels aux.

    Uses channels-last Triton kernels on CUDA (bf16 out, as under autocast) and F.conv3d elsewhere.
    Detached aux can occupy its own final K tile, avoiding a copy of x and an unused gradient.
    """
    if not (HAS_TRITON and x.is_cuda and x.ndim == 5):
        return conv(x if aux is None else torch.cat((x, aux), dim=1))
    if aux is not None:
        if (aux.ndim != 5 or x.shape[0] != aux.shape[0] or x.shape[2:] != aux.shape[2:]
                or x.device != aux.device or x.shape[1] + aux.shape[1] != conv.in_channels):
            raise ValueError("Expected matching volumes with a combined channel count of conv.in_channels")
        if aux.requires_grad or x.shape[1] % _CONV_CK or not 0 < aux.shape[1] <= _CONV_CK:
            x = torch.cat((x, aux), dim=1)
            aux = None
    dil = int(conv.dilation[0])
    bias = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels, device=x.device)
    return _conv333_cl_fwd_op(x, conv.weight, bias, dil, aux)


@torch.library.custom_op("winding_atlas::stem_wgrad", mutates_args=())
def _stem_wgrad(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    with torch.cuda.device(x.device):
        dw = _conv333_weight_grad(x, _conv333_cl_input(g), dilation=1)
    return dw.to(x.dtype).contiguous()


@_stem_wgrad.register_fake
def _stem_wgrad_fake(x, g):
    return x.new_empty((g.shape[1], x.shape[1], 3, 3, 3))


if HAS_TRITON:
    @triton.jit
    def _stem_fwd_kernel(
        X, Weight, Bias, Y, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
        BLOCK: tl.constexpr, CO: tl.constexpr,
    ):
        # One CT channel. Pack the 27 neighbors into a single, zero-padded
        # tensor-core product, avoiding a full im2col buffer.
        pid = tl.program_id(0)
        row = pid // (W // BLOCK)
        x = pid % (W // BLOCK) * BLOCK + tl.arange(0, BLOCK)
        tap = tl.arange(0, 32)
        c = tl.arange(0, CO)
        dz = tap // 9 - 1
        dy = tap // 3 % 3 - 1
        dx = tap % 3 - 1
        zz = row // H % D + dz
        yy = row % H + dy
        xx = x[:, None] + dx[None, :]
        valid = (zz >= 0) & (zz < D) & (yy >= 0) & (yy < H) & (tap < 27)
        a = tl.load(X + (row + dz * H + dy)[None, :] * W + xx,
                    mask=valid[None, :] & (xx >= 0) & (xx < W), other=0.)
        w = tl.load(Weight + tap[:, None] + c[None, :] * 27, mask=tap[:, None] < 27, other=0.)
        y = tl.dot(a, w)
        if Bias is not None:
            y = y.to(tl.bfloat16) + tl.load(Bias + c)[None, :]
        tl.store(Y + (row * W + x[:, None]) * CO + c[None, :], y)


@torch.library.custom_op("winding_atlas::stem_fwd", mutates_args=())
def _stem_fwd(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    y = _stem_fwd_fake(x, weight, bias)
    co = int(weight.shape[0])
    with torch.cuda.device(x.device):
        _stem_fwd_kernel[(x.numel() // 64,)](
            x, weight.contiguous(), bias, y, *x.shape[2:], 64, co, num_warps=1,
        )
    return y


@_stem_fwd.register_fake
def _stem_fwd_fake(x, weight, bias):
    return torch.empty((x.shape[0], int(weight.shape[0]), *x.shape[2:]), dtype=x.dtype, device=x.device,
                       memory_format=torch.channels_last_3d)


class _StemConv(torch.autograd.Function):
    """Avoid copying the 32-channel gradient to NCDHW."""

    @staticmethod
    def forward(ctx, x, weight, bias, use_triton):
        ctx.save_for_backward(x)
        ctx.has_bias = bias is not None
        if use_triton:
            return _stem_fwd(x, weight, bias)
        return F.conv3d(x, weight, bias, padding=1)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return None, _stem_wgrad(x, g), g.sum(dim=(0, 2, 3, 4)) if ctx.has_bias else None, None


def _stem_forward(self, x):
    if (HAS_TRITON and x.is_cuda and not x.requires_grad
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and x.is_contiguous() and x.ndim == 5 and x.shape[1] == 1
            and not torch.are_deterministic_algorithms_enabled()):
        # Flat NDHWC output offsets must fit signed 32-bit indexing.
        use_triton = (not torch.version.hip and torch.cuda.get_device_capability(x.device) == (8, 0)
                      and x.shape[-1] % 64 == 0 and 0 < x.numel() < 2**26)
        if use_triton or torch.is_grad_enabled():
            bias = self.bias.bfloat16().contiguous() if self.bias is not None else None
            return _StemConv.apply(x.bfloat16(), self.weight.bfloat16(), bias, use_triton)
    return nn.Conv3d.forward(self, x)


def patch_stem_grad(stem: nn.Module) -> None:
    """Specialize the DINOvol, SlimPatchEmbed3d, or fine U-Net CT stem without changing state dict keys."""
    from types import MethodType

    if isinstance(stem, nn.Conv3d):
        conv = stem
    elif hasattr(stem, "conv") and isinstance(stem.conv, nn.Conv3d):
        conv = stem.conv
    else:
        conv = stem.convs[0].conv
    if (type(conv) is not nn.Conv3d or conv.weight.shape not in ((16, 1, 3, 3, 3), (32, 1, 3, 3, 3))
            or conv.padding != (1, 1, 1) or conv.stride != (1, 1, 1) or conv.dilation != (1, 1, 1)
            or conv.groups != 1 or conv.padding_mode != "zeros"):
        raise ValueError("triton_stem_grad requires a 1-to-16 or 1-to-32 channel CT stem")
    conv.forward = MethodType(_stem_forward, conv)


if HAS_TRITON:
    @triton.jit
    def _downsample_dx_kernel(
        G, Weight, DX, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr,
    ):
        # A stride-two, pad-one convolution reaches input coordinate 2*i + p
        # from output i (tap 1+p) and, for odd coordinates, i+1 (tap 0).
        # Split by the three parity bits so each tile uses only 1, 2, 4 or 8
        # taps. Each input gradient is written once, with no atomics.
        pid = tl.program_id(0)
        row = pid // 8 * BLOCK + tl.arange(0, BLOCK)
        x = row % W
        y = row // W % H
        z = row // (H * W) % D
        co = tl.arange(0, 64)
        ci = tl.arange(0, 32)
        for p in tl.static_range(8):
            if pid % 8 == p:
                acc = tl.full((BLOCK, 32), 0., tl.float32)
                for dz in tl.static_range(1 + p // 4):
                    for dy in tl.static_range(1 + (p // 2) % 2):
                        for dx in tl.static_range(1 + p % 2):
                            tap = (1 + p // 4 - 2 * dz) * 9 + (1 + (p // 2) % 2 - 2 * dy) * 3 + 1 + p % 2 - 2 * dx
                            valid = (x + dx < W) & (y + dy < H) & (z + dz < D)
                            src = row + (dz * H + dy) * W + dx
                            g = tl.load(G + src[:, None] * 64 + co[None, :], mask=valid[:, None], other=0.)
                            w = tl.load(Weight + (tap * 64 + co[:, None]) * 32 + ci[None, :])
                            acc = tl.dot(g, w, acc)
                # Preserve the batch index in the flattened depth coordinate.
                out_z = row // (H * W) * 2 + p // 4
                out_y = y * 2 + (p // 2) % 2
                dst = (out_z * 2 * H + out_y) * 2 * W + 2 * x + p % 2
                tl.store(DX + dst[:, None] * 32 + ci[None, :], acc)


@torch.library.custom_op("winding_atlas::downsample_dx", mutates_args=())
def _downsample_dx(g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    n, _, d, h, w = g.shape
    dx = _downsample_dx_fake(g, weight)
    with torch.cuda.device(g.device):
        _downsample_dx_kernel[(n * d * h * w // 128 * 8,)](
            g.contiguous(memory_format=torch.channels_last_3d), weight.permute(2, 3, 4, 0, 1).contiguous(),
            dx, d, h, w, 128, num_warps=4,
        )
    return dx


@_downsample_dx.register_fake
def _downsample_dx_fake(g, weight):
    n, _, d, h, w = g.shape
    return torch.empty((n, 32, 2 * d, 2 * h, 2 * w), dtype=g.dtype, device=g.device, memory_format=torch.channels_last_3d)


@torch.library.custom_op("winding_atlas::encoder_dx", mutates_args=())
def _encoder_dx(g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    with torch.cuda.device(g.device):
        return _conv333_input_grad(_conv333_cl_input(g), weight, 1)


@_encoder_dx.register_fake
def _encoder_dx_fake(g, weight):
    return torch.empty_like(g, memory_format=torch.channels_last_3d)


class _SpatialConv(torch.autograd.Function):
    """Keep the forward visible to selective convolution checkpointing."""

    @staticmethod
    def forward(ctx, x, weight, stride):
        ctx.save_for_backward(x, weight)
        ctx.stride = stride
        return F.conv3d(x, weight, stride=stride, padding=1)

    @staticmethod
    def backward(ctx, g):
        x, weight = ctx.saved_tensors
        if ctx.stride == 2:
            dx = _downsample_dx(g, weight)
            _, dw, _ = torch.ops.aten.convolution_backward.default(
                g, x, weight, None, [2] * 3, [1] * 3, [1] * 3, False, [0] * 3, 1, [False, True, False],
            )
        else:
            if x.shape[1] == 32:
                dx = _encoder_dx(g, weight)
            else:
                dx, _, _ = torch.ops.aten.convolution_backward.default(
                    g, x, weight, None, [1] * 3, [1] * 3, [1] * 3, False, [0] * 3, 1, [True, False, False],
                )
            dw = _stem_wgrad(x, g)
        return dx, dw, None


def _spatial_conv_forward(self, x):
    # Choose by measured backward cost, not kernel availability. On A100
    # the rolling 32-voxel tile at width 96 lost to cuDNN for both 64 and
    # 128 input channels. Stride two and 64 -> 32 benefited from Triton.
    if (HAS_TRITON and x.is_cuda and not torch.version.hip and torch.is_grad_enabled()
            and x.ndim == 5 and x.dtype == torch.bfloat16 and x.is_contiguous(memory_format=torch.channels_last_3d)
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and not torch.are_deterministic_algorithms_enabled()
            and (torch.cuda.get_device_capability(x.device) == (12, 0)
                 or (torch.cuda.get_device_capability(x.device) == (8, 0)
                     and (self.stride[0] == 2 or (self.in_channels, self.out_channels) == (64, 32))))
            and all(s % 32 == 0 and s > 0 for s in x.shape[2:])
            and (x.shape[-1] % 64 == 0 if x.shape[1] == 32 else x.shape[3] >= 96)
            and 0 < x.numel() < 2**30):
        return _SpatialConv.apply(x, self.weight.bfloat16(), self.stride[0])
    return nn.Conv3d.forward(self, x)


def patch_encoder_grad(encoder: nn.Module) -> None:
    """Specialize the first two DINOvol stages and the downsampling between them."""
    _patch_spatial_grad(encoder, {(32, 32, 1), (32, 64, 2), (64, 64, 1)})


def patch_decoder_grad(module: nn.Module, *, fine_unet: bool = False) -> None:
    """Use rolling row reductions for decoder and orientation head weight gradients."""
    targets = {(64, 32, 1), (64, 64, 1), (128, 64, 1)}
    if fine_unet:
        targets.add((32, 32, 1))
    _patch_spatial_grad(module, targets)


def _patch_spatial_grad(module: nn.Module, targets: set[tuple[int, int, int]]) -> None:
    from types import MethodType

    for conv in module.modules():
        if (type(conv) is nn.Conv3d and conv.kernel_size == (3, 3, 3)
                and (conv.in_channels, conv.out_channels, conv.stride[0]) in targets
                and conv.stride == (conv.stride[0],) * 3
                and conv.bias is None and conv.padding == conv.dilation == (1, 1, 1)
                and conv.groups == 1 and conv.padding_mode == "zeros"):
            conv.forward = MethodType(_spatial_conv_forward, conv)
