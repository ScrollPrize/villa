"""Ballistic streamline integration on a cubic field."""
from __future__ import annotations

from ._triton import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _ballistic_trace_triton_kernel(
        field_ptr, ct_ptr, pos0_ptr, dir0_ptr,
        pos_out_ptr, dir_out_ptr, bp_out_ptr, phi_out_ptr, val_out_ptr,
        n_rays, stride_fc, stride_fd, stride_fh, stride_cd, stride_ch,
        step_vx, coast_lo, inv_coast_span,
        SIDE: tl.constexpr, MAX_STEPS: tl.constexpr, HAS_PHI: tl.constexpr, BLOCK_R: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        rmask = r < n_rays
        T1 = MAX_STEPS + 1
        s_max = float(SIDE - 1) - 1e-4
        s_hi = float(SIDE - 2)

        pz = tl.load(pos0_ptr + r * 3 + 0, mask=rmask, other=0.0)
        py = tl.load(pos0_ptr + r * 3 + 1, mask=rmask, other=0.0)
        px = tl.load(pos0_ptr + r * 3 + 2, mask=rmask, other=0.0)
        dz = tl.load(dir0_ptr + r * 3 + 0, mask=rmask, other=0.0)
        dy = tl.load(dir0_ptr + r * 3 + 1, mask=rmask, other=1.0)
        dx = tl.load(dir0_ptr + r * 3 + 2, mask=rmask, other=0.0)
        alive = rmask
        bp_cur = tl.zeros([BLOCK_R], dtype=tl.float32)
        nz = tl.zeros([BLOCK_R], dtype=tl.float32)
        ny = tl.zeros([BLOCK_R], dtype=tl.float32)
        nx = tl.zeros([BLOCK_R], dtype=tl.float32)

        for t in range(0, MAX_STEPS + 1):
            if t > 0:
                n_norm = tl.sqrt(nz * nz + ny * ny + nx * nx)
                good_n = n_norm > 0.25
                inv_n = 1.0 / tl.maximum(n_norm, 1e-6)
                nuz = tl.where(good_n, nz * inv_n, dz)
                nuy = tl.where(good_n, ny * inv_n, dy)
                nux = tl.where(good_n, nx * inv_n, dx)
                dot = nuz * dz + nuy * dy + nux * dx
                sgn = tl.where(dot >= 0.0, 1.0, -1.0)
                naz = nuz * sgn
                nay = nuy * sgn
                nax = nux * sgn

                alpha = tl.minimum(tl.maximum((bp_cur - coast_lo) * inv_coast_span, 0.0), 1.0)
                om = 1.0 - alpha
                dnz = om * dz + alpha * naz
                dny = om * dy + alpha * nay
                dnx = om * dx + alpha * nax
                inv_dn = 1.0 / tl.maximum(tl.sqrt(dnz * dnz + dny * dny + dnx * dnx), 1e-6)
                dnz = dnz * inv_dn
                dny = dny * inv_dn
                dnx = dnx * inv_dn

                pnz = pz + step_vx * dnz
                pny = py + step_vx * dny
                pnx = px + step_vx * dnx

                in_b = alive & (pnz >= 1.0) & (pnz <= s_hi) & (pny >= 1.0) & (pny <= s_hi) & (pnx >= 1.0) & (pnx <= s_hi)
                iz = tl.minimum(tl.maximum(tl.floor(pnz + 0.5).to(tl.int32), 0), SIDE - 1)
                iy = tl.minimum(tl.maximum(tl.floor(pny + 0.5).to(tl.int32), 0), SIDE - 1)
                ix = tl.minimum(tl.maximum(tl.floor(pnx + 0.5).to(tl.int32), 0), SIDE - 1)
                ctv = tl.load(ct_ptr + iz * stride_cd + iy * stride_ch + ix, mask=in_b, other=0)
                alive = in_b & (ctv > 0)

                pz = tl.where(alive, pnz, pz)
                py = tl.where(alive, pny, py)
                px = tl.where(alive, pnx, px)
                dz = tl.where(alive, dnz, dz)
                dy = tl.where(alive, dny, dy)
                dx = tl.where(alive, dnx, dx)

            cz = tl.minimum(tl.maximum(pz, 0.0), s_max)
            cy = tl.minimum(tl.maximum(py, 0.0), s_max)
            cx = tl.minimum(tl.maximum(px, 0.0), s_max)
            z0 = tl.floor(cz).to(tl.int32)
            y0 = tl.floor(cy).to(tl.int32)
            x0 = tl.floor(cx).to(tl.int32)
            fz = cz - z0.to(tl.float32)
            fy = cy - y0.to(tl.float32)
            fx = cx - x0.to(tl.float32)
            omz = 1.0 - fz
            omy = 1.0 - fy
            omx = 1.0 - fx
            w000 = omz * omy * omx
            w001 = omz * omy * fx
            w010 = omz * fy * omx
            w011 = omz * fy * fx
            w100 = fz * omy * omx
            w101 = fz * omy * fx
            w110 = fz * fy * omx
            w111 = fz * fy * fx

            base = z0 * stride_fd + y0 * stride_fh + x0
            o000 = base
            o001 = base + 1
            o010 = base + stride_fh
            o011 = o010 + 1
            o100 = base + stride_fd
            o101 = o100 + 1
            o110 = o100 + stride_fh
            o111 = o110 + 1

            smask = rmask if t == 0 else alive
            c0 = field_ptr
            bp_cur = (
                tl.load(c0 + o000, mask=smask, other=0.0) * w000 + tl.load(c0 + o001, mask=smask, other=0.0) * w001
                + tl.load(c0 + o010, mask=smask, other=0.0) * w010 + tl.load(c0 + o011, mask=smask, other=0.0) * w011
                + tl.load(c0 + o100, mask=smask, other=0.0) * w100 + tl.load(c0 + o101, mask=smask, other=0.0) * w101
                + tl.load(c0 + o110, mask=smask, other=0.0) * w110 + tl.load(c0 + o111, mask=smask, other=0.0) * w111
            )
            c1 = field_ptr + stride_fc
            nz = (
                tl.load(c1 + o000, mask=smask, other=0.0) * w000 + tl.load(c1 + o001, mask=smask, other=0.0) * w001
                + tl.load(c1 + o010, mask=smask, other=0.0) * w010 + tl.load(c1 + o011, mask=smask, other=0.0) * w011
                + tl.load(c1 + o100, mask=smask, other=0.0) * w100 + tl.load(c1 + o101, mask=smask, other=0.0) * w101
                + tl.load(c1 + o110, mask=smask, other=0.0) * w110 + tl.load(c1 + o111, mask=smask, other=0.0) * w111
            )
            c2 = field_ptr + 2 * stride_fc
            ny = (
                tl.load(c2 + o000, mask=smask, other=0.0) * w000 + tl.load(c2 + o001, mask=smask, other=0.0) * w001
                + tl.load(c2 + o010, mask=smask, other=0.0) * w010 + tl.load(c2 + o011, mask=smask, other=0.0) * w011
                + tl.load(c2 + o100, mask=smask, other=0.0) * w100 + tl.load(c2 + o101, mask=smask, other=0.0) * w101
                + tl.load(c2 + o110, mask=smask, other=0.0) * w110 + tl.load(c2 + o111, mask=smask, other=0.0) * w111
            )
            c3 = field_ptr + 3 * stride_fc
            nx = (
                tl.load(c3 + o000, mask=smask, other=0.0) * w000 + tl.load(c3 + o001, mask=smask, other=0.0) * w001
                + tl.load(c3 + o010, mask=smask, other=0.0) * w010 + tl.load(c3 + o011, mask=smask, other=0.0) * w011
                + tl.load(c3 + o100, mask=smask, other=0.0) * w100 + tl.load(c3 + o101, mask=smask, other=0.0) * w101
                + tl.load(c3 + o110, mask=smask, other=0.0) * w110 + tl.load(c3 + o111, mask=smask, other=0.0) * w111
            )

            out_rt = r * T1 + t
            tl.store(pos_out_ptr + out_rt * 3 + 0, pz, mask=rmask)
            tl.store(pos_out_ptr + out_rt * 3 + 1, py, mask=rmask)
            tl.store(pos_out_ptr + out_rt * 3 + 2, px, mask=rmask)
            tl.store(dir_out_ptr + out_rt * 3 + 0, dz, mask=rmask)
            tl.store(dir_out_ptr + out_rt * 3 + 1, dy, mask=rmask)
            tl.store(dir_out_ptr + out_rt * 3 + 2, dx, mask=rmask)
            tl.store(bp_out_ptr + out_rt, bp_cur, mask=rmask)
            tl.store(val_out_ptr + out_rt, alive.to(tl.uint8), mask=rmask)
            if HAS_PHI:
                c4 = field_ptr + 4 * stride_fc
                phi_v = (
                    tl.load(c4 + o000, mask=smask, other=0.0) * w000 + tl.load(c4 + o001, mask=smask, other=0.0) * w001
                    + tl.load(c4 + o010, mask=smask, other=0.0) * w010 + tl.load(c4 + o011, mask=smask, other=0.0) * w011
                    + tl.load(c4 + o100, mask=smask, other=0.0) * w100 + tl.load(c4 + o101, mask=smask, other=0.0) * w101
                    + tl.load(c4 + o110, mask=smask, other=0.0) * w110 + tl.load(c4 + o111, mask=smask, other=0.0) * w111
                )
                tl.store(phi_out_ptr + out_rt, phi_v, mask=rmask)
else:
    _ballistic_trace_triton_kernel = None
