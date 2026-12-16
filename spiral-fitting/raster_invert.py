"""GPU scanline inversion of a forward flatten map: source vertex -> output UV pixel.

Replaces lasagna Model3D._flatten_invert_forward_uv_map (a CPU cKDTree k=32 nearest-cell-centre search per
OUTPUT pixel followed by a barycentric test; 3 h for the PHercParis4 full concat) by rasterising every
source triangle into the few output pixels its UV bounding box covers. Same contract:

  * source cells: cell_valid & finite uv/xyz & both triangle determinants > 1e-10 (same as lasagna);
  * triangles (p00,p10,p01) and (p10,p11,p01) (VC's fixed-diagonal split), barycentric inside test with
    lasagna's tolerances (each coordinate >= -1e-4, sum <= 1 + 1e-4);
  * output lattice: lo = min of valid-cell corners (minus margin * span), shape max(min_shape, extent),
    lo shifted by half the difference, pixel (oy, ox) = UV point lo + (oy, ox);
  * clamped, renormalised barycentric weights give the output xyz and the fractional source coordinates
    src_r = row + w10 + w11, src_c = col + w01 + w11; optional per-vertex channels are interpolated with the
    same weights over their finite corners only (renormalised; NaN where no corner with weight is finite).

Differences (all confined to pixels on shared edges or inside overlapping triangles):
  * a pixel covered by several triangles takes the one whose cell centre is nearest in UV (lasagna: the
    minimum barycentric residual among its 32 nearest cell centres, ties to the nearest centre; the residual
    is ~0 for every containing triangle, so this is the same rule up to rounding); ties -> lowest cell id;
  * barycentrics are solved in float64 relative to the triangle (lasagna: float32 with absolute pixel
    coordinates up to 3.4e5, i.e. ~0.03 px rounding in the full-scroll export);
  * a pixel is never missed because its containing cell is not among 32 nearest centres.
"""
import math

import numpy as np
import torch


def output_lattice(uv, xyz, cell_valid, min_shape, margin=0.0, device='cpu', cols=16384):
    """lasagna's output lattice: (lo (2,) float64, out_h, out_w) from the corners of the valid cells."""
    H, W = uv.shape[:2]
    lo = np.array([np.inf, np.inf])
    hi = -lo
    for c0 in range(0, W - 1, cols):
        c1 = min(W - 1, c0 + cols)
        u = uv[:, c0:c1 + 1].to(device)
        ok = valid_cells(u, xyz[:, c0:c1 + 1].to(device), cell_valid[:, c0:c1].to(device))
        if not bool(ok.any()):
            continue
        for dr in (0, 1):
            for dc in (0, 1):
                q = u[dr:dr + H - 1, dc:dc + (c1 - c0)][ok].double()
                lo = np.minimum(lo, q.min(0).values.cpu().numpy())
                hi = np.maximum(hi, q.max(0).values.cpu().numpy())
    span = np.maximum(hi - lo, 1.0)
    pad = max(float(margin), 0.0) * span
    lo, hi = lo - pad, hi + pad
    eh = int(math.ceil(float(hi[0] - lo[0]))) + 1
    ew = int(math.ceil(float(hi[1] - lo[1]))) + 1
    oh, ow = max(int(min_shape[0]), eh), max(int(min_shape[1]), ew)
    if oh > eh:
        lo[0] -= 0.5 * float(oh - eh)
    if ow > ew:
        lo[1] -= 0.5 * float(ow - ew)
    return lo, oh, ow


def valid_cells(uv, xyz, cell_valid, eps=1e-10):
    """lasagna's valid_cells_2d (computed in float32 like lasagna's default float_hi)."""
    q00, q10, q01, q11 = uv[:-1, :-1], uv[1:, :-1], uv[:-1, 1:], uv[1:, 1:]
    s, t = q10 - q00, q01 - q00
    u, v = q11 - q10, q01 - q10
    d0 = s[..., 0] * t[..., 1] - s[..., 1] * t[..., 0]
    d1 = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    fin_uv = torch.isfinite(uv).all(-1)
    fin_x = torch.isfinite(xyz).all(-1)
    fu = fin_uv[:-1, :-1] & fin_uv[1:, :-1] & fin_uv[:-1, 1:] & fin_uv[1:, 1:]
    fx = fin_x[:-1, :-1] & fin_x[1:, :-1] & fin_x[:-1, 1:] & fin_x[1:, 1:]
    return cell_valid & fu & fx & torch.isfinite(d0) & torch.isfinite(d1) & (d0 > eps) & (d1 > eps)


@torch.no_grad()
def rasterize(uv, xyz, cell_valid, min_shape, *, margin=0.0, device='cuda', col_chunk=4096,
              max_cand=30_000_000, want_src=True, log=None, channels=None):
    """uv (H,W,2) float32 CPU tensor (output pixels), xyz (H,W,3) float32 CPU, cell_valid (H-1,W-1) bool CPU,
    channels (H,W,C) float32 CPU (NaN = invalid) or None.

    Returns dict(xyz (oh,ow,3) float32 numpy (-1 where empty), mask (oh,ow) bool, src (oh,ow,2) float32
    (fractional source row/col, -1 where empty) if want_src, channels (oh,ow,C) float32 (NaN where empty or
    invalid) if channels is given, lo, shape)."""
    dev = torch.device(device)
    H, W = uv.shape[:2]
    lo, oh, ow = output_lattice(uv, xyz, cell_valid, min_shape, margin, device=dev)
    out_xyz = np.full((oh, ow, 3), -1.0, np.float32)
    out_src = np.full((oh, ow, 2), -1.0, np.float32) if want_src else None
    out_ch = np.full((oh, ow, channels.shape[-1]), np.nan, np.float32) if channels is not None else None
    out_d = np.full((oh, ow), np.inf, np.float64)     # winning centre distance^2 (for cross-chunk merge)
    out_id = np.full((oh, ow), np.iinfo(np.int64).max, np.int64)
    lo_t = torch.tensor(lo, dtype=torch.float64, device=dev)
    n_pix = 0
    for c0 in range(0, W - 1, col_chunk):
        c1 = min(W - 1, c0 + col_chunk)                 # cells c0..c1-1 use vertex cols c0..c1
        ok = valid_cells(uv[:, c0:c1 + 1].to(dev), xyz[:, c0:c1 + 1].to(dev), cell_valid[:, c0:c1].to(dev))
        if not bool(ok.any()):
            continue
        U = uv[:, c0:c1 + 1].to(dev, torch.float64) - lo_t      # lattice coordinates
        X = xyz[:, c0:c1 + 1].to(dev, torch.float64)
        rr, cc = torch.nonzero(ok, as_tuple=True)
        q00, q10, q01, q11 = U[rr, cc], U[rr + 1, cc], U[rr, cc + 1], U[rr + 1, cc + 1]
        cen = 0.25 * (q00 + q10 + q01 + q11)
        cid = (rr.long() * (W - 1) + (cc + c0).long())          # global cell id
        # local output window of this chunk
        qa = torch.stack([q00, q10, q01, q11])
        y0 = int(torch.floor(qa[..., 0].min()).item()) - 1
        x0 = int(torch.floor(qa[..., 1].min()).item()) - 1
        y1 = int(torch.ceil(qa[..., 0].max()).item()) + 2
        x1 = int(torch.ceil(qa[..., 1].max()).item()) + 2
        y0, x0 = max(y0, 0), max(x0, 0)
        y1, x1 = min(y1, oh), min(x1, ow)
        hh, ww = y1 - y0, x1 - x0
        best_d = torch.full((hh * ww,), float('inf'), dtype=torch.float64, device=dev)
        best_id = torch.full((hh * ww,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=dev)
        rec = []   # (pixel, cell index in chunk list, tri, b1, b2) of inside candidates
        for tri in (0, 1):
            if tri == 0:
                A, B, C = q00, q10, q01        # p = A + s (B - A) + t (C - A)
            else:
                A, B, C = q10, q11, q01        # p = q10 + u (q11 - q10) + v (q01 - q10)
            e1, e2 = B - A, C - A
            det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            tmin = torch.minimum(torch.minimum(A, B), C)
            tmax = torch.maximum(torch.maximum(A, B), C)
            py0 = torch.ceil(tmin[:, 0] - 1e-3).long()
            px0 = torch.ceil(tmin[:, 1] - 1e-3).long()
            ny = (torch.floor(tmax[:, 0] + 1e-3).long() - py0 + 1).clamp_min(0)
            nx = (torch.floor(tmax[:, 1] + 1e-3).long() - px0 + 1).clamp_min(0)
            cnt = ny * nx
            cum = torch.cumsum(cnt, 0)
            total = int(cum[-1].item()) if cnt.numel() else 0
            start = 0
            while start < cnt.numel():
                # triangles [start, stop) whose candidates fit into max_cand
                base = int(cum[start - 1].item()) if start else 0
                stop = int(torch.searchsorted(cum, torch.tensor(base + max_cand, device=dev), right=True).item())
                stop = max(stop, start + 1)
                k = cnt[start:stop]
                ti = torch.repeat_interleave(torch.arange(start, stop, device=dev), k)
                off = torch.arange(int(k.sum().item()), device=dev) - torch.repeat_interleave(
                    torch.cumsum(k, 0) - k, k)
                oy = py0[ti] + torch.div(off, nx[ti], rounding_mode='floor')
                ox = px0[ti] + off % nx[ti]
                r0 = oy.double() - A[ti, 0]
                r1 = ox.double() - A[ti, 1]
                d = det[ti]
                b1 = (r0 * e2[ti, 1] - e2[ti, 0] * r1) / d
                b2 = (e1[ti, 0] * r1 - r0 * e1[ti, 1]) / d
                inside = (b1 >= -1e-4) & (b2 >= -1e-4) & (b1 + b2 <= 1 + 1e-4) & \
                         (oy >= y0) & (oy < y1) & (ox >= x0) & (ox < x1)
                ti, oy, ox, b1, b2 = ti[inside], oy[inside], ox[inside], b1[inside], b2[inside]
                pix = (oy - y0) * ww + (ox - x0)
                dc = (oy.double() - cen[ti, 0]) ** 2 + (ox.double() - cen[ti, 1]) ** 2
                best_d.scatter_reduce_(0, pix, dc, 'amin')
                rec.append((pix, ti, torch.full_like(ti, tri), b1, b2, dc))
                start = stop
        if not rec:
            continue
        pix, ti, tr, b1, b2, dc = [torch.cat(z) for z in zip(*rec)]
        del rec
        m = dc == best_d[pix]
        pix, ti, tr, b1, b2 = pix[m], ti[m], tr[m], b1[m], b2[m]
        best_id.scatter_reduce_(0, pix, cid[ti] * 2 + tr, 'amin')
        m = (cid[ti] * 2 + tr) == best_id[pix]
        pix, ti, tr, b1, b2 = pix[m], ti[m], tr[m], b1[m], b2[m]
        # weights (w00, w10, w01, w11) exactly as lasagna
        z = torch.zeros_like(b1)
        t1 = tr == 1
        w00 = torch.where(t1, z, 1 - b1 - b2)
        w10 = torch.where(t1, 1 - b1 - b2, b1)
        w01 = torch.where(t1, b2, b2)
        w11 = torch.where(t1, b1, z)
        wts = torch.stack((w00, w10, w01, w11), -1).clamp_min(0)
        wts = wts / wts.sum(-1, keepdim=True).clamp_min(1e-12)
        r, c = rr[ti], cc[ti]
        P = (wts[:, 0, None] * X[r, c] + wts[:, 1, None] * X[r + 1, c]
             + wts[:, 2, None] * X[r, c + 1] + wts[:, 3, None] * X[r + 1, c + 1])
        if channels is not None:
            Q = channels[:, c0:c1 + 1].to(dev, torch.float64)
            corners = torch.stack((Q[r, c], Q[r + 1, c], Q[r, c + 1], Q[r + 1, c + 1]), 1)   # (n, 4, C)
            cw = wts[:, :, None] * torch.isfinite(corners)
            cs = cw.sum(1)
            CH = torch.where(cs > 0, (cw * torch.nan_to_num(corners)).sum(1) / cs.clamp_min(1e-12),
                             torch.full_like(cs, float('nan')))
            del Q, corners, cw, cs
        sr = r.double() + wts[:, 1] + wts[:, 3]
        sc = (c + c0).double() + wts[:, 2] + wts[:, 3]
        # merge into the global arrays on the GPU, window by window (pixels shared with an earlier chunk
        # are decided by the same rule: nearest cell centre, then lowest cell/triangle id)
        wd = torch.from_numpy(out_d[y0:y1, x0:x1]).to(dev).reshape(-1)
        wi = torch.from_numpy(out_id[y0:y1, x0:x1]).to(dev).reshape(-1)
        dwin, iwin = best_d[pix], best_id[pix]
        take = (dwin < wd[pix]) | ((dwin == wd[pix]) & (iwin < wi[pix]))
        pt = pix[take]
        wd[pt] = dwin[take]
        wi[pt] = iwin[take]
        out_d[y0:y1, x0:x1] = wd.view(hh, ww).cpu().numpy()
        out_id[y0:y1, x0:x1] = wi.view(hh, ww).cpu().numpy()
        wx = torch.from_numpy(out_xyz[y0:y1, x0:x1]).to(dev).reshape(-1, 3)
        wx[pt] = P[take].float()
        out_xyz[y0:y1, x0:x1] = wx.view(hh, ww, 3).cpu().numpy()
        if want_src:
            ws = torch.from_numpy(out_src[y0:y1, x0:x1]).to(dev).reshape(-1, 2)
            ws[pt] = torch.stack([sr, sc], -1)[take].float()
            out_src[y0:y1, x0:x1] = ws.view(hh, ww, 2).cpu().numpy()
            del ws
        if channels is not None:
            wch = torch.from_numpy(out_ch[y0:y1, x0:x1]).to(dev).reshape(-1, out_ch.shape[-1])
            wch[pt] = CH[take].float()
            out_ch[y0:y1, x0:x1] = wch.view(hh, ww, -1).cpu().numpy()
            del wch, CH
        del wd, wi, wx
        n_pix += int(take.sum())
        if log:
            log(f'raster cols {c0}-{c1}: {rr.numel()} cells -> window {hh}x{ww}, {int(take.sum())} px')
        del U, X, best_d, best_id, pix, ti, tr, b1, b2, P
    mask = np.isfinite(out_d)
    return dict(xyz=out_xyz, mask=mask, src=out_src, lo=lo, shape=(oh, ow), cell_id=out_id, channels=out_ch)
