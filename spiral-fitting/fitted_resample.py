"""Task B: output samples inside badly stretched source cells take their 3D position from the fitted map.

The flatten export interpolates xyz linearly inside each source triangle. Where one source row step spans
hundreds of voxels of sheet (tears) that chord cuts across the curved sheet. For an output pixel with
fractional concat coordinates (row r + a, col c + b) inside a stretched cell, the fitted surface point is
slice_to_spiral_transform.inv at the correspondingly interpolated spiral coordinates (spiral_surface).
"""
import numpy as np
import torch


@torch.no_grad()
def stretched_cells(concat_xyz, cell_ok, thr_vox, device='cuda', cols=16384):
    """bool (H-1, W-1): valid cells with any edge longer than thr_vox (scan voxels)."""
    H, W = concat_xyz.shape[:2]
    out = torch.zeros(H - 1, W - 1, dtype=torch.bool)
    for c0 in range(0, W - 1, cols):
        c1 = min(W - 1, c0 + cols)
        P = concat_xyz[:, c0:c1 + 1].to(device)
        er = (P[1:] - P[:-1]).norm(dim=-1)          # (H-1, w+1)
        ec = (P[:, 1:] - P[:, :-1]).norm(dim=-1)    # (H, w)
        m = torch.maximum(torch.maximum(er[:, :-1], er[:, 1:]), torch.maximum(ec[:-1], ec[1:])) > thr_vox
        out[:, c0:c1] = m.cpu() & cell_ok[:, c0:c1]
    return out


@torch.no_grad()
def long_rows(concat_xyz, thr_vox, device='cuda', cols=16384):
    """bool (H-1, W): row intervals (vertical edges) longer than thr_vox."""
    H, W = concat_xyz.shape[:2]
    out = torch.zeros(H - 1, W, dtype=torch.bool)
    for c0 in range(0, W, cols):
        P = concat_xyz[:, c0:c0 + cols].to(device)
        v = (P[..., 0] != -1)
        out[:, c0:c0 + cols] = (((P[1:] - P[:-1]).norm(dim=-1) > thr_vox) & v[1:] & v[:-1]).cpu()
    return out


class ArcTables:
    """Normalised arc length along the fitted column curve of selected row intervals (r, c):
    s_k = arclen(r -> r + t_k) / arclen(r -> r + 1) at t_k = k / K, so that a row fraction a (the flatten map's
    position inside the cell, linear in the chord) can be mapped to the sz fraction t with the same fraction of
    the sheet's arc length."""

    def __init__(self, keys, W, surface, K=32, batch=1 << 21, device='cuda'):
        self.keys = keys                       # sorted unique int64 r * W + c (CPU)
        self.K = K
        n = keys.numel()
        self.s = torch.empty(n, K + 1, dtype=torch.float32)
        t = torch.linspace(0, 1, K + 1, dtype=torch.float64, device=device)
        step = max(1, batch // (K + 1))
        for i in range(0, n, step):
            k = keys[i:i + step].to(device)
            r = (k // W).double()
            c = (k % W).double()
            rr = (r[:, None] + t[None]).reshape(-1)
            cc = c[:, None].expand(-1, K + 1).reshape(-1)
            P = surface.xyz(rr, cc).reshape(-1, K + 1, 3)
            seg = (P[:, 1:] - P[:, :-1]).norm(dim=-1)
            cs = torch.cat([torch.zeros_like(seg[:, :1]), torch.cumsum(seg, 1)], 1)
            tot = cs[:, -1:].clamp_min(1e-9)
            self.s[i:i + step] = (cs / tot).float().cpu()

    def t_of_a(self, r, c, a, W, device):
        """r, c int64 (N,), a float64 (N,) on device -> t (N,) float64."""
        key = (r * W + c).cpu()
        idx = torch.searchsorted(self.keys, key)
        S = self.s[idx].to(device).double()                      # (N, K+1) nondecreasing
        j = torch.searchsorted(S, a[:, None].contiguous(), right=True).squeeze(1).clamp(1, self.K) - 1
        s0 = S.gather(1, j[:, None]).squeeze(1)
        s1 = S.gather(1, (j + 1)[:, None]).squeeze(1)
        f = ((a - s0) / (s1 - s0).clamp_min(1e-12)).clamp(0, 1)
        return (j.double() + f) / self.K


@torch.no_grad()
def resample(out_xyz, out_src, out_mask, concat_xyz, stretched, surface, *, apply=True, batch=1 << 22,
             device='cuda', row_param='sz', long_row=None):
    """out_xyz (h,w,3) float32 numpy (modified in place if apply), out_src (h,w,2) concat fractional coords.
    stretched (H-1,W-1) bool torch (CPU). row_param 'sz': fitted point at the linearly interpolated spiral
    coordinates; 'arclen': in cells with a long row interval (long_row (H-1, W) bool) the row fraction is first
    mapped to the same fraction of the fitted column curve's arc length (uniform sampling along the sheet).
    Returns stats dict (distance chord -> fitted point; normal part)."""
    H, W = concat_xyz.shape[:2]
    ys, xs = np.nonzero(out_mask)
    sr = out_src[ys, xs, 0]
    sc = out_src[ys, xs, 1]
    r = np.clip(np.floor(sr).astype(np.int64), 0, H - 2)
    c = np.clip(np.floor(sc).astype(np.int64), 0, W - 2)
    sel = stretched.numpy()[r, c]
    ys, xs, sr, sc, r, c = ys[sel], xs[sel], sr[sel], sc[sel], r[sel], c[sel]
    n = len(ys)
    tables = None
    if row_param == 'arclen':
        lr = long_row.numpy()
        use = lr[r, c] | lr[r, c + 1]
        keys = torch.unique(torch.from_numpy(np.concatenate([r[use] * W + c[use], r[use] * W + c[use] + 1])))
        keys = keys[torch.from_numpy(lr.reshape(-1))[keys]]       # only long intervals get a table
        tables = ArcTables(keys, W, surface, device=device)
        lr_t = long_row
    d_all, dn_all, len_all = [], [], []
    for i in range(0, n, batch):
        j = slice(i, i + batch)
        rr = torch.from_numpy(r[j]); cc = torch.from_numpy(c[j])
        P00 = concat_xyz[rr, cc].to(device).double(); P10 = concat_xyz[rr + 1, cc].to(device).double()
        P01 = concat_xyz[rr, cc + 1].to(device).double(); P11 = concat_xyz[rr + 1, cc + 1].to(device).double()
        nrm = torch.cross(P10 - P00 + P11 - P01, P01 - P00 + P11 - P10, dim=-1)
        nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cur = torch.from_numpy(out_xyz[ys[j], xs[j]]).to(device).double()
        srj = torch.from_numpy(sr[j].astype(np.float64)).to(device)
        scj = torch.from_numpy(sc[j].astype(np.float64)).to(device)
        if tables is not None:
            rd, cd = rr.to(device), cc.to(device)
            a = (srj - rd.double()).clamp(0, 1)
            b = (scj - cd.double()).clamp(0, 1)
            lL = lr_t[rr, cc].to(device)
            lR = lr_t[rr, cc + 1].to(device)
            tL = a.clone()
            tR = a.clone()
            if bool(lL.any()):
                tL[lL] = tables.t_of_a(rd[lL], cd[lL], a[lL], W, device)
            if bool(lR.any()):
                tR[lR] = tables.t_of_a(rd[lR], cd[lR] + 1, a[lR], W, device)
            srj = rd.double() + (1 - b) * tL + b * tR
        true = surface.xyz(srj, scj)
        ok = surface.fit_z_valid(true) & torch.isfinite(true).all(-1)
        dv = true - cur
        d_all.append(dv.norm(dim=-1)[ok].float().cpu())
        dn_all.append((dv * nrm).sum(-1).abs()[ok].float().cpu())
        len_all.append(torch.maximum((P10 - P00).norm(dim=-1), (P11 - P01).norm(dim=-1))[ok].float().cpu())
        if apply:
            okc = ok.cpu().numpy()
            out_xyz[ys[j][okc], xs[j][okc]] = true[ok].float().cpu().numpy()
    d = torch.cat(d_all) if d_all else torch.zeros(0)
    dn = torch.cat(dn_all) if dn_all else torch.zeros(0)
    L = torch.cat(len_all) if len_all else torch.zeros(0)
    st = {'pixels_in_stretched_cells': int(n), 'pixels_resampled': int(d.numel()),
          'stretched_cells': int(stretched.sum()), 'row_param': row_param}
    if tables is not None:
        st['arc_tables'] = int(tables.keys.numel())
    if d.numel():
        q = torch.tensor([0.5, 0.9, 0.99, 0.999])
        sub = torch.randperm(d.numel())[:10_000_000]
        st['dist_p50_p90_p99_p999_max'] = [round(float(v), 3) for v in torch.quantile(d[sub], q)] + [round(float(d.max()), 2)]
        st['normal_p50_p90_p99_p999_max'] = [round(float(v), 3) for v in torch.quantile(dn[sub], q)] + [round(float(dn.max()), 2)]
        for t in (2, 5, 10, 20):
            st[f'pixels_dist_gt{t}'] = int((d > t).sum())
            st[f'pixels_normal_gt{t}'] = int((dn > t).sum())
        # by cell row length
        for lo, hi in ((0, 80), (80, 200), (200, 600), (600, 1e9)):
            m = (L >= lo) & (L < hi)
            if m.any():
                st[f'rowlen_{lo}-{int(min(hi, 99999))}'] = {
                    'pixels': int(m.sum()),
                    'dist_p50_p99': [round(float(v), 2) for v in torch.quantile(d[m][:5_000_000], torch.tensor([.5, .99]))],
                    'normal_p50_p99': [round(float(v), 2) for v in torch.quantile(dn[m][:5_000_000], torch.tensor([.5, .99]))]}
    return st
