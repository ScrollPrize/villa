#!/usr/bin/env python3
"""flat_metric.py: independent isometry metric of a flattened tifxyz (or of any tifxyz grid against a nominal step).

For a grid P(i, j) (scan voxels) that is meant to sample the surface on a regular UV lattice of spacing STEP:

  er  = |P(i+1,j) - P(i,j)| / STEP   per valid row-direction (UV y) edge
  ec  = |P(i,j+1) - P(i,j)| / STEP   per valid column-direction (UV x) edge
  per valid cell (4 valid corners): J = [mean row difference, mean column difference] / STEP (3 x 2),
  singular values s1 >= s2 of J,
    area  = s1 * s2          (3D area / UV area)
    aniso = s1 / s2          (1 = conformal)
    shear = |90 deg - angle between the two columns of J|
    dist  = max(s1, 1 / s2)  (worst-direction length factor, 1 = isometric)
  within10 = fraction of cells with 1/1.1 <= s2 <= s1 <= 1.1.

Percentiles come from fine histograms (log-ratio bin 1e-3, shear bin 0.01 deg). Groups: all, z bands of the cell
centre (--zband voxels), and optional named masks.

  python flat_metric.py FLAT_TIFXYZ [--step 20] [--json OUT]
"""
import argparse
import json
import math
import os
import sys
import time

import nohuge  # noqa: F401
import numpy as np
import tifffile
import torch

PCT = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
LOGR = (-4.0, 4.0, 8000)          # log ratio histogram range / bins
SHR = (0.0, 90.0, 9000)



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

def load_tifxyz_np(path):
    a = [tifffile.imread(os.path.join(path, c + '.tif'), maxworkers=8) for c in 'xyz']
    return a


class Acc:
    def __init__(self, dev):
        self.dev = dev
        self.h = {}
        self.n = {}
        self.within = {}

    def add(self, g, key, vals, log=True):
        if vals.numel() == 0:
            return
        lo, hi, nb = LOGR if log else SHR
        v = vals.clamp_min(1e-12).log() if log else vals
        h = torch.histc(v.float().clamp(lo, hi - 1e-6), bins=nb, min=lo, max=hi)
        k = (g, key)
        self.h[k] = self.h.get(k, 0) + h.double()

    def count(self, g, key, n):
        self.n[(g, key)] = self.n.get((g, key), 0) + int(n)

    def pct(self, g, key, log=True):
        h = self.h.get((g, key))
        if h is None:
            return None
        lo, hi, nb = LOGR if log else SHR
        c = torch.cumsum(h, 0)
        tot = float(c[-1])
        out = []
        for p in PCT:
            i = int(torch.searchsorted(c, torch.tensor(p * tot, dtype=c.dtype, device=c.device)))
            x = lo + (i + 0.5) * (hi - lo) / nb
            out.append(round(math.exp(x), 4) if log else round(x, 3))
        return out

    def mean_abs(self, g, key):
        """mean |log| from the histogram (for log quantities)."""
        h = self.h.get((g, key))
        if h is None:
            return None
        lo, hi, nb = LOGR
        x = lo + (torch.arange(nb, device=h.device, dtype=torch.float64) + 0.5) * (hi - lo) / nb
        return round(float((h * x.abs()).sum() / h.sum()), 5)


@torch.no_grad()
def grid_metric(x, y, z, step, *, zband=4000.0, z0=14000.0, groups=None, band_groups=(), dev='cuda', rows=256,
                valid=None):
    """x,y,z numpy (H,W) float32 (-1 invalid). groups: dict name -> numpy bool (H-1, W-1) cell mask
    (optional); the groups named in band_groups are also split by z band ('NAME zLO-HI'). Returns dict group ->
    stats."""
    H, W = x.shape
    acc = Acc(dev)
    within = {}
    ncell = {}
    for r0 in range(0, H - 1, rows):
        r1 = min(H, r0 + rows + 1)
        P = torch.stack([torch.from_numpy(np.ascontiguousarray(a[r0:r1])).to(dev) for a in (x, y, z)], -1).double()
        if valid is None:
            v = P[..., 0] != -1
        else:
            v = torch.from_numpy(np.ascontiguousarray(valid[r0:r1])).to(dev)
        dr = (P[1:] - P[:-1]).norm(dim=-1) / step
        dc = (P[:, 1:] - P[:, :-1]).norm(dim=-1) / step
        vr = v[1:] & v[:-1]
        vc = v[:, 1:] & v[:, :-1]
        cv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
        a = 0.5 * ((P[1:, :-1] - P[:-1, :-1]) + (P[1:, 1:] - P[:-1, 1:])) / step
        b = 0.5 * ((P[:-1, 1:] - P[:-1, :-1]) + (P[1:, 1:] - P[1:, :-1])) / step
        g00 = (a * a).sum(-1)
        g01 = (a * b).sum(-1)
        g11 = (b * b).sum(-1)
        tr = g00 + g11
        det = (g00 * g11 - g01 * g01).clamp_min(0)
        disc = ((tr * tr / 4 - det).clamp_min(0)).sqrt()
        s1 = (tr / 2 + disc).sqrt()
        s2 = (tr / 2 - disc).clamp_min(0).sqrt()
        cosang = g01 / (g00 * g11).sqrt().clamp_min(1e-30)
        shear = (90.0 - torch.rad2deg(torch.arccos(cosang.clamp(-1, 1)))).abs()
        zc = 0.25 * (P[:-1, :-1, 2] + P[1:, :-1, 2] + P[:-1, 1:, 2] + P[1:, 1:, 2])
        band = torch.floor((zc - z0) / zband).long()
        gl = {'all': cv}
        bands = {}
        for k in torch.unique(band[cv]).tolist():
            lo_z = z0 + k * zband
            bands[f'z{int(lo_z):05d}-{int(lo_z + zband):05d}'] = cv & (band == k)
        gl.update(bands)
        if groups:
            for name, m in groups.items():
                mm = torch.from_numpy(np.ascontiguousarray(m[r0:r1 - 1])).to(dev)
                gl[name] = cv & mm
                if name in band_groups:
                    for bname, bm in bands.items():
                        gl[f'{name} {bname}'] = bm & mm
        # edges: an edge belongs to a group if a cell touching it does (use cell on its right/below when present)
        for name, m in gl.items():
            if not bool(m.any()):
                continue
            acc.add(name, 'area', (s1 * s2)[m])
            acc.add(name, 'aniso', (s1 / s2.clamp_min(1e-12))[m])
            acc.add(name, 'dist', torch.maximum(s1, 1 / s2.clamp_min(1e-12))[m])
            acc.add(name, 's1', s1[m])
            acc.add(name, 's2', s2[m])
            acc.add(name, 'shear', shear[m], log=False)
            # row edges: left edge of each cell; column edges: top edge of each cell
            acc.add(name, 'er', dr[:, :-1][m & vr[:, :-1]])
            acc.add(name, 'ec', dc[:-1, :][m & vc[:-1, :]])
            w = m & (s1 <= 1.1) & (s2 >= 1 / 1.1)
            within[name] = within.get(name, 0) + int(w.sum())
            ncell[name] = ncell.get(name, 0) + int(m.sum())
    out = {}
    for name in ncell:
        out[name] = {'cells': ncell[name], 'within10': round(within[name] / max(1, ncell[name]), 4)}
        for k in ('er', 'ec', 'area', 'aniso', 'dist', 's1', 's2'):
            out[name][k] = acc.pct(name, k)
            out[name][k + '_mabslog'] = acc.mean_abs(name, k)
        out[name]['shear_deg'] = acc.pct(name, 'shear', log=False)
    return out


def fmt(stats, keys=('all',)):
    lines = []
    for g in keys:
        s = stats.get(g)
        if not s:
            continue
        lines.append(f'{g}: cells {s["cells"]} within10 {s["within10"]}  '
                     f'er {s["er"]} ec {s["ec"]} area {s["area"]} aniso {s["aniso"]} dist {s["dist"]} '
                     f'shear {s["shear_deg"]}')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('tifxyz')
    ap.add_argument('--step', type=float, default=20.0)
    ap.add_argument('--zband', type=float, default=4000.0)
    ap.add_argument('--json', default=None)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    t = time.time()
    x, y, z = load_tifxyz_np(a.tifxyz)
    print(f'loaded {x.shape} ({time.time() - t:.0f} s)', flush=True)
    st = grid_metric(x, y, z, a.step, zband=a.zband, dev=a.device)
    print(fmt(st, list(st.keys())))
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(st, fh, indent=1)
    print(f'done ({time.time() - t:.0f} s)')


if __name__ == '__main__':
    main()
