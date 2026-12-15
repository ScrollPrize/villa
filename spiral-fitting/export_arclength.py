#!/usr/bin/env python3
"""export_arclength.py: re-export per-winding tifxyz meshes from a fitted spiral checkpoint with rows
spaced by ARC LENGTH along the sheet instead of by constant spiral height sz.

The regular export (spiral_helpers.save_mesh) samples each theta column of a winding at sz = z0 + 5k and
maps the points through slice_to_spiral_transform.inv. Where the fitted height coordinate barely advances
along a folded sheet, consecutive rows land hundreds of voxels apart (tears / blades). The inverse map is
continuous there, so this script samples each column finely and re-spaces its rows:

  1. base grid: exactly save_mesh's grid (same sz rows, same get_spiral_yxs columns, same inverse map);
  2. adaptive bisection of every sz interval until each sub-step chord is < --max-substep fit voxels or
     --max-depth bisections were made (the count of capped sub-steps is reported); intervals whose both
     endpoints lie outside the fit z range are not refined (they are never written);
  3. cumulative arc length s(sz) per column, s = 0 at the ANCHOR row sz_a (the base row nearest the middle
     of the fit z range; a fixed sz, so the anchor row of every column and winding is exactly the old
     export's row there, and the rows of every winding stay aligned there);
  4. optional 2D reparameterisation: --mode lsq --lam L solves exactly for the coordinate u minimising
     sum (row step - arc length)^2 + L * sum (neighbour-column slide)^2 (see lsq_reparam); or, in the default
     --mode arclen with --sigma > 0: u(sz, theta) = Gaussian average over sigma columns of
     s(sz, theta) along theta, at the base rows, with the windings laid end to end (the last column of
     winding w is next to the first of w+1). Within a base interval u is affine in the column's own arc
     length, so sigma = 0 is plain per-column arc length (u = s);
  5. rows at u = step * (r - r_anchor), step = output_step_size (5 fit voxels): the target is mapped to s,
     s to sz by linear interpolation between the fine sub-steps, and the vertex is the inverse map at that
     sz (never an interpolation of xyz). Vertices whose scroll z is outside [z_begin, z_end) or beyond the
     column's sampled range are -1.

All windings get the same row count and anchor row, so render_ink.concat_meshes (which pads at the end)
keeps them aligned. Output is written with tifxyz.save_tifxyz in the export layout, one wNNN_<tag> folder
per winding, as save_mesh does (no _spliced variant: splicing needs the fit's patches). arclen.json next
to them records the parameters, anchor row and per-winding diagnostics.

Run with env.sh sourced:
  CUDA_VISIBLE_DEVICES=6 $PY export_arclength.py CKPT OUT_DIR [--windings 137 159] [--sigma 0]
"""
import argparse
import functools
import json
import math
import os
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
import torch

# numpy madvises large arrays as huge pages; on a host with fragmented memory every such allocation can
# stall in kernel compaction for seconds. Plain pages change nothing but speed.
try:
    np._core.multiarray._set_madvise_hugepage(False)
except AttributeError:
    pass

CODE = '/home/paul/paris4-spiral/exp/code-d/spiral-fitting'
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import flatten_spiral_checkpoint as fsc  # noqa: E402
import umbilicus  # noqa: E402
from checkpoint_io import load_checkpoint_cpu  # noqa: E402
from fit_session import fit_level_scale  # noqa: E402
from render_ink import read_step_and_voxel  # noqa: E402
from sample_spiral import get_spiral_yxs  # noqa: E402
from surface_orientation import GridLayout, export_metadata  # noqa: E402
from tifxyz import save_tifxyz  # noqa: E402

DEFAULT_UMBILICUS = '/home/paul/paris4-spiral/umbilicus.json'
DEFAULT_REF_META = ('/home/paul/paris4-spiral/exp/out/zf22c/runs/x_zf22c_anneal_pin/meshes/'
                    'fitted_x_zf22c_anneal_pin/w137_x_zf22c_anneal_pin/meta.json')


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def build_model(ck, cfg, umbilicus_path, umbilicus_scale, device):
    """flatten_spiral_checkpoint._build_model, with the umbilicus read at the fit level's scale (it reads
    it at scale 1, right only for a fit at level 0)."""
    reader = functools.partial(umbilicus.json_umbilicus_z_to_yx)
    with mock.patch.object(fsc, 'json_umbilicus_z_to_yx',
                           lambda path, coordinate_scale=1.0: reader(path, coordinate_scale=umbilicus_scale)):
        return fsc._build_model(ck, cfg, Path(umbilicus_path), device)


class Exporter:
    def __init__(self, a):
        self.a = a
        self.dev = torch.device(a.device)
        ck = load_checkpoint_cpu(a.checkpoint)
        cfg = dict(ck['resolved_config'])
        self.cfg = cfg
        self.level_scale = fit_level_scale(cfg)
        ub_scale = a.umbilicus_scale if a.umbilicus_scale is not None else 1.0 / self.level_scale
        self.model = build_model(ck, cfg, a.umbilicus, ub_scale, self.dev)
        self.T = self.model.get_slice_to_spiral_transform()
        dr = self.model.get_dr_per_winding()
        self.zb, self.ze = int(ck['z_begin']), int(ck['z_end'])
        self.z_top_to_bottom = ck.get('z_direction_is_top_to_bottom')
        self.step = int(cfg['output_step_size'])
        margin = int(cfg['model_flow_bounds_z_margin'])
        outer = cfg.get('shell_outer_winding_idx')
        num_w = int(outer) if outer is not None else a.windings[1] + 2
        with torch.inference_mode():
            self.yxs = get_spiral_yxs(num_w, dr, self.step, group_by_winding=True, device=self.dev)
        self.z0 = self.zb - margin
        self.zs = torch.arange(self.z0, self.ze + margin, self.step, dtype=torch.float32, device=self.dev)
        self.K = int(self.zs.shape[0])
        self.k_anchor = int(torch.argmin((self.zs - 0.5 * (self.zb + self.ze)).abs()))
        self.sz_anchor = float(self.zs[self.k_anchor])
        log(f'model: z [{self.zb}, {self.ze}), dr {float(dr):.4f}, step {self.step}, {self.K} base rows from '
            f'sz {self.z0}, anchor row k={self.k_anchor} sz={self.sz_anchor}, umbilicus scale {ub_scale}')

    # ---- inverse map -------------------------------------------------------------------------------------
    @torch.inference_mode()
    def inv(self, sp):
        c = self.a.chunk
        return torch.cat([self.T.inv(sp[i:i + c]) for i in range(0, sp.shape[0], c)]) if sp.shape[0] else sp

    def valid(self, p):
        return (p[..., 0] >= self.zb) & (p[..., 0] < self.ze)

    # ---- per-winding refinement ----------------------------------------------------------------------
    @torch.inference_mode()
    def refine(self, w):
        """Base grid and adaptively refined column curves of winding w (spiral order: rows = sz, cols = theta).

        Returns dict: P (K,J,3) base grid, S (K,J) float64 arc length at base rows (0 at anchor),
        fine sub-steps sorted by (column, sz): j, a, b, sa, sb (sa/sb arc length at a/b), and stats."""
        yx = self.yxs[w]
        J, K, zs = int(yx.shape[0]), self.K, self.zs
        sp = torch.cat([zs[:, None, None].expand(-1, J, 1), yx[None].expand(K, -1, 2)], -1).reshape(-1, 3)
        P = self.inv(sp).reshape(K, J, 3)
        V = self.valid(P)
        thr, cap = self.a.max_substep, self.a.max_depth
        chord = (P[1:] - P[:-1]).norm(dim=-1)                                   # (K-1, J)
        kk, jj = torch.meshgrid(torch.arange(K - 1, device=self.dev), torch.arange(J, device=self.dev),
                                indexing='ij')
        kk, jj = kk.reshape(-1), jj.reshape(-1)
        a = zs[kk].double()
        b = zs[kk + 1].double()
        pa, pb = P[:-1].reshape(-1, 3), P[1:].reshape(-1, 3)
        c = chord.reshape(-1).double()
        first = torch.ones_like(kk, dtype=torch.bool)
        dead = ~(V[:-1] | V[1:]).reshape(-1)          # both ends outside the fit z range: not refined
        done = (c < thr) | dead
        acc = [(jj[done], kk[done], a[done], b[done], c[done], first[done])]
        act = ~done
        jj, kk, a, b, pa, pb, first = jj[act], kk[act], a[act], b[act], pa[act], pb[act], first[act]
        n_eval = K * J
        depth_hist = []
        capped = 0
        capped_len = 0.0
        capped_max = 0.0
        for depth in range(1, cap + 1):
            if not jj.numel():
                break
            m = 0.5 * (a + b)
            pm = self.inv(torch.cat([m.float()[:, None], yx[jj]], -1))
            n_eval += int(m.numel())
            # children: left (a, m), right (m, b)
            jj = torch.cat([jj, jj]); kk = torch.cat([kk, kk])
            a2 = torch.cat([a, m]); b2 = torch.cat([m, b])
            qa = torch.cat([pa, pm]); qb = torch.cat([pm, pb])
            first = torch.cat([first, torch.zeros_like(first)])
            a, b, pa, pb = a2, b2, qa, qb
            c = (pb - pa).norm(dim=-1).double()
            done = c < thr
            if depth == cap:
                capped = int((~done).sum())
                capped_len = float(c[~done].sum()) if capped else 0.0
                capped_max = float(c[~done].max()) if capped else 0.0
                done = torch.ones_like(done)
            depth_hist.append(int(done.sum()))
            acc.append((jj[done], kk[done], a[done], b[done], c[done], first[done]))
            act = ~done
            jj, kk, a, b, pa, pb, first = jj[act], kk[act], a[act], b[act], pa[act], pb[act], first[act]
        jj, kk, a, b, c, first = [torch.cat(t) for t in zip(*acc)]
        # sort by (column, sz)
        o = torch.argsort(a, stable=True)
        o = o[torch.argsort(jj[o], stable=True)]
        jj, kk, a, b, c, first = jj[o], kk[o], a[o], b[o], c[o], first[o]
        cs = torch.cumsum(c, 0)
        col_start = torch.searchsorted(jj, torch.arange(J, device=self.dev))
        base = torch.where(col_start > 0, cs[(col_start - 1).clamp_min(0)], torch.zeros_like(cs[:1]).expand(J))
        sb = cs - base[jj]
        sa = sb - c
        S = torch.empty(K, J, dtype=torch.float64, device=self.dev)
        S[kk[first], jj[first]] = sa[first]
        last = torch.cat([jj[1:] != jj[:-1], torch.ones(1, dtype=torch.bool, device=self.dev)])
        S[K - 1, jj[last]] = sb[last]
        S0 = S[self.k_anchor].clone()
        S -= S0[None]
        sa -= S0[jj]
        sb -= S0[jj]
        stats = {'cols': J, 'base_intervals': (K - 1) * J, 'refined_intervals': int((chord >= thr).sum()),
                 'not_refined_outside_z': int(dead.sum()), 'evaluations': n_eval,
                 'substeps': int(c.numel()), 'capped_substeps': capped, 'capped_len': capped_len,
                 'capped_max_chord': capped_max, 'accepted_per_depth': depth_hist,
                 'max_base_chord': float(chord.max())}
        return dict(P=P, V=V, S=S, j=jj, a=a, b=b, sa=sa, sb=sb, stats=stats)

    # ---- resampling ---------------------------------------------------------------------------------------
    @torch.inference_mode()
    def resample(self, w, R, r_anchor, U, rf):
        """Rows u = step * (r - r_anchor), r in [0, R), of winding w; U (K,J) float64 reparameterised
        coordinate at the base rows (U = S for per-column arc length). Returns (R,J,3) spiral-order grid
        (-1 invalid), the sz of each row, validity, and the base interval index of each row."""
        S, K = rf['S'], self.K
        J = S.shape[1]
        u = self.step * (torch.arange(R, device=self.dev, dtype=torch.float64) - r_anchor)
        Ut = U.t().contiguous()
        St = S.t().contiguous()
        uq = u[None].expand(J, -1).contiguous()
        k = torch.searchsorted(Ut, uq, right=True) - 1                         # U[k] <= u < U[k+1]
        inside = (k >= 0) & (k < K - 1)
        # the anchor row hits u == U exactly at base row k_anchor: right=True puts it in interval k_anchor
        kc = k.clamp(0, K - 2)
        u0, u1 = Ut.gather(1, kc), Ut.gather(1, kc + 1)
        s0, s1 = St.gather(1, kc), St.gather(1, kc + 1)
        s = s0 + (uq - u0) / (u1 - u0) * (s1 - s0)
        # s -> sz on the fine sub-steps of the column: global key = column offset + s
        off = 4.0 * float(max(S.abs().max(), 1.0)) + 10.0
        jcol = torch.arange(J, device=self.dev)[:, None].expand(-1, R)
        key_b = rf['j'].double() * off + rf['sb']
        q = jcol.double() * off + s
        i = torch.searchsorted(key_b, q.reshape(-1), right=True).clamp(max=key_b.numel() - 1)
        i = i.reshape(J, R)
        same = rf['j'][i] == jcol
        sa_, sb_, a_, b_ = rf['sa'][i], rf['sb'][i], rf['a'][i], rf['b'][i]
        t = ((s - sa_) / (sb_ - sa_).clamp_min(1e-300)).clamp(0, 1)
        sz = a_ + t * (b_ - a_)
        ok = inside & same
        sz = torch.where(k < 0, torch.full_like(sz, -1e30), torch.where(k >= K - 1, torch.full_like(sz, 1e30), sz))
        # the anchor row exactly on the old row
        sz = torch.where((k == self.k_anchor) & (uq == u0), self.zs[kc].double(), sz)
        yx = self.yxs[w]
        pts = torch.zeros(J, R, 3, device=self.dev)
        sel = ok.reshape(-1)
        sp = torch.cat([sz.reshape(-1)[sel].float()[:, None], yx[jcol.reshape(-1)[sel]]], -1)
        pts.view(-1, 3)[sel] = self.inv(sp)
        ok &= self.valid(pts)
        pts[~ok] = -1.0
        return pts.transpose(0, 1).contiguous(), sz.t().contiguous(), ok.t().contiguous(), kc.t().contiguous()

    # ---- diagnostics: distance between the new and old column polylines --------------------------------
    @torch.inference_mode()
    def column_distances(self, rf, G, ok, kc, sz):
        """new->old: distance of each new vertex to the old segment P_k P_k+1 of its column (same base
        interval k); old->new: distance of each valid old vertex to the new segment bracketing its sz.
        Split by whether the old interval is untorn (old chord < 2 * step)."""
        P, V = rf['P'], rf['V']
        K, J = P.shape[:2]
        chord = (P[1:] - P[:-1]).norm(dim=-1)
        jj = torch.arange(J, device=self.dev)[None].expand(G.shape[0], -1)

        def seg_dist(x, p, q):
            d = q - p
            t = ((x - p) * d).sum(-1) / (d * d).sum(-1).clamp_min(1e-12)
            return (x - (p + t.clamp(0, 1)[..., None] * d)).norm(dim=-1)

        okv = ok & V[kc, jj] & V[kc + 1, jj]
        dn = seg_dist(G[okv], P[kc[okv], jj[okv]], P[kc[okv] + 1, jj[okv]])
        torn_n = chord[kc[okv], jj[okv]] >= 2 * self.step
        # old -> new: new rows bracketing each old base row (sz monotone in r per column)
        szt = sz.t().contiguous()
        q = self.zs.double()[None].expand(J, -1).contiguous()
        r = torch.searchsorted(szt, q, right=True) - 1                         # (J, K)
        R = szt.shape[1]
        rin = (r >= 0) & (r < R - 1)
        rc = r.clamp(0, R - 2).t()                                              # (K, J)
        jk = torch.arange(J, device=self.dev)[None].expand(K, -1)
        okn = ok[rc, jk] & ok[rc + 1, jk] & rin.t() & V
        do = seg_dist(P[okn], G[rc[okn], jk[okn]], G[rc[okn] + 1, jk[okn]])
        nb = torch.full((K, J), True, device=self.dev)                          # untorn: both old
        nb[:-1] &= chord < 2 * self.step                                        # intervals at the
        nb[1:] &= chord < 2 * self.step                                         # vertex are untorn
        torn_o = ~nb[okn]
        out = {}
        for name, d, torn in (('new_to_old', dn, torn_n), ('old_to_new', do, torn_o)):
            for part, m in (('untorn', ~torn), ('torn', torn)):
                x = d[m].float()
                if x.numel():
                    qv = torch.quantile(x[torch.randperm(x.numel(), device=x.device)[:5_000_000]],
                                        torch.tensor([.5, .9, .99, .999], device=x.device))
                    out[f'{name}_{part}'] = {'n': int(x.numel()), 'p50_p90_p99_p999': [round(float(v), 4) for v in qv],
                                             'max': round(float(x.max()), 3)}
        return out


def gaussian_theta(S_list, sigma, trunc=4.0):
    """Gaussian average along theta of the per-winding (K, J_w) arrays laid end to end; returns the list
    of smoothed arrays. The ends of the concatenated strip use a renormalised (truncated) kernel."""
    if sigma <= 0:
        return [s.clone() for s in S_list]
    widths = [s.shape[1] for s in S_list]
    X = torch.cat(S_list, 1)                                                     # (K, Jtot) float64
    h = int(math.ceil(trunc * sigma))
    x = torch.arange(-h, h + 1, device=X.device, dtype=torch.float64)
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    out = torch.empty_like(X)
    ones = torch.ones(1, 1, X.shape[1], device=X.device, dtype=torch.float64)
    norm = torch.nn.functional.conv1d(ones, g.view(1, 1, -1), padding=h)[0, 0]
    for r0 in range(0, X.shape[0], 256):
        blk = X[r0:r0 + 256][:, None]
        out[r0:r0 + 256] = torch.nn.functional.conv1d(blk, g.view(1, 1, -1), padding=h)[:, 0] / norm
    return list(torch.split(out, widths, 1))


def _thomas_unit_offdiag(diag, rhs):
    """Solve tridiagonal systems with -1 off-diagonals, one per column: diag, rhs (n, M) -> x (n, M)."""
    n = diag.shape[0]
    cp = np.empty_like(diag)
    dp = np.empty_like(rhs)
    cp[0] = -1.0 / diag[0]
    dp[0] = rhs[0] / diag[0]
    for i in range(1, n):
        den = diag[i] + cp[i - 1]                 # diag - (-1) * cp
        cp[i] = -1.0 / den
        dp[i] = (rhs[i] + dp[i - 1]) / den        # rhs - (-1) * dp
    x = np.empty_like(rhs)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def lsq_reparam(L, k_anchor, lam, workers=32):
    """Least-squares 2D reparameterisation of the column strip.

    L (K-1, J): arc length of each base sz interval of each column (columns of all windings end to end).
    Returns U (K, J) minimising
        sum_{k,j} (U[k+1,j] - U[k,j] - L[k,j])^2  +  lam * sum_{k,j} (U[k,j+1] - U[k,j])^2,   U[k_anchor, :] = 0,
    i.e. row steps as close as possible to the column's own arc length (first term) against neighbouring
    columns sliding along the sheet relative to each other (second term), both in fit voxels; lam = 1
    weighs a voxel of row-step error the same as a voxel of slide. lam = 0 is per-column arc length,
    lam -> inf the constant-sz rows of the regular export. Solved exactly: an orthonormal DCT-II along theta
    (Neumann ends) diagonalises the theta term, leaving one tridiagonal system along sz per frequency."""
    import scipy.fft
    Km1, J = L.shape
    K = Km1 + 1
    Lt = scipy.fft.dct(L, type=2, norm='ortho', axis=1, workers=workers)
    mu = 4.0 * np.sin(np.pi * np.arange(J) / (2.0 * J)) ** 2
    a = lam * mu[None]
    Ut = np.zeros((K, J))
    # chain above the anchor: unknowns k = ka+1 .. K-1
    n = K - 1 - k_anchor
    if n > 0:
        diag = np.broadcast_to(2.0 + a, (n, J)).copy()
        diag[-1] = 1.0 + a[0]
        rhs = np.empty((n, J))
        rhs[:-1] = Lt[k_anchor:K - 2] - Lt[k_anchor + 1:K - 1]
        rhs[-1] = Lt[K - 2]
        Ut[k_anchor + 1:] = _thomas_unit_offdiag(diag, rhs)
    # chain below the anchor: unknowns k = 0 .. ka-1
    n = k_anchor
    if n > 0:
        diag = np.broadcast_to(2.0 + a, (n, J)).copy()
        diag[0] = 1.0 + a[0]
        rhs = np.empty((n, J))
        rhs[0] = -Lt[0]
        rhs[1:] = Lt[0:n - 1] - Lt[1:n]
        Ut[:k_anchor] = _thomas_unit_offdiag(diag, rhs)
    return scipy.fft.idct(Ut, type=2, norm='ortho', axis=1, workers=workers)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('checkpoint')
    ap.add_argument('out_dir', help='directory that receives one wNNN_<tag> tifxyz per winding and arclen.json')
    ap.add_argument('--windings', type=int, nargs=2, default=None, metavar=('FIRST', 'LAST'),
                    help='inclusive winding range (default: 4 .. shell_outer_winding_idx-1)')
    ap.add_argument('--mode', choices=('lsq', 'arclen'), default='arclen',
                    help='lsq: least-squares 2D reparameterisation (--lam); arclen: per-column arc length, '
                         'optionally Gaussian-smoothed along theta (--sigma)')
    ap.add_argument('--lam', type=float, default=1.0,
                    help='lsq weight of neighbour-column slide against row-step error (both in fit voxels)')
    ap.add_argument('--sigma', type=float, default=0.0,
                    help='Gaussian sigma (columns) of the theta smoothing of the arc-length coordinate; 0 = per column')
    ap.add_argument('--max-substep', type=float, default=1.5, help='refine until sub-step chords are below this (fit vx)')
    ap.add_argument('--max-depth', type=int, default=12, help='bisection depth cap per base sz interval')
    ap.add_argument('--tag', default='x_zf22c_anneal_pin', help='folder name suffix: wNNN_<tag>')
    ap.add_argument('--umbilicus', default=DEFAULT_UMBILICUS)
    ap.add_argument('--umbilicus-scale', type=float, default=None, help='default: 1 / 2^fit_volume_level')
    ap.add_argument('--voxel-size-um', type=float, default=None,
                    help='full-resolution voxel size; default: read from --ref-meta as render_ink does')
    ap.add_argument('--ref-meta', default=DEFAULT_REF_META)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--chunk', type=int, default=1 << 20)
    ap.add_argument('--no-write', action='store_true')
    ap.add_argument('--diagnostics', action='store_true', help='column polyline distances new<->old (slower)')
    a = ap.parse_args()

    t_all = time.time()
    E = Exporter(a)
    lo, hi = a.windings if a.windings else (4, int(E.cfg['shell_outer_winding_idx']) - 1)
    w_max = len(E.yxs) - 1
    halo_lo, halo_hi = max(lo - 1, 4), min(hi + 1, w_max)
    windings = list(range(halo_lo, halo_hi + 1))
    if a.voxel_size_um is None:
        _, a.voxel_size_um = read_step_and_voxel(a.ref_meta)
    vox_fit = a.voxel_size_um * E.level_scale

    # pass 1: arc length at the base rows of every winding (plus a one-winding halo for the smoothing)
    S_list, Vrange, info = [], {}, {}
    for w in windings:
        t = time.time()
        rf = E.refine(w)
        S_list.append(rf['S'].cpu())
        if lo <= w <= hi:
            info[w] = dict(rf['stats'])
            info[w]['pass1_s'] = round(time.time() - t, 2)
        log(f'pass 1 w{w:03d}: {rf["stats"]["cols"]} cols, {rf["stats"]["evaluations"]/1e6:.1f} M evals, '
            f'{rf["stats"]["refined_intervals"]} intervals refined, capped {rf["stats"]["capped_substeps"]}, '
            f'S range [{float(rf["S"].min()):.0f}, {float(rf["S"].max()):.0f}] ({time.time() - t:.1f} s)')
        V = rf['V'].clone()
        V[1:] |= rf['V'][:-1]                       # base nodes next to a valid one bound the
        V[:-1] |= rf['V'][1:]                       # rows that can hold a valid vertex
        Vrange[w] = V.cpu()
        del rf
    t = time.time()
    if a.mode == 'arclen':
        U_list = gaussian_theta([s.to(E.dev) for s in S_list], a.sigma)
        U_list = [u.cpu() for u in U_list]
        n_fixed = 0
    else:
        # target row step: the column's arc length where the interval touches the fit z range, else nominal
        Lt = np.concatenate([np.where((Vrange[w][1:] | Vrange[w][:-1]).numpy(), np.diff(s.numpy(), axis=0), E.step)
                             for w, s in zip(windings, S_list)], 1)
        U = lsq_reparam(Lt, E.k_anchor, a.lam)
        del Lt
        # the minimiser is not constrained to increase along sz; where it does not, floor the step at a
        # thousandth of nominal and re-accumulate from the anchor (counted in arclen.json)
        D = np.diff(U, axis=0)
        floor = 1e-3 * E.step
        n_fixed = int((D < floor).sum())
        if n_fixed:
            D = np.maximum(D, floor)
            U = np.zeros_like(U)
            U[1:] = np.cumsum(D, 0)
            U -= U[E.k_anchor]
        U_list = [torch.from_numpy(u.copy()) for u in np.split(U, np.cumsum([s.shape[1] for s in S_list])[:-1], 1)]
        del U, D
    log(f'reparameterisation ({a.mode}) {time.time() - t:.0f} s; non-increasing steps floored: {n_fixed}')
    mono = [bool((u[1:] > u[:-1]).all()) for u in U_list]
    if not all(mono):
        raise SystemExit('reparameterised coordinate is not strictly increasing along sz in some column')
    # global row range from the valid base nodes of the written windings
    umin = min(float(U_list[i][Vrange[w]].min()) for i, w in enumerate(windings) if lo <= w <= hi)
    umax = max(float(U_list[i][Vrange[w]].max()) for i, w in enumerate(windings) if lo <= w <= hi)
    r_anchor = int(math.floor(-umin / E.step)) + 2
    R = r_anchor + int(math.floor(umax / E.step)) + 3
    log(f'rows: u in [{umin:.0f}, {umax:.0f}] -> {R} rows, anchor row {r_anchor} (spiral order); '
        f'old export {E.K} rows')

    layout = GridLayout.export(E.z_top_to_bottom)
    tag = f'_{a.tag}' if a.tag else ''
    os.makedirs(a.out_dir, exist_ok=True)
    for i, w in enumerate(windings):
        if not lo <= w <= hi:
            continue
        t = time.time()
        rf = E.refine(w)
        G, sz, ok, kc = E.resample(w, R, r_anchor, U_list[i].to(E.dev), rf)
        if a.diagnostics:
            info[w]['column_distance_fitvx'] = E.column_distances(rf, G, ok, kc, sz)
        grid = G.cpu().numpy()
        info[w]['valid_vertices'] = int(ok.sum())
        info[w]['old_valid_vertices'] = int(rf['V'].sum())
        okr = ok.any(1).nonzero()
        info[w]['rows_with_valid'] = [int(okr.min()), int(okr.max())] if okr.numel() else None
        del rf, G, sz, ok, kc
        if not a.no_write:
            save_tifxyz(layout.apply(grid), a.out_dir, uuid=f'w{w:03d}{tag}', step_size=E.step,
                        voxel_size_um=vox_fit, source=f'export_arclength {a.mode} lam={a.lam} sigma={a.sigma} {os.path.basename(a.checkpoint)}',
                        layout_metadata=export_metadata(E.z_top_to_bottom), coordinate_scale=E.level_scale)
        info[w]['pass2_s'] = round(time.time() - t, 2)
        log(f'pass 2 w{w:03d}: {grid.shape[0]}x{grid.shape[1]}, valid {info[w]["valid_vertices"]} '
            f'(old {info[w]["old_valid_vertices"]}) ({time.time() - t:.1f} s)')
    # row index of the anchor in the written (export-layout) grid
    anchor_written = layout.rows(r_anchor, R)
    rec = {'checkpoint': os.path.abspath(a.checkpoint), 'windings': [lo, hi], 'mode': a.mode,
           'lam': a.lam if a.mode == 'lsq' else None, 'sigma_columns': a.sigma if a.mode == 'arclen' else None,
           'floored_steps': n_fixed, 'halo_windings': [halo_lo, halo_hi],
           'max_substep_fitvx': a.max_substep, 'max_depth': a.max_depth, 'step_fitvx': E.step,
           'coordinate_scale': E.level_scale, 'z_range_fit': [E.zb, E.ze],
           'anchor_sz': E.sz_anchor, 'anchor_row_written': anchor_written, 'anchor_row_spiral_order': r_anchor,
           'rows': R, 'old_rows': E.K, 'old_anchor_row_written': layout.rows(E.k_anchor, E.K),
           'total_s': round(time.time() - t_all, 1), 'per_winding': info}
    if not a.no_write:
        with open(os.path.join(a.out_dir, 'arclen.json'), 'w') as fh:
            json.dump(rec, fh, indent=1)
    log(f'done in {time.time() - t_all:.0f} s; anchor row (written layout) {anchor_written} of {R}')
    return rec


if __name__ == '__main__':
    main()
