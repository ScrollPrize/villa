"""The fitted spiral surface behind a render_ink full-scroll concat: concat grid coordinates -> fitted xyz.

A concat column is a theta sample of one winding, a concat row a constant fitted-height row sz (export layout:
rows and columns both reversed with respect to spiral order; render_ink concatenates the export-layout windings
outermost first, so reversing the whole concat gives spiral order w_lo..w_hi). Every vertex is
slice_to_spiral_transform.inv(sz, y, x) of the fitted checkpoint (times the fit level scale, xyz order).

Uses export_arclength.Exporter (exp/analysis/blades), which rebuilds save_mesh's exact grid from a checkpoint.
For a fractional concat point (row r + a, column c + b) the spiral point is the linear interpolation of the
spiral coordinates of the cell corners: sz linear in the row, (y, x) linear between the two spiral-plane
column samples (adjacent samples are 5 fit voxels apart on the spiral, so the chord/arc difference in the spiral
plane is < 0.05 fit voxels). Across a winding seam (last column of w, first of w+1) the two samples are
spiral neighbours too, so the same rule applies.
"""
import os
import sys
import types

import numpy as np
import torch

BLADES = os.path.dirname(os.path.abspath(__file__))
if BLADES not in sys.path:
    sys.path.append(BLADES)


class ConcatSurface:
    def __init__(self, checkpoint, windings, concat_shape, device='cuda', chunk=1 << 20,
                 umbilicus='/home/paul/paris4-spiral/umbilicus.json'):
        saved = list(sys.path)
        import export_arclength as ea
        sys.path[:] = saved
        a = types.SimpleNamespace(checkpoint=checkpoint, device=device, umbilicus=umbilicus,
                                  umbilicus_scale=None, windings=list(windings), chunk=chunk)
        self.E = ea.Exporter(a)
        self.dev = self.E.dev
        self.scale = float(self.E.level_scale)
        H, W = concat_shape
        self.H, self.W = H, W
        ws = list(range(windings[0], windings[1] + 1))
        widths = [int(self.E.yxs[w].shape[0]) for w in ws]
        if sum(widths) != W:
            raise SystemExit(f'concat width {W} != sum of winding widths {sum(widths)}')
        if H != self.E.K:
            raise SystemExit(f'concat height {H} != export rows {self.E.K}')
        # spiral-order column table: yx of every column, winding id
        self.yx = torch.cat([self.E.yxs[w] for w in ws]).to(self.dev, torch.float64)       # (W, 2)
        self.wid = torch.cat([torch.full((n,), w, dtype=torch.int32) for w, n in zip(ws, widths)])
        self.col_start = np.concatenate([[0], np.cumsum(widths)])                          # spiral order
        self.windings = ws
        self.z0 = float(self.E.z0)
        self.step = float(self.E.step)

    def spiral_coords(self, r, c):
        """r, c: concat-layout fractional row/col (float64 tensors on device) -> (N, 3) spiral (sz, y, x)."""
        k = (self.H - 1) - r                       # spiral-order row
        j = (self.W - 1) - c                       # spiral-order column
        sz = self.z0 + self.step * k
        j0 = torch.floor(j).long().clamp(0, self.W - 2)
        f = (j - j0.double()).clamp(0, 1)[:, None]
        yx = (1 - f) * self.yx[j0] + f * self.yx[j0 + 1]
        return torch.cat([sz[:, None], yx], -1)

    @torch.inference_mode()
    def xyz(self, r, c):
        """Fitted surface point (full-resolution xyz, float64) at fractional concat coordinates."""
        sp = self.spiral_coords(r.to(self.dev, torch.float64), c.to(self.dev, torch.float64))
        p = self.E.inv(sp.float())                 # fit zyx
        return p.double().flip(-1) * self.scale

    def fit_z_valid(self, p_xyz):
        z = p_xyz[:, 2] / self.scale
        return (z >= self.E.zb) & (z < self.E.ze)
