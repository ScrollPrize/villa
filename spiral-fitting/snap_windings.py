"""Snap exported spiral windings onto the papyrus sheet they are meant to follow, and check the result.

A spiral fit places each winding at the right radius on average, but locally it can sit between two
papyrus sheets. Rendered there, the surface shows air or the wrong side of a sheet, and an ink model's
forward/reverse asymmetry can look like ink (see docs/snap_windings.md). This step moves every grid
node of an exported winding along its normal onto the nearest predicted papyrus surface, and reports,
per winding, whether the snapped surface is on a sheet.

Algorithm, per winding (tifxyz grid, typically 20 voxels per cell):
1. sample a surface prediction volume (values 0..255, sheet = high) along each node's unit normal at
   integer offsets -reach..reach;
2. average those profiles over a Gaussian neighborhood of grid nodes (``sigma`` cells), so a node
   halfway between two sheets follows its neighbors instead of choosing a side on its own;
3. take the predicted-sheet run (averaged profile >= 0.5) whose center is nearest the current
   position; nodes with no sheet in reach take a smoothed offset from their neighbors;
4. median-filter the offset field, clip it to +-reach and move each node by offset * normal.

Checks reported per winding (``snap_report.json``):
- ``on_sheet_curve``: fraction of densely sampled surface points (about 5 voxels apart) with a
  predicted sheet within 2 voxels, for the surface pushed 0..12 voxels along its normal. A surface on a
  sheet peaks at 0 and falls to a minimum about half a sheet spacing away; a surface between sheets
  does the opposite.
- ``worst_quarter``: 25th percentile of that fraction in ~100-voxel bins along the winding.
- ``seams``: connected regions that moved inward or outward by more than 1.5 voxels. Two large regions
  of opposite sign mean the winding now follows two different sheets; read them as separate surfaces.
- ``accepted``: thresholds below, all required.

These checks use the same prediction the snap targets. Check the result against the CT as well,
e.g. the rendered intensity profile across the surface (docs/snap_windings.md).

usage:
  python snap_windings.py --windings RUN/meshes/fitted --surface-pred URL_OR_PATH/0 --out OUT \
      [--select w020_spliced,w040_spliced] [--reach 8] [--sigma 2]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label, map_coordinates, median_filter

import remote_zarr

ACCEPT = dict(on_sheet_min=0.70, gap_min=0.35, worst_quarter_min=0.60)
SHIFTS = tuple(range(13))
HALF_SPACING_SHIFT = 6


class ChunkSampler:
    """Trilinear samples of a Zarr v2 uint8 array (URL or local path) at zyx points; chunks cached in memory."""

    def __init__(self, array_location, workers=16):
        import numcodecs
        import requests
        self.loc = str(array_location).rstrip("/")
        self.session = requests.Session()
        self.meta = remote_zarr.get_json(self.session, f"{self.loc}/.zarray")
        if self.meta["dtype"] not in ("|u1", "uint8"):
            raise ValueError(f"surface prediction must be uint8, got {self.meta['dtype']}")
        self.shape = np.array(self.meta["shape"])
        self.chunks = np.array(self.meta["chunks"])
        self.codec = numcodecs.get_codec(self.meta["compressor"]) if self.meta.get("compressor") else None
        self.fill = self.meta.get("fill_value") or 0
        self.cache = {}
        self.workers = workers

    def _load(self, idx):
        raw = remote_zarr.fetch(self.session, remote_zarr.chunk_url(self.loc, idx, self.meta))
        if raw is None:
            return idx, None
        buf = self.codec.decode(raw) if self.codec else raw
        return idx, np.frombuffer(buf, np.uint8).reshape(self.chunks)

    def prefetch(self, points):
        idx = {tuple(c) for c in np.unique(np.floor(points).astype(np.int64) // self.chunks, axis=0)}
        idx |= {tuple(c) for c in np.unique(np.ceil(points).astype(np.int64) // self.chunks, axis=0)}
        todo = [i for i in idx if i not in self.cache
                and all(0 <= i[k] < -(-self.shape[k] // self.chunks[k]) for k in range(3))]
        with ThreadPoolExecutor(self.workers) as ex:
            for i, block in ex.map(self._load, todo):
                self.cache[i] = block

    def __call__(self, points):
        """points (k, 3) zyx float -> (k,) float32 in [0, 1]."""
        points = np.asarray(points, np.float64)
        self.prefetch(points)
        out = np.zeros(len(points), np.float32)
        base = np.floor(points).astype(np.int64)
        frac = points - base
        for corner in range(8):
            off = np.array([(corner >> 2) & 1, (corner >> 1) & 1, corner & 1])
            p = base + off
            w = np.prod(np.where(off, frac, 1 - frac), axis=1)
            vals = np.full(len(points), float(self.fill), np.float32)
            inside = np.all((p >= 0) & (p < self.shape), axis=1)
            ci = p // self.chunks
            li = p - ci * self.chunks
            for key in {tuple(c) for c in ci[inside]}:
                m = inside & np.all(ci == key, axis=1)
                block = self.cache.get(key)
                if block is not None:
                    vals[m] = block[li[m, 0], li[m, 1], li[m, 2]]
            out += w * vals
        return out / 255.0


def load_grid(path):
    zyx = np.stack([np.asarray(Image.open(os.path.join(path, f"{a}.tif")), np.float64) for a in "zyx"], -1)
    valid = np.all(zyx != -1, axis=-1) & (zyx[..., 0] > 0)
    return zyx, valid


def grid_normals(zyx, valid, smooth=1.0):
    """Unit normals d/dcol x d/drow, Gaussian-smoothed over `smooth` grid cells (node-scale bumps
    should not tilt the direction the snap searches along)."""
    g = np.where(valid[..., None], zyx, np.nan)
    du = np.gradient(g, axis=1)
    dv = np.gradient(g, axis=0)
    n = np.cross(du, dv)
    ok = valid & np.all(np.isfinite(n), axis=-1)
    if smooth:
        w = gaussian_filter(ok.astype(np.float64), smooth, mode="nearest") + 1e-12
        n = np.stack([gaussian_filter(np.where(ok, n[..., k], 0.0), smooth, mode="nearest") for k in range(3)], -1) / w[..., None]
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return n, ok & np.all(np.isfinite(n), axis=-1)


def snap_grid(zyx, valid, sampler, reach=8, sigma=2.0, median=5, threshold=0.5):
    """Return (snapped zyx, offset field d in voxels along the normal, found mask)."""
    n, ok = grid_normals(zyx, valid)
    offs = np.arange(-reach, reach + 1)
    P = zyx[ok]
    N = n[ok]
    Q = P[:, None, :] + offs[None, :, None] * N[:, None, :]
    prof = sampler(Q.reshape(-1, 3)).reshape(len(P), len(offs))
    full = np.zeros(ok.shape + (len(offs),), np.float32)
    full[ok] = prof
    weight = gaussian_filter(ok.astype(np.float32), sigma) + 1e-6
    avg = np.stack([gaussian_filter(full[..., k], sigma) for k in range(len(offs))], -1) / weight[..., None]
    def centers_of(p):
        hit = p >= threshold
        if not hit.any():
            return None
        edges = np.flatnonzero(np.diff(np.r_[0, hit.astype(np.int8), 0]))
        return (offs[edges[0::2]] + offs[edges[1::2] - 1]) / 2.0

    # pass 1: the neighborhood-averaged profile picks the side (which sheet) for each node
    d = np.full(ok.shape, np.nan, np.float32)
    for r, c in zip(*np.nonzero(ok)):
        cs = centers_of(avg[r, c])
        if cs is not None:
            d[r, c] = cs[np.argmin(np.abs(cs))]
    found = np.isfinite(d) & ok
    filled = np.where(found, d, 0.0)
    smooth = gaussian_filter(filled, 3) / (gaussian_filter(found.astype(np.float32), 3) + 1e-6)
    d = np.where(found, d, smooth)
    d = np.clip(median_filter(np.where(ok, d, 0.0), median), -reach, reach).astype(np.float32)
    # pass 2: each node lands on its OWN sheet crossing nearest that estimate (within agree voxels);
    # averaging relative offsets alone would hand a node its neighbors' offset, not their sheet
    agree = 4.0
    own = np.zeros(ok.shape, bool)
    for r, c in zip(*np.nonzero(ok)):
        cs = centers_of(full[r, c])
        if cs is None:
            continue
        best = cs[np.argmin(np.abs(cs - d[r, c]))]
        if abs(best - d[r, c]) <= agree:
            d[r, c] = best
            own[r, c] = True
    found = own
    d[~ok] = 0
    out = zyx + n * d[..., None]
    out[~ok] = -1
    return out, d, found


def on_sheet(zyx, valid, sampler, upsample=4, threshold=0.5, bin_cells=5):
    """On-sheet fraction vs normal shift, and per-bin along-winding fractions at shift 0."""
    from scipy.ndimage import zoom
    g = np.where(valid[..., None], zyx, np.nan)
    gu = np.stack([zoom(g[..., k], upsample, order=1) for k in range(3)], -1)
    vu = np.all(np.isfinite(gu), axis=-1)
    n, ok = grid_normals(np.where(vu[..., None], gu, -1), vu)
    P, N = gu[ok], n[ok]
    offs = np.arange(-2, SHIFTS[-1] + 3)
    vals = sampler((P[:, None, :] + offs[None, :, None] * N[:, None, :]).reshape(-1, 3)).reshape(len(P), -1)
    hit = vals >= threshold
    curve = [float(hit[:, s:s + 5].any(1).mean()) for s in SHIFTS]
    per = np.full(ok.shape, np.nan)
    per[ok] = hit[:, 0:5].any(1)
    col = np.nanmean(per, axis=0)
    step = bin_cells * upsample
    bins = [float(np.nanmean(col[k:k + step])) for k in range(0, len(col), step) if np.isfinite(col[k:k + step]).any()]
    return curve, bins


def seams(d, valid, cell_area_vx2, voxel_um, min_cm2=0.5, tol=1.5):
    cm2 = cell_area_vx2 * (voxel_um * 1e-4) ** 2
    out = []
    for side, m in (("inward", (d < -tol) & valid), ("outward", (d > tol) & valid), ("unmoved", (np.abs(d) <= tol) & valid)):
        lab, _ = label(m)
        for size in np.bincount(lab.ravel())[1:]:
            if size * cm2 >= min_cm2:
                out.append(dict(side=side, cm2=round(float(size * cm2), 2)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windings", required=True, help="directory of exported winding tifxyz dirs (e.g. RUN/meshes/fitted)")
    ap.add_argument("--surface-pred", required=True, help="uint8 surface prediction Zarr v2 array (level 0), URL or path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", default="", help="comma-separated winding dir names (default: all *_spliced)")
    ap.add_argument("--reach", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--voxel-um", type=float, default=None, help="voxel size for areas (default: from meta.json)")
    a = ap.parse_args()
    names = [s for s in a.select.split(",") if s] or sorted(d for d in os.listdir(a.windings) if d.endswith("_spliced"))
    sampler = ChunkSampler(a.surface_pred)
    os.makedirs(a.out, exist_ok=True)
    report = dict(surface_pred=a.surface_pred, reach=a.reach, sigma=a.sigma, accept=ACCEPT, windings={})
    for name in names:
        src = os.path.join(a.windings, name)
        meta = json.load(open(os.path.join(src, "meta.json")))
        step = 1.0 / meta["scale"][0]
        voxel_um = a.voxel_um or meta.get("voxel_size_um") or 1.0
        zyx, valid = load_grid(src)
        before, _ = on_sheet(zyx, valid, sampler)
        snapped, d, found = snap_grid(zyx, valid, sampler, a.reach, a.sigma)
        svalid = np.all(snapped != -1, axis=-1)
        after, bins = on_sheet(snapped, svalid, sampler)
        wq = float(np.percentile(bins, 25)) if bins else 0.0
        rec = dict(found=round(float(found[valid].mean()), 3),
                   offset_pct=np.percentile(d[valid], [5, 25, 50, 75, 95]).round(1).tolist(),
                   on_sheet_curve_before=[round(x, 3) for x in before],
                   on_sheet_curve=[round(x, 3) for x in after],
                   worst_quarter=round(wq, 3),
                   seams=seams(d, valid, step * step, voxel_um))
        gap = after[0] - after[HALF_SPACING_SHIFT]
        rec["accepted"] = bool(after[0] >= ACCEPT["on_sheet_min"] and gap >= ACCEPT["gap_min"]
                               and wq >= ACCEPT["worst_quarter_min"])
        dst = os.path.join(a.out, name)
        os.makedirs(dst, exist_ok=True)
        for k, ax in enumerate("zyx"):
            Image.fromarray(snapped[..., k].astype(np.float32)).save(os.path.join(dst, f"{ax}.tif"))
        meta["source"] = f"snap_windings.py {meta.get('source', '')}".strip()
        meta["snap"] = dict(reach=a.reach, sigma=a.sigma, accepted=rec["accepted"])
        json.dump(meta, open(os.path.join(dst, "meta.json"), "w"), indent=4)
        report["windings"][name] = rec
        print(name, "on-sheet %.2f -> %.2f, gap %.2f, worst quarter %.2f, accepted %s"
              % (before[0], after[0], gap, wq, rec["accepted"]), flush=True)
    json.dump(report, open(os.path.join(a.out, "snap_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
