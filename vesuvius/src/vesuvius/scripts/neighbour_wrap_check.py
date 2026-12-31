#!/usr/bin/env python3
"""
Neighbour-wrap check for a traced surface (tifxyz).

At every node of a TARGET surface, measure how far the nearest neighbouring wrap
(other tifxyz surfaces) lies, as a 3D distance and as a signed offset along the
target normal. Distances are exact: to the neighbour as a triangle mesh (each valid
grid cell = two triangles; triangles that span a mesh tear are left out). Renders integrate a slab of CT around the surface (typically
+-8..12 voxels), so a neighbour inside that slab can put its ink on the render,
and two winding traces that coincide report the same ink twice.

At chosen spots it also checks whether a close neighbour is real or two fits
crossing: the signed offset is sampled on a +-R node grid (default 5 nodes,
~1 mm at 20-voxel nodes) and given a verdict:
  CONTACT  |median| < 6 vx: the surfaces share voxels (over a region: one sheet
           traced as two windings);
  STABLE   a steady neighbour (p10-p90 spread <= 0.5 x |median|);
  WOBBLY   the offset swings (fit noise or curvature).
With --ct it writes raw-CT crops of the same 3D spot on every surface.
With --batch DIR it tables every surface in a folder of one volume's windings (adjacent wNNN, or all overlapping
pairs for unlabelled sets) and flags likely duplicate traces (>= 50 % of a surface within 4 vx of one other).

Example:
  python neighbour_wrap_check.py \
      --target PHerc0172_w064 --neighbours PHerc0172_w063 PHerc0172_w065 \
      --out ./nwc_w064 --spots 427,115 \
      --ct https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr
  python neighbour_wrap_check.py --batch ./PHerc0172_windings --voxel-um 7.91 --out ./nwc_batch
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label, map_coordinates
from scipy.spatial import cKDTree

CONTACT_VX = 6.0


def load_tifxyz(path: Path | str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (G, valid): G is (rows, cols, 3) xyz in level-0 voxels; invalid nodes have z <= 0 or NaN."""
    p = Path(path)
    G = np.stack([np.asarray(Image.open(p / f"{c}.tif"), dtype=np.float64) for c in "xyz"], -1)
    valid = (G[..., 2] > 0) & np.isfinite(G).all(-1)
    return G, valid


def surface_normals(G: np.ndarray) -> np.ndarray:
    n = np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0))
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def _closest_on_triangles(P, A, B, C):
    """Closest point to P on triangle ABC, row-wise (Ericson, Real-Time Collision Detection 5.1.5). Returns the point and its
    barycentric weights (wa, wb, wc)."""
    ab, ac = B - A, C - A; ap, bp, cp = P - A, P - B, P - C
    dot = lambda u, v: np.einsum('...i,...i->...', u, v)
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc; den = np.where(np.abs(den) > 1e-12, den, 1e-12)
    W = np.stack([1 - (vb + vc) / den, vb / den, vc / den], -1)             # interior (the default)
    done = np.zeros(d1.shape, bool)
    def put(m, wa, wb, wc):
        nonlocal done
        m = m & ~done; W[m] = np.stack([wa, wb, wc], -1)[m]; done |= m
    one, zero = np.ones_like(d1), np.zeros_like(d1)
    put((d1 <= 0) & (d2 <= 0), one, zero, zero)                                                    # vertex A
    put((d3 >= 0) & (d4 <= d3), zero, one, zero)                                                   # vertex B
    t = d1 / np.where(d1 - d3 != 0, d1 - d3, 1); put((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - t, t, zero)   # edge AB
    put((d6 >= 0) & (d5 <= d6), zero, zero, one)                                                   # vertex C
    t = d2 / np.where(d2 - d6 != 0, d2 - d6, 1); put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - t, zero, t)   # edge AC
    e1, e2 = d4 - d3, d5 - d6; t = e1 / np.where(e1 + e2 != 0, e1 + e2, 1)
    put((va <= 0) & (e1 >= 0) & (e2 >= 0), zero, 1 - t, t)                                          # edge BC
    X = W[..., :1] * A + W[..., 1:2] * B + W[..., 2:] * C
    return X, W

class Surface:
    """A tifxyz surface as a triangle mesh, for EXACT point-to-surface distances (no densifying).

    Each grid cell with 4 valid corners is two triangles; a cell with 3 valid corners is the one triangle they span. Triangles
    with an edge longer than `tear` x the measured node step span a mesh tear and are dropped. A valid node with no triangle
    counts as a point. query(P) checks every triangle that touches one of the k nearest valid nodes.
    Returns (distance, closest point xyz, fractional grid (row, col) of that point)."""
    def __init__(self, G, V, k=8, tear=2.0):
        self.G, self.V, self.k = G, V, k
        rc = np.argwhere(V); self.rc = rc.astype(np.float64); self.X = G[V].astype(np.float64)
        I = np.full(V.shape, -1, np.int64); I[V] = np.arange(len(rc))
        a, b, c, d = I[:-1, :-1], I[:-1, 1:], I[1:, :-1], I[1:, 1:]
        va, vb, vc, vd = a >= 0, b >= 0, c >= 0, d >= 0
        T = []
        full = va & vb & vc & vd
        T += [np.stack([a[full], b[full], d[full]], -1), np.stack([a[full], d[full], c[full]], -1)]
        for m, tri in (((~va) & vb & vc & vd, (b, d, c)), (va & (~vb) & vc & vd, (a, d, c)),
                       (va & vb & (~vc) & vd, (a, b, d)), (va & vb & vc & (~vd), (a, b, c))):
            T.append(np.stack([t[m] for t in tri], -1))
        T = np.concatenate(T).reshape(-1, 3)
        if len(T):                                  # a cell spanning a mesh tear is not surface: drop triangles with an edge > tear x node step
            step = max(node_spacing(G, V)) if (V[:, 1:] & V[:, :-1]).any() and (V[1:] & V[:-1]).any() else np.inf
            E = np.stack([np.linalg.norm(self.X[T[:, i]] - self.X[T[:, (i + 1) % 3]], axis=-1) for i in range(3)], -1).max(-1)
            T = T[E <= tear * step]
        self.T = T
        node, tri = self.T.ravel(), np.repeat(np.arange(len(self.T)), 3)         # incident triangles per node, padded with -1
        o = np.argsort(node, kind='stable'); node, tri = node[o], tri[o]
        start = np.searchsorted(node, np.arange(len(rc))); slot = np.arange(len(node)) - start[node]
        self.inc = np.full((len(rc), max(int(slot.max()) + 1, 1) if len(node) else 1), -1, np.int64); self.inc[node, slot] = tri
        self.tree = cKDTree(self.X)
    def query(self, P, chunk=4000):
        P = np.asarray(P, np.float64); single = P.ndim == 1; P = P.reshape(-1, 3)
        if not len(P): return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 2))
        k = min(self.k, len(self.X)); dn, jn = self.tree.query(P, k=k)
        dn, jn = dn.reshape(len(P), -1), jn.reshape(len(P), -1)
        D, X, RC = dn[:, 0].copy(), self.X[jn[:, 0]].copy(), self.rc[jn[:, 0]].copy()      # nearest node (exact for isolated nodes)
        for s in range(0, len(P), chunk):
            e = min(s + chunk, len(P)); cand = self.inc[jn[s:e]].reshape(e - s, -1)
            ok = cand >= 0
            if not ok.any(): continue
            tri = self.T[np.where(ok, cand, 0)]                                       # (n, m, 3) node indices
            Q, W = _closest_on_triangles(P[s:e, None, :], self.X[tri[..., 0]], self.X[tri[..., 1]], self.X[tri[..., 2]])
            dist = np.where(ok, np.linalg.norm(Q - P[s:e, None, :], axis=-1), np.inf)
            i = np.argmin(dist, 1); r = np.arange(e - s); best = dist[r, i]; b = best < D[s:e]
            D[s:e][b] = best[b]; X[s:e][b] = Q[r, i][b]
            rcb = np.einsum('nj,njk->nk', W[r, i], self.rc[tri[r, i]]); RC[s:e][b] = rcb[b]
        return (D[0], X[0], RC[0]) if single else (D, X, RC)


def surface_mesh(G: np.ndarray, valid: np.ndarray) -> "Surface":
    """Exact point-to-surface distances to this tifxyz surface (see Surface)."""
    return Surface(G, valid)


def node_spacing(G: np.ndarray, valid: np.ndarray) -> Tuple[float, float]:
    dx = np.linalg.norm(np.diff(G, axis=1), axis=-1)[valid[:, 1:] & valid[:, :-1]]
    dy = np.linalg.norm(np.diff(G, axis=0), axis=-1)[valid[1:] & valid[:-1]]
    return float(np.median(dx)), float(np.median(dy))


def neighbour_offsets(G: np.ndarray, valid: np.ndarray, trees: Sequence) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per target node: distance (vx) to the nearest neighbour, signed offset along the target normal, neighbour index."""
    N = surface_normals(G)
    P = G[valid]
    dist = np.full(G.shape[:2], np.inf)
    signed = np.full(G.shape[:2], np.nan)
    which = np.full(G.shape[:2], -1)
    for i, surf in enumerate(trees):
        d, X, _ = surf.query(P)
        s = np.einsum("ij,ij->i", X - P, N[valid])
        dd = np.full(G.shape[:2], np.inf)
        dd[valid] = d
        better = dd < dist
        dist[better] = dd[better]
        ss = np.full(G.shape[:2], np.nan)
        ss[valid] = s
        signed[better] = ss[better]
        which[better] = i
    return dist, signed, which


def spot_verdict(G: np.ndarray, valid: np.ndarray, tree_pts, rc: Tuple[float, float], radius: int = 5) -> Tuple[float, float, int, str]:
    """Signed offset of one neighbour over a (2*radius+1)^2 node grid around rc -> (median, p10-p90 spread, n, verdict)."""
    surf = tree_pts
    N = surface_normals(G)
    r0, c0 = int(rc[0]), int(rc[1])
    vals: List[float] = []
    for r in range(r0 - radius, r0 + radius + 1):
        for c in range(c0 - radius, c0 + radius + 1):
            if 0 <= r < G.shape[0] and 0 <= c < G.shape[1] and valid[r, c]:
                _, X, _ = surf.query(G[r, c])
                vals.append(float(np.dot(X - G[r, c], N[r, c])))
    if not vals:
        return float("nan"), float("nan"), 0, "NO DATA"
    g = np.asarray(vals)
    med = float(np.median(g))
    spread = float(np.percentile(g, 90) - np.percentile(g, 10))
    if abs(med) < CONTACT_VX:
        verdict = "CONTACT"
    elif spread > 0.5 * abs(med):
        verdict = "WOBBLY"
    else:
        verdict = "STABLE"
    return med, spread, g.size, verdict


class _CT:
    """Streams uint8 zarr v2 chunks into memory (raw, or compressed via numcodecs)."""

    def __init__(self, url: str, level: int):
        self.base = url.rstrip("/") + f"/{level}"
        self.scale = 2 ** level
        meta = json.load(urllib.request.urlopen(urllib.request.Request(self.base + "/.zarray", headers={"User-Agent": "nwc"}), timeout=60))
        if meta["dtype"] != "|u1":
            raise ValueError("expects a uint8 zarr volume")
        self.codec = None
        if meta["compressor"] is not None:
            import numcodecs

            self.codec = numcodecs.get_codec(meta["compressor"])
        self.sep = meta.get("dimension_separator", ".") or "."
        self.chunk = meta["chunks"][0]
        self.cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def _get(self, key):
        if key not in self.cache:
            try:
                b = urllib.request.urlopen(urllib.request.Request(self.base + "/" + self.sep.join(map(str, key)), headers={"User-Agent": "nwc"}), timeout=60).read()
                if self.codec is not None:
                    b = self.codec.decode(b)
                self.cache[key] = np.frombuffer(b, np.uint8).reshape((self.chunk,) * 3)
            except Exception:  # missing chunk = masked / empty region
                self.cache[key] = np.zeros((self.chunk,) * 3, np.uint8)
        return self.cache[key]

    def sample(self, P: np.ndarray) -> np.ndarray:
        q = np.round(P[..., ::-1] / self.scale).astype(int).reshape(-1, 3)
        keys = {tuple(k) for k in q // self.chunk}
        with ThreadPoolExecutor(12) as ex:
            list(ex.map(self._get, keys))
        c = self.chunk
        out = np.array([self.cache[(z // c, y // c, x // c)][z % c, y % c, x % c] for z, y, x in q], np.uint8)
        return out.reshape(P.shape[:-1])


def _crop(G, valid, rc, half_nodes, up=8):
    r = np.linspace(rc[0] - half_nodes, rc[0] + half_nodes, 2 * half_nodes * up)
    c = np.linspace(rc[1] - half_nodes, rc[1] + half_nodes, 2 * half_nodes * up)
    R, C = np.meshgrid(r, c, indexing="ij")
    Rc, Cc = R.clip(0, G.shape[0] - 1), C.clip(0, G.shape[1] - 1)
    P = np.stack([map_coordinates(G[..., k], [Rc, Cc], order=1) for k in range(3)], -1)
    ok = (R == Rc) & (C == Cc) & (map_coordinates(valid.astype(float), [Rc, Cc], order=0) > 0.5)
    return P, ok


COINCIDENT_VX = 4.0
MIN_PATCH_MM2 = 2.5
DUP_FLAG_PCT = 50.0


def winding_label(name: str):
    """wNNN in a folder name -> NNN, else None."""
    m = re.search(r"(?:^|[^a-z])w(\d{2,4})(?:[^0-9]|$)", name.lower())
    return int(m.group(1)) if m else None


def _is_tifxyz(d: Path) -> bool:
    return all((d / f).exists() for f in ("x.tif", "y.tif", "z.tif"))


def batch(root: Path | str, out: Path | str, voxel_um: float, pad_vx: float = 30.0) -> List[dict]:
    """Per-surface neighbour / duplicate table for every tifxyz folder directly under `root` (one volume).

    Neighbours: when every folder name carries a winding label (wNNN), the windings at +-step, with step = 1 if any two
    labels are consecutive, else 2; otherwise every other surface whose bounding box overlaps (padded by `pad_vx`).
    coincident = nearest neighbour <= 4 vx; patch = 8-connected coincident nodes >= 2.5 mm2. Duplicates are per pair:
    for each neighbour alone, the surface's coincident patches with it are summed; dup_of = the neighbour with the largest
    share, dup_pct = that area / the surface's area (a lower bound), dup_flag = DUP at >= 50 %.
    Writes batch.csv, patches.csv and duplicates.csv into `out`.
    """
    root, out = Path(root), Path(out)
    dirs = sorted(d for d in root.iterdir() if d.is_dir() and _is_tifxyz(d))
    if len(dirs) < 2:
        raise SystemExit(f"--batch needs >= 2 tifxyz folders in {root}, found {len(dirs)}")
    names = [d.name for d in dirs]
    W = {n: winding_label(n) for n in names}
    labelled = all(w is not None for w in W.values())
    if labelled and len({re.split(r"(?i)w\d{2,4}", n)[0] for n in names}) > 1:
        raise SystemExit(f"--batch: {root} mixes surface sets; put one scroll / volume per directory")
    ws = sorted(set(W.values())) if labelled else []
    step = 1 if labelled and any(w + 1 in ws for w in ws) else 2
    M = {n: load_tifxyz(root / n) for n in names}
    box = {n: (M[n][0][M[n][1]].min(0), M[n][0][M[n][1]].max(0)) for n in names}
    order = sorted(names, key=lambda n: W[n]) if labelled else names
    trees: Dict[str, tuple] = {}
    rows: List[dict] = []
    patches: List[dict] = []
    for s in order:
        G, valid = M[s]
        if labelled:
            nb = [t for t in order if W[t] in (W[s] - step, W[s] + step)]
            for t in [t for t in trees if W[t] < W[s] - step]:  # never needed again
                del trees[t]
        else:
            lo, hi = box[s][0] - pad_vx, box[s][1] + pad_vx
            nb = [t for t in names if t != s and np.all(box[t][1] >= lo) and np.all(box[t][0] <= hi)]
        if not nb:
            rows.append(dict(segment=s, winding=W[s], note="no neighbour"))
            continue
        for t in nb:
            if t not in trees:
                trees[t] = surface_mesh(*M[t])
        dist, _, which = neighbour_offsets(G, valid, [trees[t] for t in nb])
        sx, sy = node_spacing(G, valid)
        cell_mm2 = sx * sy * (voxel_um * 1e-3) ** 2
        shared: Counter = Counter()  # per pair: patches (>= 2.5 mm2) of s coincident with t ALONE, so one region touching two
        for t in nb:                 # neighbours is not credited twice or to the wrong one
            d_t, _, _ = neighbour_offsets(G, valid, [trees[t]])
            lab_t, n_t = label((d_t <= COINCIDENT_VX) & valid, structure=np.ones((3, 3)))
            if n_t:
                sizes = np.bincount(lab_t.ravel())[1:] * cell_mm2
                shared[t] = float(sizes[sizes >= MIN_PATCH_MM2].sum())
        co = (dist <= COINCIDENT_VX) & valid
        lab, n = label(co, structure=np.ones((3, 3)))
        for k in range(1, n + 1):
            m = lab == k
            area = m.sum() * cell_mm2
            if area < MIN_PATCH_MM2:
                continue
            t = nb[Counter(which[m]).most_common(1)[0][0]]  # patches.csv: the nearest neighbour over most of the patch
            rr, cc = np.argwhere(m).mean(0)
            x, y, z = G[m].mean(0)
            patches.append(dict(segment=s, row=round(float(rr), 1), col=round(float(cc), 1), area_mm2=round(float(area), 2),
                                x=round(float(x), 1), y=round(float(y), 1), z=round(float(z), 1), neighbour=t))
        v = dist[valid]
        total = valid.sum() * cell_mm2
        dup_of, dup_mm2 = shared.most_common(1)[0] if shared else ("", 0.0)
        dup_pct = round(100 * dup_mm2 / total, 1) if total else 0.0
        rows.append(dict(segment=s, winding=W[s], neighbours=" ".join(str(W[t]) if labelled else t for t in nb),
                         area_cm2=round(total / 100, 2), nearest_median_vx=round(float(np.median(v)), 1),
                         pct_within15=round(100 * float(np.mean(v <= 15)), 1), coinc_cm2=round(co.sum() * cell_mm2 / 100, 3),
                         coinc_pct=round(100 * co.sum() / valid.sum(), 2), n_patches=sum(1 for p in patches if p["segment"] == s),
                         dup_of=dup_of, dup_pct=dup_pct, dup_flag="DUP" if dup_pct >= DUP_FLAG_PCT else "", note=""))
        print(f"{s}: coincident {rows[-1]['coinc_pct']} %, dup_of {dup_of or '-'} {dup_pct} % {rows[-1]['dup_flag']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["segment", "winding", "neighbours", "area_cm2", "nearest_median_vx", "pct_within15", "coinc_cm2", "coinc_pct",
            "n_patches", "dup_of", "dup_pct", "dup_flag", "note"]
    for fname, fields, data in (("batch.csv", cols, rows),
                                ("patches.csv", ["segment", "row", "col", "area_mm2", "x", "y", "z", "neighbour"], patches),
                                ("duplicates.csv", ["segment", "dup_of", "dup_pct", "area_cm2"], [r for r in rows if r.get("dup_flag")])):
        with open(out / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(data)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", help="tifxyz directory of the surface to check")
    ap.add_argument("--neighbours", nargs="+", help="tifxyz directories of neighbouring wraps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spots", nargs="*", default=[], help="row,col target grid nodes to examine")
    ap.add_argument("--grid", type=int, default=5, help="half-width of the spot grid, in nodes")
    ap.add_argument("--ct", help="CT zarr URL/path (level dirs inside) for same-spot crops")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--crop-nodes", type=int, default=12)
    ap.add_argument("--batch", metavar="DIR", help="table for every tifxyz folder in DIR (one volume; wNNN names pair adjacent windings)")
    ap.add_argument("--voxel-um", type=float, help="voxel size in um, for areas in --batch mode")
    a = ap.parse_args(argv)
    if a.batch:
        if not a.voxel_um:
            ap.error("--batch needs --voxel-um")
        batch(a.batch, a.out, a.voxel_um)
        return 0
    if not (a.target and a.neighbours):
        ap.error("--target and --neighbours are required (or use --batch DIR)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    G, valid = load_tifxyz(a.target)
    names = [Path(d.rstrip("/")).name for d in a.neighbours]
    nbs = [load_tifxyz(d) for d in a.neighbours]
    trees = [surface_mesh(*nb) for nb in nbs]
    dist, signed, which = neighbour_offsets(G, valid, trees)
    v = dist[valid]
    sx, sy = node_spacing(G, valid)
    lines = [
        f"target {a.target}  grid {G.shape[:2]}  node spacing {sx:.2f} / {sy:.2f} vx",
        f"nearest neighbour: median {np.median(v):.1f} vx; within 4 vx {np.mean(v <= 4):.3f}, 10 vx {np.mean(v <= 10):.2f}, 15 vx {np.mean(v <= 15):.2f}",
    ]
    np.savez_compressed(out / "dist_map.npz", dist_vx=dist.astype(np.float32), signed_vx=signed.astype(np.float32), nearest=which, neighbours=np.array(names))
    img = np.clip(dist / 40 * 255, 0, 255)
    img[~valid] = 0
    Image.fromarray(img.astype(np.uint8)).save(out / "dist_map.png")

    ct = _CT(a.ct, a.level) if a.ct else None
    for si, spot in enumerate(a.spots):
        r, c = (float(x) for x in spot.split(","))
        lines.append(f"\nspot {si} (row {r:.0f}, col {c:.0f})")
        for name, tp in zip(names, trees):
            med, spread, n, verdict = spot_verdict(G, valid, tp, (r, c), a.grid)
            lines.append(f"  {name}: signed median {med:+.1f} vx, p10-p90 spread {spread:.1f} vx over {n} nodes -> {verdict}")
        if ct is not None:
            p = np.array([map_coordinates(G[..., k], [[r], [c]], order=1)[0] for k in range(3)])
            tiles = [("target", *_crop(G, valid, (r, c), a.crop_nodes), 0.0)]
            for name, surf, (G2, V2) in zip(names, trees, nbs):
                d, _, rc = surf.query(p)
                tiles.append((name, *_crop(G2, V2, tuple(rc), a.crop_nodes), d))
            ims = []
            for name, P, ok, d in tiles:
                vals = ct.sample(P).astype(np.float32)
                vals[~ok] = 0
                if ok.any():
                    lo, hi = np.percentile(vals[ok], [1, 99.5])
                    vals = np.clip((vals - lo) / max(1.0, hi - lo) * 255, 0, 255)
                im = Image.fromarray(vals.astype(np.uint8)).resize((280, 280)).convert("RGB")
                dr = ImageDraw.Draw(im)
                dr.ellipse([132, 132, 148, 148], outline=(255, 60, 60), width=2)
                dr.text((4, 3), name, fill=(255, 255, 0))
                dr.text((4, 266), f"{d:.0f} vx from target", fill=(255, 255, 0))
                ims.append(im)
            sheet = Image.new("RGB", (280 * len(ims), 280), "white")
            for i, im in enumerate(ims):
                sheet.paste(im, (280 * i, 0))
            sheet.save(out / f"spot_{si}.png")
    lines.append(f"\nruntime {time.time() - t0:.1f} s")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
