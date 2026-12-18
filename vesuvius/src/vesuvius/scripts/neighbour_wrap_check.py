#!/usr/bin/env python3
"""
Neighbour-wrap check for a traced surface (tifxyz).

At every node of a TARGET surface, measure how far the nearest neighbouring wrap
(other tifxyz surfaces) lies, as a 3D distance and as a signed offset along the
target normal. Renders integrate a slab of CT around the surface (typically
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

Example:
  python neighbour_wrap_check.py \
      --target PHerc0172_w064 --neighbours PHerc0172_w063 PHerc0172_w065 \
      --out ./nwc_w064 --spots 427,115 \
      --ct https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates, zoom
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


def densified_tree(G: np.ndarray, valid: np.ndarray, k: int = 4):
    """KD-tree over the surface upsampled k times (bilinear), so nearest-point distances resolve ~node/k."""
    Gd = np.stack([zoom(np.where(valid, G[..., i], 0), k, order=1) for i in range(3)], -1)
    Vd = zoom(valid.astype(np.uint8), k, order=0) > 0
    pts = Gd[Vd]
    return cKDTree(pts), pts, np.argwhere(Vd) / k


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
    for i, (tree, pts, _) in enumerate(trees):
        d, j = tree.query(P)
        s = np.einsum("ij,ij->i", pts[j] - P, N[valid])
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
    tree, pts, _ = tree_pts
    N = surface_normals(G)
    r0, c0 = int(rc[0]), int(rc[1])
    vals: List[float] = []
    for r in range(r0 - radius, r0 + radius + 1):
        for c in range(c0 - radius, c0 + radius + 1):
            if 0 <= r < G.shape[0] and 0 <= c < G.shape[1] and valid[r, c]:
                _, j = tree.query(G[r, c])
                vals.append(float(np.dot(pts[j] - G[r, c], N[r, c])))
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


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="tifxyz directory of the surface to check")
    ap.add_argument("--neighbours", nargs="+", required=True, help="tifxyz directories of neighbouring wraps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spots", nargs="*", default=[], help="row,col target grid nodes to examine")
    ap.add_argument("--grid", type=int, default=5, help="half-width of the spot grid, in nodes")
    ap.add_argument("--ct", help="CT zarr URL/path (level dirs inside) for same-spot crops")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--crop-nodes", type=int, default=12)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    G, valid = load_tifxyz(a.target)
    names = [Path(d.rstrip("/")).name for d in a.neighbours]
    nbs = [load_tifxyz(d) for d in a.neighbours]
    trees = [densified_tree(*nb) for nb in nbs]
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
            for name, (tree, _, idx), (G2, V2) in zip(names, trees, nbs):
                d, j = tree.query(p)
                tiles.append((name, *_crop(G2, V2, tuple(idx[j]), a.crop_nodes), d))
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
