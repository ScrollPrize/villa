"""Check an alignment without the images: relief of the photogrammetry mesh, seen from the multispectral
camera at its registered pose (OUT/poses), against relief of the CT render at the fitted camera.

128 px patches, signed correlation of the two depth maps' relief.  No lighting is involved, so shading
cannot bias it.  Coarse: the mesh's relief is soft, single patches scatter by 3 to 5 px, and the result
includes the error of the multispectral-to-mesh registration; the median over a fragment or a quarter
is good to a pixel or two.

Usage: check_mesh_relief.py ID --tag TAG --msi MSI [--out OUT]     TAG: the render to use, e.g. r2
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import register_ir as R          # noqa: E402
import ct_channels as C          # noqa: E402

RADIUS, HALF, STEP = 12, 64, 32   # search radius, half patch, patch spacing (px)
MIN_NCC = 0.5


def band(a, lo=2.0, hi=12.0):
    a = a.astype(np.float32)
    return cv2.GaussianBlur(a, (0, 0), lo) - cv2.GaussianBlur(a, (0, 0), hi)


def offsets(mesh_depth, mesh_mask, ct_depth, ct_mask):
    """Per patch: centre x, y, where the CT relief sits in the mesh relief (dx, dy), and the correlation."""
    both = mesh_mask & ct_mask
    a = band(np.where(mesh_mask, mesh_depth, np.nanmedian(mesh_depth[mesh_mask])))
    b = band(cv2.medianBlur(np.where(ct_mask, ct_depth, np.nanmedian(ct_depth[ct_mask])).astype(np.float32), 5))
    H, W = both.shape
    res = []
    for cy in range(HALF + RADIUS, H - HALF - RADIUS, STEP):
        for cx in range(HALF + RADIUS, W - HALF - RADIUS, STEP):
            if both[cy - HALF:cy + HALF, cx - HALF:cx + HALF].mean() < 0.95:
                continue
            t = b[cy - HALF:cy + HALF, cx - HALF:cx + HALF]
            if t.std() < 0.01:           # under 10 um of relief: nothing to match
                continue
            m = cv2.matchTemplate(a[cy - HALF - RADIUS:cy + HALF + RADIUS, cx - HALF - RADIUS:cx + HALF + RADIUS],
                                  t, cv2.TM_CCOEFF_NORMED)
            _, mx, _, (px, py) = cv2.minMaxLoc(m)
            if 0 < px < 2 * RADIUS and 0 < py < 2 * RADIUS:      # parabola through the peak and its neighbours
                sx = 0.5 * (m[py, px - 1] - m[py, px + 1]) / (m[py, px - 1] - 2 * m[py, px] + m[py, px + 1] - 1e-9)
                sy = 0.5 * (m[py - 1, px] - m[py + 1, px]) / (m[py - 1, px] - 2 * m[py, px] + m[py + 1, px] - 1e-9)
                res.append([cx, cy, px + sx - RADIUS, py + sy - RADIUS, mx])
    return np.array(res).reshape(-1, 5)


def run(fid, tag, reg):
    r = C.load(reg / "ct" / "render" / f"{fid}_ct_view_{tag}.npz")
    pose = json.loads((reg / "poses" / f"{fid}_pose.json").read_text())
    R.K = r["K"]
    Rm, tm = np.array(pose["R"]), np.array(pose["t"])
    _, mm, xyz = R.TexturedMesh(pose["mesh"]).render(Rm, tm, r["box"])
    res = offsets((xyz @ Rm.T + tm)[..., 2], mm.astype(bool), r["depth"], r["mask"])
    g = res[res[:, 4] >= MIN_NCC]
    if len(g) == 0:
        print(f"{fid}: {len(res)} patches, none with correlation >= {MIN_NCC}")
        return
    q = lambda c: f"{np.percentile(g[:, c], 25):+.2f}..{np.percentile(g[:, c], 75):+.2f}"
    print(f"{fid}: {len(res)} patches, {len(g)} with correlation >= {MIN_NCC} (median {np.median(res[:, 4]):.2f}); "
          f"where the CT relief sits in the mesh relief (px): median ({np.median(g[:, 2]):+.2f},{np.median(g[:, 3]):+.2f}), "
          f"IQR x {q(2)}, y {q(3)}")
    xs, ys = sorted(set(res[:, 0])), sorted(set(res[:, 1]))
    for lab, col in (("dy", 3), ("dx", 2)):
        print(f"  {lab} by patch (x across, y down; .. = correlation < {MIN_NCC})")
        for y in ys:
            row = "   "
            for x in xs:
                k = np.nonzero((res[:, 0] == x) & (res[:, 1] == y))[0]
                row += "     " if len(k) == 0 else ("   .." if res[k[0], 4] < MIN_NCC else f"{res[k[0], col]:+5.1f}")
            print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--tag", required=True, help="render to read, e.g. r2")
    ap.add_argument("--msi", required=True, type=Path, help="folder of multispectral capture folders")
    ap.add_argument("--out", type=Path, help="register_ir.py's output folder (default MSI/registration)")
    a = ap.parse_args()
    R.MSI = a.msi
    for fid in a.ids:
        run(fid, a.tag, a.out or a.msi / "registration")


if __name__ == "__main__":
    main()
