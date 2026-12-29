"""Ray-cast a fragment's CT volume from the multispectral camera.

For each pixel of the multispectral frame (supersampled by --ss) over the fragment, finds where
its ray first enters papyrus and reads the CT values just beneath.  The camera is the one in a
pose file (IR camera in the photogrammetry mesh frame) carried into the CT frame by a hull fit,
or a camera already in the CT frame (--camera, a ct_pose json from match_ct_ir.py).

Reads OUT/poses/<id>_pose.json and OUT/ct/hull/; writes OUT/ct/render/<id>_ct_view[_<tag>].npz:
  box      x0, y0, x1, y1 in multispectral pixels (the render covers pixel centres x0..x1-1)
  ss       samples per multispectral pixel along each axis
  depth    camera z (mm) of the first surface, NaN where the ray meets none
  below    uint8 (H, W, n): CT values at depth + (j + 1) * step_mm along the ray
The plastic film wrapped round the fragment in the scan is passed over: a run of papyrus-valued
samples thinner than 0.2 mm along the ray and of even value does not count as the surface.
  Rc, tc   camera in the CT frame: x_cam = Rc @ X_ct_mm + tc
Run with a Python that has vc_reader.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from vc_reader.reader import ZarrReader

REG = None   # set from --out: register_ir.py's output folder


def camera_in_ct(hull, pose):
    """x_cam = Rc X_ct + tc from X_ct = s R X_mesh + t and x_cam = Rp X_mesh + tp (up to scale)."""
    if hull["mirrored"]:
        raise SystemExit("mirrored volume: not handled")
    Rh, th, s = np.array(hull["R"]), np.array(hull["t"]), hull["scale"]
    Rp, tp = np.array(pose["R"]), np.array(pose["t"])
    Rc = Rp @ Rh.T
    return Rc, s * tp - Rc @ th


def render(fid, level, ss, tag, camera, reach_mm, below_mm, cache):
    hull_dir, out = REG / "ct" / "hull", REG / "ct" / "render"
    t_start = time.time()
    hull = json.loads((hull_dir / f"{fid}_hull.json").read_text())
    pose = json.loads((REG / "poses" / f"{fid}_pose.json").read_text())
    K = np.array(pose["K"])
    if camera:
        cam = json.loads(Path(camera).read_text())
        Rc, tc, K = np.array(cam["R"]), np.array(cam["t"]), np.array(cam["K"])
    else:
        Rc, tc = camera_in_ct(hull, pose)
    vox0 = hull["level0_voxel_um"] / 1000.0
    vol = ZarrReader.open(hull["volume"], level=level, cache_dir=cache, memory_cache=12 << 30)
    step = vox0 * 2 ** level                     # march in steps of one voxel of this level
    iso = hull["iso_level"]

    # where the fragment is in the frame, and a first guess of depth, from the hull fit's CT surface points
    pts = np.load(hull_dir / f"{fid}_hull_points.npz")["ct_surface_mm"].astype(np.float64)
    pc = pts @ Rc.T + tc
    uv = pc[:, :2] / pc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    pad = 24
    x0, y0 = np.floor(uv.min(0)).astype(int) - pad
    x1, y1 = np.ceil(uv.max(0)).astype(int) + pad
    W, H = (x1 - x0) * ss, (y1 - y0) * ss
    # z-buffer on the multispectral pixel grid, widened, then the nearest depth in a neighbourhood
    zb = np.full((y1 - y0, x1 - x0), np.inf)
    ix = np.clip(np.rint(uv[:, 0]).astype(int) - x0, 0, zb.shape[1] - 1)
    iy = np.clip(np.rint(uv[:, 1]).astype(int) - y0, 0, zb.shape[0] - 1)
    np.minimum.at(zb, (iy, ix), pc[:, 2])
    zb = ndi.minimum_filter(zb, size=9)
    zstart = np.repeat(np.repeat(zb, ss, 0), ss, 1) - 0.35
    live0 = np.isfinite(zstart)
    print(f"{fid}: level {level} ({step * 1000:.0f} um), box {x0},{y0}..{x1},{y1}, render {W}x{H}, "
          f"{live0.sum() / 1e6:.2f} M rays", flush=True)

    # pixel-centre rays: supersample k of pixel p sits at p - 0.5 + (k + 0.5) / ss
    us = x0 - 0.5 + (np.arange(W) + 0.5) / ss
    vs = y0 - 0.5 + (np.arange(H) + 0.5) / ss
    dirs_x = (us - K[0, 2]) / K[0, 0]
    dirs_y = (vs - K[1, 2]) / K[1, 1]
    A = Rc.T / (vox0 * 2 ** level)               # camera mm -> level voxel (x, y, z), before the half-voxel shift
    shift = 0.5 / 2 ** level - 0.5 - (Rc.T @ tc) / (vox0 * 2 ** level)

    def sample(dx, dy, z):
        cam = np.stack([dx * z, dy * z, z], -1)
        xyz = cam @ A.T + shift
        return vol.sample(np.ascontiguousarray(xyz[:, ::-1]), dtype=np.float64)

    below_step = max(step, 0.03)
    n_below = int(round(below_mm / below_step))
    contrast = hull["papyrus_level"] - hull["air_level"]
    film_mm, film_sd = 0.20, 0.25 * contrast      # runs thinner than this and more even than this are film
    depth = np.full((H, W), np.nan, np.float32)
    below = np.zeros((H, W, n_below), np.uint8)
    nmax = int(reach_mm / step)
    tile = 384
    for ty in range(0, H, tile):
        for tx in range(0, W, tile):
            sl = (slice(ty, min(ty + tile, H)), slice(tx, min(tx + tile, W)))
            m = live0[sl]
            if not m.any():
                continue
            yy, xx = np.nonzero(m)
            dx, dy = dirs_x[tx + xx], dirs_y[ty + yy]
            z0 = zstart[sl][m]
            n = len(z0)
            alive = np.arange(n)
            prev = np.zeros(n)                   # last sample
            in_run = np.zeros(n, bool)
            run_z = np.zeros(n)                  # depth at which the current run was entered
            run_n = np.zeros(n, int)
            run_s = np.zeros(n)                  # sum and sum of squares of the run's samples but the first
            run_q = np.zeros(n)
            hit = np.full(n, np.nan)
            for k in range(nmax):
                if len(alive) == 0:
                    break
                val = sample(dx[alive], dy[alive], z0[alive] + k * step)
                above = val > iso
                p = prev[alive]
                r = in_run[alive]
                # entering a run
                e = alive[above & ~r]
                pe = prev[e]
                ve = val[above & ~r]
                run_z[e] = z0[e] + (k - 1 + np.clip((iso - pe) / np.maximum(ve - pe, 1e-6), 0, 1)) * step
                run_n[e], run_s[e], run_q[e] = 1, 0.0, 0.0
                in_run[e] = True
                # continuing: thick enough is papyrus
                c = alive[above & r]
                vc = val[above & r]
                run_n[c] += 1
                run_s[c] += vc
                run_q[c] += vc * vc
                done = np.zeros(len(alive), bool)
                thick = (run_n[alive] * step > film_mm) & above & r
                done |= thick
                # leaving: a thin, even run is the film (or a speck) and is passed over; a thin uneven one is a flake
                l = above == False                                  # noqa: E712
                l &= r
                li = alive[l]
                m_in = run_n[li] - 2                                # samples that are neither first nor last
                s_in = run_s[li] - p[l]
                q_in = run_q[li] - p[l] ** 2
                sd = np.sqrt(np.maximum(q_in / np.maximum(m_in, 1) - (s_in / np.maximum(m_in, 1)) ** 2, 0))
                flake = (m_in >= 3) & (sd > film_sd)
                in_run[li] = False
                done[np.nonzero(l)[0][flake]] = True
                hit[alive[done]] = run_z[alive[done]]
                prev[alive] = val
                alive = alive[~done]
            ok = np.isfinite(hit)
            d = depth[sl]
            d[yy[ok], xx[ok]] = hit[ok]
            b = below[sl]
            for j in range(n_below):
                v = sample(dx[ok], dy[ok], hit[ok] + (j + 1) * below_step)
                b[yy[ok], xx[ok], j] = np.clip(np.rint(v), 0, 255)
        print(f"  rows {min(ty + tile, H)}/{H}  {time.time() - t_start:.0f}s", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    name = f"{fid}_ct_view" + (f"_{tag}" if tag else "")
    np.savez_compressed(out / f"{name}.npz", box=np.array([x0, y0, x1, y1]), ss=ss, depth=depth, below=below,
                        Rc=Rc, tc=tc, K=K, step_mm=below_step, march_step_mm=step, iso=iso, level=level)
    print(f"  wrote {name}.npz: {np.isfinite(depth).mean() * 100:.0f}% of the box hit, {time.time() - t_start:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--camera", help="ct_pose json; with one id only")
    ap.add_argument("--reach-mm", type=float, default=10.0, help="how far past the first guess a ray is followed")
    ap.add_argument("--below-mm", type=float, default=0.5)
    ap.add_argument("--out", required=True, type=Path, help="register_ir.py's output folder (MSI/registration)")
    ap.add_argument("--cache", type=Path, help="disk cache of CT chunks (default OUT/ct/volumes/cache)")
    a = ap.parse_args()
    global REG
    REG = a.out
    for fid in a.ids:
        render(fid, a.level, a.ss, a.tag, a.camera, a.reach_mm, a.below_mm, a.cache or REG / "ct" / "volumes" / "cache")


if __name__ == "__main__":
    main()
