"""Fit each fragment's photogrammetry mesh to the outer surface of its CT volume.

Reads OUT/ct/volumes/<id>_L<level>.npy (from dump_ct_level.py) and OUT/case_poses/<id>_case_pose.json
(render_case_ir.py), writes OUT/ct/hull/<id>_hull.json: the rigid transform
X_ct_mm = scale * R @ X_mesh + t (scale is 1), where X_ct_mm is
the level-0 voxel index (x, y, z) times the level-0 voxel size.  R may be improper (a mirrored
volume); `mirrored` says so.

Run with a Python that has scipy, scikit-image and trimesh.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import measure, filters

REG = None   # set from --out: register_ir.py's output folder


def ct_surface(vol, level, vox0_mm, log):
    """Outer papyrus surface of a masked uint8 volume: points (N,3) xyz in CT mm, and the threshold."""
    nz = vol[vol > 0]
    thr = float(filters.threshold_otsu(nz[:: max(1, nz.size // 2_000_000)]))
    air = float(np.median(nz[nz < thr])) if np.any(nz < thr) else 0.0
    pap = float(np.median(nz[nz >= thr]))
    lvl = 0.5 * (air + pap)
    log(f"  values: air {air:.0f}, papyrus {pap:.0f}, otsu {thr:.0f}, iso level {lvl:.1f}")
    g = vol.astype(np.float32)
    g[vol == 0] = air                       # outside the mask counts as air
    g = ndi.gaussian_filter(g, 0.7)
    solid = g > lvl
    # drop what is thinner than about three voxels: the plastic film wrapped round the fragment in the
    # scan (about 0.08 mm, a little off the surface), and loose flakes with it
    full = ndi.generate_binary_structure(3, 3)
    gate = ndi.binary_dilation(ndi.binary_erosion(solid, full), full, iterations=2)
    log(f"  thin structures dropped: {100 * (solid & ~gate).sum() / solid.sum():.1f}% of solid voxels")
    g[~gate] = np.minimum(g[~gate], air)
    solid &= gate
    # seal cracks and gaps between layers (about 0.6 mm) on a grid of at least 0.13 mm, so that only
    # the surface a camera could see from outside counts as outer
    vox = vox0_mm * 2 ** level
    f = max(1, int(round(0.13 / vox)))
    pz, py, px = [(-n) % f for n in solid.shape]
    c = np.pad(solid, ((0, pz), (0, py), (0, px)))
    c = c.reshape(c.shape[0] // f, f, c.shape[1] // f, f, c.shape[2] // f, f).max(axis=(1, 3, 5))
    it = max(1, int(round(0.6 / (vox * f))))
    c = np.pad(c, it + 1)
    sealed = ndi.binary_closing(c, ndi.generate_binary_structure(3, 1), iterations=it)
    lab, _ = ndi.label(~sealed)
    outer = lab == lab[0, 0, 0]
    outer = ndi.binary_dilation(outer, ndi.generate_binary_structure(3, 3), iterations=2)
    outer = outer[it + 1:-it - 1, it + 1:-it - 1, it + 1:-it - 1]
    outer = np.repeat(np.repeat(np.repeat(outer, f, 0), f, 1), f, 2)[:solid.shape[0], :solid.shape[1], :solid.shape[2]]
    zs = np.where(solid.any(axis=(1, 2)))[0]
    ys = np.where(solid.any(axis=(0, 2)))[0]
    xs = np.where(solid.any(axis=(0, 1)))[0]
    lo = np.maximum([zs[0] - 3, ys[0] - 3, xs[0] - 3], 0)
    hi = [zs[-1] + 4, ys[-1] + 4, xs[-1] + 4]
    sub = g[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    v, f, _, _ = measure.marching_cubes(sub, lvl)
    v += lo
    idx = np.clip(np.rint(v).astype(int), 0, np.array(vol.shape) - 1)
    keep = outer[idx[:, 0], idx[:, 1], idx[:, 2]]
    v = v[keep]
    # level-L index -> level-0 index -> mm, zyx -> xyz
    s = 2 ** level
    xyz = ((v[:, ::-1] + 0.5) * s - 0.5) * vox0_mm
    log(f"  CT surface: {len(xyz)} outer points of {len(keep)}; papyrus volume "
        f"{solid.sum() * (s * vox0_mm) ** 3 / 1000:.2f} cm3; bbox {np.ptp(xyz, axis=0).round(1)} mm")
    return xyz, lvl, air, pap


def umeyama(src, dst, with_scale):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    d = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    D = np.diag([1, 1, d])
    R = U @ D @ Vt
    s = (S * [1, 1, d]).sum() / a.var(0).sum() if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def icp(src, tree, tgt, M, iters, trim, with_scale, tol=1e-5):
    """src (N,3) in a right-handed frame already pre-multiplied by any mirror; M = (s, R, t)."""
    s, R, t = M
    prev = None
    for _ in range(iters):
        p = s * src @ R.T + t
        d, j = tree.query(p, workers=-1)
        k = d <= np.quantile(d, trim)
        ds, dR, dt = umeyama(p[k], tgt[j[k]], with_scale)
        s, R, t = ds * s, dR @ R, ds * dR @ t + dt
        rms = float(np.sqrt((d[k] ** 2).mean()))
        if prev is not None and abs(prev - rms) < tol:
            break
        prev = rms
    return (s, R, t), rms


def rz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def stats(d):
    return {k: float(v) for k, v in zip(("median", "p90", "p99", "max"), [*np.quantile(d, [0.5, 0.9, 0.99]), d.max()])}


def run(fid, level):
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    meta = json.loads((REG / "ct" / "volumes" / f"{fid}_L{level}.json").read_text())
    vol = np.load(REG / "ct" / "volumes" / f"{fid}_L{level}.npy")
    vox0 = meta["level0_voxel_um"] / 1000.0
    log(f"{fid}: level {level} {vol.shape} at {meta['voxel_um']:.1f} um")
    ct, iso, air, pap = ct_surface(vol, level, vox0, log)
    del vol
    tree = cKDTree(ct)

    cp = json.loads((REG / "case_poses" / f"{fid}_case_pose.json").read_text())
    mesh = trimesh.load(cp["mesh"], process=False)
    Rc, tc, sc = np.array(cp["R"]), np.array(cp["t"]), 1.0      # the case pose only starts the search
    rng = np.random.default_rng(0)
    pts_mesh, _ = trimesh.sample.sample_surface(mesh, 200_000, seed=0)
    pts_mesh = np.asarray(pts_mesh)
    case = sc * pts_mesh @ Rc.T + tc                    # case frame: z along the case axis
    coarse = case[rng.choice(len(case), 4000, replace=False)]
    ct_c = ct[rng.choice(len(ct), min(len(ct), 150_000), replace=False)]
    tree_c = cKDTree(ct_c)
    ct_mid = 0.5 * (ct.min(0) + ct.max(0))

    # the case stands on the rotation stage, so its axis is the volume's z up to sign;
    # try both signs, every 10 degrees about it, and a mirrored volume
    cands = []
    for mirror in (False, True):
        Mx = np.diag([-1.0, 1, 1]) if mirror else np.eye(3)
        src = coarse @ Mx.T
        for flip in (False, True):
            F = np.diag([1.0, -1, -1]) if flip else np.eye(3)
            for ang in range(0, 360, 10):
                R0 = rz(ang) @ F
                p = src @ R0.T
                t0_ = ct_mid - 0.5 * (p.min(0) + p.max(0))
                M, rms = icp(src, tree_c, ct_c, (1.0, R0, t0_), 30, 0.8, False, tol=1e-4)
                cands.append((rms, mirror, flip, ang, M))
    cands.sort(key=lambda c: c[0])
    log("  coarse candidates (trimmed rms mm, mirror, flip, angle): " +
        "; ".join(f"{c[0]:.3f} {'M' if c[1] else '-'}{'F' if c[2] else '-'} {c[3]}" for c in cands[:6]))
    best_other = next(c for c in cands if c[1] != cands[0][1])
    log(f"  best of the other handedness: {best_other[0]:.3f} mm")

    finals = []
    for c in (cands[0], best_other):
        Mx = np.diag([-1.0, 1, 1]) if c[1] else np.eye(3)
        src = case @ Mx.T
        M, _ = icp(src[::4], tree, ct, c[4], 60, 0.9, False)
        M, rms = icp(src, tree, ct, M, 40, 0.9, False)
        finals.append((rms, c[1], M, Mx))
    rms, mirror, (s, R, t), Mx = finals[0]
    # Rigid: the mesh's own scale is kept.  A free scale comes out 0.5 to 1% small, because the mesh sits
    # slightly proud of the CT surface on the two big faces and a trimmed fit pays for that with the edges.
    (s_free, _, _), rms_free = icp(case @ Mx.T, tree, ct, (s, R, t), 40, 0.9, True)
    log(f"  rigid fit: trimmed rms {rms:.4f} mm (other handedness {finals[1][0]:.4f} mm), mirrored={mirror}; "
        f"with a free scale {s_free:.5f}: {rms_free:.4f} mm")
    if finals[1][0] < rms:
        raise SystemExit("handedness ambiguous: the other one fits better after refinement")

    # compose to the mesh frame: X_ct = s R Mx (sc Rc X + tc) + t
    R_tot = R @ Mx @ Rc
    s_tot = s * sc
    t_tot = s * R @ Mx @ tc + t
    p = s_tot * pts_mesh @ R_tot.T + t_tot
    d_m2c, _ = tree.query(p, workers=-1)
    d_c2m, _ = cKDTree(p).query(ct, workers=-1)
    log(f"  mesh -> CT surface mm: " + ", ".join(f"{k} {v:.3f}" for k, v in stats(d_m2c).items()))
    log(f"  CT surface -> mesh mm: " + ", ".join(f"{k} {v:.3f}" for k, v in stats(d_c2m).items()))
    axis_tilt = float(np.degrees(np.arccos(min(1.0, abs((R @ Mx)[2, 2])))))
    log(f"  case axis to volume z: {axis_tilt:.2f} deg; scale CT/photogrammetry mesh {s_tot:.5f}; {time.time() - t0:.0f}s")
    res = {
        "id": fid, "mesh": cp["mesh"], "volume": meta["url"], "level_used": level,
        "level0_voxel_um": meta["level0_voxel_um"], "iso_level": iso, "air_level": air, "papyrus_level": pap,
        "convention": "X_ct_mm = scale * R @ X_mesh + t; X_ct_mm = level-0 voxel index (x, y, z) * level0_voxel_um / 1000",
        "scale": s_tot, "R": R_tot.tolist(), "t": t_tot.tolist(), "mirrored": bool(mirror),
        "fit": {"trimmed_rms_mm": rms, "other_handedness_trimmed_rms_mm": finals[1][0],
                "mesh_to_ct_mm": stats(d_m2c), "ct_to_mesh_mm": stats(d_c2m),
                "case_axis_to_volume_z_deg": axis_tilt, "free_scale_ct_over_case_frame": s_free, "free_scale_trimmed_rms_mm": rms_free},
    }
    out = REG / "ct" / "hull"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{fid}_hull.json").write_text(json.dumps(res, indent=1))
    (out / f"{fid}_hull.log").write_text("\n".join(lines) + "\n")
    np.savez_compressed(out / f"{fid}_hull_points.npz", ct_surface_mm=ct.astype(np.float32),
                        mesh_to_ct_mm=d_m2c.astype(np.float32), mesh_points=pts_mesh.astype(np.float32))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--out", required=True, type=Path, help="register_ir.py's output folder (MSI/registration)")
    a = ap.parse_args()
    global REG
    REG = a.out
    for fid in a.ids:
        run(fid, a.level)


if __name__ == "__main__":
    main()
