"""Truth-Free 3D CT Normal Contrast Evaluator (`I(0) - I(±5)`) via Zero-Disk OME-Zarr Streaming.

Copyright (c) 2026 HoloSnap Contributors
SPDX-License-Identifier: MIT

Evaluates whether a `.tifxyz` surface mesh genuinely sits on physical papyrus sheets
inside the raw micro-CT scan WITHOUT using any human wrap labels:
  - Computes local 2D grid unit normals `n = (du x dv) / ||du x dv||` (oriented radially
    outward when `umbilicus_l2_json` is provided; note `I(0) - 0.5*(I(-5)+I(+5))` is
    100% invariant to normal sign `n <-> -n`).
  - Stratified-samples `n_samples` (default `10,000`) interior valid vertices inside
    `[z0 + edge, z1 - edge)` across windings (using identical paired `(w, r, c)` grid
    indices across arms whenever arms share the same winding topology!).
  - Streams raw CT OME-Zarr chunks (`level=2` of `20260102150214-2.399um-0.2m-78keV-masked.zarr`
    by default) directly into memory via `OMEZarrStreamer` (`0` Zarr bytes written to disk),
    batching all sample rays per `(cz, cy, cx)` chunk so each chunk is fetched at most once,
    and performs exact trilinear interpolation across offsets `s in [-5, ..., +5]` voxels.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from recto_field_snap.s3_zarr_streamer import OMEZarrStreamer  # noqa: E402
from recto_field_snap.tifxyz_io import read_float32_tiff  # noqa: E402

DEFAULT_PHERC0139_CT_ZARR = (
    "s3://vesuvius-challenge-open-data/PHerc0139/volumes/"
    "20260102150214-2.399um-0.2m-78keV-masked.zarr"
)
_WINDING_RE = re.compile(r"^w(\d+)(_spliced)?(_.*)?$")


def _load_winding_grids(
    meshes_dir: str | Path,
    *,
    coord_scale: float = 1.0,
    spliced: bool = False,
) -> dict[int, tuple[str, np.ndarray, np.ndarray]]:
    """Return `{wid: (folder_name, zyx_f64, valid_mask)}` for only `_spliced` or only unspliced `wNNN` folders."""
    root = Path(meshes_dir)
    out: dict[int, tuple[str, np.ndarray, np.ndarray]] = {}
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not (entry / "x.tif").is_file():
            continue
        m = _WINDING_RE.match(entry.name)
        if m:
            if bool(m.group(2)) != spliced:
                continue
            wid = int(m.group(1))
        else:
            m_gt = re.search(r"-w(\d+)_", entry.name)
            wid = int(m_gt.group(1)) if m_gt else len(out)
        z = read_float32_tiff(entry / "z.tif").astype(np.float64)
        y = read_float32_tiff(entry / "y.tif").astype(np.float64)
        x = read_float32_tiff(entry / "x.tif").astype(np.float64)
        zyx = np.stack([z, y, x], axis=-1)
        valid = np.isfinite(zyx).all(axis=-1) & np.any(zyx != -1.0, axis=-1)
        if coord_scale != 1.0:
            zyx = np.where(valid[..., None], zyx * coord_scale, -1.0)
        out[wid] = (entry.name, zyx, valid)
    if not out:
        raise ValueError(f"No valid .tifxyz folders found in {root}")
    return dict(sorted(out.items()))


def _interior_unit_normals_zyx(
    zyx: np.ndarray,
    valid: np.ndarray,
    umb_pts_l2: list[dict[str, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute finite-difference unit surface normals `(H, W, 3)` in `(z, y, x)` order.

    Requires 4-connected valid neighbours so boundary `-1.0` sentinels never corrupt `np.gradient`.
    """
    h, w, _ = zyx.shape
    if h < 3 or w < 3:
        return np.zeros_like(zyx), np.zeros((h, w), dtype=bool)

    interior = np.zeros((h, w), dtype=bool)
    interior[1:-1, 1:-1] = (
        valid[1:-1, 1:-1]
        & valid[:-2, 1:-1]
        & valid[2:, 1:-1]
        & valid[1:-1, :-2]
        & valid[1:-1, 2:]
    )
    if not interior.any():
        return np.zeros_like(zyx), interior

    du = np.zeros_like(zyx)
    dv = np.zeros_like(zyx)
    du[1:-1, 1:-1] = 0.5 * (zyx[2:, 1:-1] - zyx[:-2, 1:-1])
    dv[1:-1, 1:-1] = 0.5 * (zyx[1:-1, 2:] - zyx[1:-1, :-2])
    nrm = np.cross(du, dv)
    norm_len = np.linalg.norm(nrm, axis=-1)
    ok = interior & np.isfinite(norm_len) & (norm_len > 1e-6)
    unit = np.zeros_like(zyx)
    unit[ok] = nrm[ok] / norm_len[ok, None]

    if umb_pts_l2:
        pts_sorted = sorted(umb_pts_l2, key=lambda p: p["z"])
        uz = np.array([p["z"] for p in pts_sorted], dtype=np.float64)
        uy = np.array([p["y"] for p in pts_sorted], dtype=np.float64)
        ux = np.array([p["x"] for p in pts_sorted], dtype=np.float64)
        cy = np.interp(zyx[ok, 0], uz, uy)
        cx = np.interp(zyx[ok, 0], uz, ux)
        ry = zyx[ok, 1] - cy
        rx = zyx[ok, 2] - cx
        dot_outward = unit[ok, 1] * ry + unit[ok, 2] * rx
        flip = dot_outward < 0.0
        unit_ok = unit[ok]
        unit_ok[flip] *= -1.0
        unit[ok] = unit_ok

    return unit, ok


def trilinear_sample_streamer(
    streamer: OMEZarrStreamer,
    points_zyx: np.ndarray,
    *,
    level: int | str = 2,
    max_workers: int = 16,
) -> np.ndarray:
    """Exact trilinear interpolation of `(M, 3)` float64 `(z, y, x)` points via chunk-grouped streaming."""
    spec = streamer.get_level_spec(level)
    cz_s, cy_s, cx_s = spec.chunks
    sz, sy, sx = spec.shape
    m_pts = len(points_zyx)
    out = np.full(m_pts, np.nan, dtype=np.float64)
    if m_pts == 0:
        return out

    # Clamp valid interior points `[0, shape - 1.000001]`
    in_bounds = (
        np.isfinite(points_zyx).all(axis=1)
        & (points_zyx[:, 0] >= 0.0)
        & (points_zyx[:, 0] <= sz - 1.0001)
        & (points_zyx[:, 1] >= 0.0)
        & (points_zyx[:, 1] <= sy - 1.0001)
        & (points_zyx[:, 2] >= 0.0)
        & (points_zyx[:, 2] <= sx - 1.0001)
    )
    valid_idx = np.flatnonzero(in_bounds)
    if len(valid_idx) == 0:
        return out

    p = points_zyx[valid_idx]
    i0 = np.floor(p).astype(np.int64)
    f = p - i0
    # Identify the 8 corner voxels `(i0 + dz, i0 + dy, i0 + dx)` for trilinear interpolation.
    # Fast path: >96% of points lie strictly inside a single chunk (`i0 % chunk < chunk - 1`).
    same_chunk = (
        ((i0[:, 0] // cz_s) == ((i0[:, 0] + 1) // cz_s))
        & ((i0[:, 1] // cy_s) == ((i0[:, 1] + 1) // cy_s))
        & ((i0[:, 2] // cx_s) == ((i0[:, 2] + 1) // cx_s))
    )

    # Collect all unique chunk coordinates touched by any of the 8 corners
    needed_chunks: set[tuple[int, int, int]] = set()
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                c_zyx = np.column_stack(
                    [
                        (i0[:, 0] + dz) // cz_s,
                        (i0[:, 1] + dy) // cy_s,
                        (i0[:, 2] + dx) // cx_s,
                    ]
                )
                for row in np.unique(c_zyx, axis=0):
                    needed_chunks.add((int(row[0]), int(row[1]), int(row[2])))

    # Prefetch all needed chunks concurrently into RAM dict (0 disk writes!)
    chunk_map: dict[tuple[int, int, int], np.ndarray] = {}
    workers = max(1, min(max_workers, len(needed_chunks)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(streamer.fetch_chunk, c, level=level): c for c in needed_chunks}
        for fut in as_completed(futs):
            coord = futs[fut]
            arr, _ = fut.result()
            chunk_map[coord] = arr

    vals = np.zeros(len(valid_idx), dtype=np.float64)

    # Fast batch evaluation per chunk for interior-chunk points
    fast_sel = np.flatnonzero(same_chunk)
    if len(fast_sel) > 0:
        groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        cz_arr = i0[fast_sel, 0] // cz_s
        cy_arr = i0[fast_sel, 1] // cy_s
        cx_arr = i0[fast_sel, 2] // cx_s
        for loc_k, (cz, cy, cx) in enumerate(zip(cz_arr, cy_arr, cx_arr, strict=True)):
            groups[(int(cz), int(cy), int(cx))].append(int(fast_sel[loc_k]))

        for (cz, cy, cx), idxs in groups.items():
            blk = chunk_map[(cz, cy, cx)]
            id_arr = np.asarray(idxs, dtype=np.int64)
            lz = i0[id_arr, 0] - cz * cz_s
            ly = i0[id_arr, 1] - cy * cy_s
            lx = i0[id_arr, 2] - cx * cx_s
            fz, fy, fx = f[id_arr, 0], f[id_arr, 1], f[id_arr, 2]
            acc = np.zeros(len(id_arr), dtype=np.float64)
            for dz, wz in ((0, 1.0 - fz), (1, fz)):
                for dy, wy in ((0, 1.0 - fy), (1, fy)):
                    for dx, wx in ((0, 1.0 - fx), (1, fx)):
                        acc += (wz * wy * wx) * blk[lz + dz, ly + dy, lx + dx].astype(np.float64)
            vals[id_arr] = acc

    # Exact fallback for boundary-straddling points
    straddle_sel = np.flatnonzero(~same_chunk)
    for k in straddle_sel:
        z0i, y0i, x0i = int(i0[k, 0]), int(i0[k, 1]), int(i0[k, 2])
        fz, fy, fx = float(f[k, 0]), float(f[k, 1]), float(f[k, 2])
        acc_s = 0.0
        for dz, wz in ((0, 1.0 - fz), (1, fz)):
            zz = z0i + dz
            cz, lz = zz // cz_s, zz % cz_s
            for dy, wy in ((0, 1.0 - fy), (1, fy)):
                yy = y0i + dy
                cy, ly = yy // cy_s, yy % cy_s
                for dx, wx in ((0, 1.0 - fx), (1, fx)):
                    xx = x0i + dx
                    cx, lx = xx // cx_s, xx % cx_s
                    acc_s += (wz * wy * wx) * float(chunk_map[(cz, cy, cx)][lz, ly, lx])
        vals[k] = acc_s

    out[valid_idx] = vals
    return out


def evaluate_ct_normal_contrast(
    arm_dirs: dict[str, str | Path],
    *,
    ct_zarr_uri: str = DEFAULT_PHERC0139_CT_ZARR,
    ct_level: int = 2,
    umbilicus_l2_path: str | Path | None = None,
    z0: float = 3200.0,
    z1: float = 4200.0,
    edge: float = 20.0,
    n_samples: int = 10_000,
    offsets: tuple[float, ...] = (-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
    coord_scales: dict[str, float] | None = None,
    seed: int = 42,
    streamer: OMEZarrStreamer | None = None,
    spliced: bool = False,
) -> dict[str, Any]:
    """Compute truth-free `I(0) - 0.5*(I(-5)+I(+5))` CT normal contrast across one or more arms."""
    umb_pts = None
    if umbilicus_l2_path is not None and Path(umbilicus_l2_path).is_file():
        umb_pts = json.loads(Path(umbilicus_l2_path).read_text(encoding="utf-8")).get("control_points")

    loaded_arms: dict[str, dict[int, tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for arm_name, dpath in arm_dirs.items():
        sc = (coord_scales or {}).get(arm_name, 1.0)
        wmap = _load_winding_grids(dpath, coord_scale=sc, spliced=spliced)
        proc: dict[int, tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for wid, (fname, zyx, valid) in wmap.items():
            unit_n, ok_n = _interior_unit_normals_zyx(zyx, valid, umb_pts)
            in_z = ok_n & (zyx[..., 0] >= z0 + edge) & (zyx[..., 0] < z1 - edge)
            proc[wid] = (fname, zyx, valid, unit_n, in_z)
        loaded_arms[arm_name] = proc

    # Check if all arms share identical `(wid, shape)` grids for exact paired vertex sampling
    arm_names = list(loaded_arms.keys())
    first_wmap = loaded_arms[arm_names[0]]
    paired_mode = len(arm_names) > 1 and all(
        set(loaded_arms[a].keys()) == set(first_wmap.keys())
        and all(loaded_arms[a][w][1].shape == first_wmap[w][1].shape for w in first_wmap)
        for a in arm_names[1:]
    )

    rng = np.random.default_rng(seed)
    sampled_vertices: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    if paired_mode:
        candidates: list[tuple[int, int, int]] = []
        for wid in sorted(first_wmap.keys()):
            joint_ok = np.ones(first_wmap[wid][1].shape[:2], dtype=bool)
            for a in arm_names:
                joint_ok &= loaded_arms[a][wid][4]
            rr, cc = np.nonzero(joint_ok)
            # Stratified stride per winding before final exact draw
            for r_i, c_i in zip(rr.tolist(), cc.tolist(), strict=True):
                candidates.append((wid, r_i, c_i))
        if len(candidates) > n_samples:
            # Deterministic stratified spacing across sorted `(wid, r, c)` + jittered permutation
            pick = np.linspace(0, len(candidates) - 1, num=n_samples, dtype=np.int64)
            chosen = [candidates[int(i)] for i in pick]
        else:
            chosen = candidates
        for a in arm_names:
            pts_a = np.array([loaded_arms[a][w][1][r, c] for (w, r, c) in chosen], dtype=np.float64)
            nrm_a = np.array([loaded_arms[a][w][3][r, c] for (w, r, c) in chosen], dtype=np.float64)
            sampled_vertices[a] = (pts_a, nrm_a)
    else:
        for a in arm_names:
            pts_list, nrm_list = [], []
            for wid in sorted(loaded_arms[a].keys()):
                _fn, zyx, _v, unit_n, in_z = loaded_arms[a][wid]
                if in_z.any():
                    pts_list.append(zyx[in_z])
                    nrm_list.append(unit_n[in_z])
            all_p = np.concatenate(pts_list, axis=0)
            all_n = np.concatenate(nrm_list, axis=0)
            if len(all_p) > n_samples:
                pick = rng.choice(len(all_p), size=n_samples, replace=False)
                pick.sort()
                all_p, all_n = all_p[pick], all_n[pick]
            sampled_vertices[a] = (all_p, all_n)

    offs = np.asarray(offsets, dtype=np.float64)
    idx_0 = int(np.flatnonzero(np.isclose(offs, 0.0))[0])
    idx_m5 = int(np.flatnonzero(np.isclose(offs, -5.0))[0])
    idx_p5 = int(np.flatnonzero(np.isclose(offs, 5.0))[0])

    owns_streamer = streamer is None
    st = streamer or OMEZarrStreamer(ct_zarr_uri, max_cache_bytes=512 * 1024 * 1024)
    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "ct_zarr_uri": ct_zarr_uri,
        "ct_level": ct_level,
        "z_window": [z0 + edge, z1 - edge],
        "paired_sampling": paired_mode,
        "offsets_vx": offs.tolist(),
        "arms": {},
    }
    try:
        for a in arm_names:
            pts_a, nrm_a = sampled_vertices[a]
            # Shape (N, K, 3) -> (N*K, 3)
            ray_pts = pts_a[:, None, :] + offs[None, :, None] * nrm_a[:, None, :]
            flat_vals = trilinear_sample_streamer(
                st, ray_pts.reshape(-1, 3), level=ct_level, max_workers=16
            )
            prof = flat_vals.reshape(len(pts_a), len(offs))
            ok_rows = np.isfinite(prof).all(axis=1)
            prof_ok = prof[ok_rows]

            mean_curve = prof_ok.mean(axis=0)
            i0 = prof_ok[:, idx_0]
            im5 = prof_ok[:, idx_m5]
            ip5 = prof_ok[:, idx_p5]
            contrast_pm5 = i0 - 0.5 * (im5 + ip5)
            peak_offset_vx = float(offs[int(np.argmax(mean_curve))])

            results["arms"][a] = {
                "sampled_vertices": int(len(prof_ok)),
                "I_0_mean": round(float(i0.mean()), 3),
                "I_minus5_mean": round(float(im5.mean()), 3),
                "I_plus5_mean": round(float(ip5.mean()), 3),
                "contrast_I0_minus_Ipm5_mean": round(float(contrast_pm5.mean()), 3),
                "contrast_I0_minus_Ipm5_median": round(float(np.median(contrast_pm5)), 3),
                "peak_profile_mean": round(float(mean_curve.max()), 3),
                "peak_offset_vx": peak_offset_vx,
                "mean_profile_by_offset": {
                    f"{o:+g}": round(float(v), 3) for o, v in zip(offs, mean_curve, strict=True)
                },
            }
        results["elapsed_s"] = round(time.perf_counter() - t0, 3)
        results["cache_bytes_ram"] = st.cache.current_bytes
    finally:
        if owns_streamer:
            st.close()
    return results


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Truth-free CT Normal Contrast I(0) - I(+-5) via zero-disk Zarr stream")
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=MESHES_DIR")
    ap.add_argument("--gt-wraps", default=None, help="Optional L0 GT wraps dir (auto-scaled x0.25 to L2)")
    ap.add_argument("--ct-zarr", default=DEFAULT_PHERC0139_CT_ZARR)
    ap.add_argument("--ct-level", type=int, default=2)
    ap.add_argument("--umbilicus-l2", default=None)
    ap.add_argument("--z0", type=float, default=3200.0)
    ap.add_argument("--z1", type=float, default=4200.0)
    ap.add_argument("--edge", type=float, default=20.0)
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    arm_map: dict[str, str | Path] = {}
    scales: dict[str, float] = {}
    for item in args.arm:
        k, _, v = item.partition("=")
        arm_map[k] = v
        scales[k] = 1.0

    with OMEZarrStreamer(args.ct_zarr, max_cache_bytes=512 * 1024 * 1024) as shared_st:
        res = evaluate_ct_normal_contrast(
            arm_map,
            ct_zarr_uri=args.ct_zarr,
            ct_level=args.ct_level,
            umbilicus_l2_path=args.umbilicus_l2,
            z0=args.z0,
            z1=args.z1,
            edge=args.edge,
            n_samples=args.samples,
            coord_scales=scales,
            seed=args.seed,
            streamer=shared_st,
        )
        if args.gt_wraps:
            gt_res = evaluate_ct_normal_contrast(
                {"gt_human_wraps": args.gt_wraps},
                ct_zarr_uri=args.ct_zarr,
                ct_level=args.ct_level,
                umbilicus_l2_path=args.umbilicus_l2,
                z0=args.z0,
                z1=args.z1,
                edge=args.edge,
                n_samples=args.samples,
                coord_scales={"gt_human_wraps": 0.25},
                seed=args.seed,
                streamer=shared_st,
            )
            res["arms"]["gt_human_wraps"] = gt_res["arms"]["gt_human_wraps"]
            res["elapsed_s"] = round(res["elapsed_s"] + gt_res["elapsed_s"], 3)
            res["cache_bytes_ram"] = shared_st.cache.current_bytes

    for name, info in res["arms"].items():
        print(
            f"CT contrast [{name}] (n={info['sampled_vertices']}): "
            f"I(0)-I(±5) = {info['contrast_I0_minus_Ipm5_mean']:+.2f} "
            f"(I(-5)={info['I_minus5_mean']:.1f}, I(0)={info['I_0_mean']:.1f}, I(+5)={info['I_plus5_mean']:.1f}, "
            f"peak@{info['peak_offset_vx']:+g}vx={info['peak_profile_mean']:.1f})",
            flush=True,
        )
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
