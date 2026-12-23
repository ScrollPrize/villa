"""Build compact Pure-H fiber sidecar caches for Atlas v14 training cubes.

Supports:
  1. `--mode praveen`: Multi-process CPU extraction from all 20 Praveen
     `*_afv_v2_clean.afv` SQLite databases with strict scroll-axis + local-V
     Pure-H gating (zero V-fiber leakage), zero-overlap deduplication, and
     cross-fiber outlier filtering.
  2. `--mode s3_sd2`: GPU `fiber_tracer_large` extraction seeded from native
     S3 `sd2` fiber predictions with signed normal-drift filtering.
  3. `--mode rescue`: GPU `fiber_tracer_large` rescue on sparse/fragmented
     Praveen cubes listed in `sparse_candidates.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from vesuvius.neural_tracing.tracers.fibers.tracing.volume_policy import Owned, runs, tangents
from vesuvius.neural_tracing.tracers.shared.geometry import resample_polyline
from vesuvius.neural_tracing.winding_models.atlas_surface.hfiber_cache import (
    HFiberCacheWriter,
    clip_polyline_to_box,
    smooth_tangents_zyx,
)


# ---------------------------------------------------------------------------
# Pure-H geometric filtering (zero V-fiber leakage, zero Atlas circularity)
# ---------------------------------------------------------------------------


def compute_scroll_axis_xyz(con: sqlite3.Connection) -> tuple[np.ndarray, float]:
    """Global scroll axial unit vector `a_scroll` in XYZ from long V-fibers (negative rejector only)."""
    rows = con.execute(
        "SELECT id FROM fibers WHERE family='V' AND length>=400 LIMIT 3000"
    ).fetchall()
    v_vecs: list[np.ndarray] = []
    for (fid,) in rows[:600]:
        blobs = con.execute(
            "SELECT points FROM blocks WHERE fiber_id=? ORDER BY first_segment", (int(fid),)
        ).fetchall()
        if not blobs:
            continue
        pts = np.vstack([np.frombuffer(b[0], dtype=np.float64).reshape(-1, 3) for b in blobs])
        d = pts[-1] - pts[0]
        dn = float(np.linalg.norm(d))
        if dn > 100.0:
            v_vecs.append(d / dn)
    if len(v_vecs) < 5:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0
    _, _, vh = np.linalg.svd(np.asarray(v_vecs, dtype=np.float64), full_matrices=False)
    a = vh[0]
    if a[2] < 0.0:
        a = -a
    tilt_deg = math.degrees(math.acos(min(1.0, abs(float(a[2])))))
    return a, tilt_deg


def _query_afv_family_xyz(
    con: sqlite3.Connection,
    family: str,
    lo_xyz: np.ndarray,
    hi_xyz: np.ndarray,
    *,
    limit: int | None = None,
) -> list[np.ndarray]:
    sql = """
        SELECT DISTINCT f.id, f.length
        FROM block_bounds bb
        JOIN blocks b ON b.id = bb.id
        JOIN fibers f ON f.id = b.fiber_id
        WHERE f.family = ?
          AND bb.max_x >= ? AND bb.min_x <= ?
          AND bb.max_y >= ? AND bb.min_y <= ?
          AND bb.max_z >= ? AND bb.min_z <= ?
        ORDER BY f.length DESC
    """
    params: list[Any] = [
        family,
        float(lo_xyz[0]), float(hi_xyz[0]),
        float(lo_xyz[1]), float(hi_xyz[1]),
        float(lo_xyz[2]), float(hi_xyz[2]),
    ]
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    rows = con.execute(sql, params).fetchall()
    out: list[np.ndarray] = []
    for fid, _flen in rows:
        blobs = con.execute(
            "SELECT points FROM blocks WHERE fiber_id=? ORDER BY first_segment", (int(fid),)
        ).fetchall()
        if not blobs:
            continue
        pts = np.vstack([np.frombuffer(b[0], dtype=np.float64).reshape(-1, 3) for b in blobs])
        if len(pts) >= 2:
            out.append(pts)
    return out


def compute_local_v_axis_xyz(
    con: sqlite3.Connection,
    lo_xyz: np.ndarray,
    hi_xyz: np.ndarray,
    *,
    pad: float = 96.0,
) -> tuple[np.ndarray | None, float]:
    """Compute local axial unit vector `V_ax` (XYZ) and anisotropy `s1/s2` in padded neighborhood."""
    q_lo = lo_xyz - pad
    q_hi = hi_xyz + pad
    vfibs = _query_afv_family_xyz(con, "V", q_lo, q_hi, limit=200)
    vecs: list[np.ndarray] = []
    for pts in vfibs:
        inb = np.all((pts >= q_lo[None, :]) & (pts <= q_hi[None, :]), axis=1)
        sub = pts[inb]
        if len(sub) < 8:
            continue
        d = sub[-1] - sub[0]
        dn = float(np.linalg.norm(d))
        if dn >= 24.0:
            vecs.append(d / dn)
    if len(vecs) < 5:
        return None, 0.0
    _, svals, vh = np.linalg.svd(np.asarray(vecs, dtype=np.float64), full_matrices=False)
    v_ax = vh[0]
    if v_ax[2] < 0.0:
        v_ax = -v_ax
    aniso = float(svals[0] / max(float(svals[1]), 1e-6)) if len(svals) > 1 else 99.0
    return v_ax, aniso


def split_pure_h_runs_xyz(
    poly_xyz: np.ndarray,
    v_ax_xyz: np.ndarray,
    a_scroll_xyz: np.ndarray,
    *,
    max_dot_v: float = 0.32,
    max_dot_a: float = 0.45,
    max_chord_v: float = 0.30,
    min_pts: int = 24,
    spacing_vx: float = 2.0,
    min_chord_ratio: float = 0.75,
) -> list[np.ndarray]:
    """Pointwise Pure-H filter (in XYZ at `spacing_vx` spacing): cuts any run turning toward V_ax or a_scroll."""
    if len(poly_xyz) < min_pts:
        return []
    t = smooth_tangents_zyx(poly_xyz, half_win=3)  # works on any (N, 3) order
    dv = np.abs(t @ v_ax_xyz)
    da = np.abs(t @ a_scroll_xyz)
    good = (dv <= max_dot_v) & (da <= max_dot_a)
    if not good.any():
        return []
    idx = np.flatnonzero(good)
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    out: list[np.ndarray] = []
    for run in np.split(idx, splits):
        if len(run) < min_pts:
            continue
        sub = poly_xyz[run]
        chord = sub[-1] - sub[0]
        cn = float(np.linalg.norm(chord))
        arc_vx = float(len(sub) - 1) * float(spacing_vx)
        if cn < max(1e-6, arc_vx * float(min_chord_ratio)):
            continue
        u = chord / cn
        if abs(float(u @ v_ax_xyz)) > max_chord_v or abs(float(u @ a_scroll_xyz)) > max_dot_a:
            continue
        out.append(sub)
    return out


def strict_dedupe_xyz(
    polys_xyz: list[np.ndarray],
    *,
    spacing_vx: float = 2.0,
    dedupe_r_vx: float = 5.0,
    min_pts: int = 24,
    max_dup_frac: float = 0.15,
) -> list[np.ndarray]:
    """Strict zero-overlap deduplication ordered longest-first."""
    if not polys_xyz:
        return []
    scale = 1.0 / float(spacing_vx)
    radius_g = float(dedupe_r_vx) * scale
    owned = Owned(96.0)
    kept: list[np.ndarray] = []
    next_fid = 1
    for poly in sorted(polys_xyz, key=len, reverse=True):
        if len(poly) < min_pts:
            continue
        seg_g = poly * scale
        dup = owned.owner(seg_g, tangents(seg_g), radius_g) >= 0
        if dup.all():
            continue
        for s, e in runs(~dup):
            if e - s < min_pts:
                continue
            sub_g = seg_g[s:e]
            dup_wide = owned.owner(sub_g, tangents(sub_g), radius_g * 1.15) >= 0
            if float(dup_wide.mean()) > max_dup_frac:
                continue
            owned.add(sub_g, next_fid)
            next_fid += 1
            kept.append(poly[s:e])
    return kept


def filter_cross_fiber_outliers_xyz(
    polys_xyz: list[np.ndarray],
    *,
    r_nbr_vx: float = 14.0,
    min_nbr_pts: int = 10,
    max_angle_deg: float = 26.0,
    min_pts: int = 24,
) -> list[np.ndarray]:
    """Remove points/runs whose tangent disagrees strongly with nearby other H-fibers."""
    if len(polys_xyz) < 3:
        return polys_xyz
    all_pts = np.concatenate(polys_xyz, axis=0)
    all_tans = np.concatenate([smooth_tangents_zyx(p, half_win=3) for p in polys_xyz], axis=0)
    all_fids = np.concatenate([np.full(len(p), i, dtype=np.int32) for i, p in enumerate(polys_xyz)])
    tree = cKDTree(all_pts)
    cos_thr = math.cos(math.radians(float(max_angle_deg)))

    out: list[np.ndarray] = []
    offset = 0
    for fi, poly in enumerate(polys_xyz):
        n = len(poly)
        t_me = all_tans[offset : offset + n]
        nbrs = tree.query_ball_point(poly, r=r_nbr_vx)
        keep = np.ones(n, dtype=bool)
        for j, nb in enumerate(nbrs):
            if len(nb) < min_nbr_pts:
                continue
            nb_a = np.asarray(nb, dtype=np.int32)
            other = nb_a[all_fids[nb_a] != fi]
            if len(other) < min_nbr_pts:
                continue
            # Local dominant neighbor direction via outer-product tensor (sign-invariant!)
            ot = all_tans[other]
            dots = np.abs(ot @ t_me[j])
            if float(np.median(dots)) < cos_thr:
                keep[j] = False
        offset += n
        if keep.all():
            out.append(poly)
        elif keep.any():
            idx = np.flatnonzero(keep)
            splits = np.flatnonzero(np.diff(idx) > 1) + 1
            for run in np.split(idx, splits):
                if len(run) >= min_pts:
                    out.append(poly[run])
    return out


# ---------------------------------------------------------------------------
# Cube target collection from Atlas v14 manifests
# ---------------------------------------------------------------------------


def collect_target_cubes(
    *,
    window_index_path: Path | None,
    pseudo_manifests: list[Path],
    window_pad_vx: int = 24,
) -> dict[str, list[dict[str, Any]]]:
    """Collect deduplicated target cubes grouped by scroll name.

    Each cube record has:
      - `origin_zyx`: `(z0, y0, x0)` key matching `dataset.py`
      - `box_lo_zyx`, `box_hi_zyx`: extraction box in global L0 ZYX
      - `core_side`: 192 (window_index) or 224 (pseudo)
      - `sources`: set/list of source names
    """
    by_key: dict[tuple[str, int, int, int], dict[str, Any]] = {}

    def register(scroll: str, origin_zyx: tuple[int, int, int], lo_zyx: tuple[int, int, int], hi_zyx: tuple[int, int, int], core_side: int, src: str) -> None:
        key = (scroll, origin_zyx[0], origin_zyx[1], origin_zyx[2])
        rec = by_key.get(key)
        if rec is None:
            by_key[key] = {
                "scroll": scroll,
                "origin_zyx": origin_zyx,
                "box_lo_zyx": list(lo_zyx),
                "box_hi_zyx": list(hi_zyx),
                "core_side": core_side,
                "sources": [src],
            }
        else:
            for a in range(3):
                rec["box_lo_zyx"][a] = min(rec["box_lo_zyx"][a], lo_zyx[a])
                rec["box_hi_zyx"][a] = max(rec["box_hi_zyx"][a], hi_zyx[a])
            if src not in rec["sources"]:
                rec["sources"].append(src)

    if window_index_path is not None and window_index_path.is_file():
        wi = json.loads(window_index_path.read_text())
        side = int(wi.get("side", 192))
        scrolls = wi["scrolls"]
        for split_name, key_name in (("wi_train", "train_windows"), ("wi_val", "val_windows")):
            for w in wi.get(key_name, []):
                sc = str(scrolls[int(w["scroll_idx"])]["scroll"])
                lx, ly, lz = int(w["low_xyz"][0]), int(w["low_xyz"][1]), int(w["low_xyz"][2])
                orig = (lz, ly, lx)
                lo = (lz - window_pad_vx, ly - window_pad_vx, lx - window_pad_vx)
                hi = (lz + side + window_pad_vx, ly + side + window_pad_vx, lx + side + window_pad_vx)
                register(sc, orig, lo, hi, side, split_name)

    for mp in pseudo_manifests:
        if not mp.is_file():
            continue
        d = json.loads(mp.read_text())
        entries = d.get("entries", d.get("crops", d.get("items", [])))
        vals = list(entries.values()) if isinstance(entries, dict) else entries
        bs_default = int(d.get("block_size", d.get("side", 224)))
        src_name = mp.parent.name
        for e in vals:
            sc = str(e.get("scroll", ""))
            zyx = e.get("zyx")
            if not sc or not zyx or len(zyx) != 3:
                continue
            bz, by, bx = int(zyx[0]), int(zyx[1]), int(zyx[2])
            bs = int(e.get("block_size", bs_default))
            orig = (bz, by, bx)
            register(sc, orig, orig, (bz + bs, by + bs, bx + bs), bs, src_name)

    by_scroll: dict[str, list[dict[str, Any]]] = {}
    for rec in by_key.values():
        by_scroll.setdefault(rec["scroll"], []).append(rec)
    for sc in by_scroll:
        by_scroll[sc].sort(key=lambda r: r["origin_zyx"])
    return by_scroll


# ---------------------------------------------------------------------------
# Per-scroll worker for `--mode praveen`
# ---------------------------------------------------------------------------


def _process_praveen_scroll(
    scroll: str,
    afv_path: str,
    cubes: list[dict[str, Any]],
    shard_dir: str,
    *,
    spacing_vx: float = 2.0,
    min_len_vx: float = 48.0,
    sparse_thr_fibers: int = 12,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    con = sqlite3.connect(f"file:{afv_path}?mode=ro", uri=True)
    a_scroll, tilt_deg = compute_scroll_axis_xyz(con)
    min_pts = max(8, int(round(min_len_vx / spacing_vx)))

    writer = HFiberCacheWriter(
        Path(shard_dir) / scroll,
        metadata={
            "mode": "praveen_pureh",
            "scroll": scroll,
            "afv_path": afv_path,
            "a_scroll_xyz": [round(float(v), 4) for v in a_scroll],
            "tilt_deg": round(tilt_deg, 2),
        },
    )

    n_gate_ok = 0
    n_gate_fail = 0
    n_with_fibers = 0
    total_fibers = 0
    sparse_list: list[dict[str, Any]] = []

    for rec in cubes:
        oz, oy, ox = rec["origin_zyx"]
        lo_zyx = np.asarray(rec["box_lo_zyx"], dtype=np.float64)
        hi_zyx = np.asarray(rec["box_hi_zyx"], dtype=np.float64)
        lo_xyz = lo_zyx[::-1]
        hi_xyz = hi_zyx[::-1]

        v_ax, v_aniso = compute_local_v_axis_xyz(con, lo_xyz, hi_xyz, pad=80.0)
        if v_ax is None:
            n_gate_fail += 1
            writer.add_cube(scroll, (oz, oy, ox), [], gate_ok=False)
            continue

        va_agree = abs(float(v_ax @ a_scroll))
        if va_agree < 0.70 or v_aniso < 1.8:
            n_gate_fail += 1
            writer.add_cube(scroll, (oz, oy, ox), [], gate_ok=False)
            continue

        afv_h = _query_afv_family_xyz(con, "H", lo_xyz, hi_xyz)
        raw_segs: list[np.ndarray] = []
        raw_dirs: list[np.ndarray] = []
        for pts in afv_h:
            poly = resample_polyline(pts, spacing_vx)
            for seg in clip_polyline_to_box(poly, lo_xyz, hi_xyz, min_pts=10):
                raw_segs.append(seg)
                d = seg[-1] - seg[0]
                dn = float(np.linalg.norm(d))
                if dn >= 16.0:
                    raw_dirs.append(d / dn)

        if not raw_dirs:
            n_gate_ok += 1
            writer.add_cube(scroll, (oz, oy, ox), [], gate_ok=True)
            sparse_list.append({
                "scroll": scroll,
                "origin_zyx": [oz, oy, ox],
                "box_lo_zyx": rec["box_lo_zyx"],
                "box_hi_zyx": rec["box_hi_zyx"],
                "n_fibers": 0,
                "sources": rec["sources"],
            })
            continue

        med_hv = float(np.median(np.abs(np.asarray(raw_dirs) @ v_ax)))
        if med_hv > 0.30:
            n_gate_fail += 1
            writer.add_cube(scroll, (oz, oy, ox), [], gate_ok=False)
            continue

        n_gate_ok += 1
        pure_xyz: list[np.ndarray] = []
        for seg in raw_segs:
            pure_xyz.extend(
                split_pure_h_runs_xyz(
                    seg, v_ax, a_scroll,
                    max_dot_v=0.32, max_dot_a=0.45, max_chord_v=0.30, min_pts=min_pts,
                )
            )
        pure_xyz = strict_dedupe_xyz(pure_xyz, spacing_vx=spacing_vx, dedupe_r_vx=5.0, min_pts=min_pts)
        pure_xyz = filter_cross_fiber_outliers_xyz(pure_xyz, r_nbr_vx=14.0, min_nbr_pts=10, max_angle_deg=26.0, min_pts=min_pts)

        # Convert global XYZ -> cube-origin-local ZYX
        orig_zyx_f = np.array([oz, oy, ox], dtype=np.float32)
        fibs_local_zyx = [p[:, ::-1].astype(np.float32) - orig_zyx_f[None, :] for p in pure_xyz]
        writer.add_cube(scroll, (oz, oy, ox), fibs_local_zyx, gate_ok=True)
        nf = len(fibs_local_zyx)
        if nf > 0:
            n_with_fibers += 1
            total_fibers += nf
        if nf < sparse_thr_fibers:
            sparse_list.append({
                "scroll": scroll,
                "origin_zyx": [oz, oy, ox],
                "box_lo_zyx": rec["box_lo_zyx"],
                "box_hi_zyx": rec["box_hi_zyx"],
                "n_fibers": nf,
                "sources": rec["sources"],
            })

    con.close()
    summary = writer.finalize()
    dt = time.perf_counter() - t0
    return {
        "scroll": scroll,
        "tilt_deg": round(tilt_deg, 1),
        "n_cubes": len(cubes),
        "gate_ok": n_gate_ok,
        "gate_fail": n_gate_fail,
        "with_fibers": n_with_fibers,
        "total_fibers": total_fibers,
        "avg_fibers": round(total_fibers / max(1, n_with_fibers), 1),
        "n_sparse": len(sparse_list),
        "sparse_list": sparse_list,
        "time_s": round(dt, 1),
        "shard_dir": str(Path(shard_dir) / scroll),
        "n_points": summary["n_points"],
    }


def merge_shards(shard_dirs: list[Path], out_dir: Path, *, metadata: dict[str, Any]) -> dict[str, Any]:
    """Concatenate per-scroll memmap shards into one unified cache directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scroll_names: list[str] = []
    scroll_to_id: dict[str, int] = {}
    all_sids: list[np.ndarray] = []
    all_orig: list[np.ndarray] = []
    all_flags: list[np.ndarray] = []
    all_cube_off: list[np.ndarray] = [np.array([0], dtype=np.int64)]
    all_fib_off: list[np.ndarray] = [np.array([0], dtype=np.int64)]
    all_pts: list[np.ndarray] = []
    all_tan: list[np.ndarray] = []

    fiber_cursor = 0
    pt_cursor = 0
    for sdir in sorted(shard_dirs):
        meta = json.loads((sdir / "meta.json").read_text())
        idx = np.load(sdir / "cube_index.npz", allow_pickle=False)
        local_names = meta["scroll_names"]
        sids = np.asarray(idx["scroll_id"], dtype=np.int32).copy()
        remapped = np.empty_like(sids)
        for lid, name in enumerate(local_names):
            gid = scroll_to_id.get(name)
            if gid is None:
                gid = len(scroll_names)
                scroll_to_id[name] = gid
                scroll_names.append(name)
            remapped[sids == lid] = gid

        c_off = np.asarray(idx["cube_fiber_offsets"], dtype=np.int64)
        f_off = np.load(sdir / "fiber_pt_offsets.npy")
        pts = np.load(sdir / "points_zyx_q16.npy")
        tan = np.load(sdir / "tangents_zyx_q8.npy")

        all_sids.append(remapped)
        all_orig.append(np.asarray(idx["origin_zyx"], dtype=np.int32))
        all_flags.append(np.asarray(idx["cube_flags"], dtype=np.uint8))
        all_cube_off.append(c_off[1:] + fiber_cursor)
        all_fib_off.append(f_off[1:] + pt_cursor)
        all_pts.append(pts)
        all_tan.append(tan)

        fiber_cursor += int(c_off[-1])
        pt_cursor += int(f_off[-1])

    pts_cat = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 3), dtype=np.int16)
    tan_cat = np.concatenate(all_tan, axis=0) if all_tan else np.zeros((0, 3), dtype=np.int8)
    fib_off_cat = np.concatenate(all_fib_off, axis=0)
    cube_off_cat = np.concatenate(all_cube_off, axis=0)
    sids_cat = np.concatenate(all_sids, axis=0) if all_sids else np.zeros((0,), dtype=np.int32)
    orig_cat = np.concatenate(all_orig, axis=0) if all_orig else np.zeros((0, 3), dtype=np.int32)
    flags_cat = np.concatenate(all_flags, axis=0) if all_flags else np.zeros((0,), dtype=np.uint8)

    np.save(out_dir / "points_zyx_q16.npy", pts_cat)
    np.save(out_dir / "tangents_zyx_q8.npy", tan_cat)
    np.save(out_dir / "fiber_pt_offsets.npy", fib_off_cat)
    np.savez(
        out_dir / "cube_index.npz",
        scroll_id=sids_cat,
        origin_zyx=orig_cat,
        cube_fiber_offsets=cube_off_cat,
        cube_flags=flags_cat,
    )
    summary = {
        "version": 1,
        "coord_scale": 16.0,
        "tangent_scale": 127.0,
        "scroll_names": scroll_names,
        "n_cubes": int(len(sids_cat)),
        "n_cubes_with_fibers": int(np.sum(np.diff(cube_off_cat) > 0)),
        "n_fibers": int(fiber_cursor),
        "n_points": int(pt_cursor),
        "metadata": metadata,
    }
    (out_dir / "meta.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Pure-H fiber sidecar cache for Atlas v14")
    ap.add_argument("--mode", choices=("praveen",), default="praveen")
    ap.add_argument("--afv-dir", type=Path, default=Path("/mnt/raid_nvme/atlas_v14_data/hf_afv_v2"))
    ap.add_argument("--window-index", type=Path, default=Path("/mnt/raid_nvme/atlas_v14_data/window_index_192_v9_highz_cert.json"))
    ap.add_argument(
        "--pseudo-manifests",
        type=Path,
        nargs="*",
        default=[
            Path("/mnt/raid_nvme/atlas_v14_data/pseudo_sheets_v14_224/pseudo_manifest.json"),
            Path("/mnt/raid_nvme/atlas_v14_data/pseudo_sheets_v14_zarr_224/pseudo_manifest.json"),
        ],
    )
    ap.add_argument("--out-dir", type=Path, default=Path("/mnt/raid_nvme/atlas_v14_data/hfiber_cache/praveen_pureh"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--min-len-vx", type=float, default=48.0)
    args = ap.parse_args()

    t_all = time.perf_counter()
    by_scroll = collect_target_cubes(
        window_index_path=args.window_index,
        pseudo_manifests=list(args.pseudo_manifests),
    )

    jobs: list[tuple[str, str, list[dict[str, Any]]]] = []
    for sc, cubes in sorted(by_scroll.items()):
        afv = args.afv_dir / f"{sc}_afv_v2_clean.afv"
        if afv.is_file():
            jobs.append((sc, str(afv), cubes))
    print(
        f"Found {len(jobs)} Praveen scrolls covering {sum(len(j[2]) for j in jobs):,d} unique cubes",
        flush=True,
    )

    shard_root = args.out_dir / "_shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    all_sparse: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = {
            ex.submit(
                _process_praveen_scroll,
                sc,
                afv,
                cubes,
                str(shard_root),
                min_len_vx=float(args.min_len_vx),
            ): sc
            for sc, afv, cubes in jobs
        }
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            all_sparse.extend(res["sparse_list"])
            print(
                f"  [{res['scroll']:10s}] cubes={res['n_cubes']:5d} | gate_ok={res['gate_ok']:5d} ({res['gate_ok']/max(1,res['n_cubes'])*100:4.1f}%) | "
                f"with_fibs={res['with_fibers']:5d} | avg_fibs={res['avg_fibers']:4.1f} | sparse={res['n_sparse']:4d} | tilt={res['tilt_deg']:4.1f}° | {res['time_s']:5.1f}s",
                flush=True,
            )

    results.sort(key=lambda r: r["scroll"])
    shard_dirs = [Path(r["shard_dir"]) for r in results]
    summary = merge_shards(
        shard_dirs,
        args.out_dir,
        metadata={
            "mode": "praveen_pureh",
            "min_len_vx": float(args.min_len_vx),
            "per_scroll": [{k: v for k, v in r.items() if k != "sparse_list"} for r in results],
        },
    )
    (args.out_dir / "sparse_candidates.json").write_text(json.dumps(all_sparse, indent=2))
    # Clean up shards after successful merge
    import shutil
    shutil.rmtree(shard_root, ignore_errors=True)

    print(
        f"\nDONE in {time.perf_counter()-t_all:.1f}s -> {args.out_dir}\n"
        f"  Total cubes: {summary['n_cubes']:,d} | with_fibers: {summary['n_cubes_with_fibers']:,d} | "
        f"fibers: {summary['n_fibers']:,d} | points: {summary['n_points']:,d} | sparse_candidates: {len(all_sparse):,d}",
        flush=True,
    )


if __name__ == "__main__":
    main()
