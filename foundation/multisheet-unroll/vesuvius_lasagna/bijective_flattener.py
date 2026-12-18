"""Scaffold ARAP mesh flattening with a parallel C++17 PCG solver."""
from __future__ import annotations

import ctypes as C
import time

import numpy as np

from .geometry_utils import load_native

_u8p = C.POINTER(C.c_uint8)
_i32p = C.POINTER(C.c_int32)
_f64p = C.POINTER(C.c_double)


class _ArapPcgIn(C.Structure):
    _fields_ = [
        ("n_verts", C.c_int32),
        ("n_real_tris", C.c_int32),
        ("n_all_tris", C.c_int32),
        ("tris", _i32p),
        ("ref_e", _f64p),
        ("w_edge", _f64p),
        ("is_fixed", _u8p),
        ("uv", _f64p),
        ("max_arap_iters", C.c_int32),
        ("max_pcg_iters", C.c_int32),
        ("pcg_rel_tol", C.c_double),
        ("tol_step", C.c_double),
        ("nthreads", C.c_int32),
    ]


_LIB = None


def _load_native() -> C.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native("aplatir_native")
    lib.aplatir_bijectif_arap_pcg.argtypes = [C.POINTER(_ArapPcgIn)]
    lib.aplatir_bijectif_arap_pcg.restype = C.c_int32
    _LIB = lib
    return lib


def flatten_bijective(
    world: np.ndarray,
    faces: np.ndarray,
    w_scaffold: float = 0.0005,
    margin_px: int = 8,
    max_iters: int = 20,
    max_pcg_iters: int = 80,
    pcg_rel_tol: float = 1e-3,
    tol_step: float = 1e-4,
    nthreads: int = 8,
) -> tuple[np.ndarray, dict]:
    """Flatten a quad-grid triangle mesh and report flips and UV length distortion.

    The rasterizer measures overlapping pixels when it samples the resulting UV map.
    """
    t0 = time.perf_counter()
    lib = _load_native()

    world = np.asarray(world, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    n_real_f = len(faces)

    # Local 2D intrinsic triangle frames
    w = world[faces]
    v1 = w[:, 1] - w[:, 0]
    v2 = w[:, 2] - w[:, 0]
    length = np.linalg.norm(v1, axis=1)
    proj = (v1 * v2).sum(axis=1) / np.maximum(length, 1e-12)
    alt = np.sqrt(np.maximum(1e-12, (v2 * v2).sum(axis=1) - proj * proj))
    loc_real = np.zeros((n_real_f, 3, 2), dtype=np.float64)
    loc_real[:, 1, 0] = length
    loc_real[:, 2, 0] = proj
    loc_real[:, 2, 1] = alt
    ref_real = np.roll(loc_real, -1, axis=1) - loc_real
    w_real = 1.0 / np.maximum((ref_real * ref_real).sum(axis=2), 1e-3)

    # Surround the mesh with a triangulated grid and fix its rectangular boundary.
    gx_r = np.rint(world[:, 0]).astype(np.int32)
    gz_r = np.rint(world[:, 2]).astype(np.int32)
    x0, x1 = int(gx_r.min()), int(gx_r.max())
    z0, z1 = int(gz_r.min()), int(gz_r.max())
    margin = max(6, int(margin_px))

    wg = (x1 - x0 + 1) + 2 * margin
    hg = (z1 - z0 + 1) + 2 * margin
    n_verts_g = hg * wg

    area_real = 0.5 * length * alt
    scale0 = float(1.05 * np.sqrt(max(float(area_real.sum()) / max(0.5 * n_real_f, 1.0), 1.0)))

    zz, xx = np.indices((hg, wg), dtype=np.float64)
    uv_g = np.ascontiguousarray(np.stack([scale0 * xx, scale0 * zz], axis=-1).reshape(-1, 2), dtype=np.float64)

    is_fixed = np.zeros((hg, wg), dtype=np.uint8)
    is_fixed[0, :] = 1
    is_fixed[-1, :] = 1
    is_fixed[:, 0] = 1
    is_fixed[:, -1] = 1
    fixed_flat = np.ascontiguousarray(is_fixed.ravel(), dtype=np.uint8)

    real_to_g = ((gz_r - z0 + margin) * wg + (gx_r - x0 + margin)).astype(np.int32)
    faces_g = real_to_g[faces]

    e1_g = uv_g[faces_g[:, 1]] - uv_g[faces_g[:, 0]]
    e2_g = uv_g[faces_g[:, 2]] - uv_g[faces_g[:, 0]]
    if np.median(e1_g[:, 0] * e2_g[:, 1] - e1_g[:, 1] * e2_g[:, 0]) < 0.0:
        faces_g = faces_g[:, [0, 2, 1]]

    tz = np.minimum(np.minimum(gz_r[faces[:, 0]], gz_r[faces[:, 1]]), gz_r[faces[:, 2]]) - z0 + margin
    tx = np.minimum(np.minimum(gx_r[faces[:, 0]], gx_r[faces[:, 1]]), gx_r[faces[:, 2]]) - x0 + margin
    has_real_quad = np.zeros((hg - 1, wg - 1), dtype=bool)
    has_real_quad[tz, tx] = True

    sz_q, sx_q = np.nonzero(~has_real_quad)
    n_scaf_q = len(sz_q)
    a_q = (sz_q * wg + sx_q).astype(np.int32)
    b_q, c_q = a_q + 1, a_q + wg
    d_q = c_q + 1
    scaf_faces = np.vstack([np.column_stack([a_q, b_q, c_q]), np.column_stack([b_q, d_q, c_q])]).astype(np.int32)
    n_scaf_f = len(scaf_faces)

    ref_scaf = np.zeros((n_scaf_f, 3, 2), dtype=np.float64)
    ref_scaf[:n_scaf_q, 0] = (scale0, 0.0)
    ref_scaf[:n_scaf_q, 1] = (-scale0, scale0)
    ref_scaf[:n_scaf_q, 2] = (0.0, -scale0)
    ref_scaf[n_scaf_q:, 0] = (0.0, scale0)
    ref_scaf[n_scaf_q:, 1] = (-scale0, 0.0)
    ref_scaf[n_scaf_q:, 2] = (scale0, -scale0)
    w_scaf_arr = float(w_scaffold) / np.maximum((ref_scaf * ref_scaf).sum(axis=2), 1e-3)

    all_tris = np.ascontiguousarray(np.vstack([faces_g, scaf_faces]), dtype=np.int32)
    all_ref = np.ascontiguousarray(np.vstack([ref_real, ref_scaf]).reshape(-1, 6), dtype=np.float64)
    all_w = np.ascontiguousarray(np.vstack([w_real, w_scaf_arr]), dtype=np.float64)

    inp = _ArapPcgIn(
        n_verts=n_verts_g,
        n_real_tris=n_real_f,
        n_all_tris=len(all_tris),
        tris=all_tris.ctypes.data_as(_i32p),
        ref_e=all_ref.ctypes.data_as(_f64p),
        w_edge=all_w.ctypes.data_as(_f64p),
        is_fixed=fixed_flat.ctypes.data_as(_u8p),
        uv=uv_g.ctypes.data_as(_f64p),
        max_arap_iters=int(max_iters),
        max_pcg_iters=int(max_pcg_iters),
        pcg_rel_tol=float(pcg_rel_tol),
        tol_step=float(tol_step),
        nthreads=int(nthreads),
    )
    it_done = int(lib.aplatir_bijectif_arap_pcg(C.byref(inp)))

    uv = uv_g[real_to_g].copy()
    uv -= uv[0].copy()

    intrinsic = np.stack((loc_real[:, 1] - loc_real[:, 0], loc_real[:, 2] - loc_real[:, 0]), axis=2)
    mapped = np.stack((uv[faces[:, 1]] - uv[faces[:, 0]], uv[faces[:, 2]] - uv[faces[:, 0]]), axis=2)
    jac = mapped @ np.linalg.inv(intrinsic)
    sv = np.linalg.svd(jac, compute_uv=False)
    dets = np.linalg.det(jac)
    flipped_real = int((dets * np.sign(np.median(dets)) <= 0.0).sum())

    e1_s = uv_g[scaf_faces[:, 1]] - uv_g[scaf_faces[:, 0]]
    e2_s = uv_g[scaf_faces[:, 2]] - uv_g[scaf_faces[:, 0]]
    flipped_scaf = int((e1_s[:, 0] * e2_s[:, 1] - e1_s[:, 1] * e2_s[:, 0] <= 0.0).sum())

    stats = {
        "method": "bijective_scaffold_arap_pcg_cpp17",
        "iterations": it_done,
        "flipped_triangles": flipped_real,
        "flipped_scaffold": flipped_scaf,
        "distortion_p95_pct": float(100.0 * np.percentile(np.abs(sv - 1.0), 95)),
        "distortion_max_pct": float(100.0 * np.max(np.abs(sv - 1.0))),
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
    return uv, stats
