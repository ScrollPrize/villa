"""Pure-unblended 3-side convex sheet-branch graph phase synchronization & reconstruction.

Solves global 3D winding numbers directly from unblended `192^3` (half-res `96^3`)
Atlas phase tile predictions (`phase_tiles_saved/`) + `fields.zarr/Q` + optional
`fibers.afv` centerline constraints — with ZERO `phi_w` phasor blending:

1. Per-tile 3-side (`side in {0, 1, 2}`) sheet-branch extraction covering 100% of
   tile foreground (`core: qa >= 0.45 & |frac| < 0.38` + EDT collar expansion),
   with `qa^2`-weighted intra-tile wrap steps (`d = +1`) and exact `k_eq`
   same-sheet (`side 0 <-> 1/2`, `d = 0`) and branch-cut (`side 2 -> 1`, `d = +1`)
   monodromy seams.
2. Spatial-grid `O(N)` midline-gated (`|frac| < 0.34, dp < 0.24`) + strict
   `purity >= 0.65` inter-tile overlap sheet matching (`1.6x` Z-overlap boost).
3. Optional streaming Z-band `fibers.afv` H (recto) + V (verso `+0.4138` shifted
   along `Q` principal normal oriented by untrimmed `grad(u)`) star attachment,
   gated by `qa >= 0.65` (breaking across `qa < 0.50` cracks) with per-fiber
   outlier dropping.
4. Single global 3D solve: max-confidence MST -> Jacobi-CG Huber-IRLS ->
   multi-scale exact piecewise-linear convex s-t Min-Cut (`merge = 4.5x`,
   `inversion = 12x`, `gap>=2 = 4x`, 100% submodular, int32-safe capacities).
5. Overlap-consensus `trust^3` inlier-blended reconstruction streamed directly
   into `fields.zarr/phase` aligned on Zarr Z-chunks (zero read-modify-write).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import shutil
import sqlite3
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from vc_reader.reader import ObjectStore, ZarrWriter, compress_bytes, decompress_bytes, open_zarr

_CACHE_TILE_MAGIC = b"SGT1"
_CACHE_CODEC = {"id": "blosc", "cname": "zstd", "clevel": 1, "shuffle": 1}
_MAX_FLOW_CAP = 200_000_000  # int32-safe ceiling for scipy.sparse.csgraph.maximum_flow

# Fork-inherited read-only globals (Linux fork COW; unused on spawn/thread fallback)
_F_CTX: dict[str, Any] = {}


def _mp_context() -> mp.context.BaseContext | None:
    if sys.platform.startswith("linux"):
        return mp.get_context("fork")
    return None


def axis_taper(n: int, tlo: bool, thi: bool, border_trim: int = 5, overlap: int = 19) -> np.ndarray:
    """Raised-cosine border taper zeroed inside `border_trim` on overlapping faces."""
    w = np.ones(n, dtype=np.float32)
    rl = max(2, overlap - 2 * border_trim)
    if tlo:
        w[: min(border_trim, n)] = 0.0
        a, c = min(border_trim, n), min(border_trim + rl, n)
        if c > a:
            t = (np.arange(c - a, dtype=np.float32) + 0.5) / float(rl)
            w[a:c] = 0.5 * (1.0 - np.cos(math.pi * t))
    if thi:
        w[max(0, n - border_trim) :] = 0.0
        c, a = max(0, n - border_trim), max(0, n - border_trim - rl)
        if c > a:
            t = (np.arange(c - a, dtype=np.float32) + 0.5) / float(rl)
            w[a:c] = np.minimum(w[a:c], 0.5 * (1.0 + np.cos(math.pi * t)))
    return w


def q_principal_evec(q5: np.ndarray) -> np.ndarray:
    """Principal unit eigenvector `(..., 3)` of 5-ch traceless symmetric `Q=(qzz,qyy,qzy,qzx,qyx)`."""
    qzz, qyy, qzy, qzx, qyx = q5[0], q5[1], q5[2], q5[3], q5[4]
    qxx = -(qzz + qyy)
    sh = qzz.shape
    M = np.empty((*sh, 3, 3), dtype=np.float32)
    M[..., 0, 0] = qzz + (1.0 / 3.0)
    M[..., 1, 1] = qyy + (1.0 / 3.0)
    M[..., 2, 2] = qxx + (1.0 / 3.0)
    M[..., 0, 1] = M[..., 1, 0] = qzy
    M[..., 0, 2] = M[..., 2, 0] = qzx
    M[..., 1, 2] = M[..., 2, 1] = qyx
    _evals, evecs = np.linalg.eigh(M)
    return evecs[..., :, 2]


def _gradient3(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`np.gradient` per axis, zero along an axis with a single sample (a thin clipped tile)."""
    return tuple(np.gradient(a, axis=i) if a.shape[i] > 1 else np.zeros_like(a) for i in range(3))


def compute_tile_q_align(
    u_raw: np.ndarray,
    q5_tile: np.ndarray | None,
) -> np.ndarray:
    """Compute per-voxel normal alignment `qa = |grad_u_hat . n_Q|` in `[0, 1]`."""
    if q5_tile is None:
        return np.ones(u_raw.shape, dtype=np.float32)
    vd, vh, vw = u_raw.shape
    q_sub = q5_tile[:, ::2, ::2, ::2].astype(np.float32) / 127.0
    nq2 = q_principal_evec(q_sub)
    nq = np.repeat(np.repeat(np.repeat(nq2, 2, axis=0), 2, axis=1), 2, axis=2)[:vd, :vh, :vw]
    gz, gy, gx = _gradient3(u_raw)
    gmag = np.sqrt(gz * gz + gy * gy + gx * gx)
    inv = 1.0 / np.maximum(gmag, 1e-6)
    dot = np.abs(gz * inv * nq[..., 0] + gy * inv * nq[..., 1] + gx * inv * nq[..., 2])
    return np.clip(dot, 0.0, 1.0).astype(np.float32)


SHEET_GRAPH_BORDER_TRIM = 5


def check_sheet_graph_overlap(side: int, overlap: int, border_trim: int = SHEET_GRAPH_BORDER_TRIM) -> None:
    """Refuse tilings whose half-res overlap keeps no shared samples after the border trim.

    Each tile drops `border_trim` half-res samples on every facing edge, so two neighbours share
    `overlap // 2 - 2 * border_trim` samples. Below one the graph has gaps or no overlap edges.
    """
    shared = int(overlap) // 2 - 2 * int(border_trim)
    if shared < 1:
        need = 2 * (2 * int(border_trim) + 1)
        raise ValueError(
            f"sheet_graph_phase needs overlap >= {need} (half-res overlap {int(overlap) // 2} minus a "
            f"{int(border_trim)}-sample trim on each facing edge leaves {shared} shared samples); "
            f"got side={int(side)}, overlap={int(overlap)}"
        )


def tile_ridge_frac(
    u_raw: np.ndarray,
    band: np.ndarray,
    fg: np.ndarray,
    q_align: np.ndarray,
    border_trim: int = 5,
) -> float:
    """Circular mean phase shift placing integer levels `u == k` onto `band` peaks."""
    return _tile_ridge_frac_ok(u_raw, band, fg, q_align, border_trim)[0]


def _tile_ridge_frac_ok(
    u_raw: np.ndarray,
    band: np.ndarray,
    fg: np.ndarray,
    q_align: np.ndarray,
    border_trim: int = 5,
) -> tuple[float, bool]:
    """`tile_ridge_frac` plus whether the shift could be established (False: no shift applied).

    The sample minimum is 80, lowered for small (clipped) tiles to 1/16 of their voxels but
    never below 16; the resultant-length gate below still refuses an unsupported shift.
    """
    d, h, w = u_raw.shape
    n_min = max(16, min(80, (d * h * w) // 16))
    b = min(border_trim, d // 4, h // 4, w // 4)
    sl = (slice(b, d - b), slice(b, h - b), slice(b, w - b))
    sel = fg[sl] & (band[sl] > 0.45) & (q_align[sl] > 0.70)
    if int(sel.sum()) < n_min:
        sel = fg & (band > 0.45)
        if int(sel.sum()) < n_min:
            return 0.0, False
        wt = (band[sel] ** 2).astype(np.float64)
        ang = (2.0 * math.pi) * u_raw[sel].astype(np.float64)
    else:
        wt = ((band[sl][sel] ** 2) * (q_align[sl][sel] ** 2)).astype(np.float64)
        ang = (2.0 * math.pi) * u_raw[sl][sel].astype(np.float64)
    re = float(np.dot(wt, np.cos(ang)))
    im = float(np.dot(wt, np.sin(ang)))
    r_len = math.hypot(re, im) / max(1e-9, float(wt.sum()))
    # Rayleigh test (p ~ 0.01): n random phases reach a resultant length of about sqrt(4.6 / n) by
    # chance, which is well above 0.15 for a minimum-size tile, so the fixed gate alone let noise pass.
    n_eff = float(wt.sum()) ** 2 / max(1e-12, float(np.dot(wt, wt)))
    if r_len < max(0.15, math.sqrt(4.6 / max(1.0, n_eff))):
        return 0.0, False
    return float(-math.atan2(im, re) / (2.0 * math.pi)), True


def _save_cache_tile(path: Path, u_sub: np.ndarray, qa_sub: np.ndarray, nid_sub: np.ndarray) -> None:
    d, h, w = u_sub.shape
    u16 = np.clip(np.rint(u_sub * 256.0), -32760, 32760).astype(np.int16)
    qa8 = np.clip(np.rint(qa_sub * 255.0), 0, 255).astype(np.uint8)
    n16 = np.ascontiguousarray(nid_sub, dtype=np.int16)
    cu = compress_bytes(u16, _CACHE_CODEC, itemsize=2)
    cq = compress_bytes(qa8, _CACHE_CODEC, itemsize=1)
    cn = compress_bytes(n16, _CACHE_CODEC, itemsize=2)
    hdr = struct.pack("<4sIIIQQQ", _CACHE_TILE_MAGIC, d, h, w, len(cu), len(cq), len(cn))
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(cu)
        f.write(cq)
        f.write(cn)


def _load_cache_tile(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        hdr = f.read(40)
        magic, d, h, w, lu, lq, ln = struct.unpack("<4sIIIQQQ", hdr)
        if magic != _CACHE_TILE_MAGIC:
            raise RuntimeError(f"Corrupt sheet-graph cache tile: {path}")
        cu = f.read(lu)
        cq = f.read(lq)
        cn = f.read(ln)
    n = d * h * w
    u = np.frombuffer(decompress_bytes(cu, _CACHE_CODEC, n * 2), dtype=np.int16).reshape(d, h, w).astype(np.float32) / 256.0
    qa = np.frombuffer(decompress_bytes(cq, _CACHE_CODEC, n), dtype=np.uint8).reshape(d, h, w).astype(np.float32) / 255.0
    nid = np.frombuffer(decompress_bytes(cn, _CACHE_CODEC, n * 2), dtype=np.int16).reshape(d, h, w)
    return u, qa, nid


def extract_tile_sheet_branches(
    u_sub: np.ndarray,
    qa_sub: np.ndarray,
    fg_sub: np.ndarray,
    sd_sub: np.ndarray,
    *,
    min_vox: int = 16,
    core_qa: float = 0.45,
    core_frac: float = 0.38,
    w_in_lo: float = 50.0,
    w_in_hi: float = 280.0,
) -> tuple[np.ndarray, int, list[tuple[int, int, int, float, int]]]:
    """Extract 3-side `(k, side, branch)` sheet nodes and intra-tile edges.

    Returns:
      nid_sub: `int16` local node id volume (`-1` outside foreground).
      lnid: number of extracted local nodes.
      l_edges: list of `(u, v, d, weight, etype)` where
        `etype=0`: `side 0 <-> side 1/2` same-sheet seam (`d=0`)
        `etype=1`: intra-tile wrap step (`d=+1` or `+2` bridge)
        `etype=2`: `side 2 -> side 1` branch-cut monodromy (`d=+1`).
    """
    struct6 = ndi.generate_binary_structure(3, 1)
    k_int = np.rint(u_sub).astype(np.int32)
    u_ks = np.unique(k_int[fg_sub])
    present_sides = np.unique(sd_sub[fg_sub]).tolist()
    nid_sub = np.full(u_sub.shape, -1, dtype=np.int16)
    k_to_nids: dict[tuple[int, int], list[tuple[int, int, float, tuple[int, int, int, int, int, int]]]] = {}
    lnid = 0

    for kv in u_ks.tolist():
        mk = fg_sub & (k_int == kv)
        if int(mk.sum()) < min_vox:
            continue
        mk_core = mk & (qa_sub >= core_qa) & (np.abs(u_sub - kv) < core_frac)
        for sg in present_sides:
            m_all = mk & (sd_sub == sg)
            if int(m_all.sum()) < min_vox:
                continue
            m_core = mk_core & (sd_sub == sg)
            if int(m_core.sum()) >= min_vox:
                lbl, nc = ndi.label(m_core, structure=struct6)
                cnts = np.bincount(lbl.ravel())
                kept_c = [c for c in range(1, nc + 1) if cnts[c] >= min_vox]
            else:
                kept_c = []

            if len(kept_c) <= 1:
                lbl2, nc2 = ndi.label(m_all, structure=struct6)
                cnts2 = np.bincount(lbl2.ravel())
                objs2 = ndi.find_objects(lbl2)
                for c in range(1, nc2 + 1):
                    if cnts2[c] < min_vox:
                        continue
                    sl_c = objs2[c - 1]
                    mc = lbl2[sl_c] == c
                    nid_sub[sl_c][mc] = lnid
                    bb = (
                        sl_c[0].start, sl_c[0].stop,
                        sl_c[1].start, sl_c[1].stop,
                        sl_c[2].start, sl_c[2].stop,
                    )
                    k_to_nids.setdefault((kv, sg), []).append(
                        (lnid, int(cnts2[c]), float(qa_sub[sl_c][mc].mean()), bb)
                    )
                    lnid += 1
            else:
                seed_map = np.zeros(m_all.shape, dtype=np.int32)
                id_map: dict[int, int] = {}
                for c in kept_c:
                    id_map[c] = lnid
                    seed_map[lbl == c] = lnid + 1
                    lnid += 1
                rem = m_all & (seed_map == 0)
                if rem.any():
                    _, idx_nn = ndi.distance_transform_edt(seed_map == 0, return_indices=True)
                    seed_map[rem] = seed_map[idx_nn[0][rem], idx_nn[1][rem], idx_nn[2][rem]]
                objs_s = ndi.find_objects(seed_map)
                for c in kept_c:
                    nid_v = id_map[c]
                    sl_c = objs_s[nid_v]
                    if sl_c is None:
                        continue
                    mc = seed_map[sl_c] == (nid_v + 1)
                    nid_sub[sl_c][mc] = nid_v
                    bb = (
                        sl_c[0].start, sl_c[0].stop,
                        sl_c[1].start, sl_c[1].stop,
                        sl_c[2].start, sl_c[2].stop,
                    )
                    k_to_nids.setdefault((kv, sg), []).append(
                        (nid_v, int(mc.sum()), float(qa_sub[sl_c][mc].mean()), bb)
                    )

    if lnid == 0:
        return nid_sub, 0, []

    l_edges: list[tuple[int, int, int, float, int]] = []
    # (a) Intra-tile wrap-step edges (qa^2 weighted, bbox-gated when multi-branch)
    for (kv, sg), nlist in k_to_nids.items():
        nxt_list = k_to_nids.get((kv + 1, sg))
        if nxt_list is not None:
            single = len(nlist) == 1 and len(nxt_list) == 1
            for u_i, sz_u, qu, bbu in nlist:
                for v_i, sz_v, qv, bbv in nxt_list:
                    if not single:
                        if (
                            bbu[1] + 10 < bbv[0] or bbv[1] + 10 < bbu[0]
                            or bbu[3] + 10 < bbv[2] or bbv[3] + 10 < bbu[2]
                            or bbu[5] + 10 < bbv[4] or bbv[5] + 10 < bbu[4]
                        ):
                            continue
                    sc_in = 10.0 * math.sqrt(min(sz_u, sz_v)) * ((qu * qv) ** 2) * (1.0 if single else 0.45)
                    w_in = float(np.clip(sc_in, w_in_lo, w_in_hi))
                    l_edges.append((u_i, v_i, 1, w_in, 1))
        elif (kv + 2, sg) in k_to_nids and len(nlist) == 1 and len(k_to_nids[(kv + 2, sg)]) == 1:
            u_i, sz_u, qu, _ = nlist[0]
            v_i, sz_v, qv, _ = k_to_nids[(kv + 2, sg)][0]
            w_in = float(np.clip(6.0 * math.sqrt(min(sz_u, sz_v)) * ((qu * qv) ** 2), 0.6 * w_in_lo, 0.6 * w_in_hi))
            l_edges.append((u_i, v_i, 2, w_in, 1))

    # (b) Exact 3-side boundary seams gated by k_int[sl0] == k_int[sl1]
    if len(present_sides) > 1:
        for axis in (0, 1, 2):
            sl0 = [slice(None)] * 3
            sl1 = [slice(None)] * 3
            sl0[axis] = slice(None, -1)
            sl1[axis] = slice(1, None)
            sl0_t, sl1_t = tuple(sl0), tuple(sl1)
            la, lb = nid_sub[sl0_t], nid_sub[sl1_t]
            sa, sb = sd_sub[sl0_t], sd_sub[sl1_t]
            base = (
                (la >= 0)
                & (lb >= 0)
                & (la != lb)
                & (sa != sb)
                & (k_int[sl0_t] == k_int[sl1_t])
                & (np.abs(u_sub[sl0_t] - u_sub[sl1_t]) < 0.25)
            )
            if not base.any():
                continue
            c_sh = np.where((sa == 1) & (sb == 2), -1, np.where((sa == 2) & (sb == 1), 1, 0))
            mc = base & (c_sh != 0)
            if mc.any():
                u_c = np.where(c_sh[mc] > 0, la[mc], lb[mc])  # side=2 (bot)
                v_c = np.where(c_sh[mc] > 0, lb[mc], la[mc])  # side=1 (top)
                uk, cnts = np.unique((u_c.astype(np.int64) << 20) | v_c.astype(np.int64), return_counts=True)
                for kv_c, cnt in zip(uk.tolist(), cnts.tolist()):
                    if cnt >= 3:
                        l_edges.append((kv_c >> 20, kv_c & 0xFFFFF, 1, float(min(380.0, 55.0 * math.sqrt(cnt))), 2))
            ms0 = base & (c_sh == 0)
            if ms0.any():
                u_s = np.minimum(la[ms0], lb[ms0])
                v_s = np.maximum(la[ms0], lb[ms0])
                uk, cnts = np.unique((u_s.astype(np.int64) << 20) | v_s.astype(np.int64), return_counts=True)
                for kv_s, cnt in zip(uk.tolist(), cnts.tolist()):
                    if cnt >= 3:
                        l_edges.append((kv_s >> 20, kv_s & 0xFFFFF, 0, float(min(380.0, 55.0 * math.sqrt(cnt))), 0))

    return nid_sub, lnid, l_edges


def match_tile_overlap_sheets(
    n1: np.ndarray,
    u1: np.ndarray,
    q1: np.ndarray,
    off1: int,
    n2: np.ndarray,
    u2: np.ndarray,
    q2: np.ndarray,
    off2: int,
    *,
    is_z_overlap: bool = False,
    z_boost: float = 1.6,
    min_vox: int = 12,
    min_purity: float = 0.65,
) -> list[tuple[int, int, float, int]]:
    """Match same-sheet overlapping nodes using midline gating + strict bidirectional purity."""
    m = (n1 >= 0) & (n2 >= 0)
    if int(m.sum()) < max(16, min_vox):
        return []
    fu1 = u1[m]
    fu2 = u2[m]
    dp = np.abs(((fu1 - fu2 + 0.5) % 1.0) - 0.5)
    ok = (dp < 0.24) & (np.abs(fu1 - np.rint(fu1)) < 0.34) & (np.abs(fu2 - np.rint(fu2)) < 0.34)
    if int(ok.sum()) < max(16, min_vox):
        return []
    aa = n1[m][ok].astype(np.int32) + int(off1)
    bb = n2[m][ok].astype(np.int32) + int(off2)
    qq = (q1[m][ok] * q2[m][ok]).astype(np.float64)
    uk, inv, cnts = np.unique((aa.astype(np.int64) << 30) | bb.astype(np.int64), return_inverse=True, return_counts=True)
    ws = np.bincount(inv, weights=qq)
    a_u = (uk >> 30).astype(np.int32)
    b_u = (uk & 0x3FFFFFFF).astype(np.int32)
    a_tot: dict[int, int] = {}
    b_tot: dict[int, int] = {}
    for ai, bi, ci in zip(a_u.tolist(), b_u.tolist(), cnts.tolist()):
        a_tot[ai] = a_tot.get(ai, 0) + ci
        b_tot[bi] = b_tot.get(bi, 0) + ci
    mult = float(z_boost) if is_z_overlap else 1.0
    out: list[tuple[int, int, float, int]] = []
    for ai, bi, wi, ci in zip(a_u.tolist(), b_u.tolist(), ws.tolist(), cnts.tolist()):
        if ci < min_vox:
            continue
        purity = min(ci / a_tot[ai], ci / b_tot[bi])
        if purity < min_purity:
            continue
        u_e, v_e = (ai, bi) if ai < bi else (bi, ai)
        out.append((u_e, v_e, wi * (purity ** 2) * mult, ci))
    return out


def solve_convex_sheet_graph(
    n_sheets: int,
    ov_u: np.ndarray,
    ov_v: np.ndarray,
    ov_w: np.ndarray,
    s0_u: np.ndarray,
    s0_v: np.ndarray,
    s0_d: np.ndarray,
    s0_w: np.ndarray,
    cut_u: np.ndarray,
    cut_v: np.ndarray,
    cut_d: np.ndarray,
    cut_w: np.ndarray,
    nm_u: np.ndarray,
    nm_v: np.ndarray,
    nm_d: np.ndarray,
    nm_w: np.ndarray,
    *,
    n_fib: int = 0,
    fib_u: np.ndarray | None = None,
    fib_v: np.ndarray | None = None,
    fib_d: np.ndarray | None = None,
    fib_w: np.ndarray | None = None,
    fib_owner: np.ndarray | None = None,
    merge_mult: float = 4.5,
    inv_mult: float = 12.0,
    gap2_mult: float = 4.0,
    irls_iters: int = 10,
    mincut_passes: int = 6,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve integer sheet offsets `W_n` via MST -> Huber-IRLS -> Exact Convex s-t Min-Cut.

    Returns:
      W_n: `int32` array `(n_sheets,)` centered around median 0.
      fib_drop: `bool` array `(n_fib,)` indicating dropped outlier fiber stars.
      stats: summary metrics dict.
    """
    t0 = time.perf_counter()
    if n_sheets == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=bool), {"n_sheets": 0}

    has_fib = n_fib > 0 and fib_u is not None and len(fib_u) > 0
    if not has_fib:
        n_fib = 0
        fib_u = np.zeros(0, dtype=np.int32)
        fib_v = np.zeros(0, dtype=np.int32)
        fib_d = np.zeros(0, dtype=np.int32)
        fib_w = np.zeros(0, dtype=np.float64)
        fib_owner = np.zeros(0, dtype=np.int32)

    n_tot = int(n_sheets + n_fib)
    u_all = np.concatenate([ov_u, s0_u, cut_u, nm_u, fib_u]).astype(np.int32)
    v_all = np.concatenate([ov_v, s0_v, cut_v, nm_v, fib_v]).astype(np.int32)
    d_all = np.concatenate([np.zeros(len(ov_u), dtype=np.int32), s0_d, cut_d, nm_d, fib_d]).astype(np.int32)
    w_all = np.concatenate([ov_w, s0_w, cut_w, nm_w, fib_w]).astype(np.float64)

    o_nm0 = len(ov_u) + len(s0_u) + len(cut_u)
    o_fb0 = o_nm0 + len(nm_u)
    is_nm = np.zeros(len(u_all), dtype=bool)
    is_nm[o_nm0:o_fb0] = True
    fb_sl = slice(o_fb0, len(u_all))

    # Stage A.1: Max-confidence spanning tree initialization
    order = np.argsort(-w_all)
    parent = np.arange(n_tot, dtype=np.int32)
    rank = np.zeros(n_tot, dtype=np.int8)

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_tot)]
    for ei in order:
        a, b = int(u_all[ei]), int(v_all[ei])
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if rank[ra] < rank[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            if rank[ra] == rank[rb]:
                rank[ra] += 1
            dd = int(d_all[ei])
            adj[a].append((b, dd))
            adj[b].append((a, -dd))

    x = np.zeros(n_tot, dtype=np.float64)
    vis = np.zeros(n_tot, dtype=bool)
    deg = np.bincount(u_all, minlength=n_tot) + np.bincount(v_all, minlength=n_tot)
    for s in np.argsort(-deg):
        si = int(s)
        if vis[si]:
            continue
        vis[si] = True
        stack = [si]
        while stack:
            cur = stack.pop()
            wc = x[cur]
            for nxt, dd in adj[cur]:
                if not vis[nxt]:
                    vis[nxt] = True
                    x[nxt] = wc + dd
                    stack.append(nxt)

    # Stage A.2: Jacobi-CG Huber-IRLS with per-fiber outlier dropping
    diag_idx = np.arange(n_tot, dtype=np.int32)
    rows_l = np.concatenate([u_all, v_all, diag_idx])
    cols_l = np.concatenate([v_all, u_all, diag_idx])
    rw = w_all.copy()
    fib_drop = np.zeros(n_fib, dtype=bool)
    drop_iter = max(1, int(irls_iters) - 4)
    for it in range(int(irls_iters)):
        diag = np.bincount(u_all, rw, minlength=n_tot) + np.bincount(v_all, rw, minlength=n_tot) + 1e-6
        A = sp.coo_matrix((np.concatenate([-rw, -rw, diag]), (rows_l, cols_l)), shape=(n_tot, n_tot)).tocsr()
        inv_d = 1.0 / np.maximum(diag, 1e-12)
        M = spla.LinearOperator((n_tot, n_tot), matvec=lambda v, id_=inv_d: v * id_, dtype=np.float64)
        wt = rw * d_all
        rhs = np.bincount(v_all, wt, minlength=n_tot) - np.bincount(u_all, wt, minlength=n_tot)
        x, _ = spla.cg(A, rhs, x0=x, M=M, rtol=1e-6, atol=1e-7, maxiter=4000)
        dx = x[v_all] - x[u_all] - d_all
        res = np.abs(dx)
        asym = np.where(is_nm & (dx < 0.0), float(merge_mult), 1.0)
        rw = w_all * asym / np.sqrt(1.0 + (res / 0.15) ** 2)
        if has_fib and it == drop_iter:
            fr = res[fb_sl]
            fc = np.bincount(fib_owner, minlength=n_fib)
            fb = np.bincount(fib_owner, weights=(fr >= 0.45).astype(np.float64), minlength=n_fib)
            fs = np.bincount(fib_owner, weights=fr, minlength=n_fib)
            fib_drop = ((fb / np.maximum(fc, 1)) > 0.30) | ((fs / np.maximum(fc, 1)) > 0.40)
        if has_fib and it >= drop_iter and fib_drop.any():
            de = np.zeros(len(u_all), dtype=bool)
            de[fb_sl] = fib_drop[fib_owner]
            rw = np.where(de, 1e-6 * w_all, rw)

    keep_e = np.ones(len(u_all), dtype=bool)
    if has_fib:
        keep_e[fb_sl] = (~fib_drop[fib_owner]) & (np.abs(x[v_all[fb_sl]] - x[u_all[fb_sl]] - d_all[fb_sl]) < 0.65)
    ui, vi, di_e, wi, nmi = u_all[keep_e], v_all[keep_e], d_all[keep_e], w_all[keep_e], is_nm[keep_e]
    W_int = np.rint(x).astype(np.int32)

    def _cvx_energy(dx_v: np.ndarray, d_v: np.ndarray, w_v: np.ndarray, is_n: np.ndarray) -> np.ndarray:
        r = dx_v - d_v
        e_std = w_v * np.abs(r)
        e_pos = np.where(r <= 1.0, w_v * r, w_v * (1.0 + float(gap2_mult) * (r - 1.0)))
        e_neg = np.where(r >= -1.0, float(merge_mult) * w_v * (-r), w_v * (float(merge_mult) + float(inv_mult) * (-r - 1.0)))
        return np.where(is_n, np.where(r >= 0.0, e_pos, e_neg), e_std)

    df = di_e.astype(np.float64)
    E0 = float(_cvx_energy((W_int[vi] - W_int[ui]).astype(np.float64), df, wi, nmi).sum())
    t_a = time.perf_counter() - t0
    if verbose:
        drop_pct = 100.0 * float(fib_drop.mean()) if n_fib > 0 else 0.0
        print(
            f"[SheetGraph Stage A] MST + Huber-IRLS in {t_a:.1f}s | nodes={n_tot:,} "
            f"edges={len(u_all):,} fib_drop={int(fib_drop.sum()):,}/{n_fib:,} ({drop_pct:.1f}%) | E0={E0:,.1f}",
            flush=True,
        )

    # Stage B: Multi-scale exact convex s-t Min-Cut
    t_b0 = time.perf_counter()
    sh_deg = np.bincount(ui[ui < n_sheets], minlength=n_sheets) + np.bincount(vi[vi < n_sheets], minlength=n_sheets)
    anc = int(np.argmax(sh_deg))
    S, T = n_tot, n_tot + 1
    deltas = [+4, -4, +2, -2] + [+1, -1] * int(mincut_passes)
    for step_idx, delta in enumerate(deltas):
        dx0 = (W_int[vi] - W_int[ui]).astype(np.float64)
        e00 = _cvx_energy(dx0, df, wi, nmi)
        e01 = _cvx_energy(dx0 + delta, df, wi, nmi)
        e10 = _cvx_energy(dx0 - delta, df, wi, nmi)
        cp = np.maximum(0.0, 0.5 * (e10 + e01 - 2.0 * e00))
        hd = 0.5 * (e10 - e01)
        uc = np.bincount(ui, weights=hd, minlength=n_tot) - np.bincount(vi, weights=hd, minlength=n_tot)
        uc[anc] += 1e7
        pos = np.flatnonzero(uc > 1e-5)
        neg = np.flatnonzero(uc < -1e-5)
        nzp = np.flatnonzero(cp > 1e-5)
        rg = np.concatenate([np.full(len(neg), S, dtype=np.int32), pos.astype(np.int32), ui[nzp], vi[nzp]])
        cg = np.concatenate([neg.astype(np.int32), np.full(len(pos), T, dtype=np.int32), vi[nzp], ui[nzp]])
        cgv = np.concatenate([
            np.clip(np.rint(-uc[neg] * 10.0), 1, _MAX_FLOW_CAP).astype(np.int32),
            np.clip(np.rint(uc[pos] * 10.0), 1, _MAX_FLOW_CAP).astype(np.int32),
            np.clip(np.rint(cp[nzp] * 10.0), 1, _MAX_FLOW_CAP).astype(np.int32),
            np.clip(np.rint(cp[nzp] * 10.0), 1, _MAX_FLOW_CAP).astype(np.int32),
        ])
        G = sp.coo_matrix((cgv, (rg, cg)), shape=(n_tot + 2, n_tot + 2)).tocsr()
        rf = maximum_flow(G, S, T)
        Rr = (G - rf.flow).tocsr()
        Rr.data = np.where(Rr.data > 0, Rr.data, 0)
        Rr.eliminate_zeros()
        ords = breadth_first_order(Rr, S, directed=True, return_predecessors=False)
        sn = ords[ords < n_tot]
        cur_E = float(e00.sum())
        if 0 < len(sn) < n_tot:
            Wc = W_int.copy()
            Wc[sn] += delta
            new_E = float(_cvx_energy((Wc[vi] - Wc[ui]).astype(np.float64), df, wi, nmi).sum())
            if new_E < cur_E - 1e-3:
                W_int = Wc
                if verbose:
                    print(f"    [MinCut {step_idx:2d} delta={delta:+d}] shifted={len(sn):,} E: {cur_E:,.1f} -> {new_E:,.1f}", flush=True)
                continue
        if verbose:
            print(f"    [MinCut {step_idx:2d} delta={delta:+d}] converged (E={cur_E:,.1f})", flush=True)
        if abs(delta) == 1 and step_idx >= 5:
            break

    W_n = (W_int[:n_sheets] - int(round(float(np.median(W_int[:n_sheets]))))).astype(np.int32)
    r_ov = np.abs(W_n[ov_v] - W_n[ov_u]) if len(ov_u) else np.zeros(1, dtype=np.int32)
    r_s0 = np.abs(W_n[s0_v] - W_n[s0_u] - s0_d) if len(s0_u) else np.zeros(1, dtype=np.int32)
    r_c = np.abs(W_n[cut_v] - W_n[cut_u] - cut_d) if len(cut_u) else np.zeros(1, dtype=np.int32)
    d_n = (W_n[nm_v] - W_n[nm_u]) if len(nm_u) else np.zeros(0, dtype=np.int32)
    r_f = np.abs(W_int[fib_v] - W_int[fib_u] - fib_d) if has_fib else np.zeros(1, dtype=np.int32)

    stats = {
        "n_sheets": int(n_sheets),
        "n_fib_stars": int(n_fib),
        "n_ov_edges": int(len(ov_u)),
        "n_cut_edges": int(len(cut_u)),
        "n_s0_edges": int(len(s0_u)),
        "n_intra_edges": int(len(nm_u)),
        "ov_exact_pct": float(100.0 * (r_ov == 0).mean()),
        "s0_exact_pct": float(100.0 * (r_s0 == 0).mean()),
        "cut_exact_pct": float(100.0 * (r_c == 0).mean()),
        "intra_exact_pct": float(100.0 * (d_n == nm_d).mean()) if len(d_n) else 100.0,
        "intra_merge_pct": float(100.0 * (d_n < nm_d).mean()) if len(d_n) else 0.0,
        "intra_inv_count": int((d_n < 0).sum()) if len(d_n) else 0,
        "intra_split_pct": float(100.0 * (d_n > nm_d).mean()) if len(d_n) else 0.0,
        "afv_exact_pct": float(100.0 * (r_f == 0).mean()) if has_fib else 0.0,
        "afv_drop_pct": float(100.0 * fib_drop.mean()) if n_fib > 0 else 0.0,
        "stage_a_s": float(t_a),
        "stage_b_s": float(time.perf_counter() - t_b0),
    }
    if verbose:
        print(
            f"[SheetGraph Solved ({stats['stage_b_s']:.1f}s MinCut)] "
            f"OV={stats['ov_exact_pct']:.2f}% SIDE0={stats['s0_exact_pct']:.2f}% CUT(+1)={stats['cut_exact_pct']:.2f}% | "
            f"INTRA exact={stats['intra_exact_pct']:.2f}% MERGE={stats['intra_merge_pct']:.2f}% (inv={stats['intra_inv_count']}) "
            f"SPLIT={stats['intra_split_pct']:.2f}% | AFV={stats['afv_exact_pct']:.2f}%",
            flush=True,
        )
    return W_n, fib_drop, stats


# ---------------------------------------------------------------------------
# Full-Volume Streaming Workers (fork-shared read-only state on Linux)
# ---------------------------------------------------------------------------

def _worker_step1_extract(items: list[tuple[int, tuple[int, int, int], tuple[int, int, int], tuple[bool, ...], int]]):
    from .infer_volume import _load_phase_tile

    phase_tile_dir: Path = _F_CTX["phase_tile_dir"]
    cache_tiles_dir: Path = _F_CTX["cache_tiles_dir"]
    q_path: Path | None = _F_CTX["q_path"]
    q_arr = open_zarr(str(q_path), threads=1) if (q_path is not None and q_path.exists()) else None
    uy_arr: np.ndarray | None = _F_CTX["uy_arr"]
    ux_arr: np.ndarray | None = _F_CTX["ux_arr"]
    uy_i_arr: np.ndarray | None = _F_CTX["uy_i_arr"]
    ux_i_arr: np.ndarray | None = _F_CTX["ux_i_arr"]
    b_trim: int = _F_CTX["border_trim"]
    out_shape: tuple[int, int, int] = _F_CTX["out_shape"]
    D, H, W = out_shape

    results = []
    for tid, po, pvs, tf, sgn in items:
        oz, oy, ox = po
        vd, vh, vw = pvs
        iz0 = max(oz + (b_trim if tf[0] else 0), 0)
        iz1 = min(oz + vd - (b_trim if tf[1] else 0), D)
        iy0 = max(oy + (b_trim if tf[2] else 0), 0)
        iy1 = min(oy + vh - (b_trim if tf[3] else 0), H)
        ix0 = max(ox + (b_trim if tf[4] else 0), 0)
        ix1 = min(ox + vw - (b_trim if tf[5] else 0), W)
        if iz0 >= iz1 or iy0 >= iy1 or ix0 >= ix1:
            continue
        # A selected tile that yields no nodes still owns its inner box: the caller must clear
        # any older phase there instead of leaving it behind (lnid == 0 marks it).
        empty_rec = (tid, oz, oy, ox, vd, vh, vw, tf, iz0, iz1, iy0, iy1, ix0, ix1, 0, [], True)

        phi96, band96, fg96 = _load_phase_tile(phase_tile_dir / f"t{tid:07d}.bin")
        # Saved tiles are padded to the full tile size; keep only the valid extent so a tile
        # clipped by the bbox or the volume edge lines up with its Q read below.
        phi96, band96, fg96 = phi96[:vd, :vh, :vw], band96[:vd, :vh, :vw], fg96[:vd, :vh, :vw]
        u_full = float(sgn) * phi96
        if q_arr is not None:
            q5_tile = np.asarray(q_arr[:, oz : oz + vd, oy : oy + vh, ox : ox + vw])
        else:
            q5_tile = None
        qa_full = compute_tile_q_align(u_full, q5_tile)
        rfrac, r_ok = _tile_ridge_frac_ok(u_full, band96, fg96, qa_full, border_trim=b_trim)
        u_full = u_full + rfrac

        sl = (slice(iz0 - oz, iz1 - oz), slice(iy0 - oy, iy1 - oy), slice(ix0 - ox, ix1 - ox))
        u_sub = u_full[sl].copy()
        qa_sub = qa_full[sl].copy()
        fg_sub = fg96[sl].copy()
        if int(fg_sub.sum()) < 40:
            results.append(empty_rec)
            continue

        sd_sub = np.zeros(u_sub.shape, dtype=np.uint8)
        if uy_arr is not None and ux_arr is not None and uy_i_arr is not None and ux_i_arr is not None:
            dz_l = iz1 - iz0
            uy_min, uy_max = float(uy_arr[iz0:iz1].min()), float(uy_arr[iz0:iz1].max())
            ux_min, ux_max = float(ux_arr[iz0:iz1].min()), float(ux_arr[iz0:iz1].max())
            near_umb = (iy1 >= uy_min - 20.0) and (iy0 <= uy_max + 20.0) and (ix1 >= ux_min - 20.0) and (ix0 <= ux_max + 20.0)
            if ix1 > int(ux_i_arr[iz0:iz1].min()):
                ys_g = np.arange(iy0, iy1, dtype=np.int32)[:, None]
                xs_g = np.arange(ix0, ix1, dtype=np.int32)[None, :]
                for lz in range(dz_l):
                    kz = iz0 + lz
                    uy_i, ux_i = int(uy_i_arr[kz]), int(ux_i_arr[kz])
                    if ix1 > ux_i:
                        sd_sub[lz] = np.where(xs_g >= ux_i, np.where(ys_g < uy_i, 1, 2), 0)
            if near_umb:
                ys_f = np.arange(iy0, iy1, dtype=np.float32)[:, None]
                xs_f = np.arange(ix0, ix1, dtype=np.float32)[None, :]
                for lz in range(dz_l):
                    kz = iz0 + lz
                    fg_sub[lz] &= ((ys_f - uy_arr[kz]) ** 2 + (xs_f - ux_arr[kz]) ** 2) >= 324.0
        if int(fg_sub.sum()) < 40:
            results.append(empty_rec)
            continue

        nid_sub, lnid, l_edges = extract_tile_sheet_branches(u_sub, qa_sub, fg_sub, sd_sub)
        if lnid == 0:
            results.append(empty_rec)
            continue
        _save_cache_tile(cache_tiles_dir / f"t{tid:07d}.sgt", u_sub, qa_sub, nid_sub)
        results.append((tid, oz, oy, ox, vd, vh, vw, tf, iz0, iz1, iy0, iy1, ix0, ix1, lnid, l_edges, r_ok))
    return results


def _worker_step2_overlaps(i_sub: list[int]):
    cache_tiles_dir: Path = _F_CTX["cache_tiles_dir"]
    tiles_meta = _F_CTX["tiles_meta"]
    adj_j = _F_CTX["adj_j"]
    local_ov: dict[tuple[int, int], list[Any]] = {}
    pair_stats: dict[tuple[int, int], list[int]] = {}

    for i in i_sub:
        tm1 = tiles_meta[i]
        tid1, za1, zb1, ya1, yb1, xa1, xb1, off1 = tm1[0], tm1[8], tm1[9], tm1[10], tm1[11], tm1[12], tm1[13], tm1[14]
        u1, q1, n1 = _load_cache_tile(cache_tiles_dir / f"t{tid1:07d}.sgt")
        for j in adj_j[i]:
            tm2 = tiles_meta[j]
            tid2, za2, zb2, ya2, yb2, xa2, xb2, off2 = tm2[0], tm2[8], tm2[9], tm2[10], tm2[11], tm2[12], tm2[13], tm2[14]
            oz0, oz1 = max(za1, za2), min(zb1, zb2)
            oy0, oy1 = max(ya1, ya2), min(yb1, yb2)
            ox0, ox1 = max(xa1, xa2), min(xb1, xb2)
            if oz0 >= oz1 or oy0 >= oy1 or ox0 >= ox1:
                continue
            u2, q2, n2 = _load_cache_tile(cache_tiles_dir / f"t{tid2:07d}.sgt")
            s1 = (slice(oz0 - za1, oz1 - za1), slice(oy0 - ya1, oy1 - ya1), slice(ox0 - xa1, ox1 - xa1))
            s2 = (slice(oz0 - za2, oz1 - za2), slice(oy0 - ya2, oy1 - ya2), slice(ox0 - xa2, ox1 - xa2))
            edges = match_tile_overlap_sheets(
                n1[s1], u1[s1], q1[s1], off1,
                n2[s2], u2[s2], q2[s2], off2,
                is_z_overlap=(za1 != za2),
            )
            shared = int(np.count_nonzero((n1[s1] >= 0) & (n2[s2] >= 0)))
            pair_stats[(tid1, tid2)] = [shared, len(edges)]
            for u_e, v_e, ew, ci in edges:
                k_e = (u_e, v_e)
                rec = local_ov.get(k_e)
                if rec is None:
                    local_ov[k_e] = [ew, ci]
                else:
                    rec[0] += ew
                    rec[1] += ci
    return local_ov, pair_stats


def _worker_afv_band_fill(sub_band: tuple[int, int]):
    za_sub, zb_sub = sub_band
    za_b: int = _F_CTX["band_z0"]
    zb_b: int = _F_CTX["band_z1"]
    H, W = _F_CTX["out_shape"][1], _F_CTX["out_shape"][2]
    b_trim: int = _F_CTX["border_trim"]
    ov_half: int = _F_CTX["ov_half"]
    cache_tiles_dir: Path = _F_CTX["cache_tiles_dir"]
    band_dir: Path = _F_CTX["band_dir"]
    btiles = _F_CTX["band_tiles"]

    db_full = zb_b - za_b
    db = zb_sub - za_sub
    mm_bnid = np.memmap(band_dir / "bnid.i32", dtype=np.int32, mode="r+", shape=(db_full, H, W))
    mm_bu = np.memmap(band_dir / "bu.i16", dtype=np.int16, mode="r+", shape=(db_full, H, W))
    mm_bqa = np.memmap(band_dir / "bqa.u8", dtype=np.uint8, mode="r+", shape=(db_full, H, W))
    mm_bg = np.memmap(band_dir / "bg.i16", dtype=np.int16, mode="r+", shape=(db_full, H, W, 3))

    bn = np.full((db, H, W), -1, dtype=np.int32)
    bs = np.zeros((db, H, W), dtype=np.float32)
    bu = np.zeros((db, H, W), dtype=np.int16)
    bqa = np.zeros((db, H, W), dtype=np.uint8)
    bg = np.zeros((db, H, W, 3), dtype=np.int16)

    for tm in btiles:
        tid, oz, oy, ox, vd, vh, vw, tf, iz0, iz1, iy0, iy1, ix0, ix1, off, _ = tm
        oz0, oz1 = max(iz0, za_sub), min(iz1, zb_sub)
        if oz0 >= oz1:
            continue
        u_t, q_t, n_t = _load_cache_tile(cache_tiles_dir / f"t{tid:07d}.sgt")
        gz_t, gy_t, gx_t = _gradient3(u_t)
        sl_z = slice(oz0 - iz0, oz1 - iz0)
        n1 = n_t[sl_z]
        u1 = u_t[sl_z]
        q1 = q_t[sl_z]
        wt_z = axis_taper(vd, tf[0], tf[1], b_trim, ov_half)[oz0 - oz : oz1 - oz]
        wt_y = axis_taper(vh, tf[2], tf[3], b_trim, ov_half)[iy0 - oy : iy1 - oy]
        wt_x = axis_taper(vw, tf[4], tf[5], b_trim, ov_half)[ix0 - ox : ix1 - ox]
        w1 = wt_z[:, None, None] * wt_y[None, :, None] * wt_x[None, None, :]
        sc = np.where(n1 >= 0, (w1 + 1e-4) * (q1 * q1), 0.0)
        sl_b = (slice(oz0 - za_sub, oz1 - za_sub), slice(iy0, iy1), slice(ix0, ix1))
        cur = bs[sl_b]
        bt = sc > cur
        if not bt.any():
            continue
        bs[sl_b] = np.where(bt, sc, cur)
        bn[sl_b] = np.where(bt, n1.astype(np.int32) + off, bn[sl_b])
        bu[sl_b] = np.where(bt, np.clip(np.rint(u1 * 256.0), -32760, 32760).astype(np.int16), bu[sl_b])
        bqa[sl_b] = np.where(bt, np.clip(np.rint(q1 * 255.0), 0, 255).astype(np.uint8), bqa[sl_b])
        bg[sl_b + (0,)] = np.where(bt, np.clip(np.rint(gz_t[sl_z] * 4096.0), -32760, 32760).astype(np.int16), bg[sl_b + (0,)])
        bg[sl_b + (1,)] = np.where(bt, np.clip(np.rint(gy_t[sl_z] * 4096.0), -32760, 32760).astype(np.int16), bg[sl_b + (1,)])
        bg[sl_b + (2,)] = np.where(bt, np.clip(np.rint(gx_t[sl_z] * 4096.0), -32760, 32760).astype(np.int16), bg[sl_b + (2,)])

    sl_out = slice(za_sub - za_b, zb_sub - za_b)
    mm_bnid[sl_out] = bn
    mm_bu[sl_out] = bu
    mm_bqa[sl_out] = bqa
    mm_bg[sl_out] = bg
    return db


def _worker_afv_band_attach(rows_chunk: list[tuple[int, str]]):
    za_b: int = _F_CTX["band_z0"]
    zb_b: int = _F_CTX["band_z1"]
    db = zb_b - za_b
    H, W = _F_CTX["out_shape"][1], _F_CTX["out_shape"][2]
    band_dir: Path = _F_CTX["band_dir"]
    afv_path: str = _F_CTX["afv_path"]
    uy_i_arr: np.ndarray | None = _F_CTX["uy_i_arr"]
    ux_i_arr: np.ndarray | None = _F_CTX["ux_i_arr"]
    has_q: bool = _F_CTX["has_q_band"]

    mm_bnid = np.memmap(band_dir / "bnid.i32", dtype=np.int32, mode="r", shape=(db, H, W))
    mm_bu = np.memmap(band_dir / "bu.i16", dtype=np.int16, mode="r", shape=(db, H, W))
    mm_bqa = np.memmap(band_dir / "bqa.u8", dtype=np.uint8, mode="r", shape=(db, H, W))
    mm_bg = np.memmap(band_dir / "bg.i16", dtype=np.int16, mode="r", shape=(db, H, W, 3))
    mm_Q = np.memmap(band_dir / "Q.i8", dtype=np.int8, mode="r", shape=(5, db, H, W)) if has_q else None

    con = sqlite3.connect(f"file:{afv_path}?mode=ro", uri=True)
    out_stars: list[tuple[int, list[tuple[int, int, int]]]] = []
    for fid, fam in rows_chunk:
        is_v = 1 if fam == "V" else 0
        blobs = con.execute(
            "SELECT points FROM blocks WHERE fiber_id=? ORDER BY first_segment",
            (int(fid),),
        ).fetchall()
        if not blobs:
            continue
        pts_raw = np.vstack([np.frombuffer(b[0], dtype=np.float64).reshape(-1, 3) for b in blobs])[::2]
        zl = ((pts_raw[:, 2] - 3.5) * 0.125 - za_b).astype(np.float32)
        yl = ((pts_raw[:, 1] - 3.5) * 0.125).astype(np.float32)
        xl = ((pts_raw[:, 0] - 3.5) * 0.125).astype(np.float32)
        inb = (zl >= 1.5) & (zl < db - 1.5) & (yl >= 1.5) & (yl < H - 1.5) & (xl >= 1.5) & (xl < W - 1.5)
        if int(inb.sum()) < 6:
            continue
        zl, yl, xl = zl[inb], yl[inb], xl[inb]
        pts = np.stack([zl, yl, xl], axis=-1)
        zi_p, yi_p, xi_p = np.rint(zl).astype(int), np.rint(yl).astype(int), np.rint(xl).astype(int)
        gv = mm_bg[zi_p, yi_p, xi_p].astype(np.float32) / 4096.0
        gz, gy, gx = gv[:, 0], gv[:, 1], gv[:, 2]
        gmag = np.sqrt(gz * gz + gy * gy + gx * gx)
        if mm_Q is not None:
            q5 = mm_Q[:, zi_p, yi_p, xi_p].astype(np.float32) / 127.0
            ev = q_principal_evec(q5)
            sgn = np.where(ev[:, 0] * gz + ev[:, 1] * gy + ev[:, 2] * gx >= 0.0, 1.0, -1.0)
            gnz, gny, gnx = ev[:, 0] * sgn, ev[:, 1] * sgn, ev[:, 2] * sgn
        else:
            inv_g = 1.0 / np.maximum(gmag, 1e-5)
            gnz, gny, gnx = gz * inv_g, gy * inv_g, gx * inv_g

        tang = np.zeros_like(pts)
        tang[1:-1] = pts[2:] - pts[:-2]
        tang[0] = pts[1] - pts[0]
        tang[-1] = pts[-1] - pts[-2]
        tang /= np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-6)
        qa_p = mm_bqa[zi_p, yi_p, xi_p].astype(np.float32) / 255.0
        bad_pt = (np.abs(tang[:, 0] * gnz + tang[:, 1] * gny + tang[:, 2] * gnx) > 0.35) | (gmag < 0.04) | (qa_p < 0.50)

        if is_v:
            sl = np.clip(0.4138 / np.maximum(gmag, 0.08), 0.5, 4.5)
            zs_f = np.clip(zl + sl * gnz, 0, db - 1)
            ys_f = np.clip(yl + sl * gny, 0, H - 1)
            xs_f = np.clip(xl + sl * gnx, 0, W - 1)
        else:
            zs_f, ys_f, xs_f = zl, yl, xl
        zs_i, ys_i, xs_i = np.rint(zs_f).astype(int), np.rint(ys_f).astype(int), np.rint(xs_f).astype(int)

        if uy_i_arr is not None and ux_i_arr is not None:
            zg_i = np.clip(zs_i + za_b, 0, len(uy_i_arr) - 1)
            uy_s = uy_i_arr[zg_i].astype(np.float32) - 0.5
            ux_s = ux_i_arr[zg_i].astype(np.float32)
            c_dn = (ys_i[:-1] < uy_s[:-1]) & (ys_i[1:] >= uy_s[1:]) & (0.5 * (xs_i[:-1] + xs_i[1:]) >= 0.5 * (ux_s[:-1] + ux_s[1:]))
            c_up = (ys_i[:-1] >= uy_s[:-1]) & (ys_i[1:] < uy_s[1:]) & (0.5 * (xs_i[:-1] + xs_i[1:]) >= 0.5 * (ux_s[:-1] + ux_s[1:]))
            cum_c = np.concatenate([[0], np.cumsum(np.where(c_up, 1, 0) - np.where(c_dn, 1, 0))]).astype(np.int32)
        else:
            cum_c = np.zeros(len(zs_i), dtype=np.int32)

        cut = (np.linalg.norm(np.diff(pts, axis=0), axis=-1) > 6.0) | bad_pt[:-1] | bad_pt[1:]
        nids = mm_bnid[zs_i, ys_i, xs_i]
        us_f = mm_bu[zs_i, ys_i, xs_i].astype(np.float32) / 256.0
        qa_s = mm_bqa[zs_i, ys_i, xs_i].astype(np.float32) / 255.0
        frac = np.abs(us_f - np.rint(us_f))
        ok = (~bad_pt) & (nids >= 0) & (qa_s >= 0.65) & (frac <= (0.28 if is_v else 0.32))
        for seg_i in np.split(np.arange(len(zl)), np.flatnonzero(cut) + 1):
            oki = seg_i[ok[seg_i]]
            if len(oki) < 5:
                continue
            # Window long fibers into ~160-pt (~4mm, 2-4 tiles) chunks with 25% overlap so a local
            # kollesis/drift only drops one local chunk while keeping global star count lean!
            win, step = 160, 120
            starts = [0] if len(oki) <= win else list(range(0, len(oki) - 24, step))
            for st_i in starts:
                sub = oki[st_i : st_i + win]
                if len(sub) < 5:
                    continue
                ps = nids[sub]
                cs = cum_c[sub] - int(cum_c[sub[0]])
                rec: dict[tuple[int, int], int] = {}
                for pv, cv_i in zip(ps.tolist(), cs.tolist()):
                    rec[(pv, cv_i)] = rec.get((pv, cv_i), 0) + 1
                kept = [(pk, ck, min(c, 25)) for (pk, ck), c in rec.items() if c >= 3]
                if len(kept) >= 2:
                    out_stars.append((is_v, kept))
    con.close()
    return out_stars


def _stored_z_block(phase_zarr_path: Path) -> int:
    """Z extent of one stored object: the shard of a sharded v3 array, else the chunk."""
    raw = ObjectStore(str(phase_zarr_path)).read("zarr.json")
    if raw is not None:
        # A sharded v3 array stores whole shards: its chunk_grid is the shard, `chunks` the inner chunk.
        shape = json.loads(raw).get("chunk_grid", {}).get("configuration", {}).get("chunk_shape")
        if shape:
            return int(shape[0])
    return int(ZarrWriter.open(str(phase_zarr_path)).chunks[0])


def _worker_step5_write_zchunk(cz: int) -> int:
    """Reconstruct and write one full Z-chunk row `[cz*cs, min(D, (cz+1)*cs))` directly into ZarrWriter."""
    cs: int = _F_CTX["chunk_size"]
    D, H, W = _F_CTX["out_shape"]
    za_b = cz * cs
    zb_b = min(D, za_b + cs)
    db = zb_b - za_b
    b_trim: int = _F_CTX["border_trim"]
    ov_half: int = _F_CTX["ov_half"]
    cache_tiles_dir: Path = _F_CTX["cache_tiles_dir"]
    phase_zarr_path: str = _F_CTX["phase_zarr_path"]
    phase_dtype: str = _F_CTX["phase_dtype"]
    W_n: np.ndarray = _F_CTX["W_n"]
    n_trust: np.ndarray = _F_CTX["n_trust"]
    btiles = _F_CTX["zchunk_tiles"][cz]
    dest_was_new: bool = _F_CTX.get("dest_was_new", True)
    if not btiles:
        return 0

    # Process in 4x4 XY super-blocks (1024x1024) to keep per-worker RAM tiny (~1.2 GB)
    z_phase = ZarrWriter.open(phase_zarr_path, skip_empty=True)
    y_step = max(cs, ((1024 + cs - 1) // cs) * cs)
    x_step = y_step
    n_written = 0

    for y0_s in range(0, H, y_step):
        y1_s = min(H, y0_s + y_step)
        for x0_s in range(0, W, x_step):
            x1_s = min(W, x0_s + x_step)
            sub_tiles = [
                tm for tm in btiles
                if max(tm[10], y0_s) < min(tm[11], y1_s) and max(tm[12], x0_s) < min(tm[13], x1_s)
            ]
            if not sub_tiles:
                continue
            dh, dw = y1_s - y0_s, x1_s - x0_s
            pb = np.zeros((db, dh, dw), dtype=np.float32)
            wb = np.zeros((db, dh, dw), dtype=np.float32)
            # Voxels this rebuild owns: the inner boxes of its tiles, empty ones included.
            cov = None if dest_was_new else np.zeros((db, dh, dw), dtype=bool)
            # Load intersecting tile crops once into local list for both passes
            loaded = []
            for tm in sub_tiles:
                tid, oz, oy, ox, vd, vh, vw, tf, iz0, iz1, iy0, iy1, ix0, ix1, off, lnid_t = tm
                oz0, oz1 = max(iz0, za_b), min(iz1, zb_b)
                oy0, oy1 = max(iy0, y0_s), min(iy1, y1_s)
                ox0, ox1 = max(ix0, x0_s), min(ix1, x1_s)
                if oz0 >= oz1 or oy0 >= oy1 or ox0 >= ox1:
                    continue
                if cov is not None:
                    cov[oz0 - za_b:oz1 - za_b, oy0 - y0_s:oy1 - y0_s, ox0 - x0_s:ox1 - x0_s] = True
                if lnid_t == 0:
                    continue  # no nodes: only the coverage above (stale phase is cleared)
                u_t, q_t, n_t = _load_cache_tile(cache_tiles_dir / f"t{tid:07d}.sgt")
                sl_t = (slice(oz0 - iz0, oz1 - iz0), slice(oy0 - iy0, oy1 - iy0), slice(ox0 - ix0, ox1 - ix0))
                n1 = n_t[sl_t]
                m = n1 >= 0
                if not m.any():
                    continue
                u1 = u_t[sl_t]
                q1 = q_t[sl_t]
                gnid = np.maximum(n1.astype(np.int32) + off, 0)
                pt = np.where(m, W_n[gnid].astype(np.float32) + (u1 - np.rint(u1)), 0.0)
                wt_z = axis_taper(vd, tf[0], tf[1], b_trim, ov_half)[oz0 - oz : oz1 - oz]
                wt_y = axis_taper(vh, tf[2], tf[3], b_trim, ov_half)[oy0 - oy : oy1 - oy]
                wt_x = axis_taper(vw, tf[4], tf[5], b_trim, ov_half)[ox0 - ox : ox1 - ox]
                w1 = wt_z[:, None, None] * wt_y[None, :, None] * wt_x[None, None, :]
                sc = np.where(m, (w1 + 1e-4) * (q1 * q1) * np.maximum(n_trust[gnid], 0.02), 0.0)
                sl_b = (slice(oz0 - za_b, oz1 - za_b), slice(oy0 - y0_s, oy1 - y0_s), slice(ox0 - x0_s, ox1 - x0_s))
                cur = wb[sl_b]
                bt = sc > cur
                wb[sl_b] = np.where(bt, sc, cur)
                pb[sl_b] = np.where(bt, pt, pb[sl_b])
                loaded.append((sl_b, m, pt, sc))

            if not loaded and (cov is None or not cov.any()):
                continue
            pn = np.zeros((db, dh, dw), dtype=np.float32)
            wd = np.zeros((db, dh, dw), dtype=np.float32)
            for sl_b, m, pt, sc in loaded:
                inl = m & (np.abs(pt - pb[sl_b]) < 0.35)
                sc_in = np.where(inl, sc, 0.0)
                pn[sl_b] += pt * sc_in
                wd[sl_b] += sc_in

            out = np.where(wd > 0.0, pn / np.maximum(wd, 1e-8), 0.0).astype(
                np.float16 if phase_dtype == "float16" else np.float32
            )
            # Write chunk-aligned (cs, cs, cs) sub-chunks cleanly
            for cy0 in range(0, dh, cs):
                cy1 = min(dh, cy0 + cs)
                for cx0 in range(0, dw, cs):
                    cx1 = min(dw, cx0 + cs)
                    chunk = out[:, cy0:cy1, cx0:cx1]
                    region = (slice(za_b, zb_b), slice(y0_s + cy0, y0_s + cy1), slice(x0_s + cx0, x0_s + cx1))
                    if cov is not None:
                        # Existing destination: zeros are written too (an all-zero chunk is removed),
                        # so no stale chunk survives inside the rebuilt tiles; voxels outside them stay.
                        cov_c = cov[:, cy0:cy1, cx0:cx1]
                        if not cov_c.any():
                            continue
                        old = np.asarray(z_phase[region])
                        chunk = np.where(cov_c, chunk, old).astype(old.dtype)
                        if np.array_equal(chunk, old, equal_nan=True):
                            continue
                    elif not np.any(chunk != 0):
                        continue
                    z_phase[region] = chunk
                    n_written += 1
    return n_written


def reconstruct_sheet_graph_phase_zarr(
    specs: list[Any],
    sync: dict[str, Any],
    phase_tile_dir: Path,
    q_zarr_path: Path | None,
    phase_zarr_path: Path,
    *,
    vol_shape: tuple[int, int, int],
    side: int = 192,
    overlap: int = 38,
    chunk_size: int = 128,
    phase_dtype: str = "float32",
    umbilicus_yx: tuple[float, float] | list[list[float]] | None = None,
    afv_path: str | Path | None = None,
    work_dir: str | Path | None = None,
    workers: int = 16,
    border_trim: int = 5,
    merge_mult: float = 4.5,
    keep_work_dir: bool = False,
) -> dict[str, Any]:
    """Run full-volume pure-unblended 3-side convex sheet-graph sync and write `fields.zarr/phase`."""
    from .infer_volume import _eval_umbilicus_at_z, _half_tile_geom

    t0 = time.perf_counter()
    check_sheet_graph_overlap(side, overlap, border_trim)
    # Cover the grid inference allocates (ceil of half the volume). An existing destination of the
    # older floor shape is refused: it cannot hold the last plane and would drop it silently.
    half_dn = tuple(int(v) // 2 for v in vol_shape)
    half_up = tuple((int(v) + 1) // 2 for v in vol_shape)
    out_shape = half_up
    ov_half = max(4, int(overlap) // 2)
    if (phase_zarr_path / ".zarray").is_file() or (phase_zarr_path / "zarr.json").is_file():
        ex_shape = tuple(int(v) for v in ZarrWriter.open(str(phase_zarr_path)).shape)
        if len(ex_shape) != 3 or any(e not in (o, u) for e, o, u in zip(ex_shape, half_dn, half_up)):
            raise ValueError(
                f"{phase_zarr_path} has shape {ex_shape}, but the half-resolution phase for volume "
                f"{tuple(vol_shape)} is {half_up}; refusing to write into it"
            )
        out_shape = ex_shape
    elif phase_zarr_path.is_dir() and any(phase_zarr_path.iterdir()):
        raise ValueError(
            f"{phase_zarr_path} is a non-empty folder (a zarr group or other data), not a phase array; "
            "refusing to overwrite it. "
            "Give --out-phase-zarr a path of its own (for example fields.zarr/phase)"
        )
    D, H, W = out_shape
    stride_half = max(1, (int(side) - int(overlap)) // 2)

    umb_use = umbilicus_yx if umbilicus_yx is not None else sync.get("umbilicus_curve")
    if umb_use is not None:
        uy_arr = np.empty(D, dtype=np.float32)
        ux_arr = np.empty(D, dtype=np.float32)
        uy_i_arr = np.empty(D, dtype=np.int32)
        ux_i_arr = np.empty(D, dtype=np.int32)
        for kz in range(D):
            ul = _eval_umbilicus_at_z(umb_use, float(kz), coord_scale=0.5)
            uy_arr[kz], ux_arr[kz] = float(ul[0]), float(ul[1])
            uy_i_arr[kz], ux_i_arr[kz] = int(round(uy_arr[kz])), int(round(ux_arr[kz]))
    else:
        uy_arr = ux_arr = uy_i_arr = ux_i_arr = None

    signs_map = sync.get("signs", {})
    active_ids = set(int(x) for x in sync.get("active_tile_ids", []))
    active_specs = [
        sp_i for sp_i in specs
        if (not active_ids or sp_i.idx in active_ids) and (phase_tile_dir / f"t{sp_i.idx:07d}.bin").is_file()
    ]
    if not active_specs:
        raise RuntimeError(f"No active phase tiles found in {phase_tile_dir}")
    if out_shape != half_up:
        # Older floor-shaped destination: fine for tiles inside it, refused for any tile that reaches the
        # last plane it cannot hold (that plane would be dropped silently).
        for sp_i in active_specs:
            po_f, pvs_f = _half_tile_geom(sp_i)
            if any(po_f[a] + pvs_f[a] > out_shape[a] for a in range(3)):
                raise ValueError(
                    f"{phase_zarr_path} has the older floor shape {out_shape}, but the half-resolution phase "
                    f"for volume {tuple(vol_shape)} is {half_up} and tile {sp_i.idx} reaches past it: writing "
                    "would silently drop the last plane. Rebuild into a new --out-phase-zarr, or re-run "
                    "inference to allocate the full grid"
                )

    # Determine overlapping face flags per tile: ONLY trim faces with an actual active neighbor tile!
    grid_set = {sp_i.grid_zyx for sp_i in active_specs}
    step1_items = []
    for sp_i in active_specs:
        po, pvs = _half_tile_geom(sp_i)
        gz, gy, gx = sp_i.grid_zyx
        tf = (
            (gz - 1, gy, gx) in grid_set,
            (gz + 1, gy, gx) in grid_set,
            (gz, gy - 1, gx) in grid_set,
            (gz, gy + 1, gx) in grid_set,
            (gz, gy, gx - 1) in grid_set,
            (gz, gy, gx + 1) in grid_set,
        )
        sgn = int(signs_map.get(str(sp_i.idx), 1))
        step1_items.append((int(sp_i.idx), po, pvs, tf, sgn))

    # Choose work directory (prefer /dev/shm on Linux when plenty of space is free)
    if work_dir is not None:
        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
    elif sys.platform.startswith("linux") and Path("/dev/shm").is_dir():
        wdir = Path(tempfile.mkdtemp(prefix="sheet_graph_sync_", dir="/dev/shm"))
    else:
        wdir = Path(tempfile.mkdtemp(prefix="sheet_graph_sync_"))
    cache_tiles_dir = wdir / "tiles"
    cache_tiles_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[SheetGraph] Starting full-volume sync: shape={out_shape} tiles={len(step1_items):,} "
        f"workers={workers} afv={afv_path} work_dir={wdir}",
        flush=True,
    )

    ctx = _mp_context()
    n_w = max(1, int(workers))

    def _run_pool(fn, chunks):
        if n_w == 1 or ctx is None:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_w) as ex:
                return list(ex.map(fn, chunks))
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as ex:
            return list(ex.map(fn, chunks))

    try:
        # ---- STEP 1: Extract 3-side sheet-branch nodes per tile ----
        t1 = time.perf_counter()
        _F_CTX.clear()
        _F_CTX.update({
            "phase_tile_dir": phase_tile_dir,
            "cache_tiles_dir": cache_tiles_dir,
            "q_path": q_zarr_path,
            "uy_arr": uy_arr,
            "ux_arr": ux_arr,
            "uy_i_arr": uy_i_arr,
            "ux_i_arr": ux_i_arr,
            "border_trim": int(border_trim),
            "ov_half": ov_half,
            "out_shape": out_shape,
        })
        item_chunks = [step1_items[k::n_w] for k in range(n_w)]
        tiles_meta: list[tuple[Any, ...]] = []
        intra_edges: list[tuple[int, int, int, float, int]] = []
        nid_cnt = 0
        ridge_unaligned: list[int] = []
        empty_meta: list[tuple[Any, ...]] = []
        for res_list in _run_pool(_worker_step1_extract, item_chunks):
            for res in res_list:
                tid, oz, oy, ox, vd, vh, vw, tf, iz0, iz1, iy0, iy1, ix0, ix1, lnid, ledges, r_ok = res
                if lnid == 0:
                    empty_meta.append((tid, oz, oy, ox, vd, vh, vw, tf, iz0, iz1, iy0, iy1, ix0, ix1, 0, 0))
                    continue
                if not r_ok:
                    ridge_unaligned.append(int(tid))
                for u_i, v_i, d_i, w_i, tp_i in ledges:
                    intra_edges.append((u_i + nid_cnt, v_i + nid_cnt, d_i, w_i, tp_i))
                tiles_meta.append((tid, oz, oy, ox, vd, vh, vw, tf, iz0, iz1, iy0, iy1, ix0, ix1, nid_cnt, lnid))
                nid_cnt += lnid
        N = nid_cnt
        print(
            f"[SheetGraph Step 1] {len(tiles_meta):,} tiles -> {N:,} sheet-branch nodes, "
            f"{len(intra_edges):,} intra-tile edges in {time.perf_counter()-t1:.1f}s",
            flush=True,
        )
        if empty_meta:
            print(
                f"[SheetGraph Step 1] WARNING: {len(empty_meta):,} selected tiles produced no sheet nodes "
                f"(too little foreground), e.g. tile ids {sorted(int(m[0]) for m in empty_meta)[:8]}; "
                "phase inside their boxes is cleared in an existing destination",
                flush=True,
            )
        if ridge_unaligned:
            print(
                f"[SheetGraph Step 1] WARNING: {len(ridge_unaligned):,} tiles kept a fractional winding offset "
                f"(too few band samples to align phase to the ridges), e.g. tile ids {sorted(ridge_unaligned)[:8]}",
                flush=True,
            )

        # ---- STEP 2: O(N) spatial-grid overlap sheet matching ----
        t2 = time.perf_counter()
        grid: dict[tuple[int, int, int], list[int]] = {}
        for idx, tm in enumerate(tiles_meta):
            iz0, iz1, iy0, iy1, ix0, ix1 = tm[8], tm[9], tm[10], tm[11], tm[12], tm[13]
            for bz in range(iz0 // stride_half, (iz1 - 1) // stride_half + 1):
                for by in range(iy0 // stride_half, (iy1 - 1) // stride_half + 1):
                    for bx in range(ix0 // stride_half, (ix1 - 1) // stride_half + 1):
                        grid.setdefault((bz, by, bx), []).append(idx)
        pair_set: set[tuple[int, int]] = set()
        for cell_list in grid.values():
            m_c = len(cell_list)
            for a_i in range(m_c):
                ia = cell_list[a_i]
                for b_i in range(a_i + 1, m_c):
                    ib = cell_list[b_i]
                    pair_set.add((ia, ib) if ia < ib else (ib, ia))
        adj_j: dict[int, list[int]] = {}
        n_pairs = 0
        for i, j in pair_set:
            t_i, t_j = tiles_meta[i], tiles_meta[j]
            if (
                max(t_i[8], t_j[8]) < min(t_i[9], t_j[9])
                and max(t_i[10], t_j[10]) < min(t_i[11], t_j[11])
                and max(t_i[12], t_j[12]) < min(t_i[13], t_j[13])
            ):
                adj_j.setdefault(i, []).append(j)
                n_pairs += 1
        i_keys = sorted(adj_j.keys())
        _F_CTX["tiles_meta"] = tiles_meta
        _F_CTX["adj_j"] = adj_j
        ov_edges: dict[tuple[int, int], list[Any]] = {}
        i_chunks = [i_keys[k::n_w] for k in range(n_w)]
        pair_stats_all: dict[tuple[int, int], list[int]] = {}
        for loc, pst in _run_pool(_worker_step2_overlaps, i_chunks):
            pair_stats_all.update(pst)
            for k_e, val in loc.items():
                rec = ov_edges.get(k_e)
                if rec is None:
                    ov_edges[k_e] = val
                else:
                    rec[0] += val[0]
                    rec[1] += val[1]
        del _F_CTX["adj_j"], pair_set, grid
        # A neighbouring pair whose overlap holds sheet nodes on both sides but produced no matching
        # edge cannot be tied together: the two tiles may sit a winding apart.
        unmatched_pairs = sorted(k for k, (sh, ne) in pair_stats_all.items() if sh > 0 and ne == 0)
        unlinked = 0
        untied_tiles: set[int] = set()
        if unmatched_pairs:
            # Tiles that are neighbours (share sheet nodes) form groups; matched pairs link tiles inside a group.
            # A pair with no direct edge is harmless while the tiles are linked through others.
            def _groups(pairs):
                par: dict[int, int] = {}

                def find(a):
                    par.setdefault(a, a)
                    while par[a] != a:
                        par[a] = par[par[a]]
                        a = par[a]
                    return a

                for a, b in pairs:
                    par[find(a)] = find(b)
                return {a: find(a) for a in list(par)}

            nb = _groups([k for k, (sh, _) in pair_stats_all.items() if sh > 0])
            mt = _groups([k for k, (sh, ne) in pair_stats_all.items() if sh > 0 and ne > 0])
            for t_ in nb:
                mt.setdefault(t_, ("alone", t_))
            tiles_per_nb: dict[Any, list[Any]] = {}
            for t_, g_ in nb.items():
                tiles_per_nb.setdefault(g_, []).append(t_)
            n_split_groups = 0
            for members in tiles_per_nb.values():
                sizes: dict[Any, int] = {}
                for t_ in members:
                    sizes[mt[t_]] = sizes.get(mt[t_], 0) + 1
                if len(sizes) > 1:
                    n_split_groups += 1
                    unlinked += len(members) - max(sizes.values())
                    main_g = max(sizes, key=lambda g_: sizes[g_])
                    untied_tiles.update(int(t_) for t_ in members if mt[t_] != main_g)
            n_nb = len(nb)
            if unlinked:
                print(
                    f"[SheetGraph Step 2] WARNING: {unlinked:,} of {n_nb:,} tiles are not tied by any matching edge "
                    f"to the main block of their neighbours ({len(unmatched_pairs):,} of {len(pair_stats_all):,} "
                    f"neighbouring pairs share sheet nodes but produced no edge, e.g. pairs {unmatched_pairs[:4]}); "
                    "their phase is written as 0 (no phase)",
                    flush=True,
                )
            else:
                print(
                    f"[SheetGraph Step 2] note: {len(unmatched_pairs):,} of {len(pair_stats_all):,} neighbouring "
                    "pairs have no direct matching edge; every tile is still tied to its neighbours through others",
                    flush=True,
                )
            if unlinked * 2 >= n_nb:
                raise RuntimeError(
                    f"overlap matching failed: {unlinked} of {n_nb} tiles are not tied to the rest by any edge "
                    f"({len(unmatched_pairs)} of {len(pair_stats_all)} pairs, no edges); refusing to write an "
                    "unsynchronized phase. Use a larger --overlap"
                )
        print(
            f"[SheetGraph Step 2] {n_pairs:,} pairs -> {len(ov_edges):,} pure overlap edges in {time.perf_counter()-t2:.1f}s",
            flush=True,
        )

        # ---- STEP 3: Optional streaming Z-band AFV H+V fiber attachment ----
        fib_v_l: list[int] = []
        fib_d_l: list[int] = []
        fib_w_l: list[float] = []
        fib_own_l: list[int] = []
        star_isv: list[int] = []
        n_fib = 0
        if afv_path is not None and Path(afv_path).is_file():
            t3 = time.perf_counter()
            band_dir = wdir / "afv_band"
            band_dir.mkdir(exist_ok=True)
            band_depth = 320
            band_stride = 256  # 64-slice overlap locks V-fibers across every band seam!
            z_lo_act = min(tm[8] for tm in tiles_meta)
            z_hi_act = max(tm[9] for tm in tiles_meta)
            z_starts = list(range(z_lo_act, z_hi_act, band_stride))
            q_zarr_main = open_zarr(str(q_zarr_path), threads=min(16, n_w)) if (q_zarr_path and q_zarr_path.exists()) else None
            con0 = sqlite3.connect(f"file:{afv_path}?mode=ro", uri=True)
            for bi, za_b in enumerate(z_starts, 1):
                zb_b = min(z_hi_act, za_b + band_depth)
                if zb_b - za_b < 8:
                    continue
                btiles = [tm for tm in tiles_meta if max(tm[8], za_b) < min(tm[9], zb_b)]
                if not btiles:
                    continue
                frows = con0.execute(
                    "SELECT id, family FROM fibers WHERE max_z >= ? AND min_z <= ? AND length >= 2000",
                    (float(za_b * 8), float(zb_b * 8)),
                ).fetchall()
                if not frows:
                    continue
                db = zb_b - za_b
                np.memmap(band_dir / "bnid.i32", dtype=np.int32, mode="w+", shape=(db, H, W))
                np.memmap(band_dir / "bu.i16", dtype=np.int16, mode="w+", shape=(db, H, W))
                np.memmap(band_dir / "bqa.u8", dtype=np.uint8, mode="w+", shape=(db, H, W))
                np.memmap(band_dir / "bg.i16", dtype=np.int16, mode="w+", shape=(db, H, W, 3))
                has_q_b = q_zarr_main is not None
                if has_q_b:
                    mm_Q = np.memmap(band_dir / "Q.i8", dtype=np.int8, mode="w+", shape=(5, db, H, W))
                    for zq0 in range(0, db, 128):
                        zq1 = min(db, zq0 + 128)
                        mm_Q[:, zq0:zq1] = np.asarray(q_zarr_main[:, za_b + zq0 : za_b + zq1, :H, :W], dtype=np.int8)
                    mm_Q.flush()
                    del mm_Q

                _F_CTX.update({
                    "band_z0": za_b,
                    "band_z1": zb_b,
                    "band_dir": band_dir,
                    "band_tiles": btiles,
                    "afv_path": str(afv_path),
                    "has_q_band": has_q_b,
                })
                splits = np.linspace(za_b, zb_b, min(n_w, db) + 1, dtype=int)
                sub_bands = [(int(splits[k]), int(splits[k + 1])) for k in range(len(splits) - 1) if splits[k] < splits[k + 1]]
                _run_pool(_worker_afv_band_fill, sub_bands)

                f_chunks = [frows[k::n_w] for k in range(n_w)]
                band_stars = 0
                for chunk_res in _run_pool(_worker_afv_band_attach, f_chunks):
                    for is_v, kept in chunk_res:
                        star_isv.append(is_v)
                        for pk, ck, cnt in kept:
                            fib_v_l.append(pk)
                            fib_d_l.append(ck)
                            fib_w_l.append((40.0 + 50.0 * min(1.0, cnt / 10.0)) if is_v else (50.0 + 60.0 * min(1.0, cnt / 10.0)))
                            fib_own_l.append(n_fib)
                        n_fib += 1
                        band_stars += 1
                for fn in ("bnid.i32", "bu.i16", "bqa.u8", "bg.i16", "Q.i8"):
                    (band_dir / fn).unlink(missing_ok=True)
                if bi == 1 or bi % 5 == 0 or bi == len(z_starts):
                    print(
                        f"[SheetGraph Step 3 AFV] band {bi}/{len(z_starts)} z=[{za_b},{zb_b}) "
                        f"+{band_stars:,} stars (total={n_fib:,} | {time.perf_counter()-t3:.1f}s)",
                        flush=True,
                    )
            con0.close()
            shutil.rmtree(band_dir, ignore_errors=True)
            _F_CTX.pop("band_tiles", None)

        # ---- STEP 4: Single Global 3D Convex Solve ----
        ov_u = np.fromiter((k[0] for k in ov_edges), dtype=np.int32, count=len(ov_edges))
        ov_v = np.fromiter((k[1] for k in ov_edges), dtype=np.int32, count=len(ov_edges))
        ov_w = np.clip(
            22.0 * np.sqrt(np.fromiter((v[0] for v in ov_edges.values()), dtype=np.float64, count=len(ov_edges))),
            40.0,
            380.0,
        )
        ov_edges.clear()

        s0_l = [(u, v, d, w) for (u, v, d, w, tp) in intra_edges if tp == 0]
        cut_l = [(u, v, d, w) for (u, v, d, w, tp) in intra_edges if tp == 2]
        nm_l = [(u, v, d, w) for (u, v, d, w, tp) in intra_edges if tp == 1]
        intra_edges.clear()

        s0_u = np.asarray([e[0] for e in s0_l], dtype=np.int32)
        s0_v = np.asarray([e[1] for e in s0_l], dtype=np.int32)
        s0_d = np.asarray([e[2] for e in s0_l], dtype=np.int32)
        s0_w = np.asarray([e[3] for e in s0_l], dtype=np.float64)
        cut_u = np.asarray([e[0] for e in cut_l], dtype=np.int32)
        cut_v = np.asarray([e[1] for e in cut_l], dtype=np.int32)
        cut_d = np.asarray([e[2] for e in cut_l], dtype=np.int32)
        cut_w = np.asarray([e[3] for e in cut_l], dtype=np.float64)
        nm_u = np.asarray([e[0] for e in nm_l], dtype=np.int32)
        nm_v = np.asarray([e[1] for e in nm_l], dtype=np.int32)
        nm_d = np.asarray([e[2] for e in nm_l], dtype=np.int32)
        nm_w = np.asarray([e[3] for e in nm_l], dtype=np.float64)
        fib_u = (N + np.asarray(fib_own_l, dtype=np.int32)).astype(np.int32) if n_fib > 0 else np.zeros(0, dtype=np.int32)
        fib_v = np.asarray(fib_v_l, dtype=np.int32)
        fib_d = np.asarray(fib_d_l, dtype=np.int32)
        fib_w = np.asarray(fib_w_l, dtype=np.float64)
        fib_own = np.asarray(fib_own_l, dtype=np.int32)

        W_n, _fib_drop, solve_stats = solve_convex_sheet_graph(
            N,
            ov_u, ov_v, ov_w,
            s0_u, s0_v, s0_d, s0_w,
            cut_u, cut_v, cut_d, cut_w,
            nm_u, nm_v, nm_d, nm_w,
            n_fib=n_fib,
            fib_u=fib_u, fib_v=fib_v, fib_d=fib_d, fib_w=fib_w, fib_owner=fib_own,
            merge_mult=merge_mult,
            verbose=True,
        )

        # Compute AFV H/V zero_span summary
        if n_fib > 0:
            star_isv_arr = np.asarray(star_isv, dtype=np.int8)
            for is_v_val, lbl_f in ((0, "H"), (1, "V")):
                m_st = star_isv_arr == is_v_val
                if not m_st.any():
                    continue
                m_e = m_st[fib_own]
                vals = W_n[fib_v[m_e]] - fib_d[m_e]
                owns = fib_own[m_e]
                mn = np.full(n_fib, 10**9, dtype=np.int32)
                mx = np.full(n_fib, -10**9, dtype=np.int32)
                np.minimum.at(mn, owns, vals)
                np.maximum.at(mx, owns, vals)
                span = (mx - mn)[m_st]
                zs_pct = float(100.0 * (span == 0).mean())
                solve_stats[f"afv_{lbl_f}_stars"] = int(m_st.sum())
                solve_stats[f"afv_{lbl_f}_zero_span_pct"] = zs_pct
                print(f"[SheetGraph AFV {lbl_f} ({int(m_st.sum()):,})] zero_span={zs_pct:.1f}%", flush=True)

        # Overlap-consensus node trust^3 for seam-free reconstruction
        r_ov = np.abs(W_n[ov_v] - W_n[ov_u]) if len(ov_u) else np.zeros(0, dtype=np.int32)
        n_tot_ov = np.bincount(ov_u, weights=ov_w, minlength=N) + np.bincount(ov_v, weights=ov_w, minlength=N)
        n_ok_ov = np.bincount(ov_u, weights=ov_w * (r_ov == 0), minlength=N) + np.bincount(ov_v, weights=ov_w * (r_ov == 0), minlength=N)
        n_trust = np.where(n_tot_ov > 0, (n_ok_ov / np.maximum(n_tot_ov, 1e-6)) ** 3, 0.5).astype(np.float32)

        # ---- STEP 5: Stream 128-slice Z-chunks directly into fields.zarr/phase ----
        t5 = time.perf_counter()
        dest_was_new = not (phase_zarr_path / ".zarray").is_file() and not (phase_zarr_path / "zarr.json").is_file()
        if dest_was_new:
            ZarrWriter.create(
                str(phase_zarr_path),
                shape=out_shape,
                chunks=(chunk_size, chunk_size, chunk_size),
                dtype=phase_dtype,
                version=2,
                overwrite=True,
            )

        n_cz = (D + chunk_size - 1) // chunk_size
        zchunk_tiles: list[list[tuple[Any, ...]]] = [[] for _ in range(n_cz)]
        # Empty tiles only matter for an existing destination (stale phase to clear).
        # A tile that is not tied to the solved graph never writes phase: it counts as an empty tile.
        step5_meta = [tm[:14] + (0, 0) if k_ in untied_tiles else tm for k_, tm in enumerate(tiles_meta)]
        for tm in step5_meta + ([] if dest_was_new else empty_meta):
            cz0 = max(0, tm[8] // chunk_size)
            cz1 = min(n_cz - 1, (tm[9] - 1) // chunk_size)
            for cz in range(cz0, cz1 + 1):
                zchunk_tiles[cz].append(tm)

        _F_CTX.update({
            "chunk_size": int(chunk_size),
            "phase_zarr_path": str(phase_zarr_path),
            "phase_dtype": str(phase_dtype),
            "W_n": W_n,
            "n_trust": n_trust,
            "zchunk_tiles": zchunk_tiles,
            "dest_was_new": dest_was_new,
        })
        recon_workers = min(n_w, 16)  # ~1.2 GB/worker -> <= 19 GB peak RAM
        stored_z = _stored_z_block(phase_zarr_path)
        if n_cz > 1 and int(chunk_size) % stored_z != 0:
            # Two rows would read-modify-write the same stored chunk or shard at once.
            print(f"[SheetGraph Step 5] stored z-block {stored_z} is not a divisor of {chunk_size}: writing rows serially", flush=True)
            recon_workers = 1
        total_chunks = 0
        if recon_workers == 1 or ctx is None:
            with concurrent.futures.ThreadPoolExecutor(max_workers=recon_workers) as ex:
                for bi, cnt in enumerate(ex.map(_worker_step5_write_zchunk, range(n_cz)), 1):
                    total_chunks += int(cnt)
                    if bi == 1 or bi % 10 == 0 or bi == n_cz:
                        print(f"[SheetGraph Step 5] {bi}/{n_cz} Z-chunk rows written ({total_chunks:,} chunks | {time.perf_counter()-t5:.1f}s)", flush=True)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=recon_workers, mp_context=ctx) as ex:
                for bi, cnt in enumerate(ex.map(_worker_step5_write_zchunk, range(n_cz)), 1):
                    total_chunks += int(cnt)
                    if bi == 1 or bi % 10 == 0 or bi == n_cz:
                        print(f"[SheetGraph Step 5] {bi}/{n_cz} Z-chunk rows written ({total_chunks:,} chunks | {time.perf_counter()-t5:.1f}s)", flush=True)

        solve_stats["written_chunks"] = int(total_chunks)
        solve_stats["ridge_unaligned_tiles"] = len(ridge_unaligned)
        solve_stats["unmatched_neighbor_pairs"] = len(unmatched_pairs)
        solve_stats["unlinked_tiles"] = unlinked
        solve_stats["untied_tiles_written_as_zero"] = len(untied_tiles)
        solve_stats["empty_selected_tiles"] = len(empty_meta)
        solve_stats["recon_s"] = float(time.perf_counter() - t5)
        solve_stats["total_s"] = float(time.perf_counter() - t0)
        _note = (
            f" ({unlinked:,} tiles are not tied to their neighbours by any matching edge; see the Step 2 warning)"
            if unlinked else ""
        )
        print(f"[SheetGraph DONE] Wrote {total_chunks:,} chunks to {phase_zarr_path} in {solve_stats['total_s']:.1f}s{_note}", flush=True)
        return solve_stats
    finally:
        _F_CTX.clear()
        if not keep_work_dir:
            shutil.rmtree(wdir, ignore_errors=True)


def _load_tile_specs(infer_dir, summary, sync, chunk_size_arg, vol_shape, bbox, side, stride, cache_dir):
    """Tile list exactly as inference made it, or refuse before anything is written.

    Tile ids come from a macro-block sort that depends on the inference ``chunk_size``; ids built
    with another chunk size point at other tiles, so a guess would write phase in wrong places.
    """
    from .infer_volume import TileSpec, _probe_coarse_foreground_mask, build_tile_specs

    sp_path = Path(infer_dir) / "tile_specs.json"
    if sp_path.exists():
        return [
            TileSpec(
                idx=int(d["idx"]),
                grid_zyx=tuple(int(v) for v in d["grid_zyx"]),
                origin_zyx=tuple(int(v) for v in d["origin_zyx"]),
                valid_shape_zyx=tuple(int(v) for v in d["valid_shape_zyx"]),
            )
            for d in json.loads(sp_path.read_text())
        ]
    rec = summary.get("chunk_size", sync.get("chunk_size"))
    if rec is None and chunk_size_arg is None:
        raise SystemExit(
            f"{infer_dir} has no tile_specs.json and no recorded chunk_size: the tile ids cannot be "
            "recovered safely. Pass --chunk-size with the value the inference ran with."
        )
    if rec is not None and chunk_size_arg is not None and int(rec) != int(chunk_size_arg):
        raise SystemExit(f"--chunk-size {chunk_size_arg} differs from the recorded {rec}; refusing")
    cs = int(rec if rec is not None else chunk_size_arg)
    coarse_fg = _probe_coarse_foreground_mask(
        summary["volume"],
        int(summary.get("volume_scale", 2)),
        vol_shape,
        bbox,
        cache_dir=cache_dir,
        cache_writes=True,
    )
    specs = build_tile_specs(vol_shape, bbox, side=side, stride=stride, chunk_size=cs, coarse_fg=coarse_fg)
    ids = {int(k) for k in sync.get("signs", {})} | {int(i) for i in sync.get("active_tile_ids", [])}
    if ids and max(ids) >= len(specs):
        raise SystemExit(f"saved tile id {max(ids)} is outside the {len(specs)} rebuilt tiles; wrong chunk size")
    return specs


def main() -> None:

    ap = argparse.ArgumentParser(description="Rebuild fields.zarr/phase via 3-side convex sheet-branch graph sync.")
    ap.add_argument("--infer-dir", type=Path, required=True, help="Directory containing summary.json, phase_sync.json, phase_tiles_saved/, fields.zarr/")
    ap.add_argument("--afv-path", type=Path, default=None, help="Optional fibers.afv SQLite centerline database")
    ap.add_argument("--out-phase-zarr", type=Path, default=None, help="Output phase Zarr path (default: <infer-dir>/fields.zarr/phase)")
    ap.add_argument("--work-dir", type=Path, default=None, help="Temporary cache directory (default: /dev/shm on Linux)")
    ap.add_argument("--cache-dir", type=str, default=None, help="Volume Zarr cache directory (for coarse foreground probe)")
    ap.add_argument("--workers", type=int, default=24, help="Parallel worker processes")
    ap.add_argument("--merge-mult", type=float, default=4.5, help="Convex merge penalty multiplier on intra-tile steps")
    ap.add_argument("--gz-range", type=int, nargs=2, default=None, help="Optional [gz_lo, gz_hi] inclusive filter for slab testing")
    ap.add_argument("--keep-work-dir", action="store_true")
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Chunk size the inference ran with; only for old outputs that have no tile_specs.json "
        "or recorded chunk_size (a wrong value gives wrong tile coordinates)",
    )
    args = ap.parse_args()

    summary = json.loads((args.infer_dir / "summary.json").read_text())
    sync = json.loads((args.infer_dir / "phase_sync.json").read_text())
    vol_shape = tuple(int(v) for v in summary["vol_shape"])
    side = int(summary["tile_side"])
    overlap = int(summary["tile_overlap"])
    stride = int(summary["tile_stride"])
    bbox = tuple(int(v) for v in summary.get("bbox_zyx", [0, 0, 0, vol_shape[0], vol_shape[1], vol_shape[2]]))

    specs = _load_tile_specs(args.infer_dir, summary, sync, args.chunk_size, vol_shape, bbox, side,
                             stride, args.cache_dir)
    if args.gz_range is not None:
        gz_lo, gz_hi = int(args.gz_range[0]), int(args.gz_range[1])
        specs = [sp_i for sp_i in specs if gz_lo <= sp_i.grid_zyx[0] <= gz_hi]

    phase_path = args.out_phase_zarr or (args.infer_dir / "fields.zarr" / "phase")
    q_path = args.infer_dir / "fields.zarr" / "Q"
    stats = reconstruct_sheet_graph_phase_zarr(
        specs,
        sync,
        args.infer_dir / "phase_tiles_saved",
        q_path if q_path.exists() else None,
        phase_path,
        vol_shape=vol_shape,
        side=side,
        overlap=overlap,
        chunk_size=128,  # write-row size only; tile ids come from _load_tile_specs
        phase_dtype="float32",
        umbilicus_yx=sync.get("umbilicus_curve"),
        afv_path=args.afv_path,
        work_dir=args.work_dir,
        workers=args.workers,
        merge_mult=args.merge_mult,
        keep_work_dir=args.keep_work_dir,
    )
    (args.infer_dir / "sheet_graph_sync_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
