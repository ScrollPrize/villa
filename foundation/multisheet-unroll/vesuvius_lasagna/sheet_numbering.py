"""Global integer sheet numbering on a straightened CT slab via C++17 kernels."""
from __future__ import annotations

import ctypes as C
import heapq
import time

import numpy as np
from scipy import ndimage as ndi

from .geometry_utils import load_native

ARETE = 2.0
TOL = 1.5
PONT = 10
PENTE = 1.5
DISQUE = 53

ETAT_VIDE = 0
ETAT_R = 1        # Face suivie bordée d'air (preuve maximale)
ETAT_J = 2        # Face mesurée au joint mince
ETAT_D = 3        # Face déduite de la face opposée réelle + épaisseur locale
ETAT_P = 4        # Position interpolée entre rives / ouvertures (papier présent)
ETAT_CREUX = 5    # Interface par creux interne dans pile de k feuilles comptée par boucles
ETAT_FAIBLE = 6   # Feuille fine retrouvée par recherche guidée (écart de boucle −1)
ETAT_INCERTAIN = 7

NOMS_ETAT = {1: "R", 2: "J", 3: "D", 4: "P", 5: "CREUX", 6: "FAIBLE", 7: "INCERTAIN"}

u8p = C.POINTER(C.c_uint8)
f32p = C.POINTER(C.c_float)
f64p = C.POINTER(C.c_double)
i32p = C.POINTER(C.c_int32)
i64p = C.POINTER(C.c_int64)


class _NumBuildSegIn(C.Structure):
    _fields_ = [
        ("ptr", i32p), ("lo", f32p), ("hi", f32p), ("allowed", u8p),
        ("nz", C.c_int32), ("nx", C.c_int32), ("n_items", C.c_int32),
        ("mode", C.c_int32), ("nthreads", C.c_int32), ("arete", C.c_float),
    ]


class _SplitIn(C.Structure):
    _fields_ = [
        ("edge_u", i32p), ("edge_v", i32p), ("n_edges", C.c_int32),
        ("col_of_item", i32p), ("y_arr", f32p),
        ("comp_id", i32p), ("comp_size", i32p), ("comp_conflict", u8p),
        ("n_items", C.c_int32), ("n_comp", C.c_int32),
        ("nz", C.c_int32), ("nx", C.c_int32),
        ("seed_item", C.c_int32), ("min_nappe_cols", C.c_int32), ("disque", C.c_int32),
        ("arete", C.c_float),
    ]


class _CoreVotesIn(C.Structure):
    _fields_ = [
        ("seg_ptr", i32p), ("seg_lo", f32p), ("seg_hi", f32p),
        ("seg_clo", u8p), ("seg_chi", u8p), ("seg_inc", u8p),
        ("seg_core", i32p), ("seg_lo_cc", i32p), ("seg_hi_cc", i32p),
        ("e_loc_map", f32p), ("cos_seg", f32p),
        ("nz", C.c_int32), ("nx", C.c_int32), ("n_core", C.c_int32),
        ("thick_stack_ratio", C.c_float), ("air_min_gap", C.c_float),
    ]


class _ClosureIn(C.Structure):
    _fields_ = [
        ("S", f32p), ("mil_map", f32p),
        ("lo_ptr", i32p), ("lo_y", f32p), ("lo_cls", u8p), ("lo_inc", u8p),
        ("hi_ptr", i32p), ("hi_y", f32p), ("hi_cls", u8p), ("hi_inc", u8p),
        ("tro_ptr", i32p), ("tro_y", f32p), ("EL_sheet", f32p),
        ("H_lo", f64p), ("E", u8p), ("marge", f32p),
        ("nz", C.c_int32), ("ny", C.c_int32), ("nx", C.c_int32),
        ("pont", C.c_int32), ("enable_troughs", C.c_int32), ("mesure_mode", C.c_int32),
        ("tol", C.c_float), ("arete", C.c_float), ("pente", C.c_float),
    ]


class _BridgesIn(C.Structure):
    _fields_ = [
        ("seg_ptr", i32p), ("seg_lo", f32p), ("seg_hi", f32p),
        ("seg_clo", u8p), ("seg_core", i32p),
        ("nz", C.c_int32), ("ny", C.c_int32), ("nx", C.c_int32),
        ("n_core", C.c_int32), ("pont", C.c_int32), ("tol", C.c_float),
    ]


class _ContactPacketsIn(C.Structure):
    _fields_ = [
        ("cand_mask", u8p), ("valid_seg", u8p), ("other_core", u8p),
        ("edge_u", i32p), ("edge_v", i32p), ("n_edges", C.c_int32),
        ("col_seg", i32p), ("h_arr", f32p), ("h_hi_arr", f32p),
        ("H_lo", f64p), ("H_hi", f64p), ("E", u8p), ("marge", f32p),
        ("nseg", C.c_int32), ("nz", C.c_int32), ("nx", C.c_int32),
        ("state_code", C.c_uint8), ("marge_val", C.c_float), ("arete", C.c_float),
    ]


class _ProjectStacksIn(C.Structure):
    _fields_ = [
        ("seg_ptr", i32p), ("seg_lo", f32p), ("seg_hi", f32p),
        ("seg_clo", u8p), ("seg_inc", u8p), ("core_nid", i32p),
        ("lo_cc", i32p), ("hi_cc", i32p), ("sheet_num", i32p),
        ("tro_ptr", i32p), ("tro_y", f32p), ("tro_seg", i32p),
        ("EL_map", f32p), ("dist_open", f32p),
        ("stack_u", i32p), ("stack_v", i32p), ("stack_k", i32p),
        ("n_stacks", C.c_int32), ("nseg", C.c_int32), ("n_core", C.c_int32),
        ("n_lo_cc", C.c_int32), ("n_hi_cc", C.c_int32),
        ("nz", C.c_int32), ("nx", C.c_int32), ("arete", C.c_float),
        ("H_lo", f64p), ("H_hi", f64p), ("E", u8p), ("marge", f32p),
    ]


_LIB = None


def _load_native() -> C.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native("numerotation_native")
    lib.num_build_nappes.argtypes = [C.POINTER(_NumBuildSegIn)]
    lib.num_build_nappes.restype = C.c_void_p
    lib.num_nappes_counts.argtypes = [C.c_void_p, i32p]
    lib.num_nappes_counts.restype = None
    lib.num_nappes_copy.argtypes = [C.c_void_p, i32p, i32p, i32p, i32p, u8p]
    lib.num_nappes_copy.restype = None
    lib.num_nappes_free.argtypes = [C.c_void_p]
    lib.num_nappes_free.restype = None

    lib.num_split_all_conflicting.argtypes = [C.POINTER(_SplitIn), i32p]
    lib.num_split_all_conflicting.restype = C.c_int32

    lib.num_collect_core_votes.argtypes = [C.POINTER(_CoreVotesIn)]
    lib.num_collect_core_votes.restype = C.c_void_p
    lib.num_core_votes_counts.argtypes = [C.c_void_p, i64p]
    lib.num_core_votes_counts.restype = None
    lib.num_core_votes_copy.argtypes = [C.c_void_p, i32p, i32p, i32p, i32p, f32p, f32p]
    lib.num_core_votes_copy.restype = None
    lib.num_core_votes_free.argtypes = [C.c_void_p]
    lib.num_core_votes_free.restype = None

    lib.num_closure_pass.argtypes = [C.POINTER(_ClosureIn)]
    lib.num_closure_pass.restype = C.c_int32

    lib.num_find_bidirectional_bridges.argtypes = [C.POINTER(_BridgesIn)]
    lib.num_find_bidirectional_bridges.restype = C.c_void_p
    lib.num_bridges_count.argtypes = [C.c_void_p]
    lib.num_bridges_count.restype = C.c_int32
    lib.num_bridges_copy.argtypes = [C.c_void_p, i32p, i32p, i32p, i32p]
    lib.num_bridges_copy.restype = None
    lib.num_bridges_free.argtypes = [C.c_void_p]
    lib.num_bridges_free.restype = None

    lib.num_add_contact_packets.argtypes = [C.POINTER(_ContactPacketsIn)]
    lib.num_add_contact_packets.restype = C.c_int32

    lib.num_compute_cos_theta.argtypes = [
        i32p, i32p, f32p, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_float, f32p, u8p,
    ]
    lib.num_compute_cos_theta.restype = None

    lib.num_grid_cc_2d.argtypes = [f64p, u8p, C.c_int32, C.c_int32, C.c_double, i32p]
    lib.num_grid_cc_2d.restype = C.c_int32

    lib.num_complete_h_hi.argtypes = [u8p, f32p, f32p, i32p, f32p, u8p, C.c_int32, C.c_int32, f64p]
    lib.num_complete_h_hi.restype = None

    lib.num_recensement_direct.argtypes = [i32p, C.c_int32, i32p, f32p, f32p, i32p, f32p]
    lib.num_recensement_direct.restype = C.c_int32

    lib.num_project_stacks.argtypes = [C.POINTER(_ProjectStacksIn), i32p]
    lib.num_project_stacks.restype = None

    lib.num_project_weak_sheets.argtypes = [
        i32p, i32p, i32p, f32p, f32p, i32p, f32p, u8p,
        C.c_int32, C.c_int32, C.c_int32, C.c_float, f64p, u8p, f32p,
    ]
    lib.num_project_weak_sheets.restype = C.c_int32

    lib.num_bounded_nearest_2d.argtypes = [u8p, C.c_int32, C.c_int32, C.c_int32, C.POINTER(C.c_int16), i32p]
    lib.num_bounded_nearest_2d.restype = None

    _LIB = lib
    return lib


def grid_cc_2d_native(H: np.ndarray, V: np.ndarray, arete: float = ARETE) -> tuple[int, np.ndarray]:
    """Composantes connexes 2D sur grille (H, V, |dH| <= arete) en C++17 (< 1 ms)."""
    lib = _load_native()
    nz, nx = V.shape
    H_c = np.ascontiguousarray(H, dtype=np.float64)
    V_c = np.ascontiguousarray(V, dtype=np.uint8)
    labels = np.empty((nz, nx), dtype=np.int32)
    ncomp = int(lib.num_grid_cc_2d(_p(H_c, C.c_double), _p(V_c, C.c_uint8), nz, nx, float(arete), _p(labels, C.c_int32)))
    return ncomp, labels


def _p(a: np.ndarray | None, ct):
    if a is None or a.size == 0:
        return C.POINTER(ct)()
    return a.ctypes.data_as(C.POINTER(ct))


def build_nappes_native(
    ptr: np.ndarray, lo: np.ndarray, hi: np.ndarray | None, allowed: np.ndarray,
    nz: int, nx: int, mode: int = 1, arete: float = ARETE, nthreads: int = 8,
) -> dict:
    lib = _load_native()
    ptr_c = np.ascontiguousarray(ptr, dtype=np.int32)
    lo_c = np.ascontiguousarray(lo, dtype=np.float32)
    hi_c = np.ascontiguousarray(hi, dtype=np.float32) if hi is not None else None
    all_c = np.ascontiguousarray(allowed, dtype=np.uint8)
    inp = _NumBuildSegIn(
        ptr=_p(ptr_c, C.c_int32), lo=_p(lo_c, C.c_float), hi=_p(hi_c, C.c_float),
        allowed=_p(all_c, C.c_uint8), nz=nz, nx=nx, n_items=len(lo_c),
        mode=int(mode), nthreads=int(nthreads), arete=arete,
    )
    h = lib.num_build_nappes(C.byref(inp))
    cnt = np.zeros(3, dtype=np.int32)
    lib.num_nappes_counts(h, _p(cnt, C.c_int32))
    ne, nc, nf = int(cnt[0]), int(cnt[1]), int(cnt[2])
    eu = np.empty(ne, dtype=np.int32)
    ev = np.empty(ne, dtype=np.int32)
    cid = np.empty(nf, dtype=np.int32)
    csz = np.empty(nc, dtype=np.int32)
    cconf = np.empty(nc, dtype=np.uint8)
    lib.num_nappes_copy(h, _p(eu, C.c_int32), _p(ev, C.c_int32), _p(cid, C.c_int32), _p(csz, C.c_int32), _p(cconf, C.c_uint8))
    lib.num_nappes_free(h)
    return dict(edge_u=eu, edge_v=ev, comp_id=cid, comp_size=csz, comp_conflict=cconf, n_comp=nc)


def _local_thickness_map(P_cs: dict, nz: int, nx: int) -> tuple[np.ndarray, float]:
    seg_ptr = P_cs["seg_ptr"]
    seg_lo, seg_hi = P_cs["seg_lo"], P_cs["seg_hi"]
    seg_clo, seg_chi, seg_inc = P_cs["seg_clo"], P_cs["seg_chi"], P_cs["seg_inc"]
    ncol = nz * nx
    ep = seg_hi - seg_lo
    clean = (seg_clo == 1) & (seg_chi == 1) & (seg_inc == 0) & (ep >= 1.5) & (ep <= 18.0)
    if not clean.any():
        return np.full((nz, nx), 6.0, dtype=np.float32), 6.0
    ep_clean = ep[clean]
    q35 = float(np.percentile(ep_clean, 35))
    single_mask = clean & (ep <= 1.6 * q35 + 1.5)
    e_global = float(np.median(ep[single_mask])) if single_mask.any() else float(np.median(ep_clean))

    col_of_seg = np.repeat(np.arange(ncol, dtype=np.int32), np.diff(seg_ptr))
    idx_s = np.flatnonzero(single_mask)
    sum_c = np.bincount(col_of_seg[idx_s], weights=ep[idx_s], minlength=ncol)
    cnt_c = np.bincount(col_of_seg[idx_s], minlength=ncol)
    ep_grid = np.where(cnt_c > 0, sum_c / np.maximum(cnt_c, 1), np.nan).reshape(nz, nx)

    # Moyenne locale rapide par convolution normalisée (7×7) -> ~3 ms au lieu de 150 ms pour nanmedian!
    val_m = np.isfinite(ep_grid)
    num = ndi.uniform_filter(np.where(val_m, ep_grid, 0.0).astype(np.float32), size=7, mode="nearest")
    den = ndi.uniform_filter(val_m.astype(np.float32), size=7, mode="nearest")
    el = np.where(den > 1e-4, num / np.maximum(den, 1e-4), np.nan)
    inc = ~np.isfinite(el)
    if inc.any():
        if inc.all():
            el[:] = e_global
        else:
            ii, jj = ndi.distance_transform_edt(inc, return_distances=False, return_indices=True)
            el = el[ii, jj]
    return np.ascontiguousarray(el, dtype=np.float32), e_global


def _compute_seg_cos_theta(
    core_id: np.ndarray, col_of_seg: np.ndarray, y_arr: np.ndarray,
    nz: int, nx: int, n_core: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y_arr)
    cos_arr = np.ones(n, dtype=np.float32)
    steep = np.zeros(max(n_core, 1), dtype=bool)
    valid = core_id >= 0
    if not valid.any():
        return cos_arr, steep
    counts = np.bincount(core_id[valid], minlength=n_core)
    big_ids = np.flatnonzero(counts >= 100)
    if len(big_ids) == 0:
        return cos_arr, steep

    order = np.argsort(core_id, kind="stable")
    cid_sorted = core_id[order]
    starts = np.searchsorted(cid_sorted, big_ids, side="left")
    ends = np.searchsorted(cid_sorted, big_ids, side="right")

    for nid, a, b in zip(big_ids, starts, ends):
        fidx = order[a:b]
        cols = col_of_seg[fidx]
        zs, xs = np.divmod(cols, nx)
        z0, z1 = int(zs.min()), int(zs.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        lz, lx = zs - z0, xs - x0
        grid = np.full((z1 - z0, x1 - x0), np.nan, dtype=np.float32)
        grid[lz, lx] = y_arr[fidx]
        with np.errstate(all="ignore"):
            dz_f = np.full_like(grid, np.nan)
            dz_b = np.full_like(grid, np.nan)
            if grid.shape[0] > 1:
                d = np.diff(grid, axis=0); dz_f[:-1] = d; dz_b[1:] = d
            dx_f = np.full_like(grid, np.nan)
            dx_b = np.full_like(grid, np.nan)
            if grid.shape[1] > 1:
                d = np.diff(grid, axis=1); dx_f[:, :-1] = d; dx_b[:, 1:] = d
            gz = np.where(np.isfinite(dz_f) & np.isfinite(dz_b), 0.5 * (dz_f + dz_b), np.where(np.isfinite(dz_f), dz_f, np.where(np.isfinite(dz_b), dz_b, 0.0)))
            gx = np.where(np.isfinite(dx_f) & np.isfinite(dx_b), 0.5 * (dx_f + dx_b), np.where(np.isfinite(dx_f), dx_f, np.where(np.isfinite(dx_b), dx_b, 0.0)))
        slope2 = gz[lz, lx] ** 2 + gx[lz, lx] ** 2
        cos_arr[fidx] = (1.0 / np.sqrt(1.0 + slope2)).astype(np.float32)
        if int((slope2 >= PENTE * PENTE).sum()) >= 5:
            steep[nid] = True
    return cos_arr, steep


def _check_no_tears(H_cur: np.ndarray, V_cur: np.ndarray, H_new: np.ndarray, mask_new: np.ndarray) -> int:
    with np.errstate(invalid="ignore"):
        dz = ((mask_new[1:] & V_cur[:-1]) & (np.abs(H_new[1:] - H_cur[:-1]) > ARETE)).sum()
        dz += ((V_cur[1:] & mask_new[:-1]) & (np.abs(H_cur[1:] - H_new[:-1]) > ARETE)).sum()
        dx = ((mask_new[:, 1:] & V_cur[:, :-1]) & (np.abs(H_new[:, 1:] - H_cur[:, :-1]) > ARETE)).sum()
        dx += ((V_cur[:, 1:] & mask_new[:, :-1]) & (np.abs(H_cur[:, 1:] - H_new[:, :-1]) > ARETE)).sum()
    return int(dz + dx)


def _prune_tears_2d(H_base: np.ndarray, V_base: np.ndarray, H_cand: np.ndarray, E_cand: np.ndarray, M_cand: np.ndarray) -> int:
    removed = 0
    while True:
        neuf = E_cand > 0
        if not neuf.any():
            break
        liv = V_base | neuf
        Ht = np.where(V_base, H_base, np.where(neuf, H_cand, np.nan))
        viol = np.zeros_like(neuf)
        with np.errstate(invalid="ignore"):
            dz = liv[1:] & liv[:-1] & (np.abs(Ht[1:] - Ht[:-1]) > ARETE)
            dx = liv[:, 1:] & liv[:, :-1] & (np.abs(Ht[:, 1:] - Ht[:, :-1]) > ARETE)
        viol[1:] |= dz; viol[:-1] |= dz; viol[:, 1:] |= dx; viol[:, :-1] |= dx; viol &= neuf
        if not viol.any():
            break
        removed += int(viol.sum())
        E_cand[viol] = 0; H_cand[viol] = np.nan; M_cand[viol] = np.inf
    return removed


def numeroter_bloc(
    brut: np.ndarray,
    P_cs: dict,
    sz: int,
    sx: int,
    y_indice: float,
    min_nappe_cols: int = 25,
    thick_stack_ratio: float = 1.55,
    vote_min_support: int = 15,
    air_min_gap: float = 1.5,
    enable_global_numbering: bool = True,
    enable_contacts: bool = True,
    enable_troughs: bool = True,
    enable_weak_search: bool = True,
    enable_closure: bool = True,
    nthreads: int = 8,
    tile_cache: dict | None = None,
) -> dict:
    """Numérotation globale 2-niveaux accélérée C++17 sur une plaque redressée `brut` [nz, ny, nx]."""
    T = {}
    t_all = time.perf_counter()
    lib = _load_native()
    S = P_cs["S"]
    nz, ny, nx = S.shape
    ncol = nz * nx

    seg_ptr, seg_lo, seg_hi = P_cs["seg_ptr"], P_cs["seg_lo"], P_cs["seg_hi"]
    seg_clo, seg_chi, seg_inc = P_cs["seg_clo"], P_cs["seg_chi"], P_cs["seg_inc"]
    lo_ptr, lo_y, lo_cls, lo_inc = P_cs["lo_ptr"], P_cs["lo_y"], P_cs["lo_cls"], P_cs["lo_inc"]
    hi_ptr, hi_y, hi_cls, hi_inc = P_cs["hi_ptr"], P_cs["hi_y"], P_cs["hi_cls"], P_cs["hi_inc"]
    tro_ptr, tro_y, tro_prom, tro_seg = P_cs["tro_ptr"], P_cs["tro_y"], P_cs["tro_prom"], P_cs["tro_seg"]
    mil_map = P_cs["MILIEU_MAP"]

    nseg = len(seg_lo)
    col_seg = np.repeat(np.arange(ncol, dtype=np.int32), np.diff(seg_ptr))

    # ---- Étape 0 : segment d'amorce à (sz, sx) le plus proche de y_indice
    c0 = sz * nx + sx
    sa0, sb0 = int(seg_ptr[c0]), int(seg_ptr[c0 + 1])
    assert sb0 > sa0, f"aucun segment dans la colonne d'amorce ({sz}, {sx})"
    seed_seg = int(sa0 + np.argmin(np.abs(seg_lo[sa0:sb0] - y_indice)))
    assert abs(float(seg_lo[seed_seg]) - y_indice) <= 4.0, (
        f"aucune face près de l'amorce ({seg_lo[seed_seg]:.2f} vs {y_indice:.2f})"
    )

    # Dual-face core sheets and independent LO/HI single-face continuities (reuses per-tile cache when available)
    t0 = time.perf_counter()
    if tile_cache is not None and "nap_lo" in tile_cache and tile_cache["ok_core"][seed_seg] and tile_cache["allow_lo"][seed_seg]:
        nap_core = tile_cache["nap_core"]
        nap_lo = tile_cache["nap_lo"]
        nap_hi = tile_cache["nap_hi"]
    else:
        ok_core = ((seg_clo == 1) & (seg_chi == 1) & (seg_inc == 0)).astype(np.uint8)
        ok_core[seed_seg] = 1
        nap_core = build_nappes_native(seg_ptr, seg_lo, seg_hi, ok_core, nz, nx, mode=1, arete=ARETE, nthreads=nthreads)

        allow_lo = ((seg_clo == 1) & (seg_inc == 0)).astype(np.uint8)
        allow_lo[seed_seg] = 1
        allow_hi = ((seg_chi == 1) & (seg_inc == 0)).astype(np.uint8)
        nap_lo = build_nappes_native(seg_ptr, seg_lo, None, allow_lo, nz, nx, mode=0, arete=ARETE, nthreads=nthreads)
        nap_hi = build_nappes_native(seg_ptr, seg_hi, None, allow_hi, nz, nx, mode=0, arete=ARETE, nthreads=nthreads)
        if tile_cache is not None:
            tile_cache["ok_core"] = ok_core
            tile_cache["allow_lo"] = allow_lo
            tile_cache["nap_core"] = nap_core
            tile_cache["nap_lo"] = nap_lo
            tile_cache["nap_hi"] = nap_hi
    T["nappes_native_s"] = round(time.perf_counter() - t0, 4)

    # ---- Étape 2 : coupe minimale C++17 (Dinic) de toutes les nappes-cœur conflictuelles + flottants
    t0 = time.perf_counter()
    cid = np.array(nap_core["comp_id"], dtype=np.int32, copy=True)
    cuts_out = C.c_int32(0)
    sp_in = _SplitIn(
        edge_u=_p(nap_core["edge_u"], C.c_int32), edge_v=_p(nap_core["edge_v"], C.c_int32),
        n_edges=len(nap_core["edge_u"]),
        col_of_item=_p(col_seg, C.c_int32), y_arr=_p(seg_lo, C.c_float),
        comp_id=_p(cid, C.c_int32), comp_size=_p(nap_core["comp_size"], C.c_int32),
        comp_conflict=_p(nap_core["comp_conflict"], C.c_uint8),
        n_items=nseg, n_comp=int(nap_core["n_comp"]), nz=nz, nx=nx,
        seed_item=seed_seg, min_nappe_cols=int(min_nappe_cols), disque=DISQUE, arete=ARETE,
    )
    next_cid = int(lib.num_split_all_conflicting(C.byref(sp_in), C.byref(cuts_out)))
    n_cuts_dinic = int(cuts_out.value)

    valid_mask = cid >= 0
    cnt = np.bincount(cid[valid_mask], minlength=next_cid)
    keep = cnt >= min_nappe_cols
    assert cid[seed_seg] >= 0, "nappe-cœur d'amorce perdue après coupe"
    keep[cid[seed_seg]] = True
    n_flottants = int(((cnt > 0) & ~keep).sum())
    remap = np.full(next_cid, -1, dtype=np.int32)
    kept_ids = np.flatnonzero(keep)
    remap[kept_ids] = np.arange(len(kept_ids), dtype=np.int32)
    core_nid = np.where(valid_mask, remap[np.maximum(cid, 0)], -1).astype(np.int32)
    n_core = len(kept_ids)
    anchor_core = int(core_nid[seed_seg])
    T["coupes_et_flottants_s"] = round(time.perf_counter() - t0, 4)

    # ---- Étape 3 : épaisseur locale + facteur de pente cos(theta) (C++17)
    t0 = time.perf_counter()
    EL_map, e_global = _local_thickness_map(P_cs, nz, nx)
    cos_seg = np.empty(nseg, dtype=np.float32)
    steep_u8 = np.zeros(max(n_core, 1), dtype=np.uint8)
    lib.num_compute_cos_theta(
        _p(seg_ptr, C.c_int32), _p(core_nid, C.c_int32), _p(seg_lo, C.c_float),
        nz, nx, nseg, n_core, float(PENTE), _p(cos_seg, C.c_float), _p(steep_u8, C.c_uint8),
    )
    steep_core = steep_u8.astype(bool)
    T["pentes_et_epaisseur_s"] = round(time.perf_counter() - t0, 4)

    # ---- Étape 4 : votes globaux entre nappes-cœur + numérotation entière N(u) ∈ Z
    t0 = time.perf_counter()
    UNSET = int(np.iinfo(np.int32).min)
    sheet_num = np.full(n_core, UNSET, dtype=np.int32)
    sheet_num[anchor_core] = 0

    decision_counts = {
        "meme_feuille_arretes_lo_hi": 0,
        "air_arretes": 0,
        "piles_comptees_par_boucle": 0,
        "poches_dedoublees_compte_0": 0,
        "morceaux_colles_double_epaisseur": 0,
        "feuilles_fines_manquees_ecart_m1": 0,
        "faux_liens_conflits_boucle": 0,
        "incertains": 0,
    }
    stack_k_table: dict[tuple[int, int], int] = {}
    loop_discrepancies_minus1: list[tuple[int, int]] = []
    votes_meta = {}

    if enable_global_numbering and n_core > 0:
        vin = _CoreVotesIn(
            seg_ptr=_p(seg_ptr, C.c_int32), seg_lo=_p(seg_lo, C.c_float), seg_hi=_p(seg_hi, C.c_float),
            seg_clo=_p(seg_clo, C.c_uint8), seg_chi=_p(seg_chi, C.c_uint8), seg_inc=_p(seg_inc, C.c_uint8),
            seg_core=_p(core_nid, C.c_int32), seg_lo_cc=_p(nap_lo["comp_id"], C.c_int32), seg_hi_cc=_p(nap_hi["comp_id"], C.c_int32),
            e_loc_map=_p(EL_map.ravel(), C.c_float), cos_seg=_p(cos_seg, C.c_float),
            nz=nz, nx=nx, n_core=n_core,
            thick_stack_ratio=float(thick_stack_ratio), air_min_gap=float(air_min_gap),
        )
        vh = lib.num_collect_core_votes(C.byref(vin))
        vcnt = np.zeros(4, dtype=np.int64)
        lib.num_core_votes_counts(vh, _p(vcnt, C.c_int64))
        ne_v = int(vcnt[0])
        votes_meta = {
            "arretes_brutes": ne_v,
            "votes_meme_feuille": int(vcnt[1]),
            "observations_piles": int(vcnt[2]),
            "votes_air": int(vcnt[3]),
        }
        vu = np.empty(ne_v, dtype=np.int32)
        vv = np.empty(ne_v, dtype=np.int32)
        vk = np.empty(ne_v, dtype=np.int32)
        vc = np.empty(ne_v, dtype=np.int32)
        vw = np.empty(ne_v, dtype=np.float32)
        vr = np.empty(ne_v, dtype=np.float32)
        lib.num_core_votes_copy(vh, _p(vu, C.c_int32), _p(vv, C.c_int32), _p(vk, C.c_int32), _p(vc, C.c_int32), _p(vw, C.c_float), _p(vr, C.c_float))
        lib.num_core_votes_free(vh)

        reliable = []
        stack_edges = []
        air_pair = {}
        for i in range(ne_v):
            if vk[i] == 1 and vc[i] >= vote_min_support:
                air_pair[(int(vu[i]), int(vv[i]))] = int(vc[i])

        for i in range(ne_v):
            u, v, k_i, cnt_i, w_i, sr_i = int(vu[i]), int(vv[i]), int(vk[i]), int(vc[i]), float(vw[i]), float(vr[i])
            if k_i == 0:
                if cnt_i >= 5 and air_pair.get((u, v), 0) == 0 and air_pair.get((v, u), 0) == 0:
                    reliable.append((w_i, u, v, 0, cnt_i, 1.0))
                    decision_counts["meme_feuille_arretes_lo_hi"] += 1
            elif k_i == 1:
                if cnt_i >= vote_min_support:
                    reliable.append((w_i, u, v, 1, cnt_i, sr_i / max(cnt_i, 1)))
                    decision_counts["air_arretes"] += 1
            elif k_i == 2:
                if cnt_i >= max(5, vote_min_support // 3):
                    stack_edges.append((u, v, cnt_i, sr_i / max(cnt_i, 1)))

        # Slope-validated bidirectional bridges between core sheets (>= 1 validated and 0 contradicted -> delta = 0)
        br_in = _BridgesIn(
            seg_ptr=_p(seg_ptr, C.c_int32), seg_lo=_p(seg_lo, C.c_float), seg_hi=_p(seg_hi, C.c_float),
            seg_clo=_p(seg_clo, C.c_uint8), seg_core=_p(core_nid, C.c_int32),
            nz=nz, ny=ny, nx=nx, n_core=n_core, pont=PONT, tol=TOL,
        )
        bh = lib.num_find_bidirectional_bridges(C.byref(br_in))
        nb_e = int(lib.num_bridges_count(bh))
        bu = np.empty(nb_e, dtype=np.int32)
        bv = np.empty(nb_e, dtype=np.int32)
        bval = np.empty(nb_e, dtype=np.int32)
        bcon = np.empty(nb_e, dtype=np.int32)
        if nb_e > 0:
            lib.num_bridges_copy(bh, _p(bu, C.c_int32), _p(bv, C.c_int32), _p(bval, C.c_int32), _p(bcon, C.c_int32))
        lib.num_bridges_free(bh)

        n_ponts_valides = 0
        for i in range(nb_e):
            u, v, val_i, con_i = int(bu[i]), int(bv[i]), int(bval[i]), int(bcon[i])
            if val_i >= 1 and con_i == 0 and air_pair.get((u, v), 0) == 0 and air_pair.get((v, u), 0) == 0:
                reliable.append((float(val_i) * 20.0 + 50.0, u, v, 0, val_i, 1.0))
                n_ponts_valides += 1
        decision_counts["ponts_bidirectionnels_valides"] = n_ponts_valides

        adj_rel: list[list[tuple[int, int, float]]] = [[] for _ in range(n_core)]
        for w_i, u, v, d, _, _ in reliable:
            adj_rel[u].append((v, d, w_i))
            adj_rel[v].append((u, -d, w_i))

        heap = []
        for v, d, w_i in adj_rel[anchor_core]:
            heapq.heappush(heap, (-w_i, anchor_core, v, d))
        while heap:
            neg_w, u, v, d = heapq.heappop(heap)
            if sheet_num[v] != UNSET:
                continue
            sheet_num[v] = sheet_num[u] + d
            for v2, d2, w2 in adj_rel[v]:
                if sheet_num[v2] == UNSET:
                    heapq.heappush(heap, (-w2, v, v2, d2))

        # Audit des boucles : compter les arêtes fiables confirmées (ok) et contredites (bad)
        node_ok = np.zeros(n_core, dtype=np.float64)
        node_bad = np.zeros(n_core, dtype=np.float64)
        node_ok_edges = np.zeros(n_core, dtype=np.int32)
        direct_same_adj: list[list[int]] = [[] for _ in range(n_core)]
        for w_i, u, v, d, cnt_i, mr in reliable:
            if d == 0:
                direct_same_adj[u].append(v)
                direct_same_adj[v].append(u)
            if sheet_num[u] == UNSET or sheet_num[v] == UNSET:
                continue
            diff_n = int(sheet_num[v]) - int(sheet_num[u])
            err = diff_n - d
            if err == 0:
                node_ok[u] += w_i
                node_ok[v] += w_i
                node_ok_edges[u] += 1
                node_ok_edges[v] += 1
            elif d == 1 and err == -1:
                decision_counts["poches_dedoublees_compte_0"] += 1
            elif d == 1 and err == 1:
                loop_discrepancies_minus1.append((u, v))
                decision_counts["feuilles_fines_manquees_ecart_m1"] += 1
            else:
                node_bad[u] += w_i
                node_bad[v] += w_i
                decision_counts["faux_liens_conflits_boucle"] += 1

        # Composante directement reliée à l'amorce par double continuité LO+HI (delta == 0 sûr)
        direct_n0 = {anchor_core}
        q_d = [anchor_core]
        while q_d:
            cur_u = q_d.pop()
            for nxt_v in direct_same_adj[cur_u]:
                if nxt_v not in direct_n0 and sheet_num[nxt_v] == 0 and node_bad[nxt_v] == 0:
                    direct_n0.add(nxt_v)
                    q_d.append(nxt_v)

        for u in range(n_core):
            if u == anchor_core:
                continue
            if sheet_num[u] != UNSET and node_bad[u] > 0.25 * (node_ok[u] + node_bad[u]):
                sheet_num[u] = UNSET
                decision_counts["incertains"] += 1

        for u, v, cnt_s, mean_r in stack_edges:
            if sheet_num[u] == UNSET or sheet_num[v] == UNSET:
                continue
            k = int(sheet_num[v]) - int(sheet_num[u]) + 1
            if k == 1 and 1.5 <= mean_r <= 2.7:
                decision_counts["morceaux_colles_double_epaisseur"] += 1
                stack_k_table[(u, v)] = 1
            elif k >= 2 and (0.55 * k <= mean_r <= 1.65 * k):
                decision_counts["piles_comptees_par_boucle"] += 1
                stack_k_table[(u, v)] = k
            else:
                decision_counts["incertains"] += 1

    T["votes_et_numerotation_s"] = round(time.perf_counter() - t0, 4)

    # ---- Étape 5 : assembler TOUS les îlots N == 0 + contacts + piles + feuilles faibles
    # IMPORTANT : on lance la fermeture AVANT la composante connexe finale de l'amorce,
    # afin que les îlots N == 0 séparés par une lacune ≤ 10 colonnes soient proprement raccordés !
    t0 = time.perf_counter()
    H_lo = np.full((nz, nx), np.nan, dtype=np.float64)
    H_hi = np.full((nz, nx), np.nan, dtype=np.float64)
    E = np.zeros((nz, nx), dtype=np.uint8)
    marge = np.full((nz, nx), np.inf, dtype=np.float32)

    s_anchor = np.flatnonzero(core_nid == anchor_core)
    za, xa = np.divmod(col_seg[s_anchor], nx)
    H_lo[za, xa] = seg_lo[s_anchor]
    H_hi[za, xa] = seg_hi[s_anchor]
    E[za, xa] = ETAT_R
    marge[za, xa] = 0.25
    used_core = {anchor_core}

    # Réunir les autres nappes-cœur portant N == 0 sous règle de sûreté stricte :
    #   - soit directement reliées par double continuité LO+HI (direct_n0, sans conflit)
    #   - soit confirmées par >= 2 arêtes de boucle indépendantes sans aucun conflit (node_bad == 0 et node_ok >= 120)
    # On ne tolère ni chevauchement de colonne ni déchirure > ARETE au bord.
    if enable_global_numbering and n_core > 0:
        n0_others = [
            u for u in range(n_core)
            if u != anchor_core and sheet_num[u] == 0 and (
                (u in direct_n0) or (node_bad[u] == 0 and node_ok_edges[u] >= 2 and node_ok[u] >= 120.0)
            )
        ]
    else:
        n0_others = []
    n0_sizes = np.bincount(core_nid[core_nid >= 0], minlength=n_core)
    # Priorité aux îlots reliés directement par LO+HI, puis par taille décroissante
    n0_others.sort(key=lambda u: (0 if (enable_global_numbering and u in direct_n0) else 1, -int(n0_sizes[u])))
    n_reunis_par_num = 0
    if n0_others:
        # Grouper une seule fois les segments appartenant à n0_others (évite 80+ scans de 1.8M)
        n0_lut = np.zeros(n_core, dtype=bool)
        n0_lut[n0_others] = True
        sel_n0 = np.flatnonzero((core_nid >= 0) & n0_lut[np.maximum(core_nid, 0)])
        cid_sel = core_nid[sel_n0]
        ord_sel = np.argsort(cid_sel, kind="stable")
        sel_sorted = sel_n0[ord_sel]
        cid_sorted = cid_sel[ord_sel]
        u_vals, u_starts, u_counts = np.unique(cid_sorted, return_index=True, return_counts=True)
        segs_by_u = {int(uv): sel_sorted[st : st + cnt_] for uv, st, cnt_ in zip(u_vals, u_starts, u_counts)}

        bfs_dist = np.empty(ncol, dtype=np.int16)
        bfs_near = np.empty(ncol, dtype=np.int32)
        h_lo_flat = H_lo.ravel()
        edt_dirty = True

        for u in n0_others:
            su = segs_by_u.get(u)
            if su is None or len(su) == 0:
                continue
            cols_u = col_seg[su]
            zu, xu = np.divmod(cols_u, nx)
            if (E[zu, xu] > 0).any():
                continue
            # Vérification locale des déchirures > ARETE aux 4 voisins de (zu, xu) sans allouer 2 grilles 401×401
            y_su = seg_lo[su].astype(np.float64)
            tear = False
            for dz_s, dx_s in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                zn, xn = zu + dz_s, xu + dx_s
                inb = (zn >= 0) & (zn < nz) & (xn >= 0) & (xn < nx)
                if not inb.any():
                    continue
                zn_v, xn_v = zn[inb], xn[inb]
                occ_n = E[zn_v, xn_v] > 0
                if occ_n.any():
                    if (np.abs(y_su[inb][occ_n] - H_lo[zn_v[occ_n], xn_v[occ_n]]) > ARETE).any():
                        tear = True
                        break
            if tear:
                continue
            if enable_global_numbering and u not in direct_n0:
                if edt_dirty:
                    lib.num_bounded_nearest_2d(_p(E, C.c_uint8), nz, nx, 12, bfs_dist.ctypes.data_as(C.POINTER(C.c_int16)), _p(bfs_near, C.c_int32))
                    edt_dirty = False
                d_u = bfs_dist[cols_u]
                near = d_u <= 12
                if near.any():
                    h_seam_diff = np.abs(seg_lo[su[near]] - h_lo_flat[bfs_near[cols_u[near]]])
                    if float(np.median(h_seam_diff)) > 2.5 + 0.25 * float(np.median(d_u[near])):
                        continue
            H_lo[zu, xu] = seg_lo[su]
            H_hi[zu, xu] = seg_hi[su]
            E[zu, xu] = ETAT_R
            marge[zu, xu] = 0.25
            used_core.add(u)
            n_reunis_par_num += int(len(su))
            edt_dirty = True

    # Split pockets / abrupt thickness jumps on the recto face:
    # nappe-cœur dans la même composante mono-face LO que l'amorce, 0 chevauchement, 0 déchirure > ARETE,
    # à distance <= 4 col de E > 0 et médiane d'écart de hauteur <= 1.5 vox (évite tout faux tour !).
    if enable_global_numbering and n_core > 0:
        anchor_lo_cc = int(nap_lo["comp_id"][seed_seg])
        if anchor_lo_cc >= 0:
            same_lo_cands = np.unique(core_nid[(core_nid >= 0) & (nap_lo["comp_id"] == anchor_lo_cc)])
            pock_cands = [int(u) for u in same_lo_cands if int(u) not in used_core]
            if pock_cands:
                pock_cands.sort(key=lambda u: -int(n0_sizes[u]))
                p_lut = np.zeros(n_core, dtype=bool)
                p_lut[pock_cands] = True
                sel_p = np.flatnonzero((core_nid >= 0) & p_lut[np.maximum(core_nid, 0)])
                cid_p = core_nid[sel_p]
                ord_p = np.argsort(cid_p, kind="stable")
                sel_ps, cid_ps = sel_p[ord_p], cid_p[ord_p]
                uv_p, st_p, cnt_p = np.unique(cid_ps, return_index=True, return_counts=True)
                p_segs = {int(uv): sel_ps[st : st + cn] for uv, st, cn in zip(uv_p, st_p, cnt_p)}
                p_dist = np.empty(ncol, dtype=np.int16)
                p_near = np.empty(ncol, dtype=np.int32)
                lib.num_bounded_nearest_2d(_p(E, C.c_uint8), nz, nx, 4, p_dist.ctypes.data_as(C.POINTER(C.c_int16)), _p(p_near, C.c_int32))
                h_lo_flat = H_lo.ravel()
                for u in pock_cands:
                    su = p_segs.get(u)
                    if su is None or len(su) == 0:
                        continue
                    cols_u = col_seg[su]
                    zu, xu = np.divmod(cols_u, nx)
                    if (E[zu, xu] > 0).any():
                        continue
                    y_su = seg_lo[su].astype(np.float64)
                    tear = False
                    for dz_s, dx_s in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        zn, xn = zu + dz_s, xu + dx_s
                        inb = (zn >= 0) & (zn < nz) & (xn >= 0) & (xn < nx)
                        if not inb.any():
                            continue
                        zn_v, xn_v = zn[inb], xn[inb]
                        occ_n = E[zn_v, xn_v] > 0
                        if occ_n.any():
                            if (np.abs(y_su[inb][occ_n] - H_lo[zn_v[occ_n], xn_v[occ_n]]) > ARETE).any():
                                tear = True
                                break
                    if tear:
                        continue
                    d_u = p_dist[cols_u]
                    near = d_u <= 4
                    if int(near.sum()) < 4:
                        continue
                    h_seam_diff = np.abs(seg_lo[su[near]] - h_lo_flat[p_near[cols_u[near]]])
                    if float(np.median(h_seam_diff)) > 1.5:
                        continue
                    H_lo[zu, xu] = seg_lo[su]
                    H_hi[zu, xu] = seg_hi[su]
                    E[zu, xu] = ETAT_R
                    marge[zu, xu] = 0.25
                    used_core.add(u)
                    n_reunis_par_num += int(len(su))

    # Single-face contact propagation (visible LO or HI face):
    # composantes connexes des SEULS segments de contact, admises si le paquet touche `valid_seg`
    # et ne touche aucun segment `other_core`, avec élagage 2D strict des déchirures > ARETE.
    n_contact_lo = 0
    n_contact_hi = 0
    if enable_contacts:
        valid_core_lut = np.zeros(max(n_core, 1), dtype=np.uint8)
        for uc in used_core:
            if 0 <= uc < n_core:
                valid_core_lut[uc] = 1
        valid_seg_u8 = np.where(core_nid >= 0, valid_core_lut[np.maximum(core_nid, 0)], 0).astype(np.uint8)
        other_core_u8 = ((core_nid >= 0) & (valid_seg_u8 == 0)).astype(np.uint8)
        col_seg_c = np.ascontiguousarray(col_seg, dtype=np.int32)

        def add_contact_packets_native(cand_mask, eu_f, ev_f, h_arr, h_hi_arr, state_code, marge_val):
            cand_u8 = np.ascontiguousarray(cand_mask, dtype=np.uint8)
            cp_in = _ContactPacketsIn(
                cand_mask=_p(cand_u8, C.c_uint8),
                valid_seg=_p(valid_seg_u8, C.c_uint8),
                other_core=_p(other_core_u8, C.c_uint8),
                edge_u=_p(eu_f, C.c_int32),
                edge_v=_p(ev_f, C.c_int32),
                n_edges=len(eu_f),
                col_seg=_p(col_seg_c, C.c_int32),
                h_arr=_p(h_arr, C.c_float),
                h_hi_arr=_p(h_hi_arr, C.c_float) if h_hi_arr is not None else C.POINTER(C.c_float)(),
                H_lo=_p(H_lo, C.c_double),
                H_hi=_p(H_hi, C.c_double) if h_hi_arr is not None else C.POINTER(C.c_double)(),
                E=_p(E, C.c_uint8),
                marge=_p(marge, C.c_float),
                nseg=nseg,
                nz=nz,
                nx=nx,
                state_code=int(state_code),
                marge_val=float(marge_val),
                arete=float(ARETE),
            )
            return int(lib.num_add_contact_packets(C.byref(cp_in)))

        cand_c5 = (seg_clo == 1) & (seg_chi != 1) & (seg_inc == 0)
        n_contact_lo = add_contact_packets_native(cand_c5, nap_lo["edge_u"], nap_lo["edge_v"], seg_lo, None, ETAT_R, 0.35)

        cand_c6 = (seg_chi == 1) & (seg_clo == 2) & (seg_inc == 0)
        n_contact_hi = add_contact_packets_native(cand_c6, nap_hi["edge_u"], nap_hi["edge_v"], seg_lo, seg_hi, ETAT_J, 0.60)

    # Fused stacks resolved by loop count around N == 0:
    n_pile_creux = 0
    n_pile_interp = 0
    if enable_global_numbering and enable_troughs and stack_k_table:
        rel_list = [
            (u, v, k) for (u, v), k in stack_k_table.items()
            if k >= 2 and int(sheet_num[u]) <= 0 <= int(sheet_num[v])
        ]
        if rel_list:
            dist_open = np.ascontiguousarray(ndi.distance_transform_edt(E == 0), dtype=np.float32)
            su_arr = np.array([x[0] for x in rel_list], dtype=np.int32)
            sv_arr = np.array([x[1] for x in rel_list], dtype=np.int32)
            sk_arr = np.array([x[2] for x in rel_list], dtype=np.int32)
            ps_in = _ProjectStacksIn(
                seg_ptr=_p(seg_ptr, C.c_int32), seg_lo=_p(seg_lo, C.c_float), seg_hi=_p(seg_hi, C.c_float),
                seg_clo=_p(seg_clo, C.c_uint8), seg_inc=_p(seg_inc, C.c_uint8), core_nid=_p(core_nid, C.c_int32),
                lo_cc=_p(nap_lo["comp_id"], C.c_int32), hi_cc=_p(nap_hi["comp_id"], C.c_int32),
                sheet_num=_p(sheet_num, C.c_int32),
                tro_ptr=_p(tro_ptr, C.c_int32), tro_y=_p(tro_y, C.c_float), tro_seg=_p(tro_seg, C.c_int32),
                EL_map=_p(EL_map, C.c_float), dist_open=_p(dist_open, C.c_float),
                stack_u=_p(su_arr, C.c_int32), stack_v=_p(sv_arr, C.c_int32), stack_k=_p(sk_arr, C.c_int32),
                n_stacks=len(rel_list), nseg=nseg, n_core=n_core,
                n_lo_cc=int(nap_lo["n_comp"]), n_hi_cc=int(nap_hi["n_comp"]),
                nz=nz, nx=nx, arete=float(ARETE),
                H_lo=_p(H_lo, C.c_double), H_hi=_p(H_hi, C.c_double), E=_p(E, C.c_uint8), marge=_p(marge, C.c_float),
            )
            out_ci = np.zeros(2, dtype=np.int32)
            lib.num_project_stacks(C.byref(ps_in), _p(out_ci, C.c_int32))
            n_pile_creux = int(out_ci[0])
            n_pile_interp = int(out_ci[1])

    # Thin sheets bracketed between N == -1 below and N == +1 above:
    n_faible_recup = 0
    if enable_global_numbering and enable_weak_search and loop_discrepancies_minus1:
        col_seg_c = np.ascontiguousarray(col_seg, dtype=np.int32)
        n_faible_recup = int(lib.num_project_weak_sheets(
            _p(col_seg_c, C.c_int32), _p(core_nid, C.c_int32), _p(sheet_num, C.c_int32),
            _p(seg_lo, C.c_float), _p(seg_hi, C.c_float),
            _p(lo_ptr, C.c_int32), _p(lo_y, C.c_float), _p(lo_inc, C.c_uint8),
            nseg, nz, nx, float(ARETE),
            _p(H_lo, C.c_double), _p(E, C.c_uint8), _p(marge, C.c_float),
        ))

    T["projection_piles_s"] = round(time.perf_counter() - t0, 4)

    # ---- Étape 6 : Fermeture C++17 par les deux rives AVANT la composante finale de l'amorce !
    # Relie automatiquement les îlots N == 0 séparés par une lacune ≤ 10 colonnes !
    t0 = time.perf_counter()
    ep_sheet = np.where((E == ETAT_R) & np.isfinite(H_hi) & np.isfinite(H_lo), H_hi - H_lo, np.nan)
    val_es = np.isfinite(ep_sheet)
    if val_es.any():
        num_e = ndi.uniform_filter(np.where(val_es, ep_sheet, 0.0).astype(np.float32), size=7, mode="nearest")
        den_e = ndi.uniform_filter(val_es.astype(np.float32), size=7, mode="nearest")
        EL_sheet = np.where(den_e > 1e-4, num_e / np.maximum(den_e, 1e-4), np.nan)
        inc_e = ~np.isfinite(EL_sheet)
        if inc_e.any():
            ii, jj = ndi.distance_transform_edt(inc_e, return_distances=False, return_indices=True)
            EL_sheet = EL_sheet[ii, jj]
        EL_sheet = np.ascontiguousarray(EL_sheet, dtype=np.float32)
    else:
        EL_sheet = EL_map.copy()

    tours_fermeture = []
    if enable_closure:
        H_lo_c = np.ascontiguousarray(H_lo, dtype=np.float64)
        E_c = np.ascontiguousarray(E, dtype=np.uint8)
        M_c = np.ascontiguousarray(marge, dtype=np.float32)
        cl_in = _ClosureIn(
            S=_p(S, C.c_float), mil_map=_p(mil_map, C.c_float),
            lo_ptr=_p(lo_ptr, C.c_int32), lo_y=_p(lo_y, C.c_float), lo_cls=_p(lo_cls, C.c_uint8), lo_inc=_p(lo_inc, C.c_uint8),
            hi_ptr=_p(hi_ptr, C.c_int32), hi_y=_p(hi_y, C.c_float), hi_cls=_p(hi_cls, C.c_uint8), hi_inc=_p(hi_inc, C.c_uint8),
            tro_ptr=_p(tro_ptr, C.c_int32), tro_y=_p(tro_y, C.c_float), EL_sheet=_p(EL_sheet, C.c_float),
            H_lo=_p(H_lo_c, C.c_double), E=_p(E_c, C.c_uint8), marge=_p(M_c, C.c_float),
            nz=nz, ny=ny, nx=nx, pont=PONT, enable_troughs=1 if enable_troughs else 0,
            mesure_mode=1, tol=TOL, arete=ARETE, pente=PENTE,
        )
        for _ in range(15):
            n_add = int(lib.num_closure_pass(C.byref(cl_in)))
            tours_fermeture.append(n_add)
            if n_add == 0:
                break
        cl_in.mesure_mode = 0
        tours_fermeture.append(("P", int(lib.num_closure_pass(C.byref(cl_in)))))
        H_lo, E, marge = H_lo_c, E_c, M_c

    # ---- Étape 7 : composante connexe finale de l'amorce (C++17) + face opposée H_hi (C++17)
    M = E > 0
    _, cc = grid_cc_2d_native(H_lo, M, ARETE)
    V = M & (cc == cc[sz, sx])

    H_lo = np.where(V, H_lo, np.nan).astype(np.float32)
    E = np.where(V, E, ETAT_VIDE).astype(np.uint8)
    marge = np.where(V, marge, np.inf).astype(np.float32)

    # Compléter H_hi pour toute colonne livrée où H_hi manquait (C++17)
    H_hi_c = np.ascontiguousarray(H_hi, dtype=np.float64)
    V_u8 = np.ascontiguousarray(V, dtype=np.uint8)
    lib.num_complete_h_hi(
        _p(V_u8, C.c_uint8), _p(H_lo, C.c_float), _p(EL_sheet, C.c_float),
        _p(hi_ptr, C.c_int32), _p(hi_y, C.c_float), _p(hi_inc, C.c_uint8),
        nz, nx, _p(H_hi_c, C.c_double),
    )
    H_hi = np.where(V, H_hi_c, np.nan).astype(np.float32)
    lisible = V & (marge <= TOL)
    T["fermeture_et_livraison_s"] = round(time.perf_counter() - t0, 4)

    # ---- Étape 8 : catalogue multi-feuilles + recensement direct indépendant (C++17, cas 26)
    t0 = time.perf_counter()
    seg_num = np.where(core_nid >= 0, sheet_num[np.maximum(core_nid, 0)], UNSET)
    seg_numbered = seg_num != UNSET
    numbered_sheet_ids = sorted(set(int(x) for x in sheet_num if x != UNSET))
    count_num_col = np.bincount(col_seg[seg_numbered], minlength=ncol).reshape(nz, nx)

    idx_num = np.flatnonzero(seg_numbered)
    if len(idx_num) > 0:
        ridge_ptr, ridge_y = P_cs["ridge_ptr"], P_cs["ridge_y"]
        step = max(1, len(idx_num) // 20000)
        samp = np.ascontiguousarray(idx_num[::step], dtype=np.int32)
        col_seg_c = np.ascontiguousarray(col_seg, dtype=np.int32)
        hits = int(lib.num_recensement_direct(
            _p(samp, C.c_int32), len(samp), _p(col_seg_c, C.c_int32),
            _p(seg_lo, C.c_float), _p(seg_hi, C.c_float),
            _p(ridge_ptr, C.c_int32), _p(ridge_y, C.c_float),
        ))
        recensement_match = round(hits / max(len(samp), 1), 4)
    else:
        recensement_match = None

    with np.errstate(invalid="ignore"):
        sauts = int(
            ((V[1:] & V[:-1]) & (np.abs(H_lo[1:] - H_lo[:-1]) > ARETE)).sum()
            + ((V[:, 1:] & V[:, :-1]) & (np.abs(H_lo[:, 1:] - H_lo[:, :-1]) > ARETE)).sum()
        )
    T["audit_s"] = round(time.perf_counter() - t0, 4)
    T["total_s"] = round(time.perf_counter() - t_all, 4)

    sheets_summary = {str(sid): int((seg_num == sid).sum()) for sid in numbered_sheet_ids}
    compte = {
        "n_core_nappes": n_core,
        "flottants_ecartes": n_flottants,
        "nappes_pli_suspecte": int(steep_core.sum()),
        "coupes_minimales_dinic": n_cuts_dinic,
        "epaisseur_globale_vox": round(e_global, 3),
        "votes": votes_meta,
        "table_decision": decision_counts,
        "feuilles_numerotees_count": len(numbered_sheet_ids),
        "feuilles_numerotees_ids": numbered_sheet_ids,
        "colonnes_par_feuille_numerotee": sheets_summary,
        "colonnes_reunies_par_numerotation": n_reunis_par_num,
        "contacts": {"LO_visible": n_contact_lo, "HI_visible": n_contact_hi},
        "piles_recuperees": {"creux": n_pile_creux, "interp": n_pile_interp},
        "feuilles_fines_recuperees": n_faible_recup,
        "tours_fermeture": tours_fermeture,
        "feuille_livree": int(V.sum()),
        "lisible_marge_1_5": int(lisible.sum()),
        "part_lisible": round(float(lisible.sum()) / max(int(V.sum()), 1), 4),
        "colonnes_par_etat": {NOMS_ETAT[k]: int((V & (E == k)).sum()) for k in (1, 2, 3, 4, 5, 6)},
        "sauts_de_plus_de_2_voxels": sauts,
        "recensement_direct_concordance": recensement_match,
    }

    return dict(
        H=H_lo,
        H_hi=H_hi,
        V=V,
        etat=E,
        marge_vox=marge,
        lisible=lisible,
        epaisseur_locale=EL_sheet,
        seg_num=seg_num.astype(np.int32),
        count_num_col=count_num_col.astype(np.uint16),
        temps=T,
        compte=compte,
    )
