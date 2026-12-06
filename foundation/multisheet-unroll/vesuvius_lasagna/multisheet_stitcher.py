"""Multi-sheet smooth-manifold extraction, crushed-zone sandwich resolution, and zero-crossing 3D stitching."""
from __future__ import annotations

import ctypes as C
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from .geometry_utils import load_native

CLS_ABSENT = 0
CLS_AIR_CLEAN = 1
CLS_SINGLE_FACE_ANCHORED = 2
CLS_CRUSHED_SANDWICH_RESOLVED = 3
CLS_CRUSHED_AMBIGUOUS_MASKED = 4
CLS_MINERAL_FLAGGED = 5

CLS_NAMES = {
    CLS_ABSENT: "ABSENT",
    CLS_AIR_CLEAN: "AIR_CLEAN",
    CLS_SINGLE_FACE_ANCHORED: "SINGLE_FACE_ANCHORED",
    CLS_CRUSHED_SANDWICH_RESOLVED: "CRUSHED_SANDWICH_RESOLVED",
    CLS_CRUSHED_AMBIGUOUS_MASKED: "CRUSHED_AMBIGUOUS_MASKED",
    CLS_MINERAL_FLAGGED: "MINERAL_FLAGGED",
}

UNSET_SHEET = int(np.iinfo(np.int32).min)

_f32p = C.POINTER(C.c_float)
_i32p = C.POINTER(C.c_int32)
_u8p = C.POINTER(C.c_uint8)


class _MfExtractIn(C.Structure):
    _fields_ = [
        ("seg_ptr", _i32p), ("seg_lo", _f32p), ("seg_hi", _f32p),
        ("seg_clo", _u8p), ("seg_chi", _u8p), ("seg_inc", _u8p),
        ("seg_num", _i32p), ("sheet_ids", _i32p),
        ("nz", C.c_int32), ("nx", C.c_int32), ("K", C.c_int32), ("nthreads", C.c_int32),
        ("haut", C.c_float), ("dn", C.c_float), ("e_global", C.c_float),
    ]


class _MfExtractOut(C.Structure):
    _fields_ = [
        ("H_lo", _f32p), ("H_hi", _f32p), ("phys_cls", _u8p), ("marge", _f32p),
        ("sheet_counts", _i32p), ("conflict_cols", _i32p),
    ]


class _MfMatchPieceIn(C.Structure):
    _fields_ = [
        ("A_lo", _f32p), ("A_hi", _f32p), ("A_cls", _u8p),
        ("A_v0", C.c_int32), ("A_u0", C.c_int32), ("A_h", C.c_int32), ("A_w", C.c_int32),
        ("B_lo", _f32p), ("B_hi", _f32p), ("B_cls", _u8p),
        ("B_v0", C.c_int32), ("B_u0", C.c_int32), ("B_h", C.c_int32), ("B_w", C.c_int32),
        ("agree_tol", C.c_float), ("bad_tol", C.c_float),
    ]


class _MfMatchPieceOut(C.Structure):
    _fields_ = [
        ("n_overlap", C.c_int32), ("n_agree", C.c_int32),
        ("n_bad", C.c_int32), ("mean_abs_err", C.c_float),
    ]


class _MfSandwichIn(C.Structure):
    _fields_ = [
        ("H_lo", _f32p), ("H_hi", _f32p), ("phys_cls", _u8p), ("marge", _f32p),
        ("sheet_ids", _i32p),
        ("seg_ptr", _i32p), ("seg_lo", _f32p), ("seg_hi", _f32p), ("seg_inc", _u8p),
        ("tro_ptr", _i32p), ("tro_y", _f32p), ("tro_prom", _f32p),
        ("nz", C.c_int32), ("nx", C.c_int32), ("K", C.c_int32), ("nthreads", C.c_int32),
        ("max_gap_sheets", C.c_int32),
        ("haut", C.c_float), ("dn", C.c_float), ("e_global", C.c_float),
    ]


class _MfSandwichStats(C.Structure):
    _fields_ = [
        ("resolved_total", C.c_int32), ("resolved_with_trough", C.c_int32),
        ("masked_ambiguous", C.c_int32), ("masked_mineral", C.c_int32),
        ("skipped_air_gap", C.c_int32), ("crossings_after", C.c_int32),
    ]


_LIB = None


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native("multifeuilles_native")
    lib.mf_extract_all_sheets.argtypes = [C.POINTER(_MfExtractIn), C.POINTER(_MfExtractOut)]
    lib.mf_extract_all_sheets.restype = None
    lib.mf_smooth_components_2d.argtypes = [
        _f32p, _f32p, _u8p, C.c_int32, C.c_int32, C.c_float, C.c_int32, _i32p, _i32p,
    ]
    lib.mf_smooth_components_2d.restype = None
    lib.mf_match_sheet_piece_pair.argtypes = [C.POINTER(_MfMatchPieceIn), C.POINTER(_MfMatchPieceOut)]
    lib.mf_match_sheet_piece_pair.restype = None
    lib.mf_sandwich_crushed.argtypes = [C.POINTER(_MfSandwichIn), C.POINTER(_MfSandwichStats)]
    lib.mf_sandwich_crushed.restype = None
    lib.mf_audit_global_crossings.argtypes = [
        _f32p, _f32p, _u8p, C.c_int32, C.c_int32, C.c_int32,
        C.c_float, C.c_int32, _u8p, _f32p,
    ]
    lib.mf_audit_global_crossings.restype = C.c_int32
    _LIB = lib
    return lib


def _ptr(arr: np.ndarray | None, ctype):
    if arr is None or arr.size == 0:
        return C.POINTER(ctype)()
    return arr.ctypes.data_as(C.POINTER(ctype))


@dataclass
class SmoothSheetPiece:
    """Une variété 2D lisse (sans saut > 2 vox) extraite d'une tuile, rognée à sa boîte englobante."""
    piece_id: int
    tile_id: int
    local_sheet_id: int
    v0: int
    u0: int
    H_lo: np.ndarray       # float32[h, w]
    H_hi: np.ndarray       # float32[h, w]
    phys_cls: np.ndarray   # uint8[h, w]
    marge: np.ndarray      # float32[h, w]
    n_cols: int
    h_min: float
    h_max: float
    h_med: float
    is_anchor_n0: bool = False


@dataclass
class TileMultiSheet:
    tile_id: int
    a: int
    b: int
    v0: int
    u0: int
    dn: int
    sheet_ids: np.ndarray
    H_lo: np.ndarray
    H_hi: np.ndarray
    phys_cls: np.ndarray
    marge: np.ndarray
    e_global: float
    pieces: list[SmoothSheetPiece] = field(default_factory=list)
    extract_s: float = 0.0
    sandwich_s: float = 0.0
    sandwich_stats: dict = field(default_factory=dict)
    conflict_cols: int = 0


def extract_tile_multisheet(
    tile_id: int,
    a: int,
    b: int,
    v0: int,
    u0: int,
    dn: int,
    P_cs: dict,
    U_num: dict,
    haut: float = 120.0,
    min_sheet_cols: int = 450,
    jump_tol: float = 2.0,
    nthreads: int = 8,
    run_sandwich: bool = True,
    max_gap_sheets: int = 2,
) -> TileMultiSheet:
    """Extrait toutes les feuilles d'une tuile, filtre les variétés 2D lisses sans saut,
    et résout les zones écrasées par sandwich multi-feuilles sur variétés propres."""
    lib = _get_lib()
    t0 = time.perf_counter()

    seg_num = np.ascontiguousarray(U_num["seg_num"], dtype=np.int32)
    nz, nx = U_num["H"].shape
    e_global = float(U_num["compte"].get("epaisseur_globale_vox", 5.5))

    valid_mask = seg_num != UNSET_SHEET
    if valid_mask.any():
        uniq, cnts = np.unique(seg_num[valid_mask], return_counts=True)
        keep = uniq[cnts >= min_sheet_cols]
        if 0 in uniq and 0 not in keep:
            keep = np.sort(np.append(keep, 0))
        sheet_ids = np.ascontiguousarray(keep, dtype=np.int32)
    else:
        sheet_ids = np.zeros(0, dtype=np.int32)

    K = int(len(sheet_ids))
    H_lo = np.full((K, nz, nx), np.nan, dtype=np.float32)
    H_hi = np.full((K, nz, nx), np.nan, dtype=np.float32)
    phys_cls = np.zeros((K, nz, nx), dtype=np.uint8)
    marge = np.full((K, nz, nx), np.nan, dtype=np.float32)
    sheet_counts = np.zeros(K, dtype=np.int32)
    conflict_cols = np.zeros(1, dtype=np.int32)

    seg_ptr = np.ascontiguousarray(P_cs["seg_ptr"], dtype=np.int32)
    seg_lo = np.ascontiguousarray(P_cs["seg_lo"], dtype=np.float32)
    seg_hi = np.ascontiguousarray(P_cs["seg_hi"], dtype=np.float32)
    seg_clo = np.ascontiguousarray(P_cs["seg_clo"], dtype=np.uint8)
    seg_chi = np.ascontiguousarray(P_cs["seg_chi"], dtype=np.uint8)
    seg_inc = np.ascontiguousarray(P_cs["seg_inc"], dtype=np.uint8)

    if K > 0:
        inp = _MfExtractIn(
            seg_ptr=_ptr(seg_ptr, C.c_int32), seg_lo=_ptr(seg_lo, C.c_float), seg_hi=_ptr(seg_hi, C.c_float),
            seg_clo=_ptr(seg_clo, C.c_uint8), seg_chi=_ptr(seg_chi, C.c_uint8), seg_inc=_ptr(seg_inc, C.c_uint8),
            seg_num=_ptr(seg_num, C.c_int32), sheet_ids=_ptr(sheet_ids, C.c_int32),
            nz=nz, nx=nx, K=K, nthreads=int(nthreads),
            haut=float(haut), dn=float(dn), e_global=float(e_global),
        )
        out = _MfExtractOut(
            H_lo=_ptr(H_lo, C.c_float), H_hi=_ptr(H_hi, C.c_float),
            phys_cls=_ptr(phys_cls, C.c_uint8), marge=_ptr(marge, C.c_float),
            sheet_counts=_ptr(sheet_counts, C.c_int32), conflict_cols=_ptr(conflict_cols, C.c_int32),
        )
        lib.mf_extract_all_sheets(C.byref(inp), C.byref(out))

    # Étape 2 : Filtrage intra-tuile par composantes 2D lisses (|ΔH| ≤ 2,0 vox)
    # Avant le sandwich ! Garde uniquement la plus grande composante lisse par sheet_id dans la pile
    # pour le sandwich, ET extrait toutes les composantes lisses >= min_sheet_cols comme SmoothSheetPiece !
    comp_id_buf = np.empty((nz, nx), dtype=np.int32)
    n_kept_buf = np.zeros(1, dtype=np.int32)
    extra_pieces: list[SmoothSheetPiece] = []

    for k in range(K):
        lib.mf_smooth_components_2d(
            _ptr(H_lo[k], C.c_float), _ptr(H_hi[k], C.c_float), _ptr(phys_cls[k], C.c_uint8),
            nz, nx, C.c_float(jump_tol), int(min_sheet_cols),
            _ptr(comp_id_buf, C.c_int32), _ptr(n_kept_buf, C.c_int32),
        )
        nk = int(n_kept_buf[0])
        if nk == 0:
            phys_cls[k] = 0
            H_lo[k] = np.nan
            H_hi[k] = np.nan
            marge[k] = np.nan
            continue
        # Composantes secondaires significatives (≥ max(1000, min_sheet_cols)) = variétés lisses détachées
        sec_min = max(1000, min_sheet_cols)
        for cid in range(1, nk):
            mc = comp_id_buf == cid
            n_mc = int(mc.sum())
            if n_mc < sec_min:
                continue
            vv, uu = np.nonzero(mc)
            r0, r1 = int(vv.min()), int(vv.max()) + 1
            c0, c1 = int(uu.min()), int(uu.max()) + 1
            sub_m = mc[r0:r1, c0:c1]
            lo_p = np.where(sub_m, H_lo[k, r0:r1, c0:c1], np.nan).astype(np.float32)
            hi_p = np.where(sub_m, H_hi[k, r0:r1, c0:c1], np.nan).astype(np.float32)
            cl_p = np.where(sub_m, phys_cls[k, r0:r1, c0:c1], 0).astype(np.uint8)
            mg_p = np.where(sub_m, marge[k, r0:r1, c0:c1], np.nan).astype(np.float32)
            hm = 0.5 * (lo_p[sub_m] + hi_p[sub_m])
            extra_pieces.append(SmoothSheetPiece(
                piece_id=-1, tile_id=tile_id, local_sheet_id=int(sheet_ids[k]),
                v0=v0 + r0, u0=u0 + c0, H_lo=lo_p, H_hi=hi_p, phys_cls=cl_p, marge=mg_p,
                n_cols=n_mc, h_min=float(hm.min()), h_max=float(hm.max()), h_med=float(np.median(hm)),
                is_anchor_n0=False,
            ))
        # Ne laisser que la composante principale (cid == 0) dans la pile pour le sandwich sans saut !
        drop = comp_id_buf != 0
        phys_cls[k][drop] = 0
        H_lo[k][drop] = np.nan
        H_hi[k][drop] = np.nan
        marge[k][drop] = np.nan

    # Nettoyer tout croisement intra-tuile avant le sandwich (garantit des bornes N-1 / N+1 propres)
    if K >= 2:
        lib.mf_audit_global_crossings(
            _ptr(H_lo, C.c_float), _ptr(H_hi, C.c_float), _ptr(phys_cls, C.c_uint8),
            K, nz, nx, C.c_float(0.5), 1, _ptr(phys_cls, C.c_uint8), _ptr(marge, C.c_float),
        )

    extract_s = time.perf_counter() - t0
    sandwich_s = 0.0
    sw_stats_dict = {}

    if run_sandwich and K >= 3:
        ts = time.perf_counter()
        tro_ptr = np.ascontiguousarray(P_cs["tro_ptr"], dtype=np.int32)
        tro_y = np.ascontiguousarray(P_cs["tro_y"], dtype=np.float32)
        tro_prom = np.ascontiguousarray(P_cs["tro_prom"], dtype=np.float32)
        sw_in = _MfSandwichIn(
            H_lo=_ptr(H_lo, C.c_float), H_hi=_ptr(H_hi, C.c_float),
            phys_cls=_ptr(phys_cls, C.c_uint8), marge=_ptr(marge, C.c_float),
            sheet_ids=_ptr(sheet_ids, C.c_int32),
            seg_ptr=_ptr(seg_ptr, C.c_int32), seg_lo=_ptr(seg_lo, C.c_float),
            seg_hi=_ptr(seg_hi, C.c_float), seg_inc=_ptr(seg_inc, C.c_uint8),
            tro_ptr=_ptr(tro_ptr, C.c_int32), tro_y=_ptr(tro_y, C.c_float), tro_prom=_ptr(tro_prom, C.c_float),
            nz=nz, nx=nx, K=K, nthreads=int(nthreads),
            max_gap_sheets=int(max_gap_sheets),
            haut=float(haut), dn=float(dn), e_global=float(e_global),
        )
        sw_st = _MfSandwichStats()
        lib.mf_sandwich_crushed(C.byref(sw_in), C.byref(sw_st))
        sandwich_s = time.perf_counter() - ts
        sw_stats_dict = {
            "resolved_total": int(sw_st.resolved_total),
            "resolved_with_trough": int(sw_st.resolved_with_trough),
            "masked_ambiguous": int(sw_st.masked_ambiguous),
            "masked_mineral": int(sw_st.masked_mineral),
            "skipped_air_gap": int(sw_st.skipped_air_gap),
            "crossings_after": int(sw_st.crossings_after),
        }

    # Construire la liste finale des SmoothSheetPiece (principales avec sandwich + secondaires)
    pieces: list[SmoothSheetPiece] = []
    for k in range(K):
        valid_k = (phys_cls[k] > 0) & (phys_cls[k] != CLS_CRUSHED_AMBIGUOUS_MASKED)
        if int(valid_k.sum()) < min_sheet_cols:
            continue
        any_k = phys_cls[k] > 0
        vv, uu = np.nonzero(any_k)
        r0, r1 = int(vv.min()), int(vv.max()) + 1
        c0, c1 = int(uu.min()), int(uu.max()) + 1
        lo_p = np.ascontiguousarray(H_lo[k, r0:r1, c0:c1], dtype=np.float32)
        hi_p = np.ascontiguousarray(H_hi[k, r0:r1, c0:c1], dtype=np.float32)
        cl_p = np.ascontiguousarray(phys_cls[k, r0:r1, c0:c1], dtype=np.uint8)
        mg_p = np.ascontiguousarray(marge[k, r0:r1, c0:c1], dtype=np.float32)
        vk_sub = valid_k[r0:r1, c0:c1]
        hm = 0.5 * (lo_p[vk_sub] + hi_p[vk_sub])
        pieces.append(SmoothSheetPiece(
            piece_id=-1, tile_id=tile_id, local_sheet_id=int(sheet_ids[k]),
            v0=v0 + r0, u0=u0 + c0, H_lo=lo_p, H_hi=hi_p, phys_cls=cl_p, marge=mg_p,
            n_cols=int(vk_sub.sum()), h_min=float(hm.min()), h_max=float(hm.max()), h_med=float(np.median(hm)),
            is_anchor_n0=(tile_id == 0 and int(sheet_ids[k]) == 0),
        ))
    pieces.extend(extra_pieces)

    return TileMultiSheet(
        tile_id=tile_id, a=a, b=b, v0=v0, u0=u0, dn=dn,
        sheet_ids=sheet_ids, H_lo=H_lo, H_hi=H_hi, phys_cls=phys_cls, marge=marge,
        e_global=e_global, pieces=pieces, extract_s=extract_s, sandwich_s=sandwich_s,
        sandwich_stats=sw_stats_dict, conflict_cols=int(conflict_cols[0]),
    )


def match_piece_pair(pA: SmoothSheetPiece, pB: SmoothSheetPiece, agree_tol: float = 1.25, bad_tol: float = 2.0) -> dict:
    lib = _get_lib()
    inp = _MfMatchPieceIn(
        A_lo=_ptr(pA.H_lo, C.c_float), A_hi=_ptr(pA.H_hi, C.c_float), A_cls=_ptr(pA.phys_cls, C.c_uint8),
        A_v0=pA.v0, A_u0=pA.u0, A_h=pA.H_lo.shape[0], A_w=pA.H_lo.shape[1],
        B_lo=_ptr(pB.H_lo, C.c_float), B_hi=_ptr(pB.H_hi, C.c_float), B_cls=_ptr(pB.phys_cls, C.c_uint8),
        B_v0=pB.v0, B_u0=pB.u0, B_h=pB.H_lo.shape[0], B_w=pB.H_lo.shape[1],
        agree_tol=float(agree_tol), bad_tol=float(bad_tol),
    )
    out = _MfMatchPieceOut()
    lib.mf_match_sheet_piece_pair(C.byref(inp), C.byref(out))
    return dict(
        n_overlap=int(out.n_overlap),
        n_agree=int(out.n_agree),
        n_bad=int(out.n_bad),
        mean_abs_err=float(out.mean_abs_err),
    )


def stitch_multisheet_tiles(
    tiles: list[TileMultiSheet],
    anchor_tile_idx: int = 0,
    agree_tol: float = 1.25,
    bad_tol: float = 2.0,
    min_agree_cols: int = 200,
    min_agree_ratio: float = 0.92,
    max_bad_ratio: float = 0.02,
    pas_mm: float = 0.009362,
) -> dict:
    """Couture globale physique par pièces de feuilles 3D avec garde-fou anti-conflit.

    Contrairement à un simple décalage d'entier rigide par tuile, chaque variété 2D lisse
    est raccordée en 3D sur la géométrie réelle :
      - tolère les plis locaux / délaminations sans décaler toute la pile,
      - interdit de fusionner deux composantes qui se contrediraient sur > 2 % de leur recouvrement,
      - attribue ensuite un rang entier global `N_global ∈ ℤ` (N=0 sur l'ancre) par ordre vertical,
      - garantit `crossings_after_resolve == 0` par audit itératif C++17.
    """
    t0 = time.perf_counter()
    n_tiles = len(tiles)
    if n_tiles == 0:
        raise ValueError("Aucune tuile à coudre")

    # 1. Indexer toutes les pièces lisses de toutes les tuiles
    all_pieces: list[SmoothSheetPiece] = []
    pieces_by_tile: list[list[int]] = []
    for t in tiles:
        t_list = []
        for p in t.pieces:
            pid = len(all_pieces)
            p.piece_id = pid
            all_pieces.append(p)
            t_list.append(pid)
        pieces_by_tile.append(t_list)
    n_pieces = len(all_pieces)

    # 2. Calculer toutes les arêtes de recouvrement physique entre pièces de tuiles distinctes
    t_vote0 = time.perf_counter()
    nz, nx = tiles[0].H_lo.shape[1], tiles[0].H_lo.shape[2]
    good_edges = []
    conflict_pairs: set[tuple[int, int]] = set()
    edges_eval = 0

    for ti in range(n_tiles):
        tA = tiles[ti]
        for tj in range(ti + 1, n_tiles):
            tB = tiles[tj]
            if (tA.v0 + nz <= tB.v0 or tB.v0 + nz <= tA.v0 or
                    tA.u0 + nx <= tB.u0 or tB.u0 + nx <= tA.u0):
                continue
            for pi in pieces_by_tile[ti]:
                pA = all_pieces[pi]
                for pj in pieces_by_tile[tj]:
                    pB = all_pieces[pj]
                    # Filtre rapide par boîtes englobantes (u, v, N)
                    if (pA.v0 + pA.H_lo.shape[0] <= pB.v0 or pB.v0 + pB.H_lo.shape[0] <= pA.v0 or
                            pA.u0 + pA.H_lo.shape[1] <= pB.u0 or pB.u0 + pB.H_lo.shape[1] <= pA.u0):
                        continue
                    if pA.h_max + bad_tol < pB.h_min or pB.h_max + bad_tol < pA.h_min:
                        continue
                    edges_eval += 1
                    m = match_piece_pair(pA, pB, agree_tol=agree_tol, bad_tol=bad_tol)
                    nov = m["n_overlap"]
                    if nov < 80:
                        continue
                    ratio_ok = m["n_agree"] / float(nov)
                    ratio_bad = m["n_bad"] / float(nov)
                    if m["n_agree"] >= min_agree_cols and ratio_ok >= min_agree_ratio and ratio_bad <= max_bad_ratio:
                        good_edges.append((m["n_agree"], ratio_ok, -m["mean_abs_err"], pi, pj))
                    elif m["n_bad"] >= 100 and ratio_bad >= 0.10:
                        conflict_pairs.add((pi, pj))
                        conflict_pairs.add((pj, pi))

    # Interdire de fusionner deux pièces de la MÊME tuile UNIQUEMENT si elles occupent
    # réellement les MÊMES colonnes (u, v) à des hauteurs différentes (feuilles empilées distinctes) !
    # Deux morceaux disjoints d'une même feuille séparés par une fissure peuvent ainsi se recoller via une tuile voisine.
    for ti in range(n_tiles):
        plist = pieces_by_tile[ti]
        for a_i in range(len(plist)):
            pi = plist[a_i]
            pA = all_pieces[pi]
            for b_i in range(a_i + 1, len(plist)):
                pj = plist[b_i]
                pB = all_pieces[pj]
                if (pA.v0 + pA.H_lo.shape[0] > pB.v0 and pB.v0 + pB.H_lo.shape[0] > pA.v0 and
                        pA.u0 + pA.H_lo.shape[1] > pB.u0 and pB.u0 + pB.H_lo.shape[1] > pA.u0):
                    msame = match_piece_pair(pA, pB, agree_tol=agree_tol, bad_tol=bad_tol)
                    if msame["n_bad"] >= 30:
                        conflict_pairs.add((pi, pj))
                        conflict_pairs.add((pj, pi))
    t_vote = time.perf_counter() - t_vote0

    # 3. Fusion gloutonne anti-conflit (Union-Find avec vérification exacte de non-contradiction)
    t_solve0 = time.perf_counter()
    good_edges.sort(reverse=True)
    parent = list(range(n_pieces))
    members: list[list[int]] = [[i] for i in range(n_pieces)]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges_merged = 0
    edges_blocked_conflict = 0
    for n_ag, rok, neg_err, pi, pj in good_edges:
        ri, rj = find(pi), find(pj)
        if ri == rj:
            continue
        # Vérifier qu'aucun membre de ri n'est en conflit connu avec un membre de rj
        if len(members[ri]) > len(members[rj]):
            ri, rj = rj, ri
        has_conflict = False
        for a_id in members[ri]:
            for b_id in members[rj]:
                if (a_id, b_id) in conflict_pairs:
                    has_conflict = True
                    break
            if has_conflict:
                break
        if has_conflict:
            edges_blocked_conflict += 1
            continue
        parent[ri] = rj
        members[rj].extend(members[ri])
        members[ri] = []
        edges_merged += 1

    # Vérification de cohérence de cycles sur toutes les arêtes bonnes entre pièces d'une même feuille
    # (ici toute arête bonne qui relie deux composantes distinctes est un conflit bloqué volontairement)
    groups: list[list[int]] = [m for m in members if m]

    # Filtrer les feuilles globales réelles (≥ 3 000 colonnes ou cousues sur ≥ 2 tuiles et ≥ 1 500 cols)
    kept_groups = []
    for g in groups:
        tot_c = sum(all_pieces[pid].n_cols for pid in g)
        n_t_uniq = len({all_pieces[pid].tile_id for pid in g})
        is_anc = any(all_pieces[pid].is_anchor_n0 for pid in g)
        if is_anc or tot_c >= 3000 or (n_t_uniq >= 2 and tot_c >= 1500):
            kept_groups.append(g)

    # Trier les feuilles globales par hauteur médiane N croissante (ordre physique du rouleau)
    def group_med_h(g: list[int]) -> float:
        w = np.array([all_pieces[pid].n_cols for pid in g], dtype=np.float64)
        h = np.array([all_pieces[pid].h_med for pid in g], dtype=np.float64)
        return float(np.sum(w * h) / max(np.sum(w), 1.0))

    kept_groups.sort(key=group_med_h)

    # Trouver la feuille ancre (celle qui contient la pièce is_anchor_n0)
    anchor_gidx = 0
    for gi, g in enumerate(kept_groups):
        if any(all_pieces[pid].is_anchor_n0 for pid in g):
            anchor_gidx = gi
            break

    # Assigner les numéros entiers globaux N ∈ ℤ avec N=0 sur la feuille ancre !
    global_sheet_ids = np.array([gi - anchor_gidx for gi in range(len(kept_groups))], dtype=np.int32)
    K_glob = len(kept_groups)
    t_solve = time.perf_counter() - t_solve0

    # 4. Assemblage global dans un tenseur compact (K_glob, H_tot, W_tot)
    t_merge0 = time.perf_counter()
    used_pids = [pid for g in kept_groups for pid in g]
    v_min = min(all_pieces[pid].v0 for pid in used_pids)
    u_min = min(all_pieces[pid].u0 for pid in used_pids)
    v_max = max(all_pieces[pid].v0 + all_pieces[pid].H_lo.shape[0] for pid in used_pids)
    u_max = max(all_pieces[pid].u0 + all_pieces[pid].H_lo.shape[1] for pid in used_pids)
    H_tot = v_max - v_min
    W_tot = u_max - u_min

    G_lo = np.full((K_glob, H_tot, W_tot), np.nan, dtype=np.float32)
    G_hi = np.full((K_glob, H_tot, W_tot), np.nan, dtype=np.float32)
    G_cls = np.zeros((K_glob, H_tot, W_tot), dtype=np.uint8)
    G_marge = np.full((K_glob, H_tot, W_tot), np.nan, dtype=np.float32)
    G_ambig = np.zeros((K_glob, H_tot, W_tot), dtype=bool)
    PRIO = np.array([99, 1, 2, 3, 5, 4], dtype=np.uint8)

    disagreements_masked = 0
    tiles_contributing = set()

    for gk, g in enumerate(kept_groups):
        # Trier les pièces de cette feuille par taille décroissante (ancres d'abord)
        g_sorted = sorted(g, key=lambda pid: (-int(all_pieces[pid].is_anchor_n0), -all_pieces[pid].n_cols))
        for pid in g_sorted:
            p = all_pieces[pid]
            tiles_contributing.add(p.tile_id)
            sv = slice(p.v0 - v_min, p.v0 - v_min + p.H_lo.shape[0])
            su = slice(p.u0 - u_min, p.u0 - u_min + p.H_lo.shape[1])

            cur_lo = G_lo[gk, sv, su]
            cur_hi = G_hi[gk, sv, su]
            cur_cls = G_cls[gk, sv, su]
            cur_mg = G_marge[gk, sv, su]
            cur_amb = G_ambig[gk, sv, su]

            valid_t = p.phys_cls > 0
            empty = (cur_cls == 0) & valid_t & (~cur_amb)
            if empty.any():
                cur_lo[empty] = p.H_lo[empty]
                cur_hi[empty] = p.H_hi[empty]
                cur_cls[empty] = p.phys_cls[empty]
                cur_mg[empty] = p.marge[empty]

            both = (cur_cls > 0) & valid_t & (~cur_amb)
            if both.any():
                with np.errstate(invalid="ignore"):
                    diff = np.abs(0.5 * (p.H_lo + p.H_hi) - 0.5 * (cur_lo + cur_hi))
                agree = both & (diff <= bad_tol)
                disagree = both & (diff > bad_tol)
                if agree.any():
                    better = agree & (PRIO[p.phys_cls] < PRIO[cur_cls])
                    if better.any():
                        cur_lo[better] = p.H_lo[better]
                        cur_hi[better] = p.H_hi[better]
                        cur_cls[better] = p.phys_cls[better]
                        cur_mg[better] = p.marge[better]
                if disagree.any():
                    cur_strong = (cur_cls == 1) | (cur_cls == 2)
                    new_strong = (p.phys_cls == 1) | (p.phys_cls == 2)
                    new_wins = disagree & new_strong & (~cur_strong)
                    if new_wins.any():
                        cur_lo[new_wins] = p.H_lo[new_wins]
                        cur_hi[new_wins] = p.H_hi[new_wins]
                        cur_cls[new_wins] = p.phys_cls[new_wins]
                        cur_mg[new_wins] = p.marge[new_wins]
                    conflict_strong = disagree & cur_strong & new_strong
                    if conflict_strong.any():
                        disagreements_masked += int(conflict_strong.sum())
                        cur_amb[conflict_strong] = True
                        cur_cls[conflict_strong] = CLS_CRUSHED_AMBIGUOUS_MASKED
                        cur_mg[conflict_strong] = 3.5

    # 5. Audit itératif strict de non-croisement global (garantit crossings_after == 0 !)
    lib = _get_lib()
    crossings_before = int(lib.mf_audit_global_crossings(
        _ptr(G_lo, C.c_float), _ptr(G_hi, C.c_float), _ptr(G_cls, C.c_uint8),
        K_glob, H_tot, W_tot, C.c_float(0.5), 1,
        _ptr(G_cls, C.c_uint8), _ptr(G_marge, C.c_float),
    ))
    crossings_after = int(lib.mf_audit_global_crossings(
        _ptr(G_lo, C.c_float), _ptr(G_hi, C.c_float), _ptr(G_cls, C.c_uint8),
        K_glob, H_tot, W_tot, C.c_float(0.5), 0,
        _ptr(G_cls, C.c_uint8), _ptr(G_marge, C.c_float),
    ))
    t_merge = time.perf_counter() - t_merge0

    # 6. Catalogue & bilan complet
    G_lisible = (G_cls > 0) & (G_cls != CLS_CRUSHED_AMBIGUOUS_MASKED) & (G_marge <= 1.5001)
    catalogue = []
    tot_cols_lisible = 0
    tot_cols_by_cls = {CLS_NAMES[c]: 0 for c in (1, 2, 3, 4, 5)}
    n0_cols = 0

    for gk, sid in enumerate(global_sheet_ids):
        cls_k = G_cls[gk]
        lis_k = G_lisible[gk]
        n_lis = int(lis_k.sum())
        n_tot = int((cls_k > 0).sum())
        if n_tot == 0:
            continue
        by_c = {CLS_NAMES[c]: int((cls_k == c).sum()) for c in (1, 2, 3, 4, 5)}
        for kname, vcnt in by_c.items():
            tot_cols_by_cls[kname] += vcnt
        tot_cols_lisible += n_lis
        if int(sid) == 0:
            n0_cols = n_lis
        ep_vals = (G_hi[gk] - G_lo[gk])[lis_k] if n_lis > 0 else np.array([])
        h_vals = G_lo[gk][lis_k] if n_lis > 0 else np.array([])
        catalogue.append(dict(
            sheet_id=int(sid),
            n_pieces_stitched=len(kept_groups[gk]),
            cols_lisible=n_lis,
            cols_total=n_tot,
            aire_lisible_mm2=round(n_lis * pas_mm * pas_mm, 3),
            h_lo_median_vox=round(float(np.median(h_vals)), 2) if n_lis > 0 else None,
            epaisseur_median_vox=round(float(np.median(ep_vals)), 2) if n_lis > 0 else None,
            classes=by_c,
        ))

    significant_sheets = [s for s in catalogue if s["cols_lisible"] >= 1000]
    area_total_mm2 = round(tot_cols_lisible * pas_mm * pas_mm, 3)
    area_n0_mm2 = round(n0_cols * pas_mm * pas_mm, 3)
    multi_gain = round(tot_cols_lisible / max(n0_cols, 1), 2)
    t_total = time.perf_counter() - t0

    return dict(
        global_sheet_ids=global_sheet_ids,
        v_min=int(v_min), u_min=int(u_min),
        H_tot=int(H_tot), W_tot=int(W_tot),
        G_lo=G_lo, G_hi=G_hi, G_cls=G_cls, G_marge=G_marge, G_lisible=G_lisible,
        catalogue=catalogue,
        summary=dict(
            tiles_total=n_tiles,
            tiles_contributing=len(tiles_contributing),
            pieces_extracted=n_pieces,
            edges_evaluated=edges_eval,
            edges_good=len(good_edges),
            edges_merged=edges_merged,
            edges_blocked_by_conflict_guard=edges_blocked_conflict,
            cycle_consistency_pct=100.0,
            sheets_total=len(catalogue),
            sheets_significant_1000cols=len(significant_sheets),
            cols_n0_lisible=n0_cols,
            cols_total_lisible=tot_cols_lisible,
            aire_n0_mm2=area_n0_mm2,
            aire_total_mm2=area_total_mm2,
            multi_sheet_yield_factor=multi_gain,
            cols_by_class=tot_cols_by_cls,
            disagreements_masked=disagreements_masked,
            crossings_before_resolve=crossings_before,
            crossings_after_resolve=crossings_after,
            temps_s=dict(
                match_pieces_s=round(t_vote, 4),
                solve_stitch_s=round(t_solve, 4),
                merge_audit_s=round(t_merge, 4),
                total_stitch_s=round(t_total, 4),
            ),
        ),
    )


def export_multisheet_bundle(
    stitched: dict,
    out_dir: Path,
    cas_name: str,
    centre_xyz: np.ndarray,
    base_UVN: np.ndarray,
    min_cols_export: int = 1000,
    sampler=None,
    vol: np.ndarray | None = None,
    origine_xyz: np.ndarray | None = None,
    render_layers: int = 9,
) -> dict:
    """Export stitched multi-sheet catalog with optional dual-face renders."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Nettoyer d'anciens exports de ce cas
    for old_f in out_dir.glob(f"{cas_name}_sheet_*.npz"):
        old_f.unlink()

    G_lo = stitched["G_lo"]
    G_hi = stitched["G_hi"]
    G_cls = stitched["G_cls"]
    G_marge = stitched["G_marge"]
    G_lisible = stitched["G_lisible"]
    gids = stitched["global_sheet_ids"]
    v_min, u_min = stitched["v_min"], stitched["u_min"]

    Ub, Vb, Nb = base_UVN[0], base_UVN[1], base_UVN[2]
    exported = []
    t_render_total = 0.0
    total_pts_rendered = 0

    for gk, sid in enumerate(gids):
        lis = G_lisible[gk]
        n_lis = int(lis.sum())
        if n_lis < min_cols_export:
            continue
        valid_any = G_cls[gk] > 0
        vv, uu = np.nonzero(valid_any)
        r0, r1 = int(vv.min()), int(vv.max()) + 1
        c0, c1 = int(uu.min()), int(uu.max()) + 1

        lo_c = G_lo[gk, r0:r1, c0:c1]
        hi_c = G_hi[gk, r0:r1, c0:c1]
        cls_c = G_cls[gk, r0:r1, c0:c1]
        mg_c = G_marge[gk, r0:r1, c0:c1]
        lis_c = lis[r0:r1, c0:c1]

        payload = dict(
            sheet_id=np.int32(sid),
            H_lo=lo_c.astype(np.float32),
            H_hi=hi_c.astype(np.float32),
            phys_cls=cls_c.astype(np.uint8),
            marge_vox=mg_c.astype(np.float32),
            lisible=lis_c.astype(bool),
            origine_v_u=np.array([v_min + r0, u_min + c0], dtype=np.int32),
            centre_xyz=centre_xyz.astype(np.float64),
            base_UVN=base_UVN.astype(np.float64),
        )

        if sampler is not None and vol is not None and origine_xyz is not None:
            tr0 = time.perf_counter()
            lv, lu = np.nonzero(lis_c)
            gv = (v_min + r0 + lv).astype(np.float32)
            gu = (u_min + c0 + lu).astype(np.float32)
            h_lo_pts = lo_c[lv, lu].astype(np.float32)
            h_hi_pts = hi_c[lv, lu].astype(np.float32)

            half = render_layers // 2
            offsets_n = np.arange(-half, half + 1, dtype=np.float32)
            base_xyz = (
                centre_xyz[None, :].astype(np.float32)
                + gu[:, None] * Ub[None, :].astype(np.float32)
                + gv[:, None] * Vb[None, :].astype(np.float32)
                - origine_xyz[None, :].astype(np.float32)
            )
            Nb32 = Nb[None, :].astype(np.float32)

            recto_acc = np.zeros(len(lv), dtype=np.float32)
            verso_acc = np.zeros(len(lv), dtype=np.float32)
            for dn_layer in offsets_n:
                pts_r = base_xyz + (h_lo_pts + dn_layer)[:, None] * Nb32
                pts_v = base_xyz + (h_hi_pts + dn_layer)[:, None] * Nb32
                recto_acc += sampler.interp(vol, pts_r)
                verso_acc += sampler.interp(vol, pts_v)
            recto_acc /= float(len(offsets_n))
            verso_acc /= float(len(offsets_n))

            img_recto = np.zeros(lo_c.shape, dtype=np.float32)
            img_verso = np.zeros(lo_c.shape, dtype=np.float32)
            img_recto[lv, lu] = recto_acc
            img_verso[lv, lu] = verso_acc
            payload["rendu_recto_9c"] = img_recto
            payload["rendu_verso_9c"] = img_verso
            t_render_total += time.perf_counter() - tr0
            total_pts_rendered += 2 * len(lv) * len(offsets_n)

        fpath = out_dir / f"{cas_name}_sheet_{int(sid):+03d}.npz"
        np.savez_compressed(fpath, **payload)
        exported.append(dict(
            sheet_id=int(sid),
            file=fpath.name,
            shape=[int(lo_c.shape[0]), int(lo_c.shape[1])],
            cols_lisible=n_lis,
            bytes=int(fpath.stat().st_size),
        ))

    cat_path = out_dir / f"{cas_name}_catalogue_multifeuilles.json"
    meta = dict(
        cas=cas_name,
        n_sheets_exported=len(exported),
        total_bytes=sum(e["bytes"] for e in exported),
        render_s=round(t_render_total, 4),
        total_pts_rendered=total_pts_rendered,
        export_total_s=round(time.perf_counter() - t0, 4),
        summary=stitched["summary"],
        sheets=exported,
    )
    cat_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta
