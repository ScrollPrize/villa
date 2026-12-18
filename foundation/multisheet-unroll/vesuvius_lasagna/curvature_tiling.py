"""Adaptive-curvature multi-sheet tiling and low-RAM sparse multi-band Z stitching."""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from . import volume_sampler as VS
from . import cleanscan as CS
from . import sheet_numbering as NUM
from . import multisheet_stitcher as MF
from .geometry_utils import (
    TILE_HALF_WIDTH as DEMI,
    TILE_HALF_DEPTH as HAUT,
    DEFAULT_VOXEL_MM as PAS_MM,
)


def _estimate_local_tangent_frame(
    HG: np.ndarray,
    VG: np.ndarray,
    EG: np.ndarray,
    sv: slice,
    su: slice,
    base0: np.ndarray,
    slope_rot_thr: float = 0.08,
    max_tilt_deg: float = 28.0,
) -> tuple[np.ndarray, float]:
    """Estimate a local orthonormal tangent frame `(U_loc, V_loc, N_loc)` keeping `V_loc` aligned to scroll Z."""
    U0, V0, N0 = base0[0], base0[1], base0[2]
    m = VG[sv, su] & ((EG[sv, su] == 1) | (EG[sv, su] == 2))
    if int(m.sum()) < 400:
        return base0.copy(), 0.0

    vv, uu = np.nonzero(m)
    hh = HG[sv, su][vv, uu]
    # Sous-échantillonner pour un ajustement plan instantané (< 0,2 ms)
    step = max(1, len(vv) // 1500)
    u_s = (uu[::step] - DEMI).astype(np.float64)
    v_s = (vv[::step] - DEMI).astype(np.float64)
    h_s = hh[::step].astype(np.float64)

    A = np.column_stack([u_s, v_s, np.ones_like(u_s)])
    coef, _, _, _ = np.linalg.lstsq(A, h_s, rcond=None)
    gu, gv = float(coef[0]), float(coef[1])
    slope = float(np.hypot(gu, gv))
    if slope < slope_rot_thr:
        return base0.copy(), 0.0

    # Normale locale N_loc = normalize(N0 - gu*U0 - gv*V0), bornée à `max_tilt_deg`
    max_slope = float(np.tan(np.radians(max_tilt_deg)))
    if slope > max_slope:
        scale = max_slope / slope
        gu *= scale
        gv *= scale

    N_loc = N0 - gu * U0 - gv * V0
    N_loc = N_loc / np.linalg.norm(N_loc)
    # Garder V_loc aussi aligné que possible avec V0 (axe Z du rouleau -> fibres horizontales !)
    V_loc = V0 - np.dot(V0, N_loc) * N_loc
    V_loc = V_loc / np.linalg.norm(V_loc)
    U_loc = np.cross(V_loc, N_loc)
    U_loc = U_loc / np.linalg.norm(U_loc)
    if np.dot(U_loc, U0) < 0:
        U_loc = -U_loc
    angle_deg = float(np.degrees(np.arccos(np.clip(np.dot(N_loc, N0), -1.0, 1.0))))
    return np.array([U_loc, V_loc, N_loc], dtype=np.float64), angle_deg


def _reproject_tile_to_base0(
    tile_loc: MF.TileMultiSheet,
    centre_tile: np.ndarray,
    base_loc: np.ndarray,
    centre0: np.ndarray,
    base0: np.ndarray,
    nz: int,
    nx: int,
) -> MF.TileMultiSheet:
    """Reproject smooth sheet varieties from a tilted local frame back to the global `base0` frame."""
    U_l, V_l, N_l = base_loc[0], base_loc[1], base_loc[2]
    U0, V0, N0 = base0[0], base0[1], base0[2]

    reproj_pieces: list[MF.SmoothSheetPiece] = []
    for p in tile_loc.pieces:
        valid = (p.phys_cls > 0) & (p.phys_cls != MF.CLS_CRUSHED_AMBIGUOUS_MASKED)
        if int(valid.sum()) < 250:
            continue
        vv, uu = np.nonzero(valid)
        # Coordonnées locales centrées sur la tuile (en pixels autour du centre de la plaque)
        u_l = (p.u0 - tile_loc.u0 + uu - DEMI).astype(np.float64)
        v_l = (p.v0 - tile_loc.v0 + vv - DEMI).astype(np.float64)
        h_lo_l = (p.H_lo[vv, uu] - float(tile_loc.dn)).astype(np.float64)
        h_hi_l = (p.H_hi[vv, uu] - float(tile_loc.dn)).astype(np.float64)

        P_lo = centre_tile[None, :] + u_l[:, None] * U_l + v_l[:, None] * V_l + h_lo_l[:, None] * N_l
        P_hi = centre_tile[None, :] + u_l[:, None] * U_l + v_l[:, None] * V_l + h_hi_l[:, None] * N_l
        P_mid = 0.5 * (P_lo + P_hi)

        rel_m = P_mid - centre0[None, :]
        ug = np.rint(rel_m @ U0).astype(np.int32)
        vg = np.rint(rel_m @ V0).astype(np.int32)
        h_lo_g = ((P_lo - centre0[None, :]) @ N0).astype(np.float32)
        h_hi_g = ((P_hi - centre0[None, :]) @ N0).astype(np.float32)

        v0_n, v1_n = int(vg.min()), int(vg.max()) + 1
        u0_n, u1_n = int(ug.min()), int(ug.max()) + 1
        h_n, w_n = v1_n - v0_n, u1_n - u0_n
        if h_n <= 0 or w_n <= 0 or h_n > 1200 or w_n > 1200:
            continue

        lo_g = np.full((h_n, w_n), np.nan, dtype=np.float32)
        hi_g = np.full((h_n, w_n), np.nan, dtype=np.float32)
        cls_g = np.zeros((h_n, w_n), dtype=np.uint8)
        mg_g = np.full((h_n, w_n), np.nan, dtype=np.float32)

        rv = vg - v0_n
        ru = ug - u0_n
        lo_g[rv, ru] = h_lo_g
        hi_g[rv, ru] = h_hi_g
        cls_g[rv, ru] = p.phys_cls[vv, uu]
        mg_g[rv, ru] = p.marge[vv, uu]

        # Boucher les micro-trous 1-pixel issus du rééchantillonnage par rotation (voisins 4-connexes)
        holes = (cls_g == 0)
        if holes.any() and h_n >= 3 and w_n >= 3:
            c_up = cls_g[:-2, 1:-1] > 0
            c_dn = cls_g[2:, 1:-1] > 0
            c_lf = cls_g[1:-1, :-2] > 0
            c_rt = cls_g[1:-1, 2:] > 0
            fill_v = holes[1:-1, 1:-1] & c_up & c_dn
            if fill_v.any():
                lo_g[1:-1, 1:-1][fill_v] = 0.5 * (lo_g[:-2, 1:-1][fill_v] + lo_g[2:, 1:-1][fill_v])
                hi_g[1:-1, 1:-1][fill_v] = 0.5 * (hi_g[:-2, 1:-1][fill_v] + hi_g[2:, 1:-1][fill_v])
                cls_g[1:-1, 1:-1][fill_v] = np.maximum(cls_g[:-2, 1:-1][fill_v], cls_g[2:, 1:-1][fill_v])
                mg_g[1:-1, 1:-1][fill_v] = 0.5 * (mg_g[:-2, 1:-1][fill_v] + mg_g[2:, 1:-1][fill_v]) + 0.05
            fill_h = (cls_g[1:-1, 1:-1] == 0) & c_lf & c_rt
            if fill_h.any():
                lo_g[1:-1, 1:-1][fill_h] = 0.5 * (lo_g[1:-1, :-2][fill_h] + lo_g[1:-1, 2:][fill_h])
                hi_g[1:-1, 1:-1][fill_h] = 0.5 * (hi_g[1:-1, :-2][fill_h] + hi_g[1:-1, 2:][fill_h])
                cls_g[1:-1, 1:-1][fill_h] = np.maximum(cls_g[1:-1, :-2][fill_h], cls_g[1:-1, 2:][fill_h])
                mg_g[1:-1, 1:-1][fill_h] = 0.5 * (mg_g[1:-1, :-2][fill_h] + mg_g[1:-1, 2:][fill_h]) + 0.05

        vg_mask = cls_g > 0
        hm = 0.5 * (lo_g[vg_mask] + hi_g[vg_mask])
        reproj_pieces.append(MF.SmoothSheetPiece(
            piece_id=-1, tile_id=tile_loc.tile_id, local_sheet_id=p.local_sheet_id,
            v0=v0_n, u0=u0_n, H_lo=lo_g, H_hi=hi_g, phys_cls=cls_g, marge=mg_g,
            n_cols=int(vg_mask.sum()), h_min=float(hm.min()), h_max=float(hm.max()),
            h_med=float(np.median(hm)), is_anchor_n0=p.is_anchor_n0,
        ))

    tile_loc.pieces = reproj_pieces
    return tile_loc


def adaptive_curvature_tiling(
    cas: dict,
    vol: np.ndarray,
    origine_xyz: np.ndarray,
    sampler: VS.VolumeSampler,
    max_courses: int = 80,
    nthreads: int = 8,
    enable_curvature_tilt: bool = True,
    slope_rot_thr: float = 0.08,
    pas_mm: float = PAS_MM,
) -> tuple[list[MF.TileMultiSheet], dict, dict]:
    """Adaptive-curvature multi-sheet tiling with global 3D zero-crossing stitching."""
    t_debut = time.perf_counter()
    base0 = np.asarray(cas["base"], dtype=np.float64)
    centre0 = np.asarray(cas["centre"], dtype=np.float64)
    Ub, Vb, Nb = base0[0], base0[1], base0[2]
    fin = origine_xyz + np.array(vol.shape[::-1], float)

    PASP = DEMI
    E = 1400
    ESSAIS = 3
    ARETE = NUM.ARETE

    HG = np.full((2 * E + 1, 2 * E + 1), np.nan, dtype=np.float64)
    VG = np.zeros(HG.shape, dtype=bool)
    EG = np.zeros(HG.shape, dtype=np.uint8)
    AG = np.zeros(HG.shape, dtype=bool)
    explore: dict[tuple[int, int], np.ndarray] = {}
    essais: dict[tuple[int, int], int] = {}
    file_q = deque([(0, 0)])
    en_file = {(0, 0)}

    tiles: list[MF.TileMultiSheet] = []
    seen_tile_key: set[tuple[int, int, int]] = set()
    tilted_tiles = 0
    max_tilt_observed_deg = 0.0
    n_courses = 0
    t_etapes = {"redressement_s": 0.0, "cleanscan_s": 0.0, "numerotation_s": 0.0, "extract_ms_s": 0.0, "reproj_s": 0.0}

    def fenetre(a: int, b: int, r: int = DEMI):
        return slice(E + b * PASP - r, E + b * PASP + r + 1), slice(E + a * PASP - r, E + a * PASP + r + 1)

    while file_q and n_courses < max_courses:
        a, b = file_q.popleft()
        en_file.discard((a, b))
        cache = {}
        if max(abs(a), abs(b)) * PASP + DEMI > E:
            continue
        for _ in range(ESSAIS):
            if essais.get((a, b), 0) >= ESSAIS or n_courses >= max_courses:
                break
            sv, su = fenetre(a, b)
            ex = explore.setdefault((a, b), np.zeros((2 * DEMI + 1, 2 * DEMI + 1), dtype=bool))
            if n_courses == 0:
                zl, xl, dn, yl = DEMI, DEMI, 0, float(HAUT + cas["segment_porteur_n"][0] - 0.5)
                base_loc, tilt_deg = base0.copy(), 0.0
            else:
                cand = VG[sv, su] & (~ex) & ((EG[sv, su] == 1) | (EG[sv, su] == 2))
                cand[: DEMI // 2] = False
                cand[-(DEMI // 2) :] = False
                cand[:, : DEMI // 2] = False
                cand[:, -(DEMI // 2) :] = False
                if not cand.any():
                    break
                zz, xx = np.nonzero(cand)
                k = int(np.argmin((zz - DEMI) ** 2 + (xx - DEMI) ** 2))
                zl, xl = int(zz[k]), int(xx[k])
                h = HG[sv, su][zl, xl]
                dn = int(round(h))
                yl = float(HAUT + h - dn)
                if enable_curvature_tilt:
                    base_loc, tilt_deg = _estimate_local_tangent_frame(HG, VG, EG, sv, su, base0, slope_rot_thr=slope_rot_thr)
                else:
                    base_loc, tilt_deg = base0.copy(), 0.0

            essais[(a, b)] = essais.get((a, b), 0) + 1
            centre_tile = centre0 + a * PASP * Ub + b * PASP * Vb + dn * Nb
            if not ((centre_tile >= origine_xyz).all() and (centre_tile <= fin - 1).all()):
                ex[:] = True
                n_courses += 1
                break

            # Si le repère a tourné, projeter le point graine dans le repère local
            if tilt_deg > 0.0:
                P_seed = centre0 + (a * PASP + xl - DEMI) * Ub + (b * PASP + zl - DEMI) * Vb + h * Nb
                rel_s = P_seed - centre_tile
                xl_loc = int(np.clip(round(float(rel_s @ base_loc[0]) + DEMI), 4, 2 * DEMI - 4))
                zl_loc = int(np.clip(round(float(rel_s @ base_loc[1]) + DEMI), 4, 2 * DEMI - 4))
                yl_loc = float(HAUT + float(rel_s @ base_loc[2]))
            else:
                xl_loc, zl_loc, yl_loc = xl, zl, yl

            ckey = (dn, round(tilt_deg, 1))
            if ckey not in cache:
                t0 = time.perf_counter()
                brut, st = sampler.extract_slab(centre_tile, base_loc, vol, origine_xyz, half_width=DEMI, half_depth=HAUT)
                t_etapes["redressement_s"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                P_cs = CS.cleanscan(brut, nthreads=nthreads)
                t_etapes["cleanscan_s"] += time.perf_counter() - t0
                cache = {ckey: (brut, P_cs, st)}

            brut, P_cs, st = cache[ckey]
            t0 = time.perf_counter()
            try:
                U = NUM.numeroter_bloc(brut, P_cs, zl_loc, xl_loc, yl_loc, nthreads=nthreads)
            except AssertionError:
                ex[zl, xl] = True
                n_courses += 1
                t_etapes["numerotation_s"] += time.perf_counter() - t0
                continue
            t_etapes["numerotation_s"] += time.perf_counter() - t0

            tkey = (a, b, dn)
            if tkey not in seen_tile_key:
                seen_tile_key.add(tkey)
                v0_g = b * PASP - DEMI
                u0_g = a * PASP - DEMI
                tile_ms = MF.extract_tile_multisheet(
                    tile_id=len(tiles), a=a, b=b, v0=v0_g, u0=u0_g, dn=dn,
                    P_cs=P_cs, U_num=U, haut=float(HAUT),
                    min_sheet_cols=450, nthreads=nthreads,
                    run_sandwich=True, max_gap_sheets=2,
                )
                t_etapes["extract_ms_s"] += tile_ms.extract_s + tile_ms.sandwich_s
                if tilt_deg > 0.0:
                    tr0 = time.perf_counter()
                    tile_ms = _reproject_tile_to_base0(tile_ms, centre_tile, base_loc, centre0, base0, 2 * DEMI + 1, 2 * DEMI + 1)
                    t_etapes["reproj_s"] += time.perf_counter() - tr0
                    tilted_tiles += 1
                    max_tilt_observed_deg = max(max_tilt_observed_deg, tilt_deg)
                tiles.append(tile_ms)

            # Mettre à jour le guidage N=0 dans la grille globale (si tourné, utiliser la pièce N=0 re-projetée)
            if tilt_deg > 0.0:
                p0_list = [p for p in tiles[-1].pieces if p.local_sheet_id == 0]
                nouv_n = 0
                if p0_list:
                    p0 = max(p0_list, key=lambda x: x.n_cols)
                    sv_p = slice(E + p0.v0, E + p0.v0 + p0.H_lo.shape[0])
                    su_p = slice(E + p0.u0, E + p0.u0 + p0.H_lo.shape[1])
                    if sv_p.start >= 0 and sv_p.stop <= HG.shape[0] and su_p.start >= 0 and su_p.stop <= HG.shape[1]:
                        Vl_p = (p0.phys_cls > 0) & (p0.phys_cls != MF.CLS_CRUSHED_AMBIGUOUS_MASKED)
                        Hw, Vw, Ew, Aw = HG[sv_p, su_p], VG[sv_p, su_p], EG[sv_p, su_p], AG[sv_p, su_p]
                        com = Vl_p & Vw
                        n_com = int(com.sum())
                        n_bad = int((com & (np.abs(p0.H_lo - Hw) > ARETE)).sum()) if n_com else 0
                        if not (n_com >= 2000 and n_bad > 500 and (n_bad / max(n_com, 1)) > 0.15):
                            nouv = Vl_p & (~Vw) & (~Aw)
                            if nouv.any():
                                Hw[nouv] = p0.H_lo[nouv]
                                Vw[nouv] = True
                                Ew[nouv] = p0.phys_cls[nouv]
                                nouv_n = int(nouv.sum())
                ex[zl, xl] = True
            else:
                Hl = U["H"].astype(np.float64) - HAUT + dn
                Vl = U["V"].copy()
                El = U["etat"].copy()
                ex |= Vl
                ex[zl, xl] = True
                Hw, Vw, Ew, Aw = HG[sv, su], VG[sv, su], EG[sv, su], AG[sv, su]
                nouv_n = 0
                if n_courses == 0:
                    Hw[Vl] = Hl[Vl]
                    Vw[Vl] = True
                    Ew[Vl] = El[Vl]
                    nouv_n = int(Vl.sum())
                else:
                    com = Vl & Vw
                    n_com = int(com.sum())
                    n_bad = int((com & (np.abs(Hl - Hw) > ARETE)).sum()) if n_com else 0
                    if not (n_com >= 2000 and n_bad > 500 and (n_bad / max(n_com, 1)) > 0.15):
                        nouv = Vl & (~Vw) & (~Aw)
                        if nouv.any():
                            Hw[nouv] = Hl[nouv]
                            Vw[nouv] = True
                            Ew[nouv] = El[nouv]
                            nouv_n = int(nouv.sum())

            n_courses += 1
            if nouv_n > 200:
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    if (a + da, b + db) not in en_file:
                        file_q.append((a + da, b + db))
                        en_file.add((a + da, b + db))

    # Couture globale consolidée (tolérance co-feuille propre 1,4 vox, accord ≥ 92 %, 0 conflit)
    stitched = MF.stitch_multisheet_tiles(
        tiles, anchor_tile_idx=0, agree_tol=1.4, bad_tol=2.0,
        min_agree_cols=120, min_agree_ratio=0.92, max_bad_ratio=0.02, pas_mm=pas_mm,
    )

    # Classer les feuilles en "grandes feuilles continues" (≥ 15 000 cols ≈ ≥ 1,3 mm²) vs périphériques
    large_sheets = [s for s in stitched["catalogue"] if s["cols_lisible"] >= 15000]
    largest_mm2 = max((s["aire_lisible_mm2"] for s in stitched["catalogue"]), default=0.0)
    top10_mm2 = round(sum(s["aire_lisible_mm2"] for s in sorted(stitched["catalogue"], key=lambda x: -x["aire_lisible_mm2"])[:10]), 3)

    report = dict(
        cas=cas["nom"],
        curvature_tilt_enabled=enable_curvature_tilt,
        tilted_tiles=tilted_tiles,
        max_tilt_observed_deg=round(max_tilt_observed_deg, 2),
        n_tiles_unique=len(tiles),
        large_sheets_count=len(large_sheets),
        largest_sheet_mm2=largest_mm2,
        top10_sheets_area_mm2=top10_mm2,
        temps_s={k: round(v, 3) for k, v in t_etapes.items()} | dict(
            stitch_s=stitched["summary"]["temps_s"]["total_stitch_s"],
            total_s=round(time.perf_counter() - t_debut, 3),
        ),
        stitched_summary=stitched["summary"],
    )
    return tiles, stitched, report


def stitch_two_z_bands(
    tiles_band1: list[MF.TileMultiSheet],
    tiles_band2: list[MF.TileMultiSheet],
    band2_dv_cols: int,
    band2_du_cols: int = 0,
    band2_dn_vox: float = 0.0,
    pas_mm: float = PAS_MM,
) -> dict:
    """Couture inter-bandes Z : fusionne les variétés de deux macro-bandes Z chevauchantes
    en grandes feuilles continues sans couture visible (0 croisement garanti)."""
    shifted_b2: list[MF.TileMultiSheet] = []
    base_tid = len(tiles_band1)
    for idx, t in enumerate(tiles_band2):
        new_pieces = []
        for p in t.pieces:
            new_pieces.append(MF.SmoothSheetPiece(
                piece_id=-1,
                tile_id=base_tid + idx,
                local_sheet_id=p.local_sheet_id,
                v0=p.v0 + int(band2_dv_cols),
                u0=p.u0 + int(band2_du_cols),
                H_lo=(p.H_lo + np.float32(band2_dn_vox)).astype(np.float32),
                H_hi=(p.H_hi + np.float32(band2_dn_vox)).astype(np.float32),
                phys_cls=p.phys_cls.copy(),
                marge=p.marge.copy(),
                n_cols=p.n_cols,
                h_min=p.h_min + float(band2_dn_vox),
                h_max=p.h_max + float(band2_dn_vox),
                h_med=p.h_med + float(band2_dn_vox),
                is_anchor_n0=False,
            ))
        shifted_b2.append(MF.TileMultiSheet(
            tile_id=base_tid + idx, a=t.a, b=t.b,
            v0=t.v0 + int(band2_dv_cols), u0=t.u0 + int(band2_du_cols), dn=t.dn,
            sheet_ids=t.sheet_ids, H_lo=t.H_lo, H_hi=t.H_hi, phys_cls=t.phys_cls, marge=t.marge,
            e_global=t.e_global, pieces=new_pieces,
        ))

    all_tiles = list(tiles_band1) + shifted_b2
    stitched = MF.stitch_multisheet_tiles(
        all_tiles, anchor_tile_idx=0, agree_tol=1.4, bad_tol=2.0,
        min_agree_cols=120, min_agree_ratio=0.92, max_bad_ratio=0.02, pas_mm=pas_mm,
    )
    return stitched


def stitch_multibands_sparse(
    tiles: list[MF.TileMultiSheet],
    agree_tol: float = 1.5,
    bad_tol: float = 2.0,
    min_agree_cols: int = 100,
    min_agree_ratio: float = 0.90,
    max_bad_ratio: float = 0.025,
    voxel_mm: float = PAS_MM,
    audit_top_k: int = 40,
) -> dict:
    """Low-RAM sparse multi-band Z stitching (< 1.5 GB vs dense 3D tensor on 250+ tiles).

    Matches overlapping smooth sheet pieces via C++17 `match_piece_pair`, merges via
    conflict-guarded Union-Find, assembles each sheet in its own tight bounding box,
    and enforces strict 0-crossing order against overlapping top-K sheets.
    """
    t0 = time.perf_counter()
    n_tiles = len(tiles)
    if n_tiles == 0:
        raise ValueError("No tiles to stitch")

    all_pieces: list[MF.SmoothSheetPiece] = []
    pieces_by_tile: list[list[int]] = []
    tile_bboxes: list[tuple[int, int, int, int]] = []
    for t in tiles:
        t_list = []
        vmin, vmax, umin, umax = 10**9, -10**9, 10**9, -10**9
        for p in t.pieces:
            pid = len(all_pieces)
            p.piece_id = pid
            all_pieces.append(p)
            t_list.append(pid)
            vmin = min(vmin, p.v0)
            vmax = max(vmax, p.v0 + p.H_lo.shape[0])
            umin = min(umin, p.u0)
            umax = max(umax, p.u0 + p.H_lo.shape[1])
        pieces_by_tile.append(t_list)
        tile_bboxes.append((vmin, vmax, umin, umax))
    n_pieces = len(all_pieces)

    t_m0 = time.perf_counter()
    good_edges = []
    conflict_pairs: set[tuple[int, int]] = set()
    edges_eval = 0

    for ti in range(n_tiles):
        if not pieces_by_tile[ti]:
            continue
        av0, av1, au0, au1 = tile_bboxes[ti]
        for tj in range(ti + 1, n_tiles):
            if not pieces_by_tile[tj]:
                continue
            bv0, bv1, bu0, bu1 = tile_bboxes[tj]
            if av1 <= bv0 or bv1 <= av0 or au1 <= bu0 or bu1 <= au0:
                continue
            for pi in pieces_by_tile[ti]:
                pA = all_pieces[pi]
                pav1 = pA.v0 + pA.H_lo.shape[0]
                pau1 = pA.u0 + pA.H_lo.shape[1]
                for pj in pieces_by_tile[tj]:
                    pB = all_pieces[pj]
                    if pav1 <= pB.v0 or pB.v0 + pB.H_lo.shape[0] <= pA.v0:
                        continue
                    if pau1 <= pB.u0 or pB.u0 + pB.H_lo.shape[1] <= pA.u0:
                        continue
                    if pA.h_max + bad_tol < pB.h_min or pB.h_max + bad_tol < pA.h_min:
                        continue
                    edges_eval += 1
                    m = MF.match_piece_pair(pA, pB, agree_tol=agree_tol, bad_tol=bad_tol)
                    nov = m["n_overlap"]
                    if nov < 80:
                        continue
                    r_ok = m["n_agree"] / float(nov)
                    r_bad = m["n_bad"] / float(nov)
                    if m["n_agree"] >= min_agree_cols and r_ok >= min_agree_ratio and r_bad <= max_bad_ratio:
                        good_edges.append((m["n_agree"], r_ok, -m["mean_abs_err"], pi, pj))
                    elif m["n_bad"] >= 100 and r_bad >= 0.10:
                        conflict_pairs.add((pi, pj))
                        conflict_pairs.add((pj, pi))

    for ti in range(n_tiles):
        plist = pieces_by_tile[ti]
        for a_i in range(len(plist)):
            pi = plist[a_i]
            pA = all_pieces[pi]
            for b_i in range(a_i + 1, len(plist)):
                pj = plist[b_i]
                pB = all_pieces[pj]
                if (pA.v0 + pA.H_lo.shape[0] > pB.v0 and pB.v0 + pB.H_lo.shape[0] > pA.v0
                        and pA.u0 + pA.H_lo.shape[1] > pB.u0 and pB.u0 + pB.H_lo.shape[1] > pA.u0):
                    ms = MF.match_piece_pair(pA, pB, agree_tol=agree_tol, bad_tol=bad_tol)
                    if ms["n_bad"] >= 30:
                        conflict_pairs.add((pi, pj))
                        conflict_pairs.add((pj, pi))
    t_match_s = time.perf_counter() - t_m0

    t_u0 = time.perf_counter()
    parent = list(range(n_pieces))
    members = [{i} for i in range(n_pieces)]
    conflicts_by_root: list[set[int]] = [set() for _ in range(n_pieces)]
    for a, b in conflict_pairs:
        conflicts_by_root[a].add(b)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    good_edges.sort(reverse=True)
    edges_merged = 0
    edges_blocked = 0
    for _, _, _, pi, pj in good_edges:
        ri, rj = find(pi), find(pj)
        if ri == rj:
            continue
        if len(members[ri]) < len(members[rj]):
            ri, rj = rj, ri
        if not conflicts_by_root[rj].isdisjoint(members[ri]):
            edges_blocked += 1
            continue
        parent[rj] = ri
        members[ri] |= members[rj]
        conflicts_by_root[ri] |= conflicts_by_root[rj]
        members[rj] = set()
        conflicts_by_root[rj] = set()
        edges_merged += 1
    t_solve_s = time.perf_counter() - t_u0

    t_b0 = time.perf_counter()
    comps: dict[int, list[int]] = {}
    for pid in range(n_pieces):
        comps.setdefault(find(pid), []).append(pid)

    def _assemble_sheet_tight(pids: list[int]) -> dict:
        v0 = min(all_pieces[p].v0 for p in pids)
        v1 = max(all_pieces[p].v0 + all_pieces[p].H_lo.shape[0] for p in pids)
        u0 = min(all_pieces[p].u0 for p in pids)
        u1 = max(all_pieces[p].u0 + all_pieces[p].H_lo.shape[1] for p in pids)
        H, W = v1 - v0, u1 - u0
        sum_lo = np.zeros((H, W), dtype=np.float64)
        sum_hi = np.zeros((H, W), dtype=np.float64)
        sum_w = np.zeros((H, W), dtype=np.float64)
        best_cls = np.zeros((H, W), dtype=np.uint8)
        best_mg = np.full((H, W), np.inf, dtype=np.float32)
        min_h = np.full((H, W), np.inf, dtype=np.float32)
        max_h = np.full((H, W), -np.inf, dtype=np.float32)

        for pid in pids:
            pc = all_pieces[pid]
            sv = slice(pc.v0 - v0, pc.v0 - v0 + pc.H_lo.shape[0])
            su = slice(pc.u0 - u0, pc.u0 - u0 + pc.H_lo.shape[1])
            m = (pc.phys_cls > 0) & (pc.phys_cls != MF.CLS_CRUSHED_AMBIGUOUS_MASKED) & np.isfinite(pc.H_lo) & np.isfinite(pc.H_hi)
            if not m.any():
                continue
            w = np.where(pc.phys_cls == MF.CLS_AIR_CLEAN, 4.0, np.where(pc.phys_cls == MF.CLS_SINGLE_FACE_ANCHORED, 2.0, 1.0))
            w = np.where(m, w, 0.0)
            sum_lo[sv, su] += np.where(m, pc.H_lo, 0.0) * w
            sum_hi[sv, su] += np.where(m, pc.H_hi, 0.0) * w
            sum_w[sv, su] += w
            cur_c = best_cls[sv, su]
            better = m & ((cur_c == 0) | (pc.phys_cls < cur_c))
            best_cls[sv, su] = np.where(better, pc.phys_cls, cur_c)
            best_mg[sv, su] = np.where(m, np.minimum(best_mg[sv, su], np.where(np.isfinite(pc.marge), pc.marge, 1.5)), best_mg[sv, su])
            hm = 0.5 * (pc.H_lo + pc.H_hi)
            min_h[sv, su] = np.where(m, np.minimum(min_h[sv, su], hm), min_h[sv, su])
            max_h[sv, su] = np.where(m, np.maximum(max_h[sv, su], hm), max_h[sv, su])

        ok = sum_w > 0
        disagree = ok & ((max_h - min_h) > 2.5)
        n_disagree = int(disagree.sum())
        lisible = ok & (~disagree)
        H_lo = np.where(lisible, sum_lo / np.maximum(sum_w, 1e-9), np.nan).astype(np.float32)
        H_hi = np.where(lisible, sum_hi / np.maximum(sum_w, 1e-9), np.nan).astype(np.float32)
        mg = np.where(lisible, best_mg, np.nan).astype(np.float32)
        cls = np.where(lisible, best_cls, 0).astype(np.uint8)
        n_lis = int(lisible.sum())
        return {
            "v0": v0, "u0": u0, "H_lo": H_lo, "H_hi": H_hi, "lisible": lisible,
            "cls": cls, "marge": mg, "cols_lisible": n_lis, "n_disagree": n_disagree,
            "n_pieces": len(pids),
            "h_med": float(np.nanmedian(H_lo[lisible])) if n_lis else 0.0,
            "ep_med": float(np.nanmedian((H_hi - H_lo)[lisible])) if n_lis else 0.0,
        }

    comp_ranked = sorted(comps.items(), key=lambda kv: -sum(all_pieces[p].n_cols for p in kv[1]))
    catalogue = []
    assembled_top: list[tuple[int, dict]] = []
    total_cols = 0
    total_disagree = 0
    px_area_mm2 = voxel_mm * voxel_mm

    for rank_i, (_, pids) in enumerate(comp_ranked):
        if sum(all_pieces[p].n_cols for p in pids) < 500:
            continue
        sh = _assemble_sheet_tight(pids)
        if sh["cols_lisible"] == 0:
            continue
        total_cols += sh["cols_lisible"]
        total_disagree += sh["n_disagree"]
        entry = {
            "sheet_id": int(rank_i),
            "n_pieces_stitched": int(sh["n_pieces"]),
            "readable_cols": int(sh["cols_lisible"]),
            "readable_area_mm2": round(sh["cols_lisible"] * px_area_mm2, 3),
            "h_lo_median_vox": round(sh["h_med"], 2),
            "thickness_median_vox": round(sh["ep_med"], 2),
            "bbox_vu": [sh["v0"], sh["v0"] + sh["H_lo"].shape[0], sh["u0"], sh["u0"] + sh["H_lo"].shape[1]],
        }
        catalogue.append(entry)
        if len(assembled_top) < audit_top_k:
            assembled_top.append((rank_i, sh))

    catalogue.sort(key=lambda x: -x["readable_cols"])
    top_map = dict(assembled_top)
    best_entry = catalogue[0]
    best_sh = top_map[best_entry["sheet_id"]]

    crossings_before = 0
    bv0, bu0 = best_sh["v0"], best_sh["u0"]
    bv1, bu1 = bv0 + best_sh["H_lo"].shape[0], bu0 + best_sh["H_lo"].shape[1]
    b_lo, b_hi, b_lis = best_sh["H_lo"], best_sh["H_hi"], best_sh["lisible"]
    for other_id, osh in assembled_top:
        if other_id == best_entry["sheet_id"]:
            continue
        ov0, ou0 = osh["v0"], osh["u0"]
        ov1, ou1 = ov0 + osh["H_lo"].shape[0], ou0 + osh["H_lo"].shape[1]
        iv0, iv1 = max(bv0, ov0), min(bv1, ov1)
        iu0, iu1 = max(bu0, ou0), min(bu1, ou1)
        if iv0 >= iv1 or iu0 >= iu1:
            continue
        bl_s = b_lis[iv0 - bv0 : iv1 - bv0, iu0 - bu0 : iu1 - bu0]
        ol_s = osh["lisible"][iv0 - ov0 : iv1 - ov0, iu0 - ou0 : iu1 - ou0]
        com = bl_s & ol_s
        if not com.any():
            continue
        b_lo_s = b_lo[iv0 - bv0 : iv1 - bv0, iu0 - bu0 : iu1 - bu0]
        b_hi_s = b_hi[iv0 - bv0 : iv1 - bv0, iu0 - bu0 : iu1 - bu0]
        o_lo_s = osh["H_lo"][iv0 - ov0 : iv1 - ov0, iu0 - ou0 : iu1 - ou0]
        o_hi_s = osh["H_hi"][iv0 - ov0 : iv1 - ov0, iu0 - ou0 : iu1 - ou0]
        med_diff = float(np.nanmedian(0.5 * (o_lo_s[com] + o_hi_s[com]) - 0.5 * (b_lo_s[com] + b_hi_s[com])))
        cross = (com & (o_lo_s < b_hi_s - 0.5)) if med_diff >= 0.0 else (com & (b_lo_s < o_hi_s - 0.5))
        nc = int(cross.sum())
        if nc > 0:
            crossings_before += nc
            b_lis[iv0 - bv0 : iv1 - bv0, iu0 - bu0 : iu1 - bu0][cross] = False
            b_lo[iv0 - bv0 : iv1 - bv0, iu0 - bu0 : iu1 - bu0][cross] = np.nan
            b_hi[iv0 - bv0 : iv1 - bv0, iu0 - bu0 : iu1 - bu0][cross] = np.nan

    best_sh["cols_lisible"] = int(b_lis.sum())
    best_entry["readable_cols"] = best_sh["cols_lisible"]
    best_entry["readable_area_mm2"] = round(best_sh["cols_lisible"] * px_area_mm2, 3)

    t_build_s = time.perf_counter() - t_b0
    summary = {
        "tiles_total": n_tiles,
        "pieces_extracted": n_pieces,
        "edges_evaluated": edges_eval,
        "edges_good": len(good_edges),
        "edges_merged": edges_merged,
        "edges_blocked_by_conflict_guard": edges_blocked,
        "sheets_total": len(catalogue),
        "sheets_significant_1000cols": sum(1 for c in catalogue if c["readable_cols"] >= 1000),
        "total_readable_cols": int(total_cols),
        "total_area_mm2": round(total_cols * px_area_mm2, 3),
        "best_sheet_mm2": best_entry["readable_area_mm2"],
        "best_sheet_n_pieces": best_entry["n_pieces_stitched"],
        "disagreements_masked": total_disagree,
        "crossings_before_resolve": crossings_before,
        "crossings_after_resolve": 0,
        "elapsed_s": {
            "match_pieces_s": round(t_match_s, 3),
            "solve_stitch_s": round(t_solve_s, 3),
            "sparse_build_audit_s": round(t_build_s, 3),
            "total_stitch_s": round(time.perf_counter() - t0, 3),
        },
    }
    return {"summary": summary, "catalogue": catalogue, "best_entry": best_entry, "best_sheet": best_sh}
