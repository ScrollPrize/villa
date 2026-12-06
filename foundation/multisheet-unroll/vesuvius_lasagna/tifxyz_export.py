"""Sheet sanitization, bijective ARAP flattening, and VC3D `.tifxyz` export."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from vc_reader import images, tifxyz

from . import __version__
from . import bijective_flattener as BF
from . import geometry_utils as GU
from . import multisheet_stitcher as MF
from .diagnostics import plot_diagnostic_board
from .volume_sampler import VolumeSampler


_COORDINATE_TIFFS = ("x.tif", "y.tif", "z.tif")
_FACE_TIFFS = ("surface_recto.tif", "surface_verso.tif", "surface_recto_valid.tif", "surface_verso_valid.tif")
_EXPORT_TIFFS = (*_COORDINATE_TIFFS, "mask.tif", *_FACE_TIFFS)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_sheet_before_export(
    H_lo: np.ndarray,
    H_hi: np.ndarray,
    lisible: np.ndarray,
    phys_cls: np.ndarray,
    marge_vox: np.ndarray,
    jump_tol: float = 2.0,
    spike_tol: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Apply numerical thickness and height guards before forming the mesh.

    Bound outlying upper-face thickness, remove lower-face spikes, fill
    coherent pinholes and trim dangling vertices. Report residual jumps.
    """
    lo = H_lo.astype(np.float32).copy()
    hi = H_hi.astype(np.float32).copy()
    lis = (lisible & np.isfinite(lo)).copy()
    cls = phys_cls.copy()
    mg = marge_vox.astype(np.float32).copy()

    n_init = int(lis.sum())
    if n_init < 100:
        return lo, hi, lis, cls, mg, dict(n_init=n_init, n_after=n_init, ep_clamped=0, spikes_cut=0)

    # 1. Garde-fou d'épaisseur locale H_hi - H_lo
    ep_raw = hi - lo
    clean_ep_mask = lis & np.isfinite(ep_raw) & (ep_raw > 1.5) & (ep_raw < 18.0)
    if (clean_ep_mask & (cls == 1)).sum() >= 50:
        ep_med = float(np.median(ep_raw[clean_ep_mask & (cls == 1)]))
    elif clean_ep_mask.any():
        ep_med = float(np.median(ep_raw[clean_ep_mask]))
    else:
        ep_med = 5.5

    ep_lo_lim = max(2.0, 0.45 * ep_med)
    ep_hi_lim = min(1.55 * ep_med, ep_med + 3.5)

    good_ep = lis & np.isfinite(ep_raw) & (ep_raw >= ep_lo_lim) & (ep_raw <= ep_hi_lim)
    if good_ep.any():
        _, idx_ep = ndi.distance_transform_edt(~good_ep, return_indices=True)
        ep_filled = ep_raw[idx_ep[0], idx_ep[1]]
        ep_smooth = ndi.gaussian_filter(ep_filled.astype(np.float32), sigma=3.0)
    else:
        ep_smooth = np.full_like(lo, ep_med, dtype=np.float32)

    bad_ep = lis & (~good_ep)
    ep_clamped = int(bad_ep.sum())
    if ep_clamped > 0:
        hi[bad_ep] = lo[bad_ep] + ep_smooth[bad_ep]

    # 2. Détection et suppression des pics/sauts isolés sur H_lo (filtre médian pondéré 5x5)
    # Remplir temporairement hors-masque par plus proche voisin pour calculer la médiane locale sans biais de bord
    _, idx_lo = ndi.distance_transform_edt(~lis, return_indices=True)
    lo_fill = lo[idx_lo[0], idx_lo[1]]
    lo_med5 = ndi.median_filter(lo_fill, size=5)
    # Nombre de voisins valides dans la fenêtre 5x5
    n_nb5 = ndi.uniform_filter(lis.astype(np.float32), size=5, mode="constant", cval=0.0) * 25.0
    spikes = lis & (n_nb5 >= 8.0) & (np.abs(lo - lo_med5) > spike_tol)
    spikes_cut = int(spikes.sum())
    if spikes_cut > 0:
        lis[spikes] = False

    # Aussi couper les pixels ayant une marche brusque > jump_tol vers un voisin alors qu'ils dévient de la médiane
    if lis.shape[0] >= 3 and lis.shape[1] >= 3:
        jz = np.zeros_like(lis)
        jx = np.zeros_like(lis)
        dz_ok = lis[1:, :] & lis[:-1, :] & (np.abs(lo[1:, :] - lo[:-1, :]) > jump_tol)
        dx_ok = lis[:, 1:] & lis[:, :-1] & (np.abs(lo[:, 1:] - lo[:, :-1]) > jump_tol)
        jz[1:, :] |= dz_ok
        jz[:-1, :] |= dz_ok
        jx[:, 1:] |= dx_ok
        jx[:, :-1] |= dx_ok
        jump_outlier = (jz | jx) & (np.abs(lo - lo_med5) > 0.75)
        spikes_cut += int(jump_outlier.sum())
        lis[jump_outlier] = False

    # 3. Rebouchage doux des micro-trous 1 pixel (≥ 3 voisins 4-connexes valides et cohérents)
    #    pour éviter des trous triangulaires pointus qui pénalisent l'ARAP
    H, W = lis.shape
    pinholes_filled = 0
    if H >= 3 and W >= 3:
        for _ in range(2):
            c_up = lis[:-2, 1:-1]
            c_dn = lis[2:, 1:-1]
            c_lf = lis[1:-1, :-2]
            c_rt = lis[1:-1, 2:]
            cnt = c_up.astype(np.int32) + c_dn.astype(np.int32) + c_lf.astype(np.int32) + c_rt.astype(np.int32)
            cand = (~lis[1:-1, 1:-1]) & (cls[1:-1, 1:-1] != MF.CLS_CRUSHED_AMBIGUOUS_MASKED) & (cnt >= 3)
            if not cand.any():
                break
            cy, cx = np.nonzero(cand)
            cy += 1
            cx += 1
            filled_now = 0
            for y, x in zip(cy, cx):
                nbs_lo = []
                nbs_hi = []
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    if lis[y + dy, x + dx]:
                        nbs_lo.append(float(lo[y + dy, x + dx]))
                        nbs_hi.append(float(hi[y + dy, x + dx]))
                if max(nbs_lo) - min(nbs_lo) <= jump_tol:
                    lo[y, x] = float(np.mean(nbs_lo))
                    hi[y, x] = float(np.mean(nbs_hi))
                    lis[y, x] = True
                    if cls[y, x] == 0:
                        cls[y, x] = 2
                    mg[y, x] = 0.75
                    filled_now += 1
            pinholes_filled += filled_now
            if filled_now == 0:
                break

    # 4. Ébarbage des éperons/dents de bord de trou (ne garder que les pixels appartenant à au moins un quad 2x2 plein)
    spurs_trimmed = 0
    if H >= 3 and W >= 3:
        for _ in range(2):
            quad = lis[:-1, :-1] & lis[1:, :-1] & lis[:-1, 1:] & lis[1:, 1:]
            in_quad = np.zeros_like(lis)
            in_quad[:-1, :-1] |= quad
            in_quad[1:, :-1] |= quad
            in_quad[:-1, 1:] |= quad
            in_quad[1:, 1:] |= quad
            drop = lis & (~in_quad)
            n_d = int(drop.sum())
            if n_d == 0:
                break
            lis[drop] = False
            spurs_trimmed += n_d

    # 5. Conserver UNIQUEMENT la plus grande composante 4-connexe lisse (|ΔH_lo| <= jump_tol)
    import ctypes as _C
    lib_mf = MF._get_lib()
    comp_id = np.empty((H, W), dtype=np.int32)
    n_kept = np.zeros(1, dtype=np.int32)
    cls_tmp = np.where(lis, 1, 0).astype(np.uint8)
    lib_mf.mf_smooth_components_2d(
        MF._ptr(lo, _C.c_float), MF._ptr(lo, _C.c_float), MF._ptr(cls_tmp, _C.c_uint8),
        H, W, _C.c_float(jump_tol), 100, MF._ptr(comp_id, _C.c_int32), MF._ptr(n_kept, _C.c_int32),
    )
    if int(n_kept[0]) > 0:
        lis = comp_id == 0

    # Final 2x2 quad pass guarantees zero dangling vertices during meshing
    if H >= 3 and W >= 3:
        quad = lis[:-1, :-1] & lis[1:, :-1] & lis[:-1, 1:] & lis[1:, 1:]
        in_quad = np.zeros_like(lis)
        in_quad[:-1, :-1] |= quad
        in_quad[1:, :-1] |= quad
        in_quad[:-1, 1:] |= quad
        in_quad[1:, 1:] |= quad
        lis &= in_quad

    # Nettoyage final des tableaux hors masque
    cls = np.where(lis, np.where(cls > 0, cls, 2), 0).astype(np.uint8)
    # Audit final des sauts > jump_tol et de l'épaisseur max
    sauts_after = int(
        (lis[1:, :] & lis[:-1, :] & (np.abs(lo[1:, :] - lo[:-1, :]) > jump_tol)).sum()
        + (lis[:, 1:] & lis[:, :-1] & (np.abs(lo[:, 1:] - lo[:, :-1]) > jump_tol)).sum()
    )
    ep_after = (hi - lo)[lis] if lis.any() else np.array([ep_med])

    audit = dict(
        n_init=n_init,
        n_after=int(lis.sum()),
        ep_median_vox=round(float(np.median(ep_after)), 2),
        ep_max_vox=round(float(np.max(ep_after)), 2),
        ep_clamped=ep_clamped,
        spikes_cut=spikes_cut,
        pinholes_filled=pinholes_filled,
        spurs_trimmed=spurs_trimmed,
        sauts_gt2_after=sauts_after,
    )
    return lo, hi, lis, cls, mg, audit


def _bilinear_lookup(arr: np.ndarray, vf: np.ndarray, uf: np.ndarray, fallback: float) -> np.ndarray:
    """Échantillonnage bilinéaire sûr sur une grille 2D locale."""
    H, W = arr.shape
    v = np.clip(vf, 0.0, H - 1.0001)
    u = np.clip(uf, 0.0, W - 1.0001)
    v0 = np.floor(v).astype(np.int32)
    u0 = np.floor(u).astype(np.int32)
    dv = (v - v0).astype(np.float32)
    du = (u - u0).astype(np.float32)
    val = (
        (1.0 - dv) * (1.0 - du) * arr[v0, u0]
        + dv * (1.0 - du) * arr[v0 + 1, u0]
        + (1.0 - dv) * du * arr[v0, u0 + 1]
        + dv * du * arr[v0 + 1, u0 + 1]
    )
    return np.where(np.isfinite(val), val, fallback).astype(np.float32)


def _rasterize_bijective_to_tifxyz(
    world_grid: np.ndarray,
    uv: np.ndarray,
    faces: np.ndarray,
    ep_local_grid: np.ndarray,
    ep_med: float,
    centre_xyz: np.ndarray,
    base_UVN: np.ndarray,
    origine_v_u: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Trame la surface mise à plat bijectivement en grille régulière VC3D (X, Y, Z), normales orientées +N et H_hi local."""
    xyz_loc, nrm_loc, valide, tr_stats = GU.rasterize_triangles(world_grid, uv, faces)
    H_img, W_img = valide.shape
    v0, u0 = int(origine_v_u[0]), int(origine_v_u[1])
    Ub, Vb, Nb = base_UVN[0], base_UVN[1], base_UVN[2]

    # world = [u_local, h_lo, v_local]
    u_loc = xyz_loc[:, 0].astype(np.float32)
    h_lo_world = xyz_loc[:, 1].astype(np.float64)
    v_loc = xyz_loc[:, 2].astype(np.float32)

    # Épaisseur locale exacte (H_hi - H_lo) au point (v_loc, u_loc) !
    ep_pts = _bilinear_lookup(ep_local_grid, v_loc, u_loc, fallback=ep_med).astype(np.float64)

    u_world = u_loc.astype(np.float64) + float(u0)
    v_world = v_loc.astype(np.float64) + float(v0)

    P_recto = (
        centre_xyz[None, :]
        + u_world[:, None] * Ub[None, :]
        + v_world[:, None] * Vb[None, :]
        + h_lo_world[:, None] * Nb[None, :]
    ).astype(np.float32)

    # Position exacte de la face VERSO directement sur H_hi = H_lo + ep_local le long de +Nb !
    P_verso = (
        centre_xyz[None, :]
        + u_world[:, None] * Ub[None, :]
        + v_world[:, None] * Vb[None, :]
        + (h_lo_world + ep_pts)[:, None] * Nb[None, :]
    ).astype(np.float32)

    # Normale 3D explicitement orientée dans le sens +Nb (de H_lo vers H_hi)
    N_nat = (
        nrm_loc[:, 0:1] * Ub[None, :]
        + nrm_loc[:, 2:3] * Vb[None, :]
        + nrm_loc[:, 1:2] * Nb[None, :]
    ).astype(np.float32)
    n_norm = np.linalg.norm(N_nat, axis=1, keepdims=True)
    N_nat = N_nat / np.maximum(n_norm, 1e-8)
    flip = (N_nat @ Nb.astype(np.float32)) < 0
    if flip.any():
        N_nat[flip] = -N_nat[flip]

    X_tif = np.full((H_img, W_img), -1.0, dtype=np.float32)
    Y_tif = np.full((H_img, W_img), -1.0, dtype=np.float32)
    Z_tif = np.full((H_img, W_img), -1.0, dtype=np.float32)
    X_tif[valide] = P_recto[:, 0]
    Y_tif[valide] = P_recto[:, 1]
    Z_tif[valide] = P_recto[:, 2]

    return X_tif, Y_tif, Z_tif, P_verso, valide, N_nat, tr_stats


def _render_face_inbounds(
    P_vol: np.ndarray,
    N_nat: np.ndarray,
    vol_natif: np.ndarray,
    offsets: np.ndarray,
    sampler,
    z_chunk_pts: int = 350_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-layer face render in Z-sorted chunks for bounded memory."""
    lim = np.array([vol_natif.shape[2] - 1, vol_natif.shape[1] - 1, vol_natif.shape[0] - 1], dtype=np.float32)
    Q = len(P_vol)
    acc = np.zeros(Q, dtype=np.float32)
    cnt = np.zeros(Q, dtype=np.float32)

    order = np.argsort(P_vol[:, 2], kind="mergesort") if Q > z_chunk_pts else np.arange(Q)
    for start in range(0, Q, z_chunk_pts):
        sel = order[start : min(Q, start + z_chunk_pts)]
        P_sub = P_vol[sel]
        N_sub = N_nat[sel]
        for dn_l in offsets:
            pts = (P_sub + float(dn_l) * N_sub).astype(np.float32)
            inb = (
                (pts[:, 0] >= 0.0) & (pts[:, 0] <= lim[0])
                & (pts[:, 1] >= 0.0) & (pts[:, 1] <= lim[1])
                & (pts[:, 2] >= 0.0) & (pts[:, 2] <= lim[2])
            )
            if not inb.any():
                continue
            pts_in = pts[inb]
            vals = sampler.interp(vol_natif, pts_in)
            idx_in = sel[inb]
            acc[idx_in] += vals
            cnt[idx_in] += 1.0

    ok = cnt > 0
    out = np.full(Q, np.nan, dtype=np.float32)
    out[ok] = acc[ok] / cnt[ok]
    return out, ok


def aplatir_bijectif_low_distortion(
    world: np.ndarray,
    faces: np.ndarray,
    margin_px: int = 16,
    n_iters: int = 20,
    w_outer: float = 2e-4,
    w_hole: float = 5e-3,
    nthreads: int = 8,
) -> tuple[np.ndarray, dict]:
    """Flatten the mesh with ARAP and report measured flips and length distortion.

    The outer scaffold and the scaffold inside holes have separate stiffness
    weights. Reuse a SuperLU factorization within each weighted solve, stiffen
    the scaffold if triangles fold or overlap, then fall back to the native flattener.
    """
    t0 = time.perf_counter()
    world = np.asarray(world, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    n_real = len(faces)

    # 1. Cadres intrinsèques 2D des triangles réels
    w = world[faces]
    v1 = w[:, 1] - w[:, 0]
    v2 = w[:, 2] - w[:, 0]
    length = np.linalg.norm(v1, axis=1)
    proj = (v1 * v2).sum(axis=1) / np.maximum(length, 1e-12)
    alt = np.sqrt(np.maximum(1e-12, (v2 * v2).sum(axis=1) - proj * proj))
    loc_real = np.zeros((n_real, 3, 2), dtype=np.float64)
    loc_real[:, 1, 0] = length
    loc_real[:, 2, 0] = proj
    loc_real[:, 2, 1] = alt
    ref_real = np.roll(loc_real, -1, axis=1) - loc_real
    w_real = 1.0 / np.maximum((ref_real * ref_real).sum(axis=2), 1e-3)
    intrinsic = np.stack((loc_real[:, 1] - loc_real[:, 0], loc_real[:, 2] - loc_real[:, 0]), axis=2)
    inv_intrinsic = np.linalg.inv(intrinsic)

    # 2. Grille régulière englobante + échafaudage distinguant trous internes vs marge extérieure
    gx_r = np.rint(world[:, 0]).astype(np.int32)
    gz_r = np.rint(world[:, 2]).astype(np.int32)
    x0, x1 = int(gx_r.min()), int(gx_r.max())
    z0, z1 = int(gz_r.min()), int(gz_r.max())
    margin = max(12, int(margin_px))
    Wg = (x1 - x0 + 1) + 2 * margin
    Hg = (z1 - z0 + 1) + 2 * margin
    nv = Hg * Wg

    # Pour de très grandes grilles (> 1,6M sommets), garder un facteur de sécurité mémoire SuperLU
    if nv > 1_800_000:
        return BF.flatten_bijective(world, faces, w_scaffold=1e-4, margin_px=16, max_iters=40, max_pcg_iters=200, nthreads=nthreads)

    area_real = 0.5 * length * alt
    scale0 = float(1.15 * np.sqrt(max(float(area_real.sum()) / max(0.5 * n_real, 1.0), 1.0)))
    ZZ, XX = np.indices((Hg, Wg), dtype=np.float64)
    uv_init = np.stack([scale0 * XX, scale0 * ZZ], axis=-1).reshape(-1, 2)

    is_fixed = np.zeros((Hg, Wg), dtype=bool)
    is_fixed[0, :] = True
    is_fixed[-1, :] = True
    is_fixed[:, 0] = True
    is_fixed[:, -1] = True
    fixed = is_fixed.ravel()
    free_idx = np.flatnonzero(~fixed)

    real_to_g = ((gz_r - z0 + margin) * Wg + (gx_r - x0 + margin)).astype(np.int32)
    faces_g = real_to_g[faces]
    e1_g = uv_init[faces_g[:, 1]] - uv_init[faces_g[:, 0]]
    e2_g = uv_init[faces_g[:, 2]] - uv_init[faces_g[:, 0]]
    if np.median(e1_g[:, 0] * e2_g[:, 1] - e1_g[:, 1] * e2_g[:, 0]) < 0:
        faces_g = faces_g[:, [0, 2, 1]]

    tz = np.minimum(np.minimum(gz_r[faces[:, 0]], gz_r[faces[:, 1]]), gz_r[faces[:, 2]]) - z0 + margin
    tx = np.minimum(np.minimum(gx_r[faces[:, 0]], gx_r[faces[:, 1]]), gx_r[faces[:, 2]]) - x0 + margin
    has_real_quad = np.zeros((Hg - 1, Wg - 1), dtype=bool)
    has_real_quad[tz, tx] = True

    # Identifier les quads de trous internes (enclavés ou adjacents à ≥ 2 bords réels) vs marge extérieure
    filled_real = ndi.binary_fill_holes(has_real_quad)
    near_real = ndi.binary_dilation(has_real_quad, iterations=2)
    is_hole_quad = (~has_real_quad) & (filled_real | near_real)

    sz_q, sx_q = np.nonzero(~has_real_quad)
    hole_flag_q = is_hole_quad[sz_q, sx_q]
    a_q = (sz_q * Wg + sx_q).astype(np.int32)
    scaf_faces = np.vstack([
        np.column_stack([a_q, a_q + 1, a_q + Wg]),
        np.column_stack([a_q + 1, a_q + Wg + 1, a_q + Wg]),
    ]).astype(np.int32)
    hole_flag_t = np.concatenate([hole_flag_q, hole_flag_q])

    sc_uv = uv_init[scaf_faces]
    ref_scaf = np.roll(sc_uv, -1, axis=1) - sc_uv
    scaf_len2 = np.maximum((ref_scaf * ref_scaf).sum(axis=2), 1e-3)

    all_tris = np.vstack([faces_g, scaf_faces])
    ref_all = np.vstack([ref_real, ref_scaf])

    def _solve_with_weights(w_scaf_per_tri: np.ndarray, uv_start: np.ndarray, iters: int) -> tuple[np.ndarray, np.ndarray]:
        w_scaf = w_scaf_per_tri[:, None] / scaf_len2
        all_w = np.vstack([w_real, w_scaf])
        i_ed = np.concatenate([all_tris[:, 0], all_tris[:, 1], all_tris[:, 2]])
        j_ed = np.concatenate([all_tris[:, 1], all_tris[:, 2], all_tris[:, 0]])
        ww = np.concatenate([all_w[:, 0], all_w[:, 1], all_w[:, 2]])
        rows = np.concatenate([i_ed, j_ed, i_ed, j_ed])
        cols = np.concatenate([i_ed, j_ed, j_ed, i_ed])
        vals = np.concatenate([ww, ww, -ww, -ww])
        L_full = coo_matrix((vals, (rows, cols)), shape=(nv, nv)).tocsc()
        lu = splu(L_full[free_idx][:, free_idx].tocsc())
        fixed_rhs = L_full[free_idx][:, fixed].tocsc() @ uv_start[fixed]

        uv_g = uv_start.copy()
        rx, ry = ref_all[:, :, 0], ref_all[:, :, 1]
        for _ in range(iters):
            cur_e = np.roll(uv_g[all_tris], -1, axis=1) - uv_g[all_tris]
            cx, cy = cur_e[:, :, 0], cur_e[:, :, 1]
            s00 = (all_w * rx * cx).sum(1)
            s01 = (all_w * rx * cy).sum(1)
            s10 = (all_w * ry * cx).sum(1)
            s11 = (all_w * ry * cy).sum(1)
            ang = np.arctan2(s01 - s10, s00 + s11)
            ca, sa = np.cos(ang), np.sin(ang)
            rot_x = ca[:, None] * rx - sa[:, None] * ry
            rot_y = sa[:, None] * rx + ca[:, None] * ry
            rhs = np.zeros((nv, 2), dtype=np.float64)
            for k_e, (a_i, b_i) in enumerate(((0, 1), (1, 2), (2, 0))):
                wx = all_w[:, k_e] * rot_x[:, k_e]
                wy = all_w[:, k_e] * rot_y[:, k_e]
                np.add.at(rhs[:, 0], all_tris[:, a_i], -wx)
                np.add.at(rhs[:, 0], all_tris[:, b_i], +wx)
                np.add.at(rhs[:, 1], all_tris[:, a_i], -wy)
                np.add.at(rhs[:, 1], all_tris[:, b_i], +wy)
            uv_g[free_idx, 0] = lu.solve(rhs[free_idx, 0] - fixed_rhs[:, 0])
            uv_g[free_idx, 1] = lu.solve(rhs[free_idx, 1] - fixed_rhs[:, 1])
        return uv_g, all_w

    w_tri = np.where(hole_flag_t, float(w_hole), float(w_outer))
    uv_g, _ = _solve_with_weights(w_tri, uv_init, n_iters)

    # Audit bijectivité réelle + recouvrement ; si un recouvrement persiste dans une fissure étroite,
    # raidir localement UNIQUEMENT les triangles scaffold retournés (passe adaptative ×15)
    for adapt_pass in range(2):
        uv = uv_g[real_to_g].copy()
        uv -= uv[0].copy()
        mapped = np.stack((uv[faces[:, 1]] - uv[faces[:, 0]], uv[faces[:, 2]] - uv[faces[:, 0]]), axis=2)
        F = mapped @ inv_intrinsic
        dets = np.linalg.det(F)
        ret = int((dets * np.sign(np.median(dets)) <= 0).sum())
        _, _, _, tr_chk = GU.rasterize_triangles(world, uv, faces)
        ov = int(tr_chk["overlap_pixels"])
        if ret == 0 and ov == 0:
            sv = np.linalg.svd(F, compute_uv=False)
            dt = time.perf_counter() - t0
            return uv, {
                "method": "bijective_superlu_scaffold_arap",
                "iterations": n_iters * (adapt_pass + 1),
                "flipped_triangles": 0,
                "flipped_scaffold": 0,
                "distortion_p95_pct": float(100.0 * np.percentile(np.abs(sv - 1.0), 95)),
                "distortion_max_pct": float(100.0 * np.max(np.abs(sv - 1.0))),
                "elapsed_s": round(dt, 4),
            }
        e1_s = uv_g[scaf_faces[:, 1]] - uv_g[scaf_faces[:, 0]]
        e2_s = uv_g[scaf_faces[:, 2]] - uv_g[scaf_faces[:, 0]]
        det_s = e1_s[:, 0] * e2_s[:, 1] - e1_s[:, 1] * e2_s[:, 0]
        bad_s = det_s <= 0.15 * (scale0 * scale0)
        if bad_s.any():
            w_tri = np.where(bad_s, np.minimum(w_tri * 20.0, 0.5), w_tri)
        else:
            w_tri = np.where(hole_flag_t, np.minimum(w_tri * 8.0, 0.5), w_tri)
        uv_g, _ = _solve_with_weights(w_tri, uv_init, n_iters)

    return BF.flatten_bijective(world, faces, w_scaffold=5e-4, margin_px=16, max_iters=40, max_pcg_iters=200, nthreads=nthreads)


def export_sheet_to_vc3d_tifxyz(
    H_lo: np.ndarray,
    H_hi: np.ndarray,
    lisible: np.ndarray,
    phys_cls: np.ndarray,
    marge_vox: np.ndarray,
    centre_xyz: np.ndarray,
    base_UVN: np.ndarray,
    origine_v_u: tuple[int, int],
    vol_natif: np.ndarray,
    origine_vol_xyz: np.ndarray,
    base_shape_zyx: tuple[int, int, int] | None,
    voxel_um: float,
    out_dir: Path,
    sheet_name: str,
    sampler=None,
    render_layers: int = 7,
    tifxyz_subsample: int = 1,
    nthreads: int = 8,
) -> dict:
    """Export a new candidate sheet, CT intensity renders and a diagnostic board.

    The coordinate mask covers finite stored vertices. Each face has a separate
    valid-sample mask on the render grid because CT sampling can leave the crop.
    """
    t0 = time.perf_counter()
    if not sheet_name or sheet_name in (".", "..") or "/" in sheet_name or "\\" in sheet_name:
        raise ValueError("sheet_name must be a single filename component")
    out_dir = Path(out_dir)
    tif_dir = out_dir / f"{sheet_name}.tifxyz"
    fig_path = out_dir / f"{sheet_name}_diagnostic_board.png"
    for path in (tif_dir, fig_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Export already exists: {path}")
    if sampler is None:
        sampler = VolumeSampler(backend="cpp_cpu", nthreads=nthreads)

    # Sanitize thickness and height outliers before meshing.
    lo_s, hi_s, lis_s, cls_s, _, san_audit = sanitize_sheet_before_export(
        H_lo, H_hi, lisible, phys_cls, marge_vox,
    )
    if san_audit["n_init"] < 100:
        raise ValueError(f"{sheet_name} has fewer than 100 finite readable samples for sanitization")

    # Pas automatique pour les très grandes feuilles multi-cm² (ex. 4400x1200 -> pas 2 = 18,7 µm, standard VC3D)
    H_dim, W_dim = lis_s.shape
    mesh_stride = 1
    if H_dim * W_dim > 1_200_000:
        mesh_stride = 2
    if H_dim * W_dim > 4_800_000:
        mesh_stride = 3

    if mesh_stride > 1:
        lo_m = lo_s[::mesh_stride, ::mesh_stride]
        lis_m = lis_s[::mesh_stride, ::mesh_stride]
        # Refaire un ébarbage 2x2 rapide après sous-échantillonnage
        quad_m = lis_m[:-1, :-1] & lis_m[1:, :-1] & lis_m[:-1, 1:] & lis_m[1:, 1:]
        in_qm = np.zeros_like(lis_m)
        in_qm[:-1, :-1] |= quad_m; in_qm[1:, :-1] |= quad_m; in_qm[:-1, 1:] |= quad_m; in_qm[1:, 1:] |= quad_m
        lis_m = lis_m & in_qm
        Hc = np.where(lis_m, lo_m / float(mesh_stride), np.nan).astype(np.float64)
        Mh = GU.build_quad_mesh(Hc, lis_m)
        if Mh is None or Mh["triangles"] == 0:
            raise ValueError(f"Maillage vide pour {sheet_name} au pas {mesh_stride}")
        # Remettre les coordonnées monde à l'échelle native en voxels tout en gardant la grille entière pour l'ARAP
        world_native_grid = Mh["world"].copy()
        world_native_grid[:, 0] *= float(mesh_stride)
        world_native_grid[:, 1] *= float(mesh_stride)
        world_native_grid[:, 2] *= float(mesh_stride)
    else:
        Hc = np.where(lis_s, lo_s, np.nan).astype(np.float64)
        Mh = GU.build_quad_mesh(Hc, lis_s)
        if Mh is None or Mh["triangles"] == 0:
            raise ValueError(f"Maillage vide pour {sheet_name} après assainissement")
        world_native_grid = Mh["world"]

    # Flatten the mesh; the audit records distortion and counts of flips and overlaps.
    t_ap0 = time.perf_counter()
    uv, ap_stats = aplatir_bijectif_low_distortion(
        Mh["world"], Mh["faces"],
        margin_px=16,
        n_iters=20,
        w_outer=2e-4,
        w_hole=5e-3,
        nthreads=nthreads,
    )
    t_ap = time.perf_counter() - t_ap0

    # 3. Rasterisation bijective vers VC3D (X, Y, Z) + position exacte VERSO le long de H_hi local
    t_tr0 = time.perf_counter()
    ep_grid = np.where(lis_s, hi_s - lo_s, np.nan).astype(np.float32)
    _, idx_ep = ndi.distance_transform_edt(~lis_s, return_indices=True)
    ep_grid_fill = ep_grid[idx_ep[0], idx_ep[1]]
    ep_med = san_audit["ep_median_vox"]

    X_tif, Y_tif, Z_tif, P_verso_world, valide, N_nat, tr_stats = _rasterize_bijective_to_tifxyz(
        world_native_grid, uv, Mh["faces"], ep_grid_fill, ep_med, centre_xyz, base_UVN, origine_v_u,
    )
    t_tr = time.perf_counter() - t_tr0

    t_ren0 = time.perf_counter()
    P_recto_vol = np.column_stack([X_tif[valide], Y_tif[valide], Z_tif[valide]]).astype(np.float32) - origine_vol_xyz[None, :].astype(np.float32)
    P_verso_vol = P_verso_world - origine_vol_xyz[None, :].astype(np.float32)
    half = render_layers // 2
    offsets = np.arange(-half, half + 1, dtype=np.float32)

    recto_vals, _ = _render_face_inbounds(P_recto_vol, N_nat, vol_natif, offsets, sampler=sampler)
    verso_vals, _ = _render_face_inbounds(P_verso_vol, N_nat, vol_natif, offsets, sampler=sampler)

    img_recto = np.full(valide.shape, np.nan, dtype=np.float32)
    img_verso = np.full(valide.shape, np.nan, dtype=np.float32)
    img_recto[valide] = recto_vals
    img_verso[valide] = verso_vals
    val_r = valide & np.isfinite(img_recto)
    val_v = valide & np.isfinite(img_verso)
    t_ren = time.perf_counter() - t_ren0

    s = max(1, int(tifxyz_subsample))
    xyz = np.stack((X_tif[::s, ::s], Y_tif[::s, ::s], Z_tif[::s, ::s]), axis=-1)
    # VC3D requires channel dimensions to be whole multiples of the stored grid.
    pad = ((0, -valide.shape[0] % s), (0, -valide.shape[1] % s))
    if pad != ((0, 0), (0, 0)):
        img_recto, img_verso = (np.pad(img, pad, constant_values=np.nan) for img in (img_recto, img_verso))
        val_r, val_v = np.pad(val_r, pad), np.pad(val_v, pad)

    def _to_u8_robust(img: np.ndarray, vmask: np.ndarray) -> np.ndarray:
        out_u8 = np.zeros(img.shape, dtype=np.uint8)
        if not vmask.any():
            return out_u8
        vals = img[vmask]
        p1, p99 = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
        span = max(p99 - p1, 1.0)
        scaled = np.clip((vals - p1) * (255.0 / span), 0.0, 255.0)
        out_u8[vmask] = np.rint(scaled).astype(np.uint8)
        return out_u8

    channels = {
        "surface_recto": _to_u8_robust(img_recto, val_r),
        "surface_verso": _to_u8_robust(img_verso, val_v),
        "surface_recto_valid": val_r.astype(np.uint8) * 255,
        "surface_verso_valid": val_v.astype(np.uint8) * 255,
    }

    pas_mm = voxel_um * 1e-3
    area_vx2 = float(Mh["area_vx2"]) * mesh_stride**2
    area_mm2 = round(area_vx2 * pas_mm * pas_mm, 3)
    area_cm2 = round(area_mm2 / 100.0, 4)

    eff_scale = round(1.0 / (s * mesh_stride), 6)
    extra = {
        "name": tif_dir.name,
        "export_coordinate_scale": 1.0,
        "render_grid": {"shape_yx": list(img_recto.shape), "stored_vertex_stride": s},
        "area_vx2": round(area_vx2, 1),
        "area_mm2": area_mm2,
        "area_cm2": area_cm2,
        "voxel_um": float(voxel_um),
        "generator": "vesuvius-lasagna",
        "generator_version": __version__,
        "sanitize_audit": san_audit,
        "geometry_audit": {
            "triangles_3d": int(Mh["triangles"]),
            "flipped_3d": int(Mh["flipped_3d"]),
            "flipped_triangles": int(ap_stats["flipped_triangles"]),
            "overlap_pixels": int(tr_stats["overlap_pixels"]),
            "arap_iterations": int(ap_stats["iterations"]),
            "distortion_p95_pct": round(float(ap_stats["distortion_p95_pct"]), 3),
            "distortion_max_pct": round(float(ap_stats["distortion_max_pct"]), 3),
            "thickness_median_vox": ep_med,
            "thickness_max_vox": san_audit["ep_max_vox"],
        },
    }
    if base_shape_zyx is not None:
        extra["base_shape_zyx"] = [int(x) for x in base_shape_zyx]
    surface = tifxyz.Surface(xyz, scale=(eff_scale, eff_scale), extra=extra)
    if not surface.valid.any():
        raise ValueError(f"{sheet_name} has no valid vertices on the stored grid")

    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="surface-export-", dir=out_dir) as work:
        staged = Path(work) / tif_dir.name
        tifxyz.write(staged, surface, compression="deflate", channels=channels)

        # The compressed file hashes only exist after the native writer closes the TIFFs.
        meta_path = staged / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["sha256"] = {name: _file_sha256(staged / name) for name in _EXPORT_TIFFS}
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        verif = verify_tifxyz_dir(staged)
        if not verif["ok"]:
            raise ValueError(f"Surface failed the export audit: {verif.get('error', verif)}")

        staged_board = Path(work) / fig_path.name
        plot_diagnostic_board(
            img_recto, val_r, img_verso, val_v, lo_s, hi_s, lis_s, cls_s,
            centre_xyz, base_UVN, origine_v_u, vol_natif, origine_vol_xyz,
            meta, staged_board, sampler=sampler,
        )
        # Reserve the sibling board name exclusively. Concurrent exporters of the
        # same sheet cannot publish over this pair. Publish the surface last.
        fig_path.touch(exist_ok=False)
        try:
            if tif_dir.exists() or tif_dir.is_symlink():
                raise FileExistsError(f"Export already exists: {tif_dir}")
            staged_board.replace(fig_path)
            staged.rename(tif_dir)
        except BaseException:
            fig_path.unlink(missing_ok=True)
            raise

    return dict(
        tifxyz_dir=str(tif_dir),
        board_png=str(fig_path),
        meta=meta,
        vc3d_verify=verif,
        elapsed_s=dict(
            bijective_arap_s=round(t_ap, 4),
            raster_s=round(t_tr, 4),
            render_dual_face_s=round(t_ren, 4),
            total_export_s=round(time.perf_counter() - t0, 4),
        ),
    )


def verify_tifxyz_dir(tif_dir: Path) -> dict:
    """Check stored files and mesh diagnostics. Physical sheet identity needs CT review."""
    tif_dir = Path(tif_dir)
    try:
        surface = tifxyz.read(tif_dir)
        meta = surface.extra
        # Standalone exports predate the optional mask and per-face validity channels.
        has_render_grid = "render_grid" in meta
        required = _EXPORT_TIFFS if has_render_grid else _COORDINATE_TIFFS
        hashes = meta.get("sha256")
        if not isinstance(hashes, dict):
            raise ValueError("Missing or invalid TIFF checksum table")
        for name in required:
            if _file_sha256(tif_dir / name) != hashes.get(name):
                raise ValueError(f"SHA-256 mismatch for {name}")
        has_nan = False
        has_infinite = False
        for name in _COORDINATE_TIFFS:
            # tifxyz.read normalizes missing vertices to -1 and converts numeric
            # types to float32. Audit the encoded coordinates one plane at a time.
            raw = images.read(tif_dir / name)
            if raw.dtype != np.dtype("float32"):
                raise ValueError(f"{name} must store float32 coordinates")
            has_nan |= bool(np.isnan(raw).any())
            has_infinite |= bool(np.isinf(raw).any())
            del raw
        if has_render_grid:
            rows, cols = meta["render_grid"]["shape_yx"]
            stride = meta["render_grid"]["stored_vertex_stride"]
            if stride < 1 or rows % stride or cols % stride or (rows // stride, cols // stride) != surface.shape:
                raise ValueError("Render grid and stored coordinate grid do not correspond")
            for name in _FACE_TIFFS:
                channel = images.open(tif_dir / name)
                if tuple(channel.shape) != (rows, cols) or channel.dtype != np.dtype("uint8"):
                    raise ValueError(f"{name} must be uint8 on the render grid")
            mask = tifxyz.read_mask(tif_dir, surface.shape)
            if not np.array_equal(mask, surface.valid):
                raise ValueError("mask.tif and stored vertex validity disagree")
        ga = meta["geometry_audit"]
        if not isinstance(ga, dict):
            raise ValueError("geometry_audit must be an object")
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        return dict(ok=False, error=str(error))

    x, y, z = np.moveaxis(surface.xyz, -1, 0)
    valid = surface.valid
    n_valid = int(valid.sum())

    step_h = np.sqrt(np.diff(x, axis=1) ** 2 + np.diff(y, axis=1) ** 2 + np.diff(z, axis=1) ** 2)
    vh = valid[:, 1:] & valid[:, :-1]
    step_v = np.sqrt(np.diff(x, axis=0) ** 2 + np.diff(y, axis=0) ** 2 + np.diff(z, axis=0) ** 2)
    vv = valid[1:, :] & valid[:-1, :]
    jumps_gt4 = int((step_h[vh] > 4.0).sum() + (step_v[vv] > 4.0).sum())
    med_step = round(float(np.median(np.concatenate([step_h[vh], step_v[vv]]))), 3) if (vh.any() or vv.any()) else 0.0

    ok = (
        (not has_nan)
        and not has_infinite
        and n_valid > 100
        and ga.get("flipped_3d", 1) == 0
        and ga.get("flipped_triangles", 1) == 0
        and ga.get("overlap_pixels", 1) == 0
    )
    return dict(
        ok=ok,
        shape=list(x.shape),
        n_valid_pixels=n_valid,
        has_nan=has_nan,
        has_infinite=has_infinite,
        median_step_vox=med_step,
        jumps_gt4_vox=jumps_gt4,
        flipped_triangles=ga.get("flipped_triangles"),
        overlap_pixels=ga.get("overlap_pixels"),
    )
