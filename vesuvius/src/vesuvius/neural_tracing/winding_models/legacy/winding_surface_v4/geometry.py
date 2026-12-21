"""Canonical surface frames, tifxyz grid resampling, and automatic all-winding discovery."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F


def canonical_normal_np(n_zyx: np.ndarray) -> np.ndarray:
    """Normalize and sign-canonicalize a ZYX normal vector deterministically."""
    n = np.asarray(n_zyx, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    n = n / norm
    idx = int(np.argmax(np.abs(n)))
    if n[idx] < 0.0:
        n = -n
    return n.astype(np.float32)


def canonical_frame_np(n_zyx: np.ndarray) -> np.ndarray:
    """Deterministic right-handed (t_u, t_v, n) frame of shape (3, 3) in ZYX from normal alone."""
    n = canonical_normal_np(n_zyx).astype(np.float64)
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(n[0]) < 0.85
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    tv = ref - float(np.dot(ref, n)) * n
    tv /= max(float(np.linalg.norm(tv)), 1e-8)
    tu = np.cross(tv, n)
    tu /= max(float(np.linalg.norm(tu)), 1e-8)
    return np.stack([tu, tv, n], axis=0).astype(np.float32)


def canonical_frame_torch(n_zyx: torch.Tensor) -> torch.Tensor:
    """Batched deterministic right-handed (t_u, t_v, n) frame (..., 3, 3) in ZYX."""
    n = F.normalize(n_zyx.float(), dim=-1, eps=1e-6)
    max_idx = n.abs().argmax(dim=-1, keepdim=True)
    sign = torch.where(n.gather(-1, max_idx) < 0.0, -1.0, 1.0)
    n = n * sign
    ref_z = torch.zeros_like(n)
    ref_z[..., 0] = 1.0
    ref_y = torch.zeros_like(n)
    ref_y[..., 1] = 1.0
    ref = torch.where(n[..., :1].abs() < 0.85, ref_z, ref_y)
    tv = ref - (ref * n).sum(dim=-1, keepdim=True) * n
    tv = F.normalize(tv, dim=-1, eps=1e-6)
    tu = F.normalize(torch.cross(tv, n, dim=-1), dim=-1, eps=1e-6)
    return torch.stack((tu, tv, n), dim=-2)


def make_plane_grid_torch(
    anchor_zyx: torch.Tensor,
    frame_zyx: torch.Tensor,
    grid_size: int,
    spacing: float,
) -> torch.Tensor:
    """Build planar initial grid P_init(u, v) = anchor + u * t_u + v * t_v -> (M, G, G, 3)."""
    device = anchor_zyx.device
    half = 0.5 * (grid_size - 1) * spacing
    coords = torch.linspace(-half, half, grid_size, device=device, dtype=torch.float32)
    uu, vv = torch.meshgrid(coords, coords, indexing="ij")
    tu = frame_zyx[:, 0, :][:, None, None, :]
    tv = frame_zyx[:, 1, :][:, None, None, :]
    return anchor_zyx[:, None, None, :] + uu[None, :, :, None] * tu + vv[None, :, :, None] * tv


def grid_normals_torch(
    pts_zyx: torch.Tensor,
    fallback_n: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Estimate unit surface normals (M, G, G, 3) from a parametric surface grid.

    When `valid` (M, G, G) bool is provided, never differentiates across invalid (e.g. (0,0,0))
    neighbors: uses central diffs when both neighbors are valid, one-sided diffs at valid
    boundaries/holes, and `fallback_n` for isolated vertices.
    """
    if valid is None:
        du = torch.zeros_like(pts_zyx)
        du[:, 1:-1] = 0.5 * (pts_zyx[:, 2:] - pts_zyx[:, :-2])
        du[:, 0] = pts_zyx[:, 1] - pts_zyx[:, 0]
        du[:, -1] = pts_zyx[:, -1] - pts_zyx[:, -2]

        dv = torch.zeros_like(pts_zyx)
        dv[:, :, 1:-1] = 0.5 * (pts_zyx[:, :, 2:] - pts_zyx[:, :, :-2])
        dv[:, :, 0] = pts_zyx[:, :, 1] - pts_zyx[:, :, 0]
        dv[:, :, -1] = pts_zyx[:, :, -1] - pts_zyx[:, :, -2]

        n = torch.cross(du, dv, dim=-1)
        n_len = n.norm(dim=-1, keepdim=True)
        fb = F.normalize(fallback_n[:, None, None, :].expand_as(pts_zyx), dim=-1, eps=1e-6)
        ok = n_len > 1e-4
        n_unit = torch.where(ok, n / n_len.clamp_min(1e-6), fb)
        # Align orientation once per sheet (never flip 180 deg mid-fold on >90 deg bends)
        dots = (n_unit * fb).sum(dim=-1)
        cg, ch = pts_zyx.shape[1] // 2, pts_zyx.shape[2] // 2
        ref_dot = torch.where(ok[:, cg, ch, 0], dots[:, cg, ch], (dots * ok[..., 0].float()).sum(dim=(1, 2)))
        sheet_sign = torch.where(ref_dot >= 0.0, 1.0, -1.0)[:, None, None, None]
        return torch.where(ok, n_unit * sheet_sign, fb)

    v = valid.bool()
    du = torch.zeros_like(pts_zyx)
    has_du = torch.zeros_like(v)
    if pts_zyx.shape[1] >= 3:
        c_u = v[:, 2:] & v[:, :-2]
        du[:, 1:-1] = torch.where(c_u[..., None], 0.5 * (pts_zyx[:, 2:] - pts_zyx[:, :-2]), du[:, 1:-1])
        has_du[:, 1:-1] = has_du[:, 1:-1] | c_u
    if pts_zyx.shape[1] >= 2:
        f_u = (~has_du[:, :-1]) & v[:, :-1] & v[:, 1:]
        du[:, :-1] = torch.where(f_u[..., None], pts_zyx[:, 1:] - pts_zyx[:, :-1], du[:, :-1])
        has_du[:, :-1] = has_du[:, :-1] | f_u
        b_u = (~has_du[:, 1:]) & v[:, 1:] & v[:, :-1]
        du[:, 1:] = torch.where(b_u[..., None], pts_zyx[:, 1:] - pts_zyx[:, :-1], du[:, 1:])
        has_du[:, 1:] = has_du[:, 1:] | b_u

    dv = torch.zeros_like(pts_zyx)
    has_dv = torch.zeros_like(v)
    if pts_zyx.shape[2] >= 3:
        c_v = v[:, :, 2:] & v[:, :, :-2]
        dv[:, :, 1:-1] = torch.where(c_v[..., None], 0.5 * (pts_zyx[:, :, 2:] - pts_zyx[:, :, :-2]), dv[:, :, 1:-1])
        has_dv[:, :, 1:-1] = has_dv[:, :, 1:-1] | c_v
    if pts_zyx.shape[2] >= 2:
        f_v = (~has_dv[:, :, :-1]) & v[:, :, :-1] & v[:, :, 1:]
        dv[:, :, :-1] = torch.where(f_v[..., None], pts_zyx[:, :, 1:] - pts_zyx[:, :, :-1], dv[:, :, :-1])
        has_dv[:, :, :-1] = has_dv[:, :, :-1] | f_v
        b_v = (~has_dv[:, :, 1:]) & v[:, :, 1:] & v[:, :, :-1]
        dv[:, :, 1:] = torch.where(b_v[..., None], pts_zyx[:, :, 1:] - pts_zyx[:, :, :-1], dv[:, :, 1:])
        has_dv[:, :, 1:] = has_dv[:, :, 1:] | b_v

    n = torch.cross(du, dv, dim=-1)
    n_len = n.norm(dim=-1, keepdim=True)
    fb = F.normalize(fallback_n[:, None, None, :].expand_as(pts_zyx), dim=-1, eps=1e-6)
    ok = (has_du & has_dv)[..., None] & (n_len > 1e-4)
    n_unit = torch.where(ok, n / n_len.clamp_min(1e-6), fb)
    dots = (n_unit * fb).sum(dim=-1)
    cg, ch = pts_zyx.shape[1] // 2, pts_zyx.shape[2] // 2
    w_ok = ok[..., 0] & v
    ref_dot = torch.where(w_ok[:, cg, ch], dots[:, cg, ch], (dots * w_ok.float()).sum(dim=(1, 2)))
    sheet_sign = torch.where(ref_dot >= 0.0, 1.0, -1.0)[:, None, None, None]
    return torch.where(ok, n_unit * sheet_sign, fb)


def local_grid_frame_torch(
    pts_zyx: torch.Tensor,
    anchor_frame_zyx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-vertex right-handed orthonormal frame (tu_loc, tv_loc, n_loc) matching canonical_frame_torch.

    On a flat plane `p0 + u*tu + v*tv`, `(tu_loc, tv_loc, n_loc)` equals `(tu, tv, n)` identically;
    on strongly curved/folded sheets (>90 deg), `n_loc` stays perpendicular to the local surface
    and `(tu_loc, tv_loc)` stay tangent to the local sheet.
    """
    n_loc = grid_normals_torch(pts_zyx, anchor_frame_zyx[:, 2, :])
    du = torch.zeros_like(pts_zyx)
    du[:, 1:-1] = 0.5 * (pts_zyx[:, 2:] - pts_zyx[:, :-2])
    du[:, 0] = pts_zyx[:, 1] - pts_zyx[:, 0]
    du[:, -1] = pts_zyx[:, -1] - pts_zyx[:, -2]

    tu_raw = du - (du * n_loc).sum(dim=-1, keepdim=True) * n_loc
    tu_len = tu_raw.norm(dim=-1, keepdim=True)
    tu_anc = anchor_frame_zyx[:, 0, :][:, None, None, :].expand_as(pts_zyx)
    tu_fb = tu_anc - (tu_anc * n_loc).sum(dim=-1, keepdim=True) * n_loc
    tu_fb_len = tu_fb.norm(dim=-1, keepdim=True)
    tv_anc = anchor_frame_zyx[:, 1, :][:, None, None, :].expand_as(pts_zyx)
    tu_fb2 = tv_anc - (tv_anc * n_loc).sum(dim=-1, keepdim=True) * n_loc
    tu_use = torch.where(tu_len > 1e-4, tu_raw, torch.where(tu_fb_len > 1e-4, tu_fb, tu_fb2))
    tu_loc = F.normalize(tu_use, dim=-1, eps=1e-6)
    tv_loc = F.normalize(torch.cross(n_loc, tu_loc, dim=-1), dim=-1, eps=1e-6)
    return tu_loc, tv_loc, n_loc


def resample_tifxyz_to_canonical_grid(
    xyz_zyx: np.ndarray,
    valid: np.ndarray,
    anchor_rc: tuple[int, int],
    *,
    grid_size: int = 33,
    spacing: float = 4.0,
    side: int = 128,
    border: float = 0.0,
    max_quad_edge: float = 35.0,
    normal_override: np.ndarray | None = None,
    allow_partial_quads: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Resample a GT tifxyz surface (R, C, 3) in cube-local ZYX onto a canonical (G, G, 3) arc-length grid.

    When `allow_partial_quads=True` (for continuous 49x49 pseudo-GT grids whose `valid` mask marks
    2-view consensus vertices while non-consensus neighbors still carry smooth 3D View-1 coords),
    estimates the local Jacobian over a wider 5x5 neighborhood and allows bilinear interpolation
    when the nearest corner is valid and >= 2 quad corners are valid with smooth edges (< 15 vx),
    preventing 1-pixel consensus holes from wiping out 2x2 quads.
    """
    r_tot, c_tot, _ = xyz_zyx.shape
    r0, c0 = int(anchor_rc[0]), int(anchor_rc[1])
    if not (0 <= r0 < r_tot and 0 <= c0 < c_tot and valid[r0, c0]):
        return None
    p0 = xyz_zyx[r0, c0].astype(np.float64)

    # Estimate local tangent basis (dr_vec, dc_vec) robustly over a 3x3 (or 5x5 for pseudo-GT) neighborhood
    # around (r0, c0) so a single pinched or jittered quad never rescales the entire canonical grid.
    jac_rad = 2 if allow_partial_quads else 1
    edge_cap = min(float(max_quad_edge), 15.0) if allow_partial_quads else float(max_quad_edge)
    dr_samples: list[np.ndarray] = []
    dc_samples: list[np.ndarray] = []
    for rr_i in range(max(0, r0 - jac_rad), min(r_tot, r0 + jac_rad + 1)):
        for cc_i in range(max(0, c0 - jac_rad), min(c_tot, c0 + jac_rad + 1)):
            if not valid[rr_i, cc_i]:
                continue
            v_r = None
            if rr_i > 0 and rr_i + 1 < r_tot and valid[rr_i - 1, cc_i] and valid[rr_i + 1, cc_i]:
                v_r = 0.5 * (xyz_zyx[rr_i + 1, cc_i] - xyz_zyx[rr_i - 1, cc_i])
            elif rr_i + 1 < r_tot and valid[rr_i + 1, cc_i]:
                v_r = xyz_zyx[rr_i + 1, cc_i] - xyz_zyx[rr_i, cc_i]
            elif rr_i > 0 and valid[rr_i - 1, cc_i]:
                v_r = xyz_zyx[rr_i, cc_i] - xyz_zyx[rr_i - 1, cc_i]
            if v_r is not None:
                n_vr = float(np.linalg.norm(v_r))
                if 0.25 <= n_vr <= edge_cap:
                    dr_samples.append(v_r.astype(np.float64))

            v_c = None
            if cc_i > 0 and cc_i + 1 < c_tot and valid[rr_i, cc_i - 1] and valid[rr_i, cc_i + 1]:
                v_c = 0.5 * (xyz_zyx[rr_i, cc_i + 1] - xyz_zyx[rr_i, cc_i - 1])
            elif cc_i + 1 < c_tot and valid[rr_i, cc_i + 1]:
                v_c = xyz_zyx[rr_i, cc_i + 1] - xyz_zyx[rr_i, cc_i]
            elif cc_i > 0 and valid[rr_i, cc_i - 1]:
                v_c = xyz_zyx[rr_i, cc_i] - xyz_zyx[rr_i, cc_i - 1]
            if v_c is not None:
                n_vc = float(np.linalg.norm(v_c))
                if 0.25 <= n_vc <= edge_cap:
                    dc_samples.append(v_c.astype(np.float64))

    if not dr_samples or not dc_samples:
        return None
    dr_vec = np.median(np.stack(dr_samples, axis=0), axis=0).astype(np.float64)
    dc_vec = np.median(np.stack(dc_samples, axis=0), axis=0).astype(np.float64)
    nr, nc = float(np.linalg.norm(dr_vec)), float(np.linalg.norm(dc_vec))
    if nr < 0.25 or nc < 0.25 or nr > max_quad_edge or nc > max_quad_edge:
        return None

    n_raw = np.cross(dr_vec, dc_vec)
    if float(np.linalg.norm(n_raw)) < 0.1 * nr * nc:
        return None
    frame = canonical_frame_np(normal_override if normal_override is not None else n_raw)
    tu, tv = frame[0].astype(np.float64), frame[1].astype(np.float64)

    J = np.stack([dr_vec, dc_vec], axis=1)
    JtJ = J.T @ J
    if abs(float(np.linalg.det(JtJ))) < 1e-8:
        return None
    pinv = np.linalg.inv(JtJ) @ J.T
    rc_per_u = pinv @ tu
    rc_per_v = pinv @ tv

    half = 0.5 * (grid_size - 1) * spacing
    offs = np.linspace(-half, half, grid_size, dtype=np.float64)
    uu, vv = np.meshgrid(offs, offs, indexing="ij")
    rr = r0 + uu * rc_per_u[0] + vv * rc_per_v[0]
    cc = c0 + uu * rc_per_u[1] + vv * rc_per_v[1]

    ri = np.floor(rr).astype(np.int64)
    ci = np.floor(cc).astype(np.int64)
    in_rc = (ri >= 0) & (ri < r_tot - 1) & (ci >= 0) & (ci < c_tot - 1)

    pts = np.zeros((grid_size, grid_size, 3), dtype=np.float32)
    v_out = np.zeros((grid_size, grid_size), dtype=bool)
    if not in_rc.any():
        return None

    ri_c = np.clip(ri, 0, r_tot - 2)
    ci_c = np.clip(ci, 0, c_tot - 2)
    fr = (rr - ri_c)[..., None].astype(np.float32)
    fc = (cc - ci_c)[..., None].astype(np.float32)

    p00 = xyz_zyx[ri_c, ci_c]
    p10 = xyz_zyx[ri_c + 1, ci_c]
    p01 = xyz_zyx[ri_c, ci_c + 1]
    p11 = xyz_zyx[ri_c + 1, ci_c + 1]

    if allow_partial_quads:
        v00 = valid[ri_c, ci_c]
        v10 = valid[ri_c + 1, ci_c]
        v01 = valid[ri_c, ci_c + 1]
        v11 = valid[ri_c + 1, ci_c + 1]
        n_vcorners = v00.astype(np.int32) + v10.astype(np.int32) + v01.astype(np.int32) + v11.astype(np.int32)
        nr_idx = np.clip(np.rint(rr).astype(np.int64), 0, r_tot - 1)
        nc_idx = np.clip(np.rint(cc).astype(np.int64), 0, c_tot - 1)
        finite_q = (
            np.isfinite(p00).all(axis=-1)
            & np.isfinite(p10).all(axis=-1)
            & np.isfinite(p01).all(axis=-1)
            & np.isfinite(p11).all(axis=-1)
        )
        q_ok = in_rc & finite_q & valid[nr_idx, nc_idx] & (n_vcorners >= 2)
    else:
        q_ok = (
            in_rc
            & valid[ri_c, ci_c]
            & valid[ri_c + 1, ci_c]
            & valid[ri_c, ci_c + 1]
            & valid[ri_c + 1, ci_c + 1]
        )
    e1 = np.linalg.norm(p10 - p00, axis=-1)
    e2 = np.linalg.norm(p01 - p00, axis=-1)
    e3 = np.linalg.norm(p11 - p10, axis=-1)
    e4 = np.linalg.norm(p11 - p01, axis=-1)
    q_ok &= (e1 < edge_cap) & (e2 < edge_cap) & (e3 < edge_cap) & (e4 < edge_cap)

    interp = (
        (1.0 - fr) * (1.0 - fc) * p00
        + fr * (1.0 - fc) * p10
        + (1.0 - fr) * fc * p01
        + fr * fc * p11
    )
    in_cube = (
        (interp[..., 0] >= border) & (interp[..., 0] <= side - 1.0 - border)
        & (interp[..., 1] >= border) & (interp[..., 1] <= side - 1.0 - border)
        & (interp[..., 2] >= border) & (interp[..., 2] <= side - 1.0 - border)
    )
    v_out = q_ok & in_cube
    # Preserve true uncropped tifxyz coordinates outside [0, side-1]^3 so overhang supervision
    # teaches the decoder to march straight out past the crop edge without folding back onto walls.
    pts[q_ok] = interp[q_ok]
    return pts, v_out, p0.astype(np.float32), frame


@torch.no_grad()
def rasterize_surfaces_occupancy(
    pts_g: torch.Tensor,
    val_g: torch.Tensor,
    shape_dhw: tuple[int, int, int],
    *,
    upsample_factor: int = 4,
    dilate_radius: float = 1.5,
) -> torch.Tensor:
    """Rasterize valid decoded surface meshes into a 3D boolean occupancy grid, spherically dilated.

    Args:
        pts_g: (M, G, G, 3) surface grid coordinates in ZYX.
        val_g: (M, G, G) boolean validity mask.
        shape_dhw: (D, H, W) volume dimensions.
        upsample_factor: Bilinear densification factor (4 turns 4-vx grid into 1-vx dense surface).
        dilate_radius: Spherical dilation radius in voxels (<= 0 disables dilation).

    Returns:
        (D, H, W) bool tensor on pts_g.device.
    """
    d, h, w = (int(v) for v in shape_dhw)
    device = pts_g.device
    if pts_g.numel() == 0 or not bool(val_g.any()):
        return torch.zeros((d, h, w), dtype=torch.bool, device=device)

    pts_f = pts_g.float()
    val_b = val_g.bool()
    m, g, _, _ = pts_f.shape

    dense_list = []
    if upsample_factor > 1 and g > 1:
        g_hi = (g - 1) * upsample_factor + 1
        pts_hi = F.interpolate(
            pts_f.permute(0, 3, 1, 2), size=(g_hi, g_hi), mode="bilinear", align_corners=True
        ).permute(0, 2, 3, 1)
        val_hi = (
            F.interpolate(val_b[:, None].float(), size=(g_hi, g_hi), mode="bilinear", align_corners=True)[:, 0]
            > 0.95
        )
        for wi in range(m):
            if val_hi[wi].any():
                dense_list.append(pts_hi[wi, val_hi[wi]])
    else:
        for wi in range(m):
            if val_b[wi].any():
                dense_list.append(pts_f[wi, val_b[wi]])

    if not dense_list:
        return torch.zeros((d, h, w), dtype=torch.bool, device=device)

    all_mesh_pts = torch.cat(dense_list, dim=0)
    iz = all_mesh_pts[:, 0].round().long()
    iy = all_mesh_pts[:, 1].round().long()
    ix = all_mesh_pts[:, 2].round().long()
    in_b = (iz >= 0) & (iz < d) & (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
    if not bool(in_b.any()):
        return torch.zeros((d, h, w), dtype=torch.bool, device=device)

    occ = torch.zeros((1, 1, d, h, w), dtype=torch.float32, device=device)
    occ[0, 0, iz[in_b], iy[in_b], ix[in_b]] = 1.0
    if dilate_radius <= 0.0:
        return occ[0, 0] > 0.5

    rad_i = int(math.ceil(dilate_radius))
    g1 = torch.arange(-rad_i, rad_i + 1, device=device, dtype=torch.float32)
    gz, gy, gx = torch.meshgrid(g1, g1, g1, indexing="ij")
    ker = ((gz * gz + gy * gy + gx * gx) <= (dilate_radius * dilate_radius + 1e-6)).float()[None, None]
    return F.conv3d(occ, ker, padding=rad_i)[0, 0] > 0.5


@torch.no_grad()
def discover_windings_in_cube(
    band_p: torch.Tensor,
    normal_zyx: torch.Tensor,
    embedding: torch.Tensor,
    phase: torch.Tensor,
    *,
    band_thresh: float | None = None,
    border: int | None = None,
    phase_tol: float = 0.42,
    emb_cos_thresh: float = 0.50,
    min_vox: int | None = None,
    max_windings: int | None = None,
    max_candidates: int | None = None,
    exclude_mask: torch.Tensor | None = None,
) -> list[dict[str, torch.Tensor]]:
    """Automatically extract distinct windings in a 128^3 or 192^3 cube from AtlasWindingModel outputs.

    Defaults automatically adapt to cube size (>= 160^3 uses higher winding cap, denser candidate
    budget, and tighter border margin so corner & dense-pack wraps are preserved). Optional
    `exclude_mask` (D, H, W) bool skips already-covered voxels for residual re-seeding passes.
    """
    d, h, w = band_p.shape
    device = band_p.device
    large_cube = min(d, h, w) >= 160
    b_thr = 0.50 if band_thresh is None else float(band_thresh)
    brd = 0 if border is None else int(border)
    m_vox = (250 if large_cube else 100) if min_vox is None else int(min_vox)
    m_wind = (24 if large_cube else 16) if max_windings is None else int(max_windings)
    m_cand = (48000 if large_cube else 16000) if max_candidates is None else int(max_candidates)

    inner = torch.zeros_like(band_p, dtype=torch.bool)
    if brd > 0 and brd * 2 < min(d, h, w):
        inner[brd : d - brd, brd : h - brd, brd : w - brd] = True
    else:
        inner[:] = True
    cand_mask = inner & (band_p > b_thr)
    if exclude_mask is not None:
        cand_mask = cand_mask & (~exclude_mask.to(device=device, dtype=torch.bool))
    cand_zyx = torch.nonzero(cand_mask, as_tuple=False)
    if cand_zyx.shape[0] < m_vox:
        return []

    scale_factor = 1.0
    if cand_zyx.shape[0] > m_cand:
        stride = max(1, cand_zyx.shape[0] // m_cand)
        cand_zyx = cand_zyx[::stride]
        scale_factor = float(stride)

    cz, cy, cx = cand_zyx[:, 0], cand_zyx[:, 1], cand_zyx[:, 2]
    c_phi = phase[cz, cy, cx].float()
    c_emb = F.normalize(embedding[:, cz, cy, cx].float().t(), dim=-1, eps=1e-6)
    c_norm = F.normalize(normal_zyx[:, cz, cy, cx].float().t(), dim=-1, eps=1e-6)
    c_band = band_p[cz, cy, cx].float()
    c_pts = cand_zyx.float()

    alive = torch.ones(c_pts.shape[0], dtype=torch.bool, device=device)
    min_sub = max(6, int(round(m_vox / scale_factor)))
    windings = []

    for _ in range(m_wind):
        rem = torch.nonzero(alive, as_tuple=False)[:, 0]
        if rem.numel() < min_sub:
            break
        r_phi = c_phi[rem]
        p_min = float(r_phi.min().item())
        p_max = float(r_phi.max().item())
        n_bins = max(4, int(round((p_max - p_min) / 0.15)) + 1)
        hist = torch.histc(r_phi, bins=n_bins, min=p_min, max=p_max + 1e-4)
        best_bin = int(hist.argmax().item())
        bin_center = p_min + (best_bin + 0.5) * (p_max - p_min + 1e-4) / n_bins
        in_bin = rem[(r_phi - bin_center).abs() <= 0.25]
        if in_bin.numel() == 0:
            in_bin = rem
        seed_idx = in_bin[c_band[in_bin].argmax()]
        e0 = c_emb[seed_idx]
        p0 = c_phi[seed_idx]

        sim = c_emb[rem] @ e0
        dphi = (c_phi[rem] - p0).abs()
        members = rem[(sim > emb_cos_thresh) & (dphi < phase_tol)]
        if members.numel() < min_sub:
            alive[members] = False
            alive[seed_idx] = False
            continue

        e_mean = F.normalize(c_emb[members].mean(dim=0), dim=0, eps=1e-6)
        p_med = c_phi[members].median()
        sim2 = c_emb[rem] @ e_mean
        dphi2 = (c_phi[rem] - p_med).abs()
        members = rem[(sim2 > emb_cos_thresh) & (dphi2 < phase_tol)]
        # Absorb same-winding voxels (always bounded by dphi < 0.72 so smooth 8D embeddings
        # never delete distinct adjacent wraps at |dphi| >= 1.0).
        absorb = rem[
            ((sim2 > max(emb_cos_thresh + 0.05, 0.55)) & (dphi2 < 0.72))
            | ((sim2 > 0.35) & (dphi2 < 0.58))
        ]
        alive[absorb] = False
        alive[members] = False
        alive[seed_idx] = False
        if members.numel() < min_sub:
            continue

        pts_m = c_pts[members]
        band_m = c_band[members]
        centroid = pts_m.mean(dim=0, keepdim=True)
        dist_c = (pts_m - centroid).norm(dim=-1)
        # Pick highest-confidence band voxel within the central 25% of the sheet so the anchor
        # avoids low-confidence cracks/high-curvature creases near the centroid.
        k_cent = max(1, min(int(pts_m.shape[0]), max(8, int(round(0.25 * pts_m.shape[0])))))
        cent_idx = torch.topk(dist_c, k=k_cent, largest=False).indices
        anchor_local = int(cent_idx[band_m[cent_idx].argmax()].item())
        anchor_idx = members[anchor_local]
        anchor_zyx = c_pts[anchor_idx]

        dist_anc = (pts_m - anchor_zyx[None, :]).norm(dim=-1)
        near = dist_anc <= 14.0
        if near.any():
            n_near = c_norm[members[near]]
            b_near = band_m[near].clamp_min(1e-3)
            n_ref = n_near[b_near.argmax()]
            n_signs = torch.where((n_near @ n_ref) >= 0.0, 1.0, -1.0)[:, None]
            n_avg = F.normalize((n_near * n_signs * b_near[:, None]).sum(dim=0), dim=0, eps=1e-6)
        else:
            n_avg = c_norm[anchor_idx]
        frame_zyx = canonical_frame_torch(n_avg)

        windings.append({
            "anchor_zyx": anchor_zyx,
            "frame_zyx": frame_zyx,
            "phi_m": c_phi[members].median(),
            "emb_m": F.normalize(c_emb[members].mean(dim=0), dim=0, eps=1e-6),
            "n_vox": int(round(members.numel() * scale_factor)),
        })

    # NMS dedup by descending voxel support: drop any smaller fragment that duplicates a parent winding
    windings.sort(key=lambda w: int(w["n_vox"]), reverse=True)
    kept: list[dict[str, torch.Tensor]] = []
    for cand in windings:
        dup = False
        for prev in kept:
            ec = float((cand["emb_m"] @ prev["emb_m"]).item())
            dp = abs(float(cand["phi_m"].item()) - float(prev["phi_m"].item()))
            if (dp < 0.72 and ec > 0.55) or (dp < 0.58 and ec > 0.30):
                dup = True
                break
        if not dup:
            kept.append(cand)
    kept.sort(key=lambda w: float(w["phi_m"].item()))
    return kept


@torch.no_grad()
def discover_windings_from_integer_phase(
    band_p: torch.Tensor,
    normal_zyx: torch.Tensor,
    embedding: torch.Tensor,
    phase: torch.Tensor,
    *,
    band_thresh: float | None = None,
    border: int | None = None,
    phase_tol: float = 0.38,
    min_vox: int | None = None,
    max_windings: int | None = None,
    max_candidates: int | None = None,
    exclude_mask: torch.Tensor | None = None,
    cc_stride: int = 4,
) -> list[dict[str, torch.Tensor]]:
    """Extract distinct windings directly from integer phase level sets phi = k (k in Z).

    Each band voxel is assigned to its nearest integer phase k when |phi - k| <= phase_tol,
    split into 3D 26-connected components on a coarse (/cc_stride) grid (so rare delaminated or
    folded sheets sharing k separate cleanly while small cracks stay bridged), and given a
    band-weighted centroid anchor + local PCA surface normal frame.
    """
    from scipy import ndimage as nd

    d, h, w = band_p.shape
    device = band_p.device
    large_cube = min(d, h, w) >= 160
    b_thr = 0.50 if band_thresh is None else float(band_thresh)
    brd = 0 if border is None else int(border)
    m_vox = (250 if large_cube else 100) if min_vox is None else int(min_vox)
    m_wind = (24 if large_cube else 16) if max_windings is None else int(max_windings)
    m_cand = (48000 if large_cube else 16000) if max_candidates is None else int(max_candidates)
    cs = max(1, int(cc_stride))

    inner = torch.zeros_like(band_p, dtype=torch.bool)
    if brd > 0 and brd * 2 < min(d, h, w):
        inner[brd : d - brd, brd : h - brd, brd : w - brd] = True
    else:
        inner[:] = True
    cand_mask = inner & (band_p > b_thr)
    if exclude_mask is not None:
        cand_mask = cand_mask & (~exclude_mask.to(device=device, dtype=torch.bool))
    cand_zyx = torch.nonzero(cand_mask, as_tuple=False)
    if cand_zyx.shape[0] < m_vox:
        return []

    scale_factor = 1.0
    if cand_zyx.shape[0] > m_cand:
        stride = max(1, cand_zyx.shape[0] // m_cand)
        cand_zyx = cand_zyx[::stride]
        scale_factor = float(stride)

    cz, cy, cx = cand_zyx[:, 0], cand_zyx[:, 1], cand_zyx[:, 2]
    c_phi = phase[cz, cy, cx].float()
    c_emb = F.normalize(embedding[:, cz, cy, cx].float().t(), dim=-1, eps=1e-6)
    c_norm = F.normalize(normal_zyx[:, cz, cy, cx].float().t(), dim=-1, eps=1e-6)
    c_band = band_p[cz, cy, cx].float()
    c_pts = cand_zyx.float()

    min_sub = max(6, int(round(m_vox / scale_factor)))
    k_vox = torch.round(c_phi).long()
    in_level = (c_phi - k_vox.float()).abs() <= float(phase_tol)
    if int(in_level.sum().item()) < min_sub:
        return []

    k_valid = k_vox[in_level]
    uniq_k, counts_k = torch.unique(k_valid, return_counts=True)
    keep_k = uniq_k[counts_k >= min_sub].tolist()
    if not keep_k:
        return []
    # Defensive clamp if an unconverged phase field spans hundreds of bogus integer bins
    if len(keep_k) > max(2 * m_wind, 96):
        top_k_idx = torch.topk(counts_k, k=max(2 * m_wind, 96)).indices
        keep_k = sorted(uniq_k[top_k_idx].tolist())

    struct26 = np.ones((3, 3, 3), dtype=np.int32)
    windings: list[dict[str, torch.Tensor]] = []

    for k_int in keep_k:
        lvl_idx = torch.nonzero(in_level & (k_vox == int(k_int)), as_tuple=False)[:, 0]
        if lvl_idx.numel() < min_sub:
            continue

        # 3D 26-CC on tight bounding box at /cc_stride
        pts_int = cand_zyx[lvl_idx]
        g_zyx = (pts_int // cs).cpu().numpy()
        g_min = g_zyx.min(axis=0)
        g_rel = g_zyx - g_min
        g_shape = tuple(int(v) + 1 for v in g_rel.max(axis=0))
        occ = np.zeros(g_shape, dtype=np.uint8)
        occ[g_rel[:, 0], g_rel[:, 1], g_rel[:, 2]] = 1
        cc_vol, n_cc = nd.label(occ, structure=struct26)
        pt_cc = torch.from_numpy(cc_vol[g_rel[:, 0], g_rel[:, 1], g_rel[:, 2]]).to(device=device)

        for cc_id in range(1, int(n_cc) + 1):
            members = lvl_idx[pt_cc == cc_id]
            if members.numel() < min_sub:
                continue

            pts_m = c_pts[members]
            band_m = c_band[members].clamp_min(1e-3)
            centroid = (pts_m * band_m[:, None]).sum(dim=0, keepdim=True) / band_m.sum()
            dist_c = (pts_m - centroid).norm(dim=-1)
            k_cent = max(1, min(int(pts_m.shape[0]), max(8, int(round(0.25 * pts_m.shape[0])))))
            cent_idx = torch.topk(dist_c, k=k_cent, largest=False).indices
            anchor_local = int(cent_idx[band_m[cent_idx].argmax()].item())
            anchor_idx = members[anchor_local]
            anchor_zyx = c_pts[anchor_idx]

            # Prefer geometric band-weighted PCA normal over a 24-vx local sheet patch;
            # fall back to sign-aligned normal_zyx average if degenerate or too small.
            dist_anc = (pts_m - anchor_zyx[None, :]).norm(dim=-1)
            near = dist_anc <= 24.0
            n_avg: torch.Tensor | None = None
            if int(near.sum().item()) >= 16:
                p_near = pts_m[near]
                w_near = band_m[near]
                w_norm = w_near / w_near.sum()
                mu = (p_near * w_norm[:, None]).sum(dim=0, keepdim=True)
                diff = p_near - mu
                with torch.autocast(device_type=device.type, enabled=False):
                    cov = (diff.float() * w_norm.float()[:, None]).t() @ diff.float()
                    eigvals, eigvecs = torch.linalg.eigh(cov)
                if float(eigvals[1].item()) > 1e-3 and float(eigvals[0].item()) / float(eigvals[1].item()) <= 0.35:
                    n_avg = F.normalize(eigvecs[:, 0], dim=0, eps=1e-6)
            if n_avg is None:
                near_n = dist_anc <= 14.0
                if near_n.any():
                    n_near = c_norm[members[near_n]]
                    b_near = band_m[near_n]
                    n_ref = n_near[b_near.argmax()]
                    n_signs = torch.where((n_near @ n_ref) >= 0.0, 1.0, -1.0)[:, None]
                    n_avg = F.normalize((n_near * n_signs * b_near[:, None]).sum(dim=0), dim=0, eps=1e-6)
                else:
                    n_avg = c_norm[anchor_idx]

            frame_zyx = canonical_frame_torch(n_avg)
            windings.append({
                "anchor_zyx": anchor_zyx,
                "frame_zyx": frame_zyx,
                "phi_m": torch.tensor(float(k_int), device=device, dtype=torch.float32),
                "emb_m": F.normalize(c_emb[members].mean(dim=0), dim=0, eps=1e-6),
                "n_vox": int(round(members.numel() * scale_factor)),
            })

    windings.sort(key=lambda w: int(w["n_vox"]), reverse=True)
    windings = windings[:m_wind]
    windings.sort(key=lambda w: (float(w["phi_m"].item()), -int(w["n_vox"])))
    return windings


def certify_two_view_wrap_ids(
    phi_v1: np.ndarray,
    phi_v2: np.ndarray,
    *,
    std_v1: np.ndarray | None = None,
    std_v2: np.ndarray | None = None,
    max_sheet_std: float = 0.25,
    max_round_err: float = 0.28,
    max_view_disagree: float = 0.25,
) -> np.ndarray:
    """Certify cycle-consistent relative integer wrap IDs across M sheets from 2 independent views.

    Args:
        phi_v1: (M,) median predicted phase per sheet from View 1.
        phi_v2: (M,) median predicted phase per sheet from View 2 (arbitrary global offset & sign).
        std_v1, std_v2: optional (M,) intra-sheet phase stds for each view.
        max_sheet_std: reject sheets whose intra-sheet phase std exceeds this threshold in either view.
        max_round_err: both views' pairwise phase difference must lie within this margin of the same integer.
        max_view_disagree: max |dphi_v1 - sign * dphi_v2| to certify a pair.

    Returns:
        (M,) int16 array of 0-based relative integer wrap IDs (consistent across the largest
        cycle-consistent connected component), with -1 for uncertified/inconsistent sheets.
    """
    p1 = np.asarray(phi_v1, dtype=np.float64).reshape(-1)
    p2_raw = np.asarray(phi_v2, dtype=np.float64).reshape(-1)
    m = int(p1.shape[0])
    out = np.full((m,), -1, dtype=np.int16)
    if m < 2 or p2_raw.shape[0] != m:
        return out

    elig = np.isfinite(p1) & np.isfinite(p2_raw)
    if std_v1 is not None:
        s1 = np.asarray(std_v1, dtype=np.float64).reshape(-1)
        elig &= np.isfinite(s1) & (s1 <= float(max_sheet_std))
    if std_v2 is not None:
        s2 = np.asarray(std_v2, dtype=np.float64).reshape(-1)
        elig &= np.isfinite(s2) & (s2 <= float(max_sheet_std))
    idx_e = np.flatnonzero(elig)
    if idx_e.size < 2:
        return out

    # Align global sign of View 2 to View 1
    c1 = p1[idx_e] - p1[idx_e].mean()
    c2 = p2_raw[idx_e] - p2_raw[idx_e].mean()
    sign = 1.0 if float(np.dot(c1, c2)) >= 0.0 else -1.0
    p2 = sign * p2_raw

    # Build certified integer-difference graph
    adj: dict[int, list[tuple[int, int]]] = {int(i): [] for i in idx_e}
    for ii in range(idx_e.size):
        a = int(idx_e[ii])
        for jj in range(ii + 1, idx_e.size):
            b = int(idx_e[jj])
            d1 = float(p1[b] - p1[a])
            d2 = float(p2[b] - p2[a])
            k1 = int(round(d1))
            k2 = int(round(d2))
            if (
                k1 == k2
                and abs(k1) >= 1
                and abs(d1 - k1) <= float(max_round_err)
                and abs(d2 - k2) <= float(max_round_err)
                and abs(d1 - d2) <= float(max_view_disagree)
            ):
                adj[a].append((b, k1))
                adj[b].append((a, -k1))

    # Extract largest connected component and verify cycle consistency via BFS
    visited_global: set[int] = set()
    best_assign: dict[int, int] = {}
    for start in idx_e.tolist():
        if start in visited_global or not adj[start]:
            continue
        # Collect component nodes
        comp: list[int] = []
        q = [start]
        visited_global.add(start)
        while q:
            u = q.pop()
            comp.append(u)
            for v, _ in adj[u]:
                if v not in visited_global:
                    visited_global.add(v)
                    q.append(v)
        # Root BFS at highest-degree node in component; reject the entire component if ANY cycle conflicts
        root = max(comp, key=lambda n: (len(adj[n]), -n))
        assign: dict[int, int] = {root: 0}
        conflict = False
        bfs = [root]
        while bfs and not conflict:
            u = bfs.pop(0)
            ku = assign[u]
            for v, dk in adj[u]:
                cand_kv = ku + dk
                if v not in assign:
                    assign[v] = cand_kv
                    bfs.append(v)
                elif assign[v] != cand_kv:
                    conflict = True
                    break
        if conflict:
            continue
        clean = assign
        # Reject any duplicate wrap IDs inside the same component
        by_k: dict[int, list[int]] = {}
        for u, k in clean.items():
            by_k.setdefault(k, []).append(u)
        clean = {u: k for k, us in by_k.items() if len(us) == 1 for u in us}
        if len(clean) > len(best_assign):
            best_assign = clean

    if len(best_assign) < 2:
        return out
    min_k = min(best_assign.values())
    for u, k in best_assign.items():
        out[u] = np.int16(k - min_k)
    return out


@torch.no_grad()
def compute_cube_shared_frame(
    band_p_3d: torch.Tensor,
    normal_zyx_3d: torch.Tensor,
    phase_3d: torch.Tensor,
    *,
    band_thresh: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ONE shared cube-level orthonormal frame (3, 3) oriented along increasing phase.

    Returns (frame_cube, n_cube) where:
      - n_cube (3,) is the dominant band-weighted sheet normal across the cube, oriented so
        cov(pts @ n_cube, phase) >= 0 (increasing phase always moves along +n_cube).
      - frame_cube (3, 3) = [tu_cube, tv_cube, n_cube] from canonical_frame_torch(n_cube) with
        exact n_cube sign preserved so all wraps k = 0..S-1 share aligned (u, v) coordinates.
    """
    device = band_p_3d.device
    bp = band_p_3d.detach().float()
    nm = normal_zyx_3d.detach().float()
    ph = phase_3d.detach().float()

    b_mask = bp > float(band_thresh)
    if int(b_mask.sum().item()) < 32:
        b_mask = bp > 0.20
    if int(b_mask.sum().item()) < 8:
        n_cube = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32)
        return canonical_frame_torch(n_cube), n_cube

    coords = torch.nonzero(b_mask, as_tuple=False)
    if coords.shape[0] > 48000:
        coords = coords[:: max(1, coords.shape[0] // 48000)]
    cz, cy, cx = coords[:, 0], coords[:, 1], coords[:, 2]
    n_vox = F.normalize(nm[:, cz, cy, cx].t(), dim=-1, eps=1e-6)
    w_vox = bp[cz, cy, cx].clamp_min(1e-3)
    wn = w_vox / w_vox.sum()
    with torch.autocast(device_type=device.type, enabled=False):
        cov_n = (n_vox.float() * wn.float()[:, None]).t() @ n_vox.float()
        _, evecs = torch.linalg.eigh(cov_n)
    n_cube = F.normalize(evecs[:, 2], dim=0, eps=1e-6)

    # Orient n_cube consistently along increasing phase so (pts[k+1] - pts[k]) . n_cube > 0
    proj = coords.float() @ n_cube
    p_vals = ph[cz, cy, cx]
    cov = float(((proj - proj.mean()) * (p_vals - p_vals.mean())).sum().item())
    if cov < 0.0:
        n_cube = -n_cube

    # Preserve exact oriented n_cube sign in row 2 of the orthonormal frame
    fr = canonical_frame_torch(n_cube).clone()
    if float((fr[2] * n_cube).sum().item()) < 0.0:
        fr[2] = -fr[2]
        fr[1] = -fr[1]  # keep right-handed basis (tu x tv = n_cube)
    return fr, n_cube


def parallel_transport_frame_torch(frame_ref: torch.Tensor, n_target: torch.Tensor) -> torch.Tensor:
    """Minimally rotate right-handed orthonormal frame (3, 3) from n_ref -> n_target with zero in-plane twist.

    Closed-form exact Rodrigues transport for vectors orthogonal to n_ref:
      u_new = u - (dot(n_tgt, u) / (1 + c)) * (n_ref + n_tgt),  c = dot(n_ref, n_tgt) >= 0.
    """
    n0 = F.normalize(frame_ref[2].float(), dim=0, eps=1e-6)
    n1 = F.normalize(n_target.float(), dim=0, eps=1e-6)
    if float((n0 * n1).sum().item()) < 0.0:
        n1 = -n1
    c = float((n0 * n1).sum().clamp(0.0, 1.0).item())
    denom = 1.0 + c
    nsum = n0 + n1
    tu0 = frame_ref[0].float()
    tv0 = frame_ref[1].float()
    tu1 = F.normalize(tu0 - ((n1 * tu0).sum() / denom) * nsum, dim=0, eps=1e-6)
    tv1 = F.normalize(tv0 - ((n1 * tv0).sum() / denom) * nsum, dim=0, eps=1e-6)
    # Re-orthogonalize tv1 slightly against tu1/n1 to prevent any FP32 drift over long chains
    tv1 = F.normalize(torch.cross(n1, tu1, dim=0), dim=0, eps=1e-6)
    return torch.stack((tu1, tv1, n1), dim=0)


@torch.no_grad()
def compute_stack_transported_frames(
    frame_cube: torch.Tensor,
    n_cube: torch.Tensor,
    band_p_3d: torch.Tensor,
    normal_zyx_3d: torch.Tensor,
    phase_3d: torch.Tensor,
    phi_s: torch.Tensor,
    *,
    band_thresh: float = 0.50,
    phase_tol: float = 0.38,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute twist-free parallel-transported per-wrap frames (S, 3, 3) and normals (S, 3).

    For parallel wraps, returns frame_cube identically. For strongly curved cubes (up to 90+ deg
    bends across the cube), smoothly tilts each wrap's normal along the sorted stack k = 0..S-1
    with zero in-plane twist so every wrap stays a clean low-tilt heightfield while adjacent wraps
    (k-1, k, k+1) maintain aligned (u, v) grids.
    """
    s_tot = int(phi_s.shape[0])
    device = frame_cube.device
    if s_tot == 0:
        return frame_cube.new_zeros((0, 3, 3)), n_cube.new_zeros((0, 3))
    if s_tot == 1:
        return frame_cube[None], n_cube[None]

    bp = band_p_3d.detach().float()
    nm = normal_zyx_3d.detach().float()
    ph = phase_3d.detach().float()
    b_mask = bp > float(band_thresh)
    if int(b_mask.sum().item()) < 32:
        return frame_cube[None].expand(s_tot, -1, -1).clone(), n_cube[None].expand(s_tot, -1).clone()

    coords = torch.nonzero(b_mask, as_tuple=False)
    if coords.shape[0] > 48000:
        coords = coords[:: max(1, coords.shape[0] // 48000)]
    cz, cy, cx = coords[:, 0], coords[:, 1], coords[:, 2]
    c_phi = ph[cz, cy, cx]
    c_bp = bp[cz, cy, cx].clamp_min(1e-3)
    c_nm = F.normalize(nm[:, cz, cy, cx].t(), dim=-1, eps=1e-6)

    n_list: list[torch.Tensor] = []
    align_dots: list[float] = []
    with torch.autocast(device_type=device.type, enabled=False):
        for k in range(s_tot):
            mk = (c_phi - float(phi_s[k].item())).abs() <= float(phase_tol)
            if int(mk.sum().item()) >= 32:
                nk_vox = c_nm[mk].float()
                wk = c_bp[mk].float()
                wk = wk / wk.sum()
                cov = (nk_vox * wk[:, None]).t() @ nk_vox
                _, evecs = torch.linalg.eigh(cov)
                nk = F.normalize(evecs[:, 2], dim=0, eps=1e-6)
            else:
                nk = n_cube.float()
            n_list.append(nk)
            align_dots.append(abs(float((nk * n_cube.float()).sum().item())))

    # Anchor sign & frame at the wrap best aligned with n_cube, then sequentially transport outward
    k_ref = int(max(range(s_tot), key=lambda i: align_dots[i]))
    if float((n_list[k_ref] * n_cube.float()).sum().item()) < 0.0:
        n_list[k_ref] = -n_list[k_ref]
    for k in range(k_ref + 1, s_tot):
        if float((n_list[k] * n_list[k - 1]).sum().item()) < 0.0:
            n_list[k] = -n_list[k]
    for k in range(k_ref - 1, -1, -1):
        if float((n_list[k] * n_list[k + 1]).sum().item()) < 0.0:
            n_list[k] = -n_list[k]

    frames: list[torch.Tensor | None] = [None] * s_tot
    frames[k_ref] = parallel_transport_frame_torch(frame_cube, n_list[k_ref])
    for k in range(k_ref + 1, s_tot):
        frames[k] = parallel_transport_frame_torch(frames[k - 1], n_list[k])  # type: ignore[arg-type]
    for k in range(k_ref - 1, -1, -1):
        frames[k] = parallel_transport_frame_torch(frames[k + 1], n_list[k])  # type: ignore[arg-type]

    frame_s = torch.stack([f for f in frames if f is not None], dim=0)
    n_s = frame_s[:, 2, :]
    return frame_s, n_s


def _solve_tps_2d_batched(
    uv_c: torch.Tensor,
    h_c: torch.Tensor,
    w_c: torch.Tensor,
    uv_q: torch.Tensor,
    *,
    reg: float = 0.05,
) -> torch.Tensor:
    """Batched FP32 regularized 2D TPS solve: uv_c (B, C, 2), h_c (B, C, 1), w_c (B, C), uv_q (B, N, 2) -> (B, N)."""
    b, c, _ = uv_c.shape
    device = uv_c.device
    uv_f = uv_c.float()
    h_f = h_c.float()
    w_f = w_c.float()
    uv_qf = uv_q.float()

    with torch.autocast(device_type=device.type, enabled=False):
        r2 = torch.cdist(uv_f, uv_f).square().clamp_min(1e-8)
        k_mat = 0.5 * r2 * torch.log(r2)
        p_mat = torch.cat([torch.ones((b, c, 1), device=device, dtype=torch.float32), uv_f], dim=-1)
        a_mat = torch.zeros((b, c + 3, c + 3), device=device, dtype=torch.float32)
        a_mat[:, :c, :c] = k_mat
        diag_i = torch.arange(c, device=device)
        a_mat[:, diag_i, diag_i] += float(reg) / w_f.clamp_min(1e-6)
        a_mat[:, :c, c:] = p_mat
        a_mat[:, c:, :c] = p_mat.transpose(1, 2)
        # Tiny negative ridge on the 3x3 polynomial block keeps the Schur complement strictly negative
        # definite even for collinear/degenerate (u, v) slivers, preventing singular solves & CUDA NaNs.
        poly_i = torch.arange(c, c + 3, device=device)
        a_mat[:, poly_i, poly_i] -= 1e-6
        rhs = torch.zeros((b, c + 3, 1), device=device, dtype=torch.float32)
        rhs[:, :c] = h_f
        try:
            sol = torch.linalg.solve(a_mat, rhs)
        except RuntimeError:
            sol = torch.linalg.pinv(a_mat) @ rhs
        r2_q = torch.cdist(uv_qf, uv_f).square().clamp_min(1e-8)
        k_q = 0.5 * r2_q * torch.log(r2_q)
        p_q = torch.cat([torch.ones((b, uv_qf.shape[1], 1), device=device, dtype=torch.float32), uv_qf], dim=-1)
        out_h = (k_q @ sol[:, :c] + p_q @ sol[:, c:])[..., 0]
        return torch.nan_to_num(out_h, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def fit_tps_grid_from_level_set(
    band_p: torch.Tensor,
    phase: torch.Tensor,
    embedding: torch.Tensor | None,
    cube_idx: torch.Tensor,
    anchor_zyx: torch.Tensor,
    frame_zyx: torch.Tensor,
    phi_m: torch.Tensor,
    emb_m: torch.Tensor | None,
    *,
    grid_size: int = 49,
    spacing: float = 5.0,
    n_ctrl: int = 256,
    reg: float = 0.05,
    clip_res_vx: float = 4.0,
    phase_tol: float = 0.38,
    band_thresh: float = 0.50,
    cc_stride: int = 4,
    training_augment: bool = False,
    grid_origin_zyx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fit batched regularized 2D heightfield TPS sheets directly to phase level sets M_k -> (M, G, G, 3).

    For each target sheet m in cube b, extracts candidate voxels in M_k = (band_p > band_thresh) &
    (|phase - phi_m| <= phase_tol), isolates the 3D 26-connected component nearest to anchor_zyx,
    solves a single batched FP32 band-weighted normalized 2D TPS with 1-step outlier downweighting
    across all valid sheets, and evaluates on the (G, G) grid. Falls back cleanly to the tangent
    plane if M_k has too few points.
    """
    from scipy import ndimage as nd

    m = int(cube_idx.shape[0])
    device = anchor_zyx.device
    g = int(grid_size)
    if m == 0:
        return anchor_zyx.new_zeros((0, g, g, 3), dtype=torch.float32)

    origins = anchor_zyx.float() if grid_origin_zyx is None else grid_origin_zyx.float()
    pts_out = make_plane_grid_torch(origins, frame_zyx.float(), g, float(spacing))
    scale = 100.0
    span_half = 0.5 * (g - 1) * float(spacing)
    lin = torch.linspace(-span_half / scale, span_half / scale, g, device=device, dtype=torch.float32)
    uu, vv = torch.meshgrid(lin, lin, indexing="ij")
    uv_g = torch.stack((uu.reshape(-1), vv.reshape(-1)), dim=-1)  # (G*G, 2)
    h_clamp = 1.5 * span_half
    struct26 = np.ones((3, 3, 3), dtype=np.int32)
    cs = max(1, int(cc_stride))
    c_lim = int(n_ctrl)

    b_vol = band_p.detach().float()
    p_vol = phase.detach().float()
    e_vol = embedding.detach().float() if embedding is not None else None
    d_sz, h_sz, w_sz = b_vol.shape[2:]
    emb_half = e_vol is not None and e_vol.shape[2:] != (d_sz, h_sz, w_sz)

    valid_sids: list[int] = []
    uv_list: list[torch.Tensor] = []
    h_list: list[torch.Tensor] = []
    w_list: list[torch.Tensor] = []

    for bi in torch.unique(cube_idx).tolist():
        sel = torch.nonzero(cube_idx == bi, as_tuple=False)[:, 0]
        if sel.numel() == 0:
            continue
        bp_b = b_vol[bi, 0]
        ph_b = p_vol[bi, 0]
        cand = torch.nonzero(bp_b > float(band_thresh), as_tuple=False)
        if cand.shape[0] < 16:
            continue
        if cand.shape[0] > 48000:
            cand = cand[:: max(1, cand.shape[0] // 48000)]
        cz, cy, cx = cand[:, 0], cand[:, 1], cand[:, 2]
        c_pts = cand.float()
        c_phi = ph_b[cz, cy, cx]
        c_bp = bp_b[cz, cy, cx]
        if e_vol is not None and emb_m is not None:
            if emb_half:
                ez = (cz // 2).clamp(max=e_vol.shape[2] - 1)
                ey = (cy // 2).clamp(max=e_vol.shape[3] - 1)
                ex = (cx // 2).clamp(max=e_vol.shape[4] - 1)
                c_emb = F.normalize(e_vol[bi, :, ez, ey, ex].t(), dim=-1, eps=1e-6)
            else:
                c_emb = F.normalize(e_vol[bi, :, cz, cy, cx].t(), dim=-1, eps=1e-6)
        else:
            c_emb = None

        # Precompute coarse /cs grid coords on CPU once per cube to avoid per-sheet GPU->CPU syncs
        cand_g_np = (cand // cs).cpu().numpy()

        for si in sel.tolist():
            m_sel = (c_phi - float(phi_m[si].item())).abs() <= float(phase_tol)
            if int(m_sel.sum().item()) < 16:
                continue
            if c_emb is not None and emb_m is not None:
                cos_m = c_emb[m_sel] @ F.normalize(emb_m[si].float(), dim=0, eps=1e-6)
                m_emb = cos_m > 0.25
                if int(m_emb.sum().item()) >= 48:
                    idx_all = torch.nonzero(m_sel, as_tuple=False)[:, 0]
                    m_sel = torch.zeros_like(m_sel)
                    m_sel[idx_all[m_emb]] = True

            pts_m = c_pts[m_sel]
            w_m = c_bp[m_sel]
            anc = anchor_zyx[si].float()
            fr = frame_zyx[si].float()

            # Isolate 3D connected component closest to anchor_zyx so disconnected sheets sharing k never mix
            g_zyx = cand_g_np[m_sel.cpu().numpy()]
            g_rel = g_zyx - g_zyx.min(axis=0)
            g_shape = tuple(int(v) + 1 for v in g_rel.max(axis=0))
            occ = np.zeros(g_shape, dtype=np.uint8)
            occ[g_rel[:, 0], g_rel[:, 1], g_rel[:, 2]] = 1
            cc_vol, n_cc = nd.label(occ, structure=struct26)
            if n_cc > 1:
                pt_cc = torch.from_numpy(cc_vol[g_rel[:, 0], g_rel[:, 1], g_rel[:, 2]]).to(device=device)
                best_cc = 1
                best_d = 1e9
                for cid in range(1, int(n_cc) + 1):
                    cm = pt_cc == cid
                    if int(cm.sum().item()) < 16:
                        continue
                    dc = float((pts_m[cm] - anc[None, :]).norm(dim=-1).min().item())
                    if dc < best_d:
                        best_d = dc
                        best_cc = cid
                keep_cc = pt_cc == best_cc
                if int(keep_cc.sum().item()) >= 16:
                    pts_m = pts_m[keep_cc]
                    w_m = w_m[keep_cc]

            # Training-only hole dropout on M_k so the 2D U-Net learns to bridge cracks/missing bands
            if training_augment and pts_m.shape[0] > 96 and float(torch.rand((), device=device).item()) < 0.40:
                hole_center = pts_m[int(torch.randint(0, pts_m.shape[0], (1,), device=device).item())]
                hole_rad = 18.0 + 18.0 * float(torch.rand((), device=device).item())
                keep_h = (pts_m - hole_center[None, :]).norm(dim=-1) > hole_rad
                if int(keep_h.sum().item()) >= 48:
                    pts_m = pts_m[keep_h]
                    w_m = w_m[keep_h]

            tu, tv, nn_v = fr[0], fr[1], fr[2]
            orig = origins[si]
            rel = pts_m - orig[None, :]
            u = (rel @ tu) / scale
            v = (rel @ tv) / scale
            h = rel @ nn_v
            n_pts = pts_m.shape[0]
            if n_pts >= c_lim:
                if training_augment:
                    idx_c = torch.randperm(n_pts, device=device)[:c_lim]
                else:
                    gen = torch.Generator(device=device).manual_seed(0)
                    idx_c = torch.randperm(n_pts, generator=gen, device=device)[:c_lim]
                uv_c = torch.stack((u[idx_c], v[idx_c]), dim=-1)
                h_c = h[idx_c, None]
                w_c = w_m[idx_c].clamp_min(0.1)
            else:
                # Pad short sheets to c_lim with negligible weight so all sheets solve in one GPU batch
                pad_n = c_lim - n_pts
                uv_pad = torch.zeros((pad_n, 2), device=device, dtype=torch.float32)
                h_pad = torch.full((pad_n, 1), float(h.mean().item()), device=device, dtype=torch.float32)
                w_pad = torch.full((pad_n,), 1e-6, device=device, dtype=torch.float32)
                uv_c = torch.cat((torch.stack((u, v), dim=-1), uv_pad), dim=0)
                h_c = torch.cat((h[:, None], h_pad), dim=0)
                w_c = torch.cat((w_m.clamp_min(0.1), w_pad), dim=0)

            valid_sids.append(si)
            uv_list.append(uv_c)
            h_list.append(h_c)
            w_list.append(w_c)

    if not valid_sids:
        return pts_out

    uv_b = torch.stack(uv_list, dim=0)
    h_b = torch.stack(h_list, dim=0)
    w_b = torch.stack(w_list, dim=0)
    if float(clip_res_vx) > 0.0:
        h_fit = _solve_tps_2d_batched(uv_b, h_b, w_b, uv_b, reg=reg)
        ok = (h_fit - h_b[:, :, 0]).abs() <= float(clip_res_vx)
        # Keep original weights if too many points would be clipped; NEVER amplify padded dummy weights!
        real_pt = w_b > 1e-3
        enough = (ok & real_pt).sum(dim=1, keepdim=True) >= 12
        w_b = torch.where(enough & real_pt & (~ok), torch.full_like(w_b, 1e-4), w_b)

    uv_gb = uv_g[None].expand(len(valid_sids), -1, -1)
    h_g = _solve_tps_2d_batched(uv_b, h_b, w_b, uv_gb, reg=reg).reshape(len(valid_sids), g, g)
    h_g = h_g.clamp(-h_clamp, h_clamp)
    if training_augment:
        noise_lo = torch.randn((len(valid_sids), 1, 5, 5), device=device, dtype=torch.float32) * 1.5
        noise_hi = F.interpolate(noise_lo, size=(g, g), mode="bilinear", align_corners=True)[:, 0].clamp(-4.0, 4.0)
        h_g = h_g + noise_hi

    sid_t = torch.tensor(valid_sids, device=device, dtype=torch.long)
    orig_s = origins[sid_t]
    fr_s = frame_zyx[sid_t].float()
    pts_out[sid_t] = (
        orig_s[:, None, None, :]
        + (uu * scale)[None, :, :, None] * fr_s[:, 0, None, None, :]
        + (vv * scale)[None, :, :, None] * fr_s[:, 1, None, None, :]
        + h_g[..., None] * fr_s[:, 2, None, None, :]
    )
    return pts_out
