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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Resample a GT tifxyz surface (R, C, 3) in cube-local ZYX onto a canonical (G, G, 3) arc-length grid."""
    r_tot, c_tot, _ = xyz_zyx.shape
    r0, c0 = int(anchor_rc[0]), int(anchor_rc[1])
    if not (0 <= r0 < r_tot and 0 <= c0 < c_tot and valid[r0, c0]):
        return None
    p0 = xyz_zyx[r0, c0].astype(np.float64)

    # Estimate local tangent basis (dr_vec, dc_vec) robustly over a 3x3 neighborhood around (r0, c0)
    # so a single pinched or stretched tifxyz quad never rescales the entire canonical grid.
    dr_samples: list[np.ndarray] = []
    dc_samples: list[np.ndarray] = []
    for rr_i in range(max(0, r0 - 1), min(r_tot, r0 + 2)):
        for cc_i in range(max(0, c0 - 1), min(c_tot, c0 + 2)):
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
                if 0.25 <= n_vr <= max_quad_edge:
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
                if 0.25 <= n_vc <= max_quad_edge:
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
    q_ok &= (e1 < max_quad_edge) & (e2 < max_quad_edge) & (e3 < max_quad_edge) & (e4 < max_quad_edge)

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
    m_vox = (80 if large_cube else 100) if min_vox is None else int(min_vox)
    m_wind = (40 if large_cube else 24) if max_windings is None else int(max_windings)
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
        centroid = pts_m.mean(dim=0, keepdim=True)
        dist_c = (pts_m - centroid).norm(dim=-1)
        anchor_local = int(dist_c.argmin().item())
        anchor_idx = members[anchor_local]
        anchor_zyx = c_pts[anchor_idx]

        near = dist_c <= 14.0
        n_near = c_norm[members[near]] if near.any() else c_norm[anchor_idx : anchor_idx + 1]
        n0 = c_norm[anchor_idx]
        n_signs = torch.where((n_near @ n0) >= 0.0, 1.0, -1.0)[:, None]
        n_avg = F.normalize((n_near * n_signs).mean(dim=0), dim=0, eps=1e-6)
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
