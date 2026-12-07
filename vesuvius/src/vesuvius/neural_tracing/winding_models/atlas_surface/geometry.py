"""Canonical surface frames, tifxyz grid resampling, and automatic all-winding discovery."""
from __future__ import annotations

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


def grid_normals_torch(pts_zyx: torch.Tensor, fallback_n: torch.Tensor) -> torch.Tensor:
    """Estimate unit surface normals (M, G, G, 3) from a parametric surface grid via central diffs."""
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
    n_unit = torch.where(n_len > 1e-4, n / n_len.clamp_min(1e-6), fb)
    sign = torch.where((n_unit * fb).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
    return n_unit * sign


def resample_tifxyz_to_canonical_grid(
    xyz_zyx: np.ndarray,
    valid: np.ndarray,
    anchor_rc: tuple[int, int],
    *,
    grid_size: int = 33,
    spacing: float = 4.0,
    side: int = 128,
    border: float = 2.0,
    max_quad_edge: float = 35.0,
    normal_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Resample a GT tifxyz surface (R, C, 3) in cube-local ZYX onto a canonical (G, G, 3) arc-length grid."""
    r_tot, c_tot, _ = xyz_zyx.shape
    r0, c0 = int(anchor_rc[0]), int(anchor_rc[1])
    if not (0 <= r0 < r_tot and 0 <= c0 < c_tot and valid[r0, c0]):
        return None
    p0 = xyz_zyx[r0, c0].astype(np.float64)

    dr_vec = None
    if r0 > 0 and r0 + 1 < r_tot and valid[r0 - 1, c0] and valid[r0 + 1, c0]:
        dr_vec = 0.5 * (xyz_zyx[r0 + 1, c0] - xyz_zyx[r0 - 1, c0])
    elif r0 + 1 < r_tot and valid[r0 + 1, c0]:
        dr_vec = xyz_zyx[r0 + 1, c0] - xyz_zyx[r0, c0]
    elif r0 > 0 and valid[r0 - 1, c0]:
        dr_vec = xyz_zyx[r0, c0] - xyz_zyx[r0 - 1, c0]

    dc_vec = None
    if c0 > 0 and c0 + 1 < c_tot and valid[r0, c0 - 1] and valid[r0, c0 + 1]:
        dc_vec = 0.5 * (xyz_zyx[r0, c0 + 1] - xyz_zyx[r0, c0 - 1])
    elif c0 + 1 < c_tot and valid[r0, c0 + 1]:
        dc_vec = xyz_zyx[r0, c0 + 1] - xyz_zyx[r0, c0]
    elif c0 > 0 and valid[r0, c0 - 1]:
        dc_vec = xyz_zyx[r0, c0] - xyz_zyx[r0, c0 - 1]

    if dr_vec is None or dc_vec is None:
        return None
    dr_vec = dr_vec.astype(np.float64)
    dc_vec = dc_vec.astype(np.float64)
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
    pts[v_out] = interp[v_out]
    return pts, v_out, p0.astype(np.float32), frame


@torch.no_grad()
def discover_windings_in_cube(
    band_p: torch.Tensor,
    normal_zyx: torch.Tensor,
    embedding: torch.Tensor,
    phase: torch.Tensor,
    *,
    band_thresh: float = 0.55,
    border: int = 8,
    phase_tol: float = 0.42,
    emb_cos_thresh: float = 0.50,
    min_vox: int = 120,
    max_windings: int = 24,
    max_candidates: int = 12000,
) -> list[dict[str, torch.Tensor]]:
    """Automatically extract all distinct windings in a single 128^3 cube from AtlasWindingModel outputs."""
    d, h, w = band_p.shape
    device = band_p.device
    inner = torch.zeros_like(band_p, dtype=torch.bool)
    inner[border : d - border, border : h - border, border : w - border] = True
    cand_zyx = torch.nonzero(inner & (band_p > band_thresh), as_tuple=False)
    if cand_zyx.shape[0] < min_vox:
        return []

    scale_factor = 1.0
    if cand_zyx.shape[0] > max_candidates:
        stride = max(1, cand_zyx.shape[0] // max_candidates)
        cand_zyx = cand_zyx[::stride]
        scale_factor = float(stride)

    cz, cy, cx = cand_zyx[:, 0], cand_zyx[:, 1], cand_zyx[:, 2]
    c_phi = phase[cz, cy, cx].float()
    c_emb = F.normalize(embedding[:, cz, cy, cx].float().t(), dim=-1, eps=1e-6)
    c_norm = F.normalize(normal_zyx[:, cz, cy, cx].float().t(), dim=-1, eps=1e-6)
    c_band = band_p[cz, cy, cx].float()
    c_pts = cand_zyx.float()

    alive = torch.ones(c_pts.shape[0], dtype=torch.bool, device=device)
    min_sub = max(16, int(round(min_vox / scale_factor)))
    windings = []

    for _ in range(max_windings):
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
        # Absorb all voxels that belong to this winding by strong embedding match OR relaxed phase+emb
        # so edge phase drift never leaves fragments behind to spawn duplicate surfaces on the same winding.
        absorb = rem[(sim2 > max(emb_cos_thresh + 0.05, 0.55)) | ((sim2 > 0.35) & (dphi2 < 0.58))]
        alive[absorb] = False
        alive[members] = False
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
            if ec > 0.55 or (dp < 0.58 and ec > 0.30):
                dup = True
                break
        if not dup:
            kept.append(cand)
    kept.sort(key=lambda w: float(w["phi_m"].item()))
    return kept
