"""Clean 5-term scale-verified orthogonal loss and uncheatable validation metrics for AtlasV9Model.

5 Orthogonal Loss Terms (all in exact physical 192^3 voxel units, zero circularity):
  1. `l_band`     (w=1.5): Weighted BCE (`code=1: 1.0`, `code=2: 10.0`, `code=3: 0.15`, `code=0: 0.0`, `pos_weight=1.0`).
  2. `l_orient`   (w=2.0): Exact O(3)-equivariant Frobenius MSE on traceless symmetric `Q = n n^T - I/3`.
  3. `l_phase_gt` (w=2.0): Pure phase-space Huber (`beta=0.10`) on uncapped GT sheet clouds:
       - Case A (>= 2 certified sheets): sheet-balanced 3-step no_grad() IRLS `(sigma, c)` on `phi_96`
         + `0.25x` deep supervision on zero-centered `phi_24_c` (exact Envelope-Theorem zero DC grad).
       - Case B (uncertified sheets): intra-sheet isophase Huber + curvature-exact midpoint-normal A3
         physical bounds `1 <= |Delta phi| <= max(1.5, dist / 2.8)` strictly on `dist < 50 vx`.
  4. `l_geom`: Physical 192^3 voxel-unit (`h = 2.0`) regularizers:
       - `0.15 * l_d2` (`beta=0.01`, active step 0) + `0.02 * (delta_phi_48^2 + delta_phi_96^2)` (step 0)
       - Ramped `0.5 * l_tan` (`beta=0.025`, eigenvector `n_96` weighted by `lam1 - lam2`)
       - Ramped `0.3 * g_floor` (`mean(relu(1 - |grad_vx phi| / 0.035)^2)` on `band_96 > 0.45`)
  5. `l_mv`       (w=0.5, ramped): Synchronized 1-pair/batch frozen `ema_model` independent-O_h + even-shift
     consistency weighted by `interior_taper(ct_pair)` (zero weight within 16 vx of `ct_pair`'s faces).
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    align_phase_circular_3d,
    eigendecomp_Q_3x3,
    invert_oh_to_vol,
    normal_to_Q,
    sample_grouped_3d,
)
from vesuvius.neural_tracing.winding_models.triton_kernels import trilinear_upsample_3d


# ---------------------------------------------------------------------------
# 1 & 2) Band BCE + O(3)-Equivariant Orientation Tensor Q Frobenius MSE
# ---------------------------------------------------------------------------


def band_and_orient_loss(
    band_logits: torch.Tensor,
    Q_pred: torch.Tensor,
    target_band: torch.Tensor,
    code: torch.Tensor,
    target_normal_zyx: torch.Tensor,
    *,
    separation_weight: float = 10.0,
    background_weight: float = 0.15,
    band_pos_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute `(l_band, l_orient, metrics)` in 100% `(z, y, x)` channel order."""
    weights = torch.tensor(
        [0.0, 1.0, float(separation_weight), float(background_weight)],
        device=band_logits.device,
        dtype=torch.float32,
    )
    w = weights[code.to(torch.int32)]
    pw = (
        torch.tensor(float(band_pos_weight), device=band_logits.device, dtype=torch.float32)
        if float(band_pos_weight) != 1.0
        else None
    )
    bce = F.binary_cross_entropy_with_logits(
        band_logits[:, 0].float(),
        target_band.float() / 255.0,
        reduction="none",
        pos_weight=pw,
    )
    l_band = (bce * w).sum() / w.sum().clamp_min(1.0)

    # Convert CPU int8 target_normal (B, 3, Z, Y, X) -> exact rank-1 Q_gt on GPU (branchless, zero host sync!)
    tgt_n = target_normal_zyx.float() * (1.0 / 127.0)
    known_f = (tgt_n.square().sum(dim=1) > 0.25).to(torch.float32)
    Q_gt = normal_to_Q(tgt_n, channel_dim=1)
    dq = Q_pred.float() - Q_gt
    dq_zz, dq_yy, dq_zy, dq_zx, dq_yx = dq.unbind(dim=1)
    # Exact Frobenius squared norm: ||dQ||_F^2 = dzz^2 + dyy^2 + (dzz+dyy)^2 + 2*(dzy^2 + dzx^2 + dyx^2)
    frob_sq = (
        dq_zz.square()
        + dq_yy.square()
        + (dq_zz + dq_yy).square()
        + 2.0 * (dq_zy.square() + dq_zx.square() + dq_yx.square())
    )
    l_orient = (frob_sq * known_f).sum() / known_f.sum().clamp_min(1.0)

    return l_band, l_orient, {
        "band_loss": l_band.detach(),
        "orient_loss": l_orient.detach(),
    }


# ---------------------------------------------------------------------------
# 3) Pure Phase-Space (sigma, c) GT Supervision (3-step no_grad() IRLS + A3 Case B)
# ---------------------------------------------------------------------------


@torch.no_grad()
def solve_sheet_balanced_huber_offset_irls(
    sheet_phases: list[torch.Tensor],
    sheet_targets: list[float],
    sign: float,
    *,
    beta: float = 0.10,
    n_steps: int = 24,
) -> torch.Tensor:
    """Solve exact sheet-balanced Huber offset `c*(sign)` via bracketed bisection.

    Minimizes `sum_s mean_p Huber(sign * phi(p) - c - k_s, beta=beta)` by solving the strictly
    monotone stationarity equation `mean_s mean_p clip((v_sp - c) / beta, -1, 1) = 0`.
    By the Envelope Theorem, at the stationary minimizer `dL/dc = 0`, detaching `c*(sign)` yields
    exact gradients and exact zero DC gradient even with outliers or unequal sheet sizes.
    """
    vals = [sign * p.detach().float() - float(k) for p, k in zip(sheet_phases, sheet_targets)]
    lo = torch.stack([v.min() for v in vals]).min()
    hi = torch.stack([v.max() for v in vals]).max()
    inv_beta = 1.0 / max(float(beta), 1e-8)
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        g = torch.stack([((v - mid) * inv_beta).clamp(-1.0, 1.0).mean() for v in vals]).mean()
        lo = torch.where(g > 0.0, mid, lo)
        hi = torch.where(g > 0.0, hi, mid)
    return 0.5 * (lo + hi)


def _eval_case_a_loss(
    sheet_phases: list[torch.Tensor],
    sheet_targets: list[float],
    sign: float,
    *,
    beta: float = 0.10,
    irls_steps: int = 24,
) -> tuple[torch.Tensor, torch.Tensor]:
    c_star = solve_sheet_balanced_huber_offset_irls(
        sheet_phases, sheet_targets, sign, beta=beta, n_steps=irls_steps
    )
    losses = [
        F.smooth_l1_loss(sign * p - c_star - float(k), torch.zeros_like(p), beta=float(beta))
        for p, k in zip(sheet_phases, sheet_targets)
    ]
    return torch.stack(losses).mean(), c_star


@torch.no_grad()
def midpoint_normal_a3_test(
    pts_a: torch.Tensor,
    nrm_a: torch.Tensor,
    pts_b: torch.Tensor,
    nrm_b: torch.Tensor,
    *,
    max_dist_vx: float = 50.0,
    min_parallel_cos: float = 0.75,
    k_pairs: int = 8,
) -> tuple[bool, float]:
    """Curvature-exact midpoint-normal A3 tangential-fragment test over closest correspondences.

    On any circular arc with locally parallel normals, chord `p_b - p_a` is orthogonal to
    `normalize(n_a + n_b)`, giving projection `0.000`. Non-parallel or obtuse-arc pairs
    (`|n_a . n_b| < min_parallel_cos`) are treated as ambiguous and left unconstrained so a
    curved or folded single sheet is never split by a lower-bound penalty.

    Returns `(is_tangential_or_unconstrained, min_dist_vx)`:
      - `min_dist_vx >= max_dist_vx` (50 vx): returns `(True, min_dist)` (unconstrained).
      - `min_dist_vx < 2.0`: physical overlap -> returns `(True, min_dist)`.
      - `median |n_a . n_b| < min_parallel_cos`: ambiguous fold/corner -> returns `(True, min_dist)`.
      - Else sign-aligns `n_b` to `n_a`, computes `n_mid = normalize(n_a + n_b_aligned)` across
        the closest local correspondences, and classifies as tangential same-wrap fragment if
        `median |(p_b - p_a) . n_mid| < max(2.5, 0.12 * median_dist)`.
    """
    d_mat = torch.cdist(pts_a, pts_b)
    flat = d_mat.reshape(-1)
    k_eff = min(int(k_pairs), int(flat.numel()))
    top_d, top_idx = torch.topk(flat, k=k_eff, largest=False)
    min_dist = float(top_d[0].item())
    if min_dist >= float(max_dist_vx) or min_dist < 2.0:
        return True, min_dist

    # Keep local correspondences near the closest contact (within +4 vx of min_dist)
    keep = top_d <= (min_dist + 4.0)
    top_d = top_d[keep]
    top_idx = top_idx[keep]
    nb_pts = int(pts_b.shape[0])
    ia = top_idx // nb_pts
    ib = top_idx % nb_pts

    vecs = pts_b[ib] - pts_a[ia]
    na = F.normalize(nrm_a[ia].float(), dim=-1, eps=1e-6)
    nb = F.normalize(nrm_b[ib].float(), dim=-1, eps=1e-6)
    dot_ab = (na * nb).sum(dim=-1)
    if float(dot_ab.abs().median().item()) < float(min_parallel_cos):
        # Ambiguous / non-parallel fold or obtuse arc: leave lower bound unconstrained!
        return True, min_dist
    nb_al = torch.where(dot_ab[:, None] >= 0.0, nb, -nb)
    n_mid = F.normalize(na + nb_al, dim=-1, eps=1e-6)
    normal_sep = (vecs * n_mid).sum(dim=-1).abs()
    med_sep = float(normal_sep.median().item())
    med_dist = float(top_d.median().item())
    is_tan = med_sep < max(2.5, 0.12 * med_dist)
    return is_tan, min_dist


def phase_gt_loss(
    phi_96: torch.Tensor,
    phi_24_c: torch.Tensor,
    sheet_pts_zyx: torch.Tensor,
    sheet_normals: torch.Tensor,
    sheet_valid: torch.Tensor,
    sheet_cube_idx: torch.Tensor,
    sheet_wrap_id: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int] = (192, 192, 192),
    beta: float = 0.10,
    deep_sup_weight: float = 0.25,
    min_wrap_thickness_vx: float = 2.8,
    max_uncert_pair_dist_vx: float = 50.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Pure phase-space GT supervision on uncapped exact float32 sheet clouds (no 1/|grad phi|, no sin^2)."""
    zero_g = phi_96.float().sum() * 0.0 + phi_24_c.float().sum() * 0.0
    nan_t = phi_96.new_full((), float("nan"))
    if sheet_pts_zyx.shape[0] == 0:
        return zero_g, {
            "phase_gt_loss": zero_g.detach(),
            "phase_case_a_loss": nan_t,
            "phase_case_a_mae": nan_t,
            "phase_24_loss": nan_t,
            "phase_case_b_iso": nan_t,
            "phase_case_b_bounds": nan_t,
        }

    # Sparse exact sampling at 96^3 and 24^3 (align_corners=False, never materializes 192^3 phase!)
    p96_all = sample_grouped_3d(phi_96, sheet_cube_idx, sheet_pts_zyx, coord_shape=coord_shape)[..., 0]
    p24_all = sample_grouped_3d(phi_24_c, sheet_cube_idx, sheet_pts_zyx, coord_shape=coord_shape)[..., 0]

    b = int(phi_96.shape[0])
    case_a_losses, case_a_maes, p24_losses = [], [], []
    case_b_iso_losses, case_b_bound_losses = [], []

    # One bulk CPU pull of tiny (M,) sheet metadata instead of ~40 per-sheet CUDA .item() syncs
    cidx_list = sheet_cube_idx.detach().cpu().tolist()
    wid_list = sheet_wrap_id.detach().cpu().tolist()
    v_cnt_list = sheet_valid.sum(dim=1).detach().cpu().tolist()
    sheets_by_cube: list[list[int]] = [[] for _ in range(b)]
    for si, ci_val in enumerate(cidx_list):
        if 0 <= ci_val < b and v_cnt_list[si] >= 8:
            sheets_by_cube[ci_val].append(si)

    for ci in range(b):
        s_indices = sheets_by_cube[ci]
        if not s_indices:
            continue

        # Collect valid point tensors per sheet in cube ci
        cert_96: list[torch.Tensor] = []
        cert_24: list[torch.Tensor] = []
        cert_ks: list[float] = []
        cert_ids: list[int] = []
        all_sheets: list[tuple[int, bool, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for si in s_indices:
            vm = sheet_valid[si]
            p96_s = p96_all[si, vm]
            p24_s = p24_all[si, vm]
            pts_s = sheet_pts_zyx[si, vm]
            nrm_s = sheet_normals[si, vm]
            wid = int(wid_list[si])
            if wid >= 0:
                cert_96.append(p96_s)
                cert_24.append(p24_s)
                cert_ks.append(float(wid))
                cert_ids.append(si)
            all_sheets.append((si, wid >= 0, p96_s, pts_s, nrm_s))

        # Case A requires >= 2 certified sheets with >= 2 distinct wrap_ids
        has_case_a = len(set(cert_ks)) >= 2
        if has_case_a:
            l_pos, c_pos = _eval_case_a_loss(cert_96, cert_ks, +1.0, beta=beta)
            l_neg, c_neg = _eval_case_a_loss(cert_96, cert_ks, -1.0, beta=beta)
            use_pos = l_pos.detach() <= l_neg.detach()
            l_a = torch.where(use_pos, l_pos, l_neg)
            c_a = torch.where(use_pos, c_pos, c_neg)
            sigma = torch.where(use_pos, l_pos.new_tensor(1.0), l_pos.new_tensor(-1.0))
            case_a_losses.append(l_a)
            with torch.no_grad():
                mae_a = torch.stack(
                    [(sigma * p - c_a - k).abs().mean() for p, k in zip(cert_96, cert_ks)]
                ).mean()
                case_a_maes.append(mae_a)
            # Lightweight deep supervision on phi_24_c using the SAME sign sigma!
            l_24, _ = _eval_case_a_loss(cert_24, cert_ks, sigma, beta=beta)
            p24_losses.append(l_24)

        # Case B: strictly uncertified sheets (or all sheets when cube has < 2 distinct certified wraps)
        cert_set = set(cert_ids) if has_case_a else set()
        for si, _is_c, p96_s, _pts_s, _nrm_s in all_sheets:
            if si in cert_set:
                continue
            res = p96_s - p96_s.mean()
            case_b_iso_losses.append(F.smooth_l1_loss(res, torch.zeros_like(res), beta=float(beta)))

        # Uncertified pairwise physical bounds: (cert, uncert) and (uncert, uncert) pairs with dist < 50 vx
        n_sh = len(all_sheets)
        for ia in range(n_sh):
            si_a, _, p_a, pts_a, nrm_a = all_sheets[ia]
            for ib in range(ia + 1, n_sh):
                si_b, _, p_b, pts_b, nrm_b = all_sheets[ib]
                if (si_a in cert_set) and (si_b in cert_set):
                    continue  # already exactly supervised by Case A!
                is_tan_or_far, min_dist = midpoint_normal_a3_test(
                    pts_a, nrm_a, pts_b, nrm_b, max_dist_vx=max_uncert_pair_dist_vx
                )
                if min_dist >= float(max_uncert_pair_dist_vx):
                    continue
                delta = p_b.mean() - p_a.mean()
                abs_d = (delta.square() + 1e-6).sqrt()
                hinge_lo = delta.new_zeros(()) if is_tan_or_far else F.relu(1.0 - abs_d)
                max_wraps = max(1.5, min_dist / float(min_wrap_thickness_vx))
                hinge_hi = F.relu(abs_d - max_wraps)
                # C^1 collapse-proof fractional phase lock: zero for |Delta| <= 1.0 (never fights
                # hinge_lo) and max slope 0.15*pi = 0.471 < 0.50 (never traps above max_wraps),
                # driving non-tangential uncertified and cert-uncert gaps to exact integers.
                frac_pen = (
                    delta.new_zeros(())
                    if is_tan_or_far
                    else torch.where(abs_d > 1.0, torch.sin(math.pi * abs_d).square(), delta.new_zeros(()))
                )
                case_b_bound_losses.append(0.5 * hinge_lo + 0.5 * hinge_hi + 0.15 * frac_pen)

    l_case_a = torch.stack(case_a_losses).mean() if case_a_losses else zero_g
    l_p24 = torch.stack(p24_losses).mean() if p24_losses else zero_g
    l_b_iso = torch.stack(case_b_iso_losses).mean() if case_b_iso_losses else zero_g
    l_b_bnd = torch.stack(case_b_bound_losses).mean() if case_b_bound_losses else zero_g

    total = l_case_a + float(deep_sup_weight) * l_p24 + l_b_iso + l_b_bnd
    return total, {
        "phase_gt_loss": total.detach(),
        "phase_case_a_loss": l_case_a.detach() if case_a_losses else nan_t,
        "phase_case_a_mae": torch.stack(case_a_maes).mean() if case_a_maes else nan_t,
        "phase_24_loss": l_p24.detach() if p24_losses else nan_t,
        "phase_case_b_iso": l_b_iso.detach() if case_b_iso_losses else nan_t,
        "phase_case_b_bounds": l_b_bnd.detach() if case_b_bound_losses else nan_t,
    }


# ---------------------------------------------------------------------------
# 4) Geometric Phase Regularizers in Physical 192^3 Voxel Units (h = 2.0)
# ---------------------------------------------------------------------------


def phase_geom_reg_loss(
    phi_96: torch.Tensor,
    delta_phi_48: torch.Tensor,
    delta_phi_96: torch.Tensor,
    Q_pred: torch.Tensor,
    band_p: torch.Tensor,
    ct: torch.Tensor,
    *,
    d2_weight: float = 0.15,
    pyr_res_weight: float = 0.02,
    tan_weight: float = 0.50,
    gfloor_weight: float = 0.30,
    band_guided_scale: float = 1.0,
    h_vx: float = 2.0,
    gfloor_thresh_vx: float = 0.035,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Physical 192^3 voxel-unit geometric regularizers on `phi_96` (`h = 2.0 vx`).

    - `l_d2`: gentle Huber (`beta=0.01`) on `d2_vx = d2_96 / h^2` strictly inside eroded `ct > 0`
    - `l_pyr`: `delta_phi_48^2 + delta_phi_96^2` forcing global ramp + sign into `phi_24`
    - `l_tan`: sign-invariant eigenvector tangential alignment (`beta=0.025`) weighted by `lam1 - lam2`
    - `l_gfloor`: normalized anti-stall floor `mean(relu(1 - |grad_vx phi| / 0.035)^2)` on `band_96 > 0.45`
    """
    phi = phi_96[:, 0].float()  # (B, D, H, W) at 96^3
    b, d, h, w = phi.shape
    h_f = float(h_vx)
    inv_h2 = 1.0 / (h_f * h_f)
    inv_2h = 1.0 / (2.0 * h_f)

    # Pyramid residual-energy discipline (active from step 0)
    l_pyr = delta_phi_48.float().square().mean() + delta_phi_96.float().square().mean()

    if min(d, h, w) < 3:
        zero_g = phi.sum() * 0.0
        tot = float(pyr_res_weight) * l_pyr
        return tot, {
            "phase_d2_loss": zero_g.detach(),
            "phase_pyr_loss": l_pyr.detach(),
            "phase_tan_loss": zero_g.detach(),
            "phase_gfloor_loss": zero_g.detach(),
        }

    with torch.no_grad():
        ct_fg = (ct[:, 0] > 0) if ct.ndim == 5 else (ct > 0)
        if ct_fg.shape[1:] != (d, h, w):
            # Strict min-pool: a 96^3 voxel is foreground iff ALL 2x2x2 sub-voxels have ct > 0
            ct_fg = (-F.max_pool3d((-ct_fg[:, None].float()), kernel_size=2, stride=2))[:, 0] > 0.5
        fg_in = (
            ct_fg[:, 1:-1, 1:-1, 1:-1]
            & ct_fg[:, 2:, 1:-1, 1:-1] & ct_fg[:, :-2, 1:-1, 1:-1]
            & ct_fg[:, 1:-1, 2:, 1:-1] & ct_fg[:, 1:-1, :-2, 1:-1]
            & ct_fg[:, 1:-1, 1:-1, 2:] & ct_fg[:, 1:-1, 1:-1, :-2]
        )

    # 1) Voxel-unit second derivative d2_vx = d2_96 / h^2 (Huber beta = 0.01, branchless!)
    c0 = phi[:, 1:-1, 1:-1, 1:-1]
    d2z = (phi[:, 2:, 1:-1, 1:-1] - 2.0 * c0 + phi[:, :-2, 1:-1, 1:-1]) * inv_h2
    d2y = (phi[:, 1:-1, 2:, 1:-1] - 2.0 * c0 + phi[:, 1:-1, :-2, 1:-1]) * inv_h2
    d2x = (phi[:, 1:-1, 1:-1, 2:] - 2.0 * c0 + phi[:, 1:-1, 1:-1, :-2]) * inv_h2
    fg_f = fg_in.to(phi.dtype)
    fg_den = fg_f.sum().clamp_min(1.0)
    l_d2 = (
        (F.smooth_l1_loss(d2z, torch.zeros_like(d2z), beta=0.01, reduction="none") * fg_f).sum()
        + (F.smooth_l1_loss(d2y, torch.zeros_like(d2y), beta=0.01, reduction="none") * fg_f).sum()
        + (F.smooth_l1_loss(d2x, torch.zeros_like(d2x), beta=0.01, reduction="none") * fg_f).sum()
    ) / (3.0 * fg_den)

    # 2) Band-guided eigenvector tangential alignment + normalized anti-stall floor
    eff_tan_w = float(tan_weight) * float(band_guided_scale)
    eff_gf_w = float(gfloor_weight) * float(band_guided_scale)
    if eff_tan_w > 0.0 or eff_gf_w > 0.0:
        with torch.no_grad():
            bp_det = band_p.detach().float()
            Q_det = Q_pred.detach().float()
            if bp_det.shape[2:] != (d, h, w):
                band_96 = F.avg_pool3d(bp_det, kernel_size=2, stride=2)[:, 0]
                Q_96 = F.avg_pool3d(Q_det, kernel_size=2, stride=2)
            else:
                band_96 = bp_det[:, 0]
                Q_96 = Q_det
            bp_in = band_96[:, 1:-1, 1:-1, 1:-1]
            tan_mask = fg_in & (bp_in > 0.35)
            stall_mask = fg_in & (bp_in > 0.45)

        # Voxel-unit central difference gradient: grad_vx = (phi[+1] - phi[-1]) / (2 * h)
        gz = (phi[:, 2:, 1:-1, 1:-1] - phi[:, :-2, 1:-1, 1:-1]) * inv_2h
        gy = (phi[:, 1:-1, 2:, 1:-1] - phi[:, 1:-1, :-2, 1:-1]) * inv_2h
        gx = (phi[:, 1:-1, 1:-1, 2:] - phi[:, 1:-1, 1:-1, :-2]) * inv_2h

        if eff_tan_w > 0.0 and bool(tan_mask.any()):
            with torch.no_grad():
                # Extract Q_96 only on active tan_mask voxels -> fast eigendecomp!
                Q_in = Q_96[:, :, 1:-1, 1:-1, 1:-1].permute(0, 2, 3, 4, 1)[tan_mask]  # (N_act, 5)
                n_hat, c_aniso, _, _ = eigendecomp_Q_3x3(Q_in, channel_dim=-1)
            g_act = torch.stack((gz[tan_mask], gy[tan_mask], gx[tan_mask]), dim=-1)  # (N_act, 3)
            g_sq = g_act.square().sum(dim=-1)
            g_dot_n = (g_act * n_hat).sum(dim=-1)
            g_tan_mag = ((g_sq - g_dot_n.square()).clamp_min(0.0) + 1e-8).sqrt()
            l_tan = (c_aniso * F.smooth_l1_loss(g_tan_mag, torch.zeros_like(g_tan_mag), beta=0.025, reduction="none")).mean()
        else:
            l_tan = phi.sum() * 0.0

        if eff_gf_w > 0.0:
            st_f = stall_mask.to(phi.dtype)
            g_mag = (gz.square() + gy.square() + gx.square() + 1e-8).sqrt()
            l_gfloor = (F.relu(1.0 - g_mag / float(gfloor_thresh_vx)).square() * st_f).sum() / st_f.sum().clamp_min(1.0)
        else:
            l_gfloor = phi.sum() * 0.0
    else:
        l_tan = phi.sum() * 0.0
        l_gfloor = phi.sum() * 0.0

    total = (
        float(d2_weight) * l_d2
        + float(pyr_res_weight) * l_pyr
        + eff_tan_w * l_tan
        + eff_gf_w * l_gfloor
    )
    return total, {
        "phase_d2_loss": l_d2.detach(),
        "phase_pyr_loss": l_pyr.detach(),
        "phase_tan_loss": l_tan.detach(),
        "phase_gfloor_loss": l_gfloor.detach(),
    }


# ---------------------------------------------------------------------------
# 5) Synchronized 1-Pair/Batch Independent-O_h + Even-Shift Multiview Consistency
# ---------------------------------------------------------------------------


def _interior_taper_96(shape_zyx: tuple[int, int, int], device: torch.device, *, border_96: float = 8.0, ramp_96: float = 8.0) -> torch.Tensor:
    """Interior reliability taper on `ct_pair`'s 96^3 grid:
    strictly 0.0 within `16 vx` (`border_96=8`) of `ct_pair`'s 6 faces, ramping linearly to 1.0."""
    d, h, w = shape_zyx
    tz = torch.minimum(torch.arange(d, device=device, dtype=torch.float32), torch.arange(d - 1, -1, -1, device=device, dtype=torch.float32))
    ty = torch.minimum(torch.arange(h, device=device, dtype=torch.float32), torch.arange(h - 1, -1, -1, device=device, dtype=torch.float32))
    tx = torch.minimum(torch.arange(w, device=device, dtype=torch.float32), torch.arange(w - 1, -1, -1, device=device, dtype=torch.float32))
    wz = ((tz - float(border_96)) / max(float(ramp_96), 1.0)).clamp(0.0, 1.0)
    wy = ((ty - float(border_96)) / max(float(ramp_96), 1.0)).clamp(0.0, 1.0)
    wx = ((tx - float(border_96)) / max(float(ramp_96), 1.0)).clamp(0.0, 1.0)
    return wz[:, None, None] * wy[None, :, None] * wx[None, None, :]


def multiview_consistency_loss(
    phi1_96: torch.Tensor,
    phi2_96_det: torch.Tensor,
    ct1: torch.Tensor,
    ct2_pair: torch.Tensor,
    shift_zyx: tuple[int, int, int] | torch.Tensor,
    flips2: tuple[bool, bool, bool] | torch.Tensor,
    perm2: tuple[int, int, int] | torch.Tensor,
    *,
    beta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Independent-O_h + even-shift consistency at 96^3 weighted by `interior_taper(ct_pair)`.

    `phi1_96`: `(1, 1, 96, 96, 96)` student phase (with grad)
    `phi2_96_det`: `(1, 1, 96, 96, 96)` frozen EMA teacher phase on `ct_pair` (detached)
    `shift_zyx`: even-integer shift of `ct_pair` relative to `ct1` in view-1 full-res coords.
    """
    zero_g = phi1_96.float().sum() * 0.0
    if isinstance(shift_zyx, torch.Tensor):
        sh = [int(v) for v in shift_zyx.tolist()]
    else:
        sh = [int(v) for v in shift_zyx]
    if isinstance(flips2, torch.Tensor):
        fl2 = tuple(bool(v) for v in flips2.tolist())
    else:
        fl2 = tuple(bool(v) for v in flips2)
    if isinstance(perm2, torch.Tensor):
        pm2 = tuple(int(v) for v in perm2.tolist())
    else:
        pm2 = tuple(int(v) for v in perm2)

    assert sh[0] % 2 == 0 and sh[1] % 2 == 0 and sh[2] % 2 == 0, f"Expected even shift_zyx, got {sh}"
    sz, sy, sx = sh[0] // 2, sh[1] // 2, sh[2] // 2
    d, h, w = (int(v) for v in phi1_96.shape[2:])

    with torch.no_grad():
        # Exact zero-interpolation inverse O_h on teacher phase & ct_pair
        phi2_inv = invert_oh_to_vol(phi2_96_det.detach().float(), fl2, pm2)[0, 0]  # (96, 96, 96)
        ct1_3d = ct1[0] if ct1.ndim == 4 else ct1
        ct2_3d = ct2_pair[0] if ct2_pair.ndim == 4 else ct2_pair
        ct2_inv = invert_oh_to_vol(ct2_3d, fl2, pm2)

        # Downsample foreground masks strictly (min-pool 2x2x2) to 96^3
        fg1 = (-F.max_pool3d((-(ct1_3d > 0).float())[None, None], 2, 2))[0, 0] > 0.5
        fg2 = (-F.max_pool3d((-(ct2_inv > 0).float())[None, None], 2, 2))[0, 0] > 0.5

        # Interior taper strictly in ct_pair's frame (symmetric under O_h, zero within 16 vx of ct_pair faces)
        taper2 = _interior_taper_96((d, h, w), phi1_96.device, border_96=8.0, ramp_96=8.0)

        s1 = (
            slice(max(0, sz), min(d, d + sz)),
            slice(max(0, sy), min(h, h + sy)),
            slice(max(0, sx), min(w, w + sx)),
        )
        s2 = (
            slice(max(0, -sz), min(d, d - sz)),
            slice(max(0, -sy), min(h, h - sy)),
            slice(max(0, -sx), min(w, w - sx)),
        )
        w_ov = taper2[s2] * (fg1[s1] & fg2[s2]).float()
        w_sum = w_ov.sum()

    w_valid = w_sum >= 16.0
    w_den = w_sum.clamp_min(1.0)
    p1_ov = phi1_96[0, 0][s1].float()
    p2_ov = phi2_inv[s2]

    def _mv_eval(sign: float) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            diff_d = sign * p1_ov.detach() - p2_ov
            # Exact zero-sync weighted bracketed bisection on monotone Huber stationarity
            lo = diff_d.min()
            hi = diff_d.max()
            inv_beta = 1.0 / max(float(beta), 1e-8)
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                g = (w_ov * ((diff_d - mid) * inv_beta).clamp(-1.0, 1.0)).sum()
                lo = torch.where(g > 0.0, mid, lo)
                hi = torch.where(g > 0.0, hi, mid)
            c = 0.5 * (lo + hi)
        res = sign * p1_ov - p2_ov - c
        loss_s = (w_ov * F.smooth_l1_loss(res, torch.zeros_like(res), beta=float(beta), reduction="none")).sum() / w_den
        mae_s = (w_ov * res.detach().abs()).sum() / w_den
        return loss_s, mae_s

    l_pos, m_pos = _mv_eval(+1.0)
    l_neg, m_neg = _mv_eval(-1.0)
    use_pos = l_pos.detach() <= l_neg.detach()
    l_best = torch.where(w_valid, torch.where(use_pos, l_pos, l_neg), zero_g)
    m_best = torch.where(w_valid, torch.where(use_pos, m_pos, m_neg), phi1_96.new_full((), float("nan")))
    return l_best, {"mv_loss": l_best.detach(), "mv_mae": m_best}


# ---------------------------------------------------------------------------
# Step 3.1: Uncheatable Full-Cube Validation Metrics (B6 + C4)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _edge_crossing_mask_3d(phi_3d: torch.Tensor) -> torch.Tensor:
    """Exact 1-voxel-thin topological integer edge-crossing detector (`floor(p) != floor(q)`).

    Uncheatable even if `|grad phi|` stalls: marks the closer voxel of every grid edge crossing
    an integer level `phi = k` along Z, Y, or X.
    """
    fl = torch.floor(phi_3d)
    mask = torch.zeros_like(phi_3d, dtype=torch.bool)

    for axis in (0, 1, 2):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        f0 = fl[tuple(sl0)]
        f1 = fl[tuple(sl1)]
        cross = f0 != f1
        if not bool(cross.any()):
            continue
        # Integer crossing level k = max(f0, f1)
        k_int = torch.maximum(f0, f1)
        d0 = (phi_3d[tuple(sl0)] - k_int).abs()
        d1 = (phi_3d[tuple(sl1)] - k_int).abs()
        pick0 = cross & (d0 <= d1)
        pick1 = cross & (d1 < d0)
        mask[tuple(sl0)] |= pick0
        mask[tuple(sl1)] |= pick1
    return mask


@torch.no_grad()
def _trace_gt_normal_ray_dists(
    phi_192: torch.Tensor,
    pts_zyx: torch.Tensor,
    nrm_zyx: torch.Tensor,
    target_k: float,
    *,
    max_ray_vx: float = 12.0,
    ray_step_vx: float = 0.5,
    band_p_192: torch.Tensor | None = None,
    band_mask_thresh: float = 0.45,
) -> torch.Tensor:
    """Exact 1D normal-ray zero-crossing distance from `pts_zyx` along GT normals `nrm_zyx` to `phi_192 == target_k`.

    When `band_p_192` is provided, only crossings where the interpolated `band_p` exceeds
    `band_mask_thresh` (matching `infer_cube_all_windings` extraction masking) are counted.
    """
    d, h, w = (int(v) for v in phi_192.shape)
    device = phi_192.device
    n_steps = int(round(2.0 * float(max_ray_vx) / float(ray_step_vx))) + 1
    t_grid = torch.linspace(-float(max_ray_vx), float(max_ray_vx), n_steps, device=device, dtype=torch.float32)
    u = F.normalize(nrm_zyx.float(), dim=-1, eps=1e-6)
    ray_pts = pts_zyx[:, None, :] + t_grid[None, :, None] * u[:, None, :]  # (N, S, 3)

    c0 = torch.zeros(1, dtype=torch.long, device=device)
    flat_rays = ray_pts.reshape(1, -1, 3)
    vals = sample_grouped_3d(
        phi_192[None, None], c0, flat_rays, coord_shape=(d, h, w), padding_mode="border"
    )[0, :, 0]
    vals = vals.reshape(pts_zyx.shape[0], n_steps) - float(target_k)
    r0 = vals[:, :-1]
    r1 = vals[:, 1:]
    cross = (r0 * r1) <= 0.0
    frac = r0.abs() / (r0.abs() + r1.abs()).clamp_min(1e-6)
    if band_p_192 is not None:
        bp_vals = sample_grouped_3d(
            band_p_192[None, None], c0, flat_rays, coord_shape=(d, h, w), padding_mode="border"
        )[0, :, 0].reshape(pts_zyx.shape[0], n_steps)
        bp_cross = (1.0 - frac) * bp_vals[:, :-1] + frac * bp_vals[:, 1:]
        cross = cross & (bp_cross > float(band_mask_thresh))
    t_root = (t_grid[:-1][None, :] + float(ray_step_vx) * frac).abs()
    t_cand = torch.where(cross, t_root, torch.full_like(t_root, float(max_ray_vx)))
    return t_cand.min(dim=1).values


@torch.no_grad()
def evaluate_implicit_cube(
    band_p_single: torch.Tensor,
    Q_single: torch.Tensor,
    phi_96_single: torch.Tensor,
    delta_phi_48_single: torch.Tensor,
    delta_phi_96_single: torch.Tensor,
    ct_single: torch.Tensor,
    code_single: torch.Tensor,
    target_band_single: torch.Tensor,
    target_normal_single: torch.Tensor,
    sheet_pts_zyx: torch.Tensor,
    sheet_normals: torch.Tensor,
    sheet_valid: torch.Tensor,
    sheet_wrap_id: torch.Tensor,
    *,
    band_thresh: float = 0.50,
    extract_band_thresh: float = 0.45,
    hit_thresh_vx: float = 1.5,
    max_ray_vx: float = 12.0,
    ray_step_vx: float = 0.5,
) -> dict[str, float]:
    """Uncheatable Step 3.1 full-cube validation audit (zero placeholder metrics).

    All inputs are single-cube tensors (`band_p_single: (1, 192, 192, 192)`, `Q_single: (5, 192, 192, 192)`,
    `phi_96_single: (1, 96, 96, 96)`, `sheet_*: (M, N_pts, ...)`).
    """
    device = phi_96_single.device
    bp = band_p_single[0].float() if band_p_single.ndim == 4 else band_p_single.float()
    d, h, w = (int(v) for v in bp.shape)
    ct_fg = ct_single > 0

    # Upsample phi_96 -> 192^3 in FP32 and run ridge-weighted align_phase_circular_3d ONCE
    phi_192_raw = trilinear_upsample_3d(phi_96_single[None].float(), (d, h, w))
    phi_al_b, _c_cube, circ_r = align_phase_circular_3d(phi_192_raw, bp[None, None], band_thresh=band_thresh)
    phi_al = phi_al_b[0, 0]  # (D, H, W)

    # 1) Pyramid residual RMS diagnostics
    dp48_rms = float(delta_phi_48_single.float().square().mean().sqrt().item())
    dp96_rms = float(delta_phi_96_single.float().square().mean().sqrt().item())

    # 2) Orientation angular error (degrees) via principal eigenvector of Q + I/3
    tgt_n = target_normal_single.float() / 127.0  # (3, D, H, W)
    known_n = tgt_n.square().sum(dim=0) > 0.25
    if bool(known_n.any()):
        Q_k = Q_single.float().permute(1, 2, 3, 0)[known_n]
        n_gt_k = F.normalize(tgt_n.permute(1, 2, 3, 0)[known_n], dim=-1, eps=1e-6)
        n_pred_k, _, _, _ = eigendecomp_Q_3x3(Q_k, channel_dim=-1)
        cos_k = (n_pred_k * n_gt_k).sum(dim=-1).abs().clamp(0.0, 1.0)
        orient_deg_err = float((torch.acos(cos_k) * (180.0 / math.pi)).mean().item())
    else:
        orient_deg_err = float("nan")

    # 3) Band stall fraction: |grad_vx phi_96| < 0.025 wraps/vx on band_96 > 0.5
    p96 = phi_96_single[0].float()
    bp96 = F.avg_pool3d(bp[None, None], 2, 2)[0, 0]
    fg96 = (-F.max_pool3d((-ct_fg.float())[None, None], 2, 2))[0, 0] > 0.5
    if min(p96.shape) >= 3:
        gz = (p96[2:, 1:-1, 1:-1] - p96[:-2, 1:-1, 1:-1]) * 0.25
        gy = (p96[1:-1, 2:, 1:-1] - p96[1:-1, :-2, 1:-1]) * 0.25
        gx = (p96[1:-1, 1:-1, 2:] - p96[1:-1, 1:-1, :-2]) * 0.25
        gmag96 = (gz.square() + gy.square() + gx.square()).sqrt()
        bm96 = fg96[1:-1, 1:-1, 1:-1] & (bp96[1:-1, 1:-1, 1:-1] > float(band_thresh))
        band_stall_frac = float((gmag96[bm96] < 0.025).float().mean().item()) if bool(bm96.any()) else 0.0
    else:
        band_stall_frac = 0.0

    # 4) Exact 1-voxel-thin topological edge-crossing precision (iso_precision_sup & iso_precision_near)
    iso_mask = _edge_crossing_mask_3d(phi_al)
    sup_region = (code_single == 1) | (code_single == 2) | ((code_single == 3) & ct_fg)
    iso_in_sup = iso_mask & sup_region
    if bool(iso_in_sup.any()):
        true_gt_band = (code_single == 1) & (target_band_single >= 128)
        iso_precision_sup = float(true_gt_band[iso_in_sup].float().mean().item())
    else:
        iso_precision_sup = float("nan")

    b_pos = (bp > float(band_thresh)).float()[None, None]
    near_1vx = F.max_pool3d(b_pos, kernel_size=3, stride=1, padding=1)[0, 0] > 0.5
    near_8vx = F.max_pool3d(b_pos, kernel_size=17, stride=1, padding=8)[0, 0] > 0.5
    iso_in_near = iso_mask & ct_fg & near_8vx
    if bool(iso_in_near.any()):
        iso_precision_near = float(near_1vx[iso_in_near].float().mean().item())
    else:
        iso_precision_near = float("nan")

    # Band coverage: fraction of band_p > 0.5 voxels within 1.5 vx of an integer crossing
    iso_near_15 = F.max_pool3d(iso_mask.float()[None, None], kernel_size=3, stride=1, padding=1)[0, 0] > 0.5
    b_fg = (bp > float(band_thresh)) & ct_fg
    band_coverage = float(iso_near_15[b_fg].float().mean().item()) if bool(b_fg.any()) else 0.0

    # 5) Sheet-level metrics along exact GT normals: err_true, extract_err/recall (band-masked),
    #    err_true_cert, wrap_count_exact_acc/mae, crack-safe gt_k_coll_rate, gt_order_viol
    m = int(sheet_pts_zyx.shape[0])
    c0 = torch.zeros(1, dtype=torch.long, device=device)
    sheet_info = []
    true_dists = []
    extract_dists = []

    for si in range(m):
        vm = sheet_valid[si]
        if int(vm.sum().item()) < 8:
            continue
        pts = sheet_pts_zyx[si, vm].float()
        nrm = sheet_normals[si, vm].float()
        in_b = (
            (pts[:, 0] >= 1.0) & (pts[:, 0] <= float(d - 2))
            & (pts[:, 1] >= 1.0) & (pts[:, 1] <= float(h - 2))
            & (pts[:, 2] >= 1.0) & (pts[:, 2] <= float(w - 2))
        )
        pts, nrm = pts[in_b], nrm[in_b]
        if pts.shape[0] < 8:
            continue
        pa_s = sample_grouped_3d(phi_al[None, None], c0, pts[None], coord_shape=(d, h, w))[0, :, 0]
        med_phi = float(pa_s.median().item())
        k_round = int(round(med_phi))
        wid = int(sheet_wrap_id[si].item())
        sheet_info.append((pts, nrm, pa_s, med_phi, k_round, wid))
        td = _trace_gt_normal_ray_dists(
            phi_al, pts, nrm, float(k_round), max_ray_vx=max_ray_vx, ray_step_vx=ray_step_vx
        )
        ed = _trace_gt_normal_ray_dists(
            phi_al,
            pts,
            nrm,
            float(k_round),
            max_ray_vx=max_ray_vx,
            ray_step_vx=ray_step_vx,
            band_p_192=bp,
            band_mask_thresh=extract_band_thresh,
        )
        true_dists.append(td)
        extract_dists.append(ed)

    if true_dists:
        td_all = torch.cat(true_dists, dim=0)
        ed_all = torch.cat(extract_dists, dim=0)
        err_true = float(td_all.mean().item())
        err_true_p50 = float(td_all.median().item())
        err_true_p90 = float(torch.quantile(td_all, 0.90).item())
        gt_recall = float((td_all <= float(hit_thresh_vx)).float().mean().item())
        extract_err = float(ed_all.mean().item())
        extract_recall = float((ed_all <= float(hit_thresh_vx)).float().mean().item())
    else:
        err_true = err_true_p50 = err_true_p90 = gt_recall = float("nan")
        extract_err = extract_recall = float("nan")

    # Crack-safe gt_k_coll_rate using certified IDs when available, else midpoint-normal A3 test
    n_dist_pairs = 0
    n_coll_pairs = 0
    for ia in range(len(sheet_info)):
        pts_a, nrm_a, _, _, ka, wa = sheet_info[ia]
        for ib in range(ia + 1, len(sheet_info)):
            pts_b, nrm_b, _, _, kb, wb = sheet_info[ib]
            if wa >= 0 and wb >= 0:
                if wa == wb:
                    continue
            else:
                is_tan_or_far, _ = midpoint_normal_a3_test(pts_a, nrm_a, pts_b, nrm_b, max_dist_vx=50.0)
                if is_tan_or_far:
                    continue
            n_dist_pairs += 1
            if ka == kb:
                n_coll_pairs += 1
    gt_k_coll_rate = float(n_coll_pairs) / float(n_dist_pairs) if n_dist_pairs > 0 else float("nan")

    # Certified non-circular metrics: err_true_cert, wrap_count_exact_acc, wrap_count_mae, gt_order_viol
    cert_items = [it for it in sheet_info if it[5] >= 0]
    distinct_cert_ks = {it[5] for it in cert_items}
    if len(distinct_cert_ks) >= 2:
        cert_phases = [it[2] for it in cert_items]
        cert_ks = [float(it[5]) for it in cert_items]
        l_p, c_p = _eval_case_a_loss(cert_phases, cert_ks, +1.0, beta=0.10)
        l_n, c_n = _eval_case_a_loss(cert_phases, cert_ks, -1.0, beta=0.10)
        sigma, c_star = (+1.0, c_p) if float(l_p.item()) <= float(l_n.item()) else (-1.0, c_n)
        phi_cert_solved = sigma * phi_al - c_star

        cert_dists = []
        for pts, nrm, _, _, _, wid in cert_items:
            cert_dists.append(
                _trace_gt_normal_ray_dists(
                    phi_cert_solved, pts, nrm, float(wid), max_ray_vx=max_ray_vx, ray_step_vx=ray_step_vx
                )
            )
        err_true_cert = float(torch.cat(cert_dists, dim=0).mean().item())

        exact_hits, wc_errs = [], []
        n_ord_pairs, n_ord_viol = 0, 0
        for ia in range(len(cert_items)):
            pts_a, nrm_a, _, med_a, _, wa = cert_items[ia]
            for ib in range(ia + 1, len(cert_items)):
                pts_b, nrm_b, _, med_b, _, wb = cert_items[ib]
                if wa == wb:
                    continue
                true_dk = abs(wb - wa)
                pred_dk = abs(sigma * (med_b - med_a))
                exact_hits.append(1.0 if int(round(pred_dk)) == true_dk else 0.0)
                wc_errs.append(abs(pred_dk - float(true_dk)))

                # Local-normal-cylinder ordering check (lateral dist <= 3.0 vx from normal ray of a to b)
                diff_ab = pts_b[None, :, :] - pts_a[:, None, :]  # (Na, Nb, 3)
                na_u = F.normalize(nrm_a, dim=-1, eps=1e-6)
                proj = (diff_ab * na_u[:, None, :]).sum(dim=-1)  # (Na, Nb)
                lat_sq = (diff_ab.square().sum(dim=-1) - proj.square()).clamp_min(0.0)
                if bool((lat_sq <= 9.0).any()):
                    n_ord_pairs += 1
                    signed_pred = sigma * (med_b - med_a)
                    if signed_pred * float(wb - wa) <= 0.0:
                        n_ord_viol += 1

        wrap_count_exact_acc = float(sum(exact_hits) / len(exact_hits)) if exact_hits else float("nan")
        wrap_count_mae = float(sum(wc_errs) / len(wc_errs)) if wc_errs else float("nan")
        gt_order_viol = float(n_ord_viol) / float(n_ord_pairs) if n_ord_pairs > 0 else float("nan")
    else:
        err_true_cert = float("nan")
        wrap_count_exact_acc = float("nan")
        wrap_count_mae = float("nan")
        gt_order_viol = float("nan")

    return {
        "band_coverage": band_coverage,
        "gt_recall": gt_recall,
        "extract_recall": extract_recall,
        "extract_err": extract_err,
        "err_true": err_true,
        "err_true_p50": err_true_p50,
        "err_true_p90": err_true_p90,
        "err_true_cert": err_true_cert,
        "wrap_count_exact_acc": wrap_count_exact_acc,
        "wrap_count_mae": wrap_count_mae,
        "iso_precision_sup": iso_precision_sup,
        "iso_precision_near": iso_precision_near,
        "gt_k_coll_rate": gt_k_coll_rate,
        "gt_order_viol": gt_order_viol,
        "band_stall_frac": band_stall_frac,
        "orient_deg_err": orient_deg_err,
        "circ_R": float(circ_r[0].item()),
        "delta_phi_48_rms": dp48_rms,
        "delta_phi_96_rms": dp96_rms,
    }
