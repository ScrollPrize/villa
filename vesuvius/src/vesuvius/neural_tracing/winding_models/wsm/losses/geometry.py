"""Surface localization (placement + crossing margin), combined geometry loss, and loss config defaults."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d
from .band_orient import ddp_weighted_means
from .phase import (
    _crossing_hinge,
    _integer_targets,
    _normal_probes,
    _placement_huber,
    _sheet_balanced_sums,
    integer_crossing_slope_loss,
    phase_gt_loss,
    snap_slope_loss,
)

DEFAULTS = {
    "geometry_scale": 1.0,
    "overlap_weight": 0.025,
    "face_consistency_weight": 0.0,
    "face_count_weight": 0.0,
    "face_signed_weight": 0.0,
    "context_winding_weight": 0.0,
    "context_label_weight": 0.0,
    "context_direction_weight": 0.0,
    "context_signed_loss": False,
    "coarse_deep_sup_weight": 0.0,
    "coarse_q_weight": 0.0,
    "coarse_context_q_weight": 0.0,
    "coarse_int_lock_weight": 0.0,
    "coarse_context_int_lock_weight": 0.0,
    "coarse_siamese_weight": 0.0,
    "siamese_overlap_weight": 0.0,
    "siamese_band_weight": 0.25,
    "band_weight": 1.5,
    "orientation_weight": 2.0,
    "winding_weight": 2.0,
    "winding_beta": 0.1,
    "placement_weight": 0.06,
    "placement_beta_vx": 1.0,
    "placement_slope_min": 0.03,
    "placement_slope_max": 0.20,
    "crossing_weight": 1.0,
    "crossing_margin": 0.02,
    "integer_slope_weight": 0.1,
    "integer_slope_floor": 0.012,
    "snap_slope_weight": 1.0,
    "snap_slope_ratio": 0.15,
}


def validate_config(cfg):
    for name in DEFAULTS:
        value = cfg[name]
        if name == "context_signed_loss":
            if type(value) is not bool:
                raise ValueError(f"Invalid {name}={value!r}; expected bool")
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (
            value == 0 and not name.endswith("_weight")
        ):
            raise ValueError(f"Invalid {name}={value!r}")
    if cfg["placement_slope_min"] > cfg["placement_slope_max"]:
        raise ValueError("placement_slope_min exceeds placement_slope_max")
    if cfg["phase_snap_width"] <= 0 or not cfg["pooled_phasor_grid"]:
        raise ValueError("Atlas v15 requires sheet snap and pooled phasor")


@torch.no_grad()
def _stable_levels(center, target, mask, membership, cube_idx, wrap_ids):
    """Trust joint fits, including repeated IDs. Require consensus for other patches.

    Three quarters of valid samples must be within 0.4 turns of the rounded
    patch median. This leaves a 0.1-turn dead zone at half-integer ties.
    """
    known = (wrap_ids >= 0) & mask.any(1)
    joint = known & ((membership & known).sum(1)[cube_idx] >= 2)
    agrees = mask & ((center - target).abs() <= 0.4)
    return joint | (4 * agrees.sum(1) >= 3 * mask.sum(1).clamp_min(1))


def surface_localization_loss(
    phi,
    global_phi,
    pts,
    normals,
    valid,
    cube_idx,
    wrap_ids,
    *,
    code,
    cfg,
    sheet_meta=None,
):
    """One integer per patch and a shared set of normal probes for both final losses."""
    step = cfg["geometry_scale"]
    offsets, probes, inside, values, coarse_slope, oriented = _normal_probes(
        phi, global_phi, pts, normals, cube_idx, step
    )
    center = values[..., 2]
    target, mask = _integer_targets(
        center, valid & inside[..., 2], cube_idx, wrap_ids, len(phi), sheet_meta=sheet_meta
    )
    membership = cube_idx[None] == torch.arange(len(phi), device=phi.device)[:, None]
    stable = _stable_levels(center, target, mask, membership, cube_idx, wrap_ids)
    with torch.no_grad():
        ijk = probes.round().long()
        for axis, size in enumerate(phi.shape[-3:]):
            ijk[..., axis].clamp_(0, size - 1)
        labels = code[(cube_idx[:, None, None], *ijk.unbind(-1))]
        safe = mask & stable[:, None] & oriented & (labels == 1).all(-1)
        increasing = (values.diff(dim=-1) * coarse_slope.sign()[..., None] > 0).all(-1)
        slope = (values[..., 4] - values[..., 0]).abs() / (4 * step)
        reliable = safe & increasing & (slope >= cfg["placement_slope_min"])
        scale = slope.clamp(cfg["placement_slope_min"], cfg["placement_slope_max"])

    mean = (center * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
    error = center - torch.where(stable[:, None], target, mean)
    zero = torch.zeros_like(error)
    distance = _placement_huber(error, scale, beta=cfg["placement_beta_vx"])
    fallback = F.smooth_l1_loss(error, zero, beta=cfg["winding_beta"], reduction="none")
    placement = torch.where(reliable, distance, fallback)

    crossing, bracket = _crossing_hinge(values - target[..., None], coarse_slope, offsets, margin=cfg["crossing_margin"])
    terms = (
        _sheet_balanced_sums(placement, mask, membership),
        _sheet_balanced_sums(crossing, safe, membership),
        _sheet_balanced_sums(bracket.float(), safe, membership),
        _sheet_balanced_sums(reliable.float(), mask, membership),
    )
    sums, counts = zip(*terms)
    place, cross, bracket_rate, scaled = ddp_weighted_means(torch.stack(sums), torch.stack(counts)).unbind()
    return place + phi[0, 0, 0, 0, 0] * 0.0, cross, {
        "placement_loss": place.detach(),
        "crossing_loss": cross.detach(),
        "cross_bracket": bracket_rate.detach(),
        "scaled_fraction": scaled.detach(),
    }


def geometry_loss(
    out,
    ct,
    code,
    sheets,
    sheet_meta,
    pair_bounds,
    cfg,
    *,
    slope_fn=integer_crossing_slope_loss,
    snap_fn=snap_slope_loss,
):
    """Train the global pyramid and its detached local refinements separately."""
    global_phi, final = out["phi_96"], out["phi_192"]
    has_coarse_pyr = "phi_coarse_24" in out
    coarse_field = out["phi_coarse_24"] if has_coarse_pyr else out["phi_24_c"]
    deep_sup_w = float(cfg.get("coarse_deep_sup_weight", 0.0)) if has_coarse_pyr else 0.0
    winding, m_pgt = phase_gt_loss(
        global_phi,
        coarse_field,
        *sheets,
        coord_shape=ct.shape[-3:],
        beta=cfg["winding_beta"],
        deep_sup_weight=deep_sup_w,
        fractional_weight=0.0,
        sheet_meta=sheet_meta,
        uncert_pair_bounds=pair_bounds,
        min_wrap_thickness_vx=2.8 * cfg["geometry_scale"],
        max_uncert_pair_dist_vx=50.0 * cfg["geometry_scale"],
    )
    place, cross, metrics = surface_localization_loss(
        final, global_phi, *sheets, code=code, cfg=cfg, sheet_meta=sheet_meta
    )
    slope, flat = slope_fn(final, ct, floor_vx=cfg["integer_slope_floor"])
    snap, snap_metrics = snap_fn(out["snap_192"], out["phi_192_pre_snap"], ct, ratio=cfg["snap_slope_ratio"])
    metrics.update(snap_metrics)
    metrics.update(
        winding_loss=winding.detach(),
        integer_slope_loss=slope.detach(),
        flat_fraction=flat.detach(),
        snap_slope_loss=snap.detach(),
    )
    if has_coarse_pyr:
        d48 = out["delta_phi_48"].detach().float()
        metrics["coarse_winding_loss"] = m_pgt["phase_24_loss"]
        metrics["delta_48_rms"] = d48.square().mean().sqrt()
        m48 = float(cfg.get("coarse_delta_48_max_turns", 0.0))
        if m48 > 0.0:
            metrics["delta_48_sat"] = (d48.abs() > 0.9 * m48).float().mean()
        if "delta_phi_24" in out:
            d24 = out["delta_phi_24"].detach().float()
            metrics["delta_24_rms"] = d24.square().mean().sqrt()
            m24 = float(cfg.get("coarse_delta_24_max_turns", 0.0))
            if m24 > 0.0:
                metrics["delta_24_sat"] = (d24.abs() > 0.9 * m24).float().mean()
        if "phi_global" in out and int(out["phi_global"].shape[-1]) == 2 * (
            int(ct.shape[-1]) // int(cfg.get("token_patch_size", 8))
        ):
            pg = out["phi_global"].detach().float()
            pg_lo = trilinear_upsample_3d(F.avg_pool3d(pg, 2), tuple(pg.shape[2:]))
            metrics["coarse_d48_rms"] = (pg - pg_lo).square().mean().sqrt()
    return (
        cfg["winding_weight"] * winding
        + cfg["placement_weight"] * place
        + cfg["crossing_weight"] * cross
        + cfg["integer_slope_weight"] * slope
        + cfg["snap_slope_weight"] * snap
    ), metrics
