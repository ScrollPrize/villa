"""Loss for the lightweight winding model: the band labels plus five phase terms.

    band    weighted BCE against the band labels; fiber points are band positives
    orient  the orientation tensor Q matches `n n^T - I/3` of the labelled sheet normals (`orientation_sums`)
    known   different wraps, number known: the certified sheets of a cube sit on the integers their wrap numbers
            give (one sign and one integer offset per cube)
    apart   different wraps, number unknown: two distinct sheets of a cube are at least one wrap apart
    iso     same wrap: the phase is constant along every sheet without a known wrap number, and along every fiber
    snap    same wrap: that constant is an integer (the one nearest the curve's mean phase)
    slope   level-set topology: the phase is not flat where an integer level passes
    smooth  field: second differences of the phase stay under a ceiling

The phase is in wraps; sheets are its integer level sets.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
    integer_crossing_slope_loss,
    midpoint_normal_a3_test,
    orientation_sums,
    supervised_band_positive,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import sample_grouped_3d

MIN_CURVE_POINTS = 8


def _huber(x: torch.Tensor, beta: float) -> torch.Tensor:
    return F.smooth_l1_loss(x, torch.zeros_like(x), beta=beta, reduction="none")


def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1e-6)


def points_on_integers(phi, cube_idx, pts, valid, shape, *, wrap_id=None, beta: float = 0.10) -> dict[str, torch.Tensor]:
    """Huber distance of the phase sampled along each curve (sheet or fiber) to that curve's integer target.

    Certified sheets (`wrap_id >= 0`, two or more in a cube) share one sign and one integer offset per cube, chosen
    to fit the current prediction; their `loss` is the distance of every point to that integer. Every other curve
    gets two parts: `iso`, the distance of its points to the curve's own mean phase, and `snap`, the distance of
    that mean to the nearest integer.

    Returns per-curve `loss`, `abs_err`, `iso`, `iso_err`, `snap`, `snap_err` (errors in wraps), `usable` (enough
    in-cube points), `certified`, `mean` (mean phase, with gradient) and the per-point `valid` mask.
    """
    hi = torch.tensor([s - 1 for s in shape], device=pts.device, dtype=pts.dtype)
    valid = valid & ((pts >= 0) & (pts <= hi)).all(dim=-1)
    p = sample_grouped_3d(phi, cube_idx, pts, coord_shape=shape)[..., 0]
    vf = valid.float()
    count = vf.sum(dim=1)
    usable = count >= MIN_CURVE_POINTS
    mean = (p * vf).sum(dim=1) / count.clamp_min(1.0)
    mean_d = mean.detach()
    target = mean_d.round()
    sign = torch.ones_like(mean_d)
    certified = torch.zeros_like(usable)
    if wrap_id is not None:
        cubes, wraps, ok = cube_idx.tolist(), wrap_id.tolist(), usable.tolist()
        for ci in set(cubes):
            rows = [s for s in range(len(cubes)) if cubes[s] == ci and ok[s] and wraps[s] >= 0]
            if len(rows) < 2:
                continue
            ix = torch.tensor(rows, device=p.device)
            k = torch.tensor([float(wraps[s]) for s in rows], device=p.device)
            best = None
            for sg in (1.0, -1.0):
                dev = sg * mean_d[ix] - k
                offset = dev.median().round()
                cost = float(_huber(dev - offset, beta).mean())
                if best is None or cost < best[0]:
                    best = (cost, sg, offset)
            sign[ix] = best[1]
            target[ix] = k + best[2]
            certified[ix] = True
    err = sign[:, None] * p - target[:, None]
    spread = p - mean[:, None]
    off_integer = mean - target
    return {
        "loss": (_huber(err, beta) * vf).sum(dim=1) / count.clamp_min(1.0),
        "abs_err": (err.detach().abs() * vf).sum(dim=1) / count.clamp_min(1.0),
        "iso": (_huber(spread, beta) * vf).sum(dim=1) / count.clamp_min(1.0),
        "iso_err": (spread.detach().abs() * vf).sum(dim=1) / count.clamp_min(1.0),
        "snap": _huber(off_integer, beta),
        "snap_err": off_integer.detach().abs(),
        "usable": usable,
        "certified": certified,
        "mean": mean,
        "valid": valid,
    }


def distinct_sheets_apart_loss(mean, cube_idx, pts, normals, valid, usable, certified, weight, *, max_dist_vx: float = 50.0):
    """Hinge `relu(1 - |mean_a - mean_b|)` over pairs of distinct sheets in a cube whose wrap relation is not known.

    Pairs that touch tangentially (one surface continuing) or lie farther apart than `max_dist_vx` are skipped
    (`midpoint_normal_a3_test`). Pairs of two certified sheets belong to the known-wrap term.
    Returns `(loss, pair_count)`.
    """
    terms, weights = [], []
    cubes, ok, cert = cube_idx.tolist(), usable.tolist(), certified.tolist()
    for ci in set(cubes):
        rows = [s for s in range(len(cubes)) if cubes[s] == ci and ok[s]]
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                if cert[a] and cert[b]:
                    continue
                tangent_or_far, min_dist = midpoint_normal_a3_test(
                    pts[a, valid[a]], normals[a, valid[a]], pts[b, valid[b]], normals[b, valid[b]], max_dist_vx=max_dist_vx
                )
                if tangent_or_far or min_dist >= max_dist_vx:
                    continue
                terms.append(F.relu(1.0 - ((mean[b] - mean[a]).square() + 1e-6).sqrt()))
                weights.append(torch.minimum(weight[a], weight[b]))
    if not terms:
        return mean.sum() * 0.0, 0
    return _weighted_mean(torch.stack(terms), torch.stack(weights)), len(terms)


def phase_curvature_ceiling_loss(phi: torch.Tensor, ct: torch.Tensor, *, ceiling: float = 0.02):
    """Mean over CT foreground of `relu(|second differences| / ceiling - 1)^2`, in wraps/vx^2.

    `|.|` is the Euclidean norm of the three axis-wise second differences. Returns `(loss, mean magnitude)`.
    """
    fg = ((ct[:, 0] if ct.ndim == 5 else ct) > 0)[:, None, 1:-1, 1:-1, 1:-1].float()
    c = phi[:, :, 1:-1, 1:-1, 1:-1]
    dz = phi[:, :, 2:, 1:-1, 1:-1] + phi[:, :, :-2, 1:-1, 1:-1] - 2 * c
    dy = phi[:, :, 1:-1, 2:, 1:-1] + phi[:, :, 1:-1, :-2, 1:-1] - 2 * c
    dx = phi[:, :, 1:-1, 1:-1, 2:] + phi[:, :, 1:-1, 1:-1, :-2] - 2 * c
    mag = (dz.square() + dy.square() + dx.square() + 1e-12).sqrt()
    n = fg.sum().clamp_min(1.0)
    return (F.relu(mag / float(ceiling) - 1.0).square() * fg).sum() / n, (mag.detach() * fg).sum() / n


def lite_loss_terms(
    out: dict[str, torch.Tensor],
    batch: dict,
    device: torch.device,
    *,
    slope_floor: float = 0.012,
    smooth_ceiling: float = 0.02,
    pseudo_weight: float = 0.35,
    background_weight: float = 0.15,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor | float]]:
    """The unweighted loss terms (with gradient) and the metrics for one batch."""
    ct = batch["ct"].to(device)
    phi = out["phi_192"]
    shape = tuple(phi.shape[2:])

    # band: label code 1/2 = near a labelled sheet (positive where the band target is on), 3 = background, 0 = unknown
    code = batch["code"].to(device)
    positive = supervised_band_positive(code, batch["target_band"].to(device))
    band_w = ((code == 1) | (code == 2)).float() + background_weight * (code == 3).float()
    l_band = _weighted_mean(F.binary_cross_entropy_with_logits(out["band"][:, 0], positive.float(), reduction="none"), band_w)

    # orientation: per-cube mean squared Frobenius error of Q where a sheet normal is labelled
    orient_sum, orient_count = orientation_sums(out["Q"], batch["target_normal"].to(device))
    l_orient = orient_sum / orient_count.clamp_min(1.0)

    # sheets
    cube_idx = batch["sheet_cube_idx"].to(device)
    pts = batch["sheet_pts_zyx"].to(device).float()
    weight = torch.ones(pts.shape[0], device=device)
    if "sheet_is_pseudo" in batch:
        weight = torch.where(batch["sheet_is_pseudo"].to(device), pseudo_weight, 1.0)
    normals = batch["sheet_normals"].to(device).float()
    s = points_on_integers(phi, cube_idx, pts, batch["sheet_valid"].to(device), shape, wrap_id=batch["sheet_wrap_id"])
    w_known = weight * (s["usable"] & s["certified"])
    w_same = weight * (s["usable"] & ~s["certified"])
    l_apart, n_pairs = distinct_sheets_apart_loss(
        s["mean"], cube_idx, pts, normals, s["valid"], s["usable"], s["certified"], weight
    )

    # fibers: each lies in one sheet, so on one integer, and its points are band positives
    l_fib_iso = l_fib_snap = l_fib_band = phi.sum() * 0.0
    fib_iso_mae = fib_snap_mae = float("nan")
    fib_pts = batch.get("hfiber_pts_zyx")
    if fib_pts is not None and fib_pts.shape[0] > 0:
        fib_idx = batch["hfiber_cube_idx"].to(device)
        fib_pts = fib_pts.to(device).float()
        f = points_on_integers(phi, fib_idx, fib_pts, batch["hfiber_valid"].to(device), shape)
        fib_w = f["usable"].float()
        l_fib_iso, l_fib_snap = _weighted_mean(f["iso"], fib_w), _weighted_mean(f["snap"], fib_w)
        fib_iso_mae, fib_snap_mae = _weighted_mean(f["iso_err"], fib_w), _weighted_mean(f["snap_err"], fib_w)
        band_at_fib = sample_grouped_3d(out["band"], fib_idx, fib_pts, coord_shape=shape)[..., 0]
        l_fib_band = _weighted_mean(F.softplus(-band_at_fib), f["valid"].float())

    # regularisers
    l_slope, flat = integer_crossing_slope_loss(phi, ct, floor_vx=slope_floor)
    l_smooth, d2 = phase_curvature_ceiling_loss(phi, ct, ceiling=smooth_ceiling)

    terms = {
        "band": l_band, "fib_band": l_fib_band, "orient": l_orient,
        "known": _weighted_mean(s["loss"], w_known), "apart": l_apart,
        "iso": _weighted_mean(s["iso"], w_same), "fib_iso": l_fib_iso,
        "snap": _weighted_mean(s["snap"], w_same), "fib_snap": l_fib_snap,
        "slope": l_slope, "smooth": l_smooth,
    }
    metrics = {k: v.detach() for k, v in terms.items()}
    metrics.update({
        "known_mae": _weighted_mean(s["abs_err"], w_known),
        "iso_mae": _weighted_mean(s["iso_err"], w_same), "snap_mae": _weighted_mean(s["snap_err"], w_same),
        "fib_iso_mae": fib_iso_mae, "fib_snap_mae": fib_snap_mae,
        "flat": flat, "d2": d2,
        "detail_rms": out["delta_phi_192"].detach().square().mean().sqrt(), "ramp_std": out["phi_24_c"].detach().std(),
        "n_cert": (s["usable"] & s["certified"]).sum().float(), "n_uncert": (s["usable"] & ~s["certified"]).sum().float(),
        "n_pairs": float(n_pairs),
    })
    return terms, metrics


def lite_loss(
    out: dict[str, torch.Tensor],
    batch: dict,
    device: torch.device,
    *,
    snap_scale: float = 1.0,
    slope_weight: float = 0.1,
    slope_floor: float = 0.012,
    smooth_weight: float = 0.1,
    smooth_ceiling: float = 0.02,
    fiber_band_weight: float = 0.25,
    orient_weight: float = 2.0,
    pseudo_weight: float = 0.35,
    background_weight: float = 0.15,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Total loss and metrics for one batch. `snap_scale` scales the integer-snap terms (see the trainer's gate)."""
    t, metrics = lite_loss_terms(
        out, batch, device,
        slope_floor=slope_floor, smooth_ceiling=smooth_ceiling, pseudo_weight=pseudo_weight, background_weight=background_weight,
    )
    total = (
        t["band"] + fiber_band_weight * t["fib_band"] + orient_weight * t["orient"]
        + t["known"] + t["apart"] + t["iso"] + t["fib_iso"] + snap_scale * (t["snap"] + t["fib_snap"])
        + slope_weight * t["slope"] + smooth_weight * t["smooth"]
    )
    return total, metrics
