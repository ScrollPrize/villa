"""Atlas v15 geometry objectives. Global winding differences use turns and local placement uses voxels."""
from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.triton_kernels import trilinear_upsample_3d
from .model import invert_oh_to_vol, sample_grouped_3d
from .neighbors import sheet_position
from .losses import (
    _crossing_hinge,
    _integer_targets,
    _normal_probes,
    _placement_huber,
    _sheet_balanced_sums,
    ddp_weighted_means,
    integer_crossing_slope_loss,
    phase_gt_loss,
    snap_slope_loss,
)

DEFAULTS = {
    "geometry_scale": 1.,
    "overlap_weight": 0.025,
    "face_consistency_weight": 0.,
    "face_count_weight": 0.,
    "face_signed_weight": 0.,
    "context_winding_weight": 0.,
    "context_label_weight": 0.,
    "context_direction_weight": 0.,
    "context_signed_loss": False,
    "coarse_deep_sup_weight": 0.,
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
    if not cfg["pooled_phasor_grid"] or cfg["phase_snap_width"] <= 0 or cfg["decoder_96_only"]:
        raise ValueError("Atlas v15 requires a full decoder with pooled phasor and sheet snap")


def uses_face_teacher(cfg):
    return bool(cfg.get("face_consistency_weight") or cfg.get("face_count_weight")
                or cfg.get("face_signed_weight") or cfg.get("context_winding_weight"))


def _shifts(view):
    """Teacher translation in half-side units, in the unaugmented frame."""
    if "shifts" in view:
        return view["shifts"]
    return tuple((1 if view["high"] else -1) if i == view["axis"] else 0 for i in range(3))


def _face_slice(vol, view, *, teacher):
    """Map the same native voxels to the student face and the teacher interior in world ZYX."""
    side = vol.shape[-1]
    width, margin = side // 8, side // 12
    start = side - width if view["high"] else 0
    if teacher:
        start += -side // 2 if view["high"] else side // 2
    box = []
    for shift in _shifts(view):
        delta = shift * (side // 2) * (-1 if teacher else 1)
        box.append(slice(margin + max(0, delta), side - margin + min(0, delta)))
    box[view["axis"]] = slice(start, start + width)
    orientation = view["teacher_orientation" if teacher else "student_orientation"]
    return invert_oh_to_vol(vol, *orientation)[tuple(box)]


@torch.no_grad()
def face_target(ema, view, *, include_context=False):
    """Run before the student forward so the two decoders never share activation memory."""
    if ema is None or ema.training or "ct_aug_plan" in view:
        raise ValueError("Face targets require an eval-mode EMA and an augmented view")
    out = ema(view["ct"], context_ct=view["context_ct"])
    # Retain the slab and optionally a compact target for the shared coarse decoder.
    phase = _face_slice(out["phi_192"][0, 0], view, teacher=True).clone(memory_format=torch.contiguous_format)
    band = _face_slice(out["band"][0, 0], view, teacher=True).float().sigmoid()
    valid = _face_slice(view["ct"][0], view, teacher=True) != 0
    target = phase, band.square() * valid
    if not include_context:
        return target

    # One target per 8³ native voxels, centered on the same lattice as the
    # student context interpolated by 4. Work in the teacher frame until pooled.
    w = out["band"].float().sigmoid().square() * (view["ct"][:, None] != 0)
    confidence = F.avg_pool3d(w, 8)
    turns = F.avg_pool3d(w * out["phi_192"].float(), 8) / confidence.clamp_min(1.e-8)
    return (*target, (turns[0, 0], confidence[0, 0]))


@lru_cache(maxsize=8)
def _face_partners(size, device):
    # A fixed shuffle covers the entire slab in linear space without advancing any training RNG.
    generator = torch.Generator(device="cpu").manual_seed(202632)
    order = torch.randperm(size, generator=generator, device="cpu")
    partner = torch.empty_like(order)
    partner[order] = order.roll(1)  # One cycle, so no voxel is paired with itself.
    return partner.to(device)


def face_count_loss(student, teacher, weights):
    """Compare absolute unwrapped turn differences, independent of sign and per-crop offset."""
    partner = _face_partners(student.numel(), student.device)

    def spans(phase):
        x = phase.float().reshape(-1)
        return (x - x.index_select(0, partner)).abs()

    w = weights.detach().reshape(-1)
    pair_weights = w * w.index_select(0, partner)
    error = (spans(student) - spans(teacher.detach())).abs()
    return (pair_weights * error).sum() / pair_weights.sum().clamp_min(1.)


def context_label_loss(phi_context, pairs, side):
    """Sparse within-component spans on annotated surfaces, independent of view or winding sign."""
    batch = len(phi_context)
    samples = sample_grouped_3d(phi_context, torch.arange(batch, device=phi_context.device),
                                pairs[..., :6].reshape(batch, -1, 3).contiguous(), coord_shape=(2 * side,) * 3)
    a, b = samples.reshape(batch, -1, 2).unbind(-1)
    span = pairs[..., 6]
    valid = span >= 0
    error = ((a - b).abs() - span).abs()
    return (error * valid).sum() / valid.sum().clamp_min(1), valid.any(1).float().mean()


def _direction_loss(student, teacher, weights, shifts):
    """Use one relative sign per view, then measure signed changes along each shifted axis."""
    def centered(x):
        return x - (x * weights).sum() / weights.sum().clamp_min(1.e-8)

    cov = (centered(student.detach()) * centered(teacher) * weights).sum()
    error = student - torch.where(cov < 0, -teacher, teacher)
    losses, predicted, reference = [], [], []
    for axis, shift in enumerate(shifts):
        if not shift:
            continue
        def outward(x):
            v = x.movedim(axis, 0)
            return v if shift > 0 else v.flip(0)

        err, w, s, t = map(outward, (error, weights, student, teacher))
        # The outermost two samples were removed to avoid extrapolation.
        mid = (len(err) + 2) // 2
        outer = slice(mid, None)
        # Pair each outer point with an interior point on the same line.
        # Also constrain the slope *within* the outer region to prevent flattening.
        for start in (slice(2, mid), slice(mid - 1, mid)):
            pair_w = w[start] * w[outer]
            loss = (pair_w * (err[outer] - err[start]).abs()).sum() / pair_w.sum().clamp_min(1.e-8)
            losses.append(loss)
        endpoint = w[mid] * w[-1]
        for field, spans in ((s.detach(), predicted), (t, reference)):
            spans.append((endpoint * (field[-1] - field[mid]).abs()).sum() / endpoint.sum().clamp_min(1.e-8))
    return tuple(torch.stack(values).mean() for values in (losses, predicted, reference))


def context_winding_losses(phi_context, context_ct, view, target, *, directional):
    """Match relative turns across the shifted EMA volume, including the outer half."""
    turns, confidence = target
    n = turns.shape[-1]
    # Teacher center is shifted by half a fine crop. Its footprint spans
    # [0, n) or [n, 2n) along that axis and the middle half along the others.
    shifts = _shifts(view)
    starts = [(1 + shift) * (n // 2) for shift in shifts]
    box = [slice(i, i + n) for i in starts]
    up = F.interpolate(phi_context[:1].float(), size=(2 * n,) * 3, mode="trilinear", align_corners=False)
    valid = F.avg_pool3d((context_ct[:1, None] != 0).float(), 4)
    student = invert_oh_to_vol(up[0, 0], *view["student_orientation"])[tuple(box)]
    support = invert_oh_to_vol(valid[0, 0], *view["student_orientation"])[tuple(box)]
    teacher = invert_oh_to_vol(turns, *view["teacher_orientation"])
    weights = support * invert_oh_to_vol(confidence, *view["teacher_orientation"])
    # The final half-token at the outside edge has no bracketing token.
    # Exclude the constant padding from interpolation on that side.
    idx = tuple(slice(2 if shift < 0 else None, -2 if shift > 0 else None) for shift in shifts)
    aligned = student[idx], teacher[idx], weights[idx]
    count = face_count_loss(*aligned)
    return count, _direction_loss(*aligned, shifts) if directional else None


def context_winding_loss(phi_context, context_ct, view, target):
    return context_winding_losses(phi_context, context_ct, view, target, directional=False)[0]


@torch.no_grad()
def _weighted_huber_offset(vals: torch.Tensor, weights: torch.Tensor, *, beta: float, n_steps: int = 24) -> torch.Tensor:
    """Exact weighted-Huber offset minimizer along the last dimension (zero sync, envelope-theorem stationary)."""
    active = weights > 0
    lo = torch.where(active, vals, 1e9).amin(dim=-1, keepdim=True)
    hi = torch.where(active, vals, -1e9).amax(dim=-1, keepdim=True)
    inv_beta = 1.0 / max(float(beta), 1e-8)
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        g = (((vals - mid) * inv_beta).clamp(-1.0, 1.0) * weights).sum(dim=-1, keepdim=True)
        lo = torch.where(g > 0.0, mid, lo)
        hi = torch.where(g > 0.0, hi, mid)
    has_w = weights.sum(dim=-1, keepdim=True) > 1e-8
    return torch.where(has_w, 0.5 * (lo + hi), torch.zeros_like(lo))


def signed_phase_fit_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    weights: torch.Tensor,
    *,
    beta: float = 0.25,
    integer_offset: bool = False,
) -> torch.Tensor:
    """Gauge-invariant signed `(s in {+1,-1}, c)` or `(s in {+1,-1}, k in Z)` weighted Huber loss on 1D/ND tensors."""
    s = student.float().reshape(-1)
    t = teacher.detach().float().reshape(-1)
    w = weights.detach().float().reshape(-1).clamp_min(0.0)
    w_sum = w.sum()
    zero_g = s.sum() * 0.0

    def eval_sign(sign: float) -> torch.Tensor:
        c_star = _weighted_huber_offset(s.detach() - sign * t, w, beta=beta)
        def cost(offset: torch.Tensor) -> torch.Tensor:
            diff = s - (sign * t + offset)
            per = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=float(beta), reduction="none")
            return (per * w).sum() / w_sum.clamp_min(1e-8)
        if not integer_offset:
            return cost(c_star)
        lo_k, hi_k = c_star.floor(), c_star.ceil()
        l_lo, l_hi = cost(lo_k), cost(hi_k)
        return torch.where(l_lo.detach() <= l_hi.detach(), l_lo, l_hi)

    l_pos = eval_sign(+1.0)
    l_neg = eval_sign(-1.0)
    best = torch.where(l_pos.detach() <= l_neg.detach(), l_pos, l_neg)
    return torch.where(w_sum > 1e-8, best, zero_g)


@torch.no_grad()
def _outer_span_metrics(student: torch.Tensor, teacher: torch.Tensor, weights: torch.Tensor, shifts) -> tuple[torch.Tensor, torch.Tensor]:
    """Diagnostic outer-half turn span ratio (matches `_direction_loss` reporting with zero grad)."""
    predicted, reference = [], []
    for axis, shift in enumerate(shifts):
        if not shift:
            continue
        def outward(x):
            v = x.movedim(axis, 0)
            return v if shift > 0 else v.flip(0)
        w, s, t = map(outward, (weights, student.detach(), teacher.detach()))
        mid = (len(w) + 2) // 2
        endpoint = w[mid] * w[-1]
        denom = endpoint.sum().clamp_min(1e-8)
        predicted.append((endpoint * (s[-1] - s[mid]).abs()).sum() / denom)
        reference.append((endpoint * (t[-1] - t[mid]).abs()).sum() / denom)
    return torch.stack(predicted).mean(), torch.stack(reference).mean()


def context_signed_winding_losses(phi_context, context_ct, view, target, *, beta: float = 0.25):
    """Signed `(sigma, c)` Huber match across the shifted EMA teacher volume + outer-span diagnostics."""
    turns, confidence = target
    n = turns.shape[-1]
    shifts = _shifts(view)
    starts = [(1 + shift) * (n // 2) for shift in shifts]
    box = [slice(i, i + n) for i in starts]
    up = F.interpolate(phi_context[:1].float(), size=(2 * n,) * 3, mode="trilinear", align_corners=False)
    valid = F.avg_pool3d((context_ct[:1, None] != 0).float(), 4)
    student = invert_oh_to_vol(up[0, 0], *view["student_orientation"])[tuple(box)]
    support = invert_oh_to_vol(valid[0, 0], *view["student_orientation"])[tuple(box)]
    teacher = invert_oh_to_vol(turns, *view["teacher_orientation"])
    weights = support * invert_oh_to_vol(confidence, *view["teacher_orientation"])
    idx = tuple(slice(2 if shift < 0 else None, -2 if shift > 0 else None) for shift in shifts)
    s_al, t_al, w_al = student[idx], teacher[idx], weights[idx]
    loss = signed_phase_fit_loss(s_al, t_al, w_al, beta=beta, integer_offset=False)
    pred_span, ref_span = _outer_span_metrics(s_al, t_al, w_al, shifts)
    return loss, pred_span, ref_span


def context_signed_label_loss(phi_context: torch.Tensor, points: torch.Tensor, side: int, *, beta: float = 0.25):
    """Vectorized per-component signed `(sigma, c)` wrap-balanced Huber loss on `points: (B, C, P, 5)`."""
    b, c, p, _ = points.shape
    coords = points[..., :3].reshape(b, c * p, 3).contiguous()
    pred = sample_grouped_3d(
        phi_context, torch.arange(b, device=phi_context.device), coords, coord_shape=(2 * side,) * 3
    )[..., 0].reshape(b, c, p)
    k = points[..., 3].float()
    w = points[..., 4].float().clamp_min(0.0)
    w_sum = w.sum(dim=-1)  # (B, C)
    active = w_sum > 0.5
    zeros = torch.zeros_like(pred)

    def eval_sign(sign: float) -> torch.Tensor:
        c_star = _weighted_huber_offset(sign * pred.detach() - k, w, beta=beta)
        diff = sign * pred - c_star - k
        per = F.smooth_l1_loss(diff, zeros, beta=float(beta), reduction="none")
        return (per * w).sum(dim=-1) / w_sum.clamp_min(1e-8)

    l_pos = eval_sign(+1.0)
    l_neg = eval_sign(-1.0)
    best = torch.where(l_pos.detach() <= l_neg.detach(), l_pos, l_neg)
    act_f = active.to(best.dtype)
    n_act = act_f.sum()
    loss = (best * act_f).sum() / n_act.clamp_min(1.0) + phi_context.float().sum() * 0.0
    coverage = active.any(dim=-1).float().mean()
    return loss, coverage


def face_signed_loss(phi, ct, view, target, *, global_phi, beta: float = 0.15):
    """Rigid signed `(s in {+1,-1}, k in Z)` Huber loss on the overlap face slab, restoring `phi_96` gradients."""
    teacher, confidence = target[:2]
    valid = _face_slice(ct[0], view, teacher=False) != 0
    weights = confidence * valid
    student = _face_slice(phi[0, 0], view, teacher=False)
    base = trilinear_upsample_3d(global_phi[:1], phi.shape[-3:])
    base = _face_slice(base[0, 0], view, teacher=False)
    student_full = student + (base - base.detach())
    return signed_phase_fit_loss(student_full, teacher, weights, beta=beta, integer_offset=True)


def face_consistency_losses(phi, ct, view, target, *, global_phi=None):
    """Share the aligned voxels and EMA confidence between periodic and optional count supervision."""
    teacher, confidence = target[:2]
    valid = _face_slice(ct[0], view, teacher=False) != 0
    weights = confidence * valid
    student = _face_slice(phi[0, 0], view, teacher=False)
    error = (sheet_position(student) - sheet_position(teacher)).abs()
    position = (error * weights).sum() / weights.sum().clamp_min(1.)
    if global_phi is None:
        return position, position.new_zeros(())

    # The snapped prediction includes a detached upsample of phi_96. Restore its direct
    # derivative for count only. The per-cube alignment constant cancels in every difference.
    base = trilinear_upsample_3d(global_phi[:1], phi.shape[-3:])
    base = _face_slice(base[0, 0], view, teacher=False)
    count = face_count_loss(student + (base - base.detach()), teacher, weights)
    return position, count


def face_consistency_loss(phi, ct, view, target):
    """Periodic position loss without winding supervision."""
    return face_consistency_losses(phi, ct, view, target)[0]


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


def surface_localization_loss(phi, global_phi, pts, normals, valid, cube_idx, wrap_ids, *,
                              code, cfg, sheet_meta=None):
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
        # The existing separation label marks the valley between distinct sheets.
        # Never bracket across it, ambiguous overlaps, unknown voxels or padding.
        ijk = probes.round().long()
        for axis, size in enumerate(phi.shape[-3:]):
            ijk[..., axis].clamp_(0, size - 1)
        labels = code[(cube_idx[:, None, None], *ijk.unbind(-1))]
        safe = mask & stable[:, None] & oriented & (labels == 1).all(-1)
        # A wrong or flat final slope still receives the crossing hinge. It
        # cannot serve as a local conversion from phase error to distance.
        increasing = (values.diff(dim=-1) * coarse_slope.sign()[..., None] > 0).all(-1)
        slope = (values[..., 4] - values[..., 0]).abs() / (4 * step)
        reliable = safe & increasing & (slope >= cfg["placement_slope_min"])
        scale = slope.clamp(cfg["placement_slope_min"], cfg["placement_slope_max"])

    # Unstable unknown patches train constancy only, without picking a winding.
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
    # A rank with no sheets must still participate in both refinement heads' backward.
    return place + phi[0, 0, 0, 0, 0] * 0., cross, {
        "placement_loss": place.detach(), "crossing_loss": cross.detach(),
        "cross_bracket": bracket_rate.detach(), "scaled_fraction": scaled.detach(),
    }


def geometry_loss(out, ct, code, sheets, sheet_meta, pair_bounds, cfg, *,
                  slope_fn=integer_crossing_slope_loss, snap_fn=snap_slope_loss):
    """Train the global pyramid and its detached local refinements separately."""
    global_phi, final = out["phi_96"], out["phi_192"]
    has_coarse_pyr = "phi_coarse_24" in out
    coarse_field = out["phi_coarse_24"] if has_coarse_pyr else out["phi_24_c"]
    deep_sup_w = float(cfg.get("coarse_deep_sup_weight", 0.0)) if has_coarse_pyr else 0.0
    winding, m_pgt = phase_gt_loss(
        global_phi, coarse_field, *sheets, coord_shape=ct.shape[-3:],
        beta=cfg["winding_beta"], deep_sup_weight=deep_sup_w, fractional_weight=0.,
        sheet_meta=sheet_meta, uncert_pair_bounds=pair_bounds,
        min_wrap_thickness_vx=2.8 * cfg["geometry_scale"], max_uncert_pair_dist_vx=50. * cfg["geometry_scale"],
    )
    place, cross, metrics = surface_localization_loss(
        final, global_phi, *sheets, code=code, cfg=cfg, sheet_meta=sheet_meta
    )
    slope, flat = slope_fn(final, ct, floor_vx=cfg["integer_slope_floor"])
    snap, snap_metrics = snap_fn(out["snap_192"], out["phi_192_pre_snap"], ct, ratio=cfg["snap_slope_ratio"])
    metrics.update(snap_metrics)
    metrics.update(winding_loss=winding.detach(), integer_slope_loss=slope.detach(),
                   flat_fraction=flat.detach(), snap_slope_loss=snap.detach())
    if has_coarse_pyr and "delta_phi_24" in out:
        d24 = out["delta_phi_24"].detach().float()
        d48 = out["delta_phi_48"].detach().float()
        metrics["coarse_winding_loss"] = m_pgt["phase_24_loss"]
        metrics["delta_24_rms"] = d24.square().mean().sqrt()
        metrics["delta_48_rms"] = d48.square().mean().sqrt()
        m24 = float(cfg.get("coarse_delta_24_max_turns", 0.0))
        m48 = float(cfg.get("coarse_delta_48_max_turns", 0.0))
        if m24 > 0.0:
            metrics["delta_24_sat"] = (d24.abs() > 0.9 * m24).float().mean()
        if m48 > 0.0:
            metrics["delta_48_sat"] = (d48.abs() > 0.9 * m48).float().mean()
    return (
        cfg["winding_weight"] * winding + cfg["placement_weight"] * place + cfg["crossing_weight"] * cross
        + cfg["integer_slope_weight"] * slope + cfg["snap_slope_weight"] * snap
    ), metrics
