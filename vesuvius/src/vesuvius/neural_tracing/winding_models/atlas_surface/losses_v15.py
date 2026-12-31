"""Atlas v15 geometry objectives. Global winding differences use turns and local placement uses voxels."""
from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d
from .model import (
    apply_oh_to_Q,
    apply_oh_to_vol,
    invert_oh_to_Q,
    invert_oh_to_vol,
    normal_to_Q,
    sample_grouped_3d,
)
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
    q_frobenius_sq,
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
    "coarse_band_q_weight": 0.,
    "coarse_q_weight": 0.,
    "coarse_context_q_weight": 0.,
    "coarse_int_lock_weight": 0.,
    "coarse_context_int_lock_weight": 0.,
    "coarse_siamese_weight": 0.,
    "siamese_overlap_weight": 0.,
    "siamese_band_weight": 0.25,
    "distill_weight": 0.,
    "distill_feat_weight": 1.0,
    "distill_phase_weight": 1.0,
    "distill_band_weight": 1.0,
    "distill_q_weight": 0.5,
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
    if cfg["phase_snap_width"] <= 0 or (
        not cfg.get("coarse_unet_2x", False) and not cfg["pooled_phasor_grid"]
    ):
        raise ValueError("Atlas v15 requires sheet snap (and pooled phasor unless coarse_unet_2x)")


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


@torch.no_grad()
def siamese_pair_target(
    ema_model,
    phi_global_a: torch.Tensor,
    c_cube_a: torch.Tensor,
    batch: dict,
    device: torch.device,
    *,
    band_global_a: torch.Tensor | None = None,
    Q_global_a: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Run the EMA fine refiner on shifted, independently O_h-rotated & CT-augmented `pair_ct`,
    reusing `phi_global_a.detach()` (and optional `band_global_a`, `Q_global_a`) transformed
    exact-equivariantly into Crop B's O_h frame and sharing `c_cube_a` (zero EMA ViT forward)."""
    if ema_model is None or ema_model.training:
        raise ValueError("siamese_pair_target requires an eval-mode EMA model")
    pair_ct = batch["pair_ct"].to(device, non_blocking=True)
    o_b_aug = batch["pair_o_b_aug"].to(device, non_blocking=True)
    flips_a = batch["pair_flips_a"].tolist()
    perm_a = batch["pair_perm_a"].tolist()
    flips_b = batch["pair_flips_b"].tolist()
    perm_b = batch["pair_perm_b"].tolist()
    pg_b_list, bg_b_list, qg_b_list = [], [], []
    pg_det = phi_global_a.detach()
    bg_det = band_global_a.detach() if band_global_a is not None else None
    qg_det = Q_global_a.detach() if Q_global_a is not None else None
    for i in range(int(pg_det.shape[0])):
        fa, pa = tuple(bool(v) for v in flips_a[i]), tuple(int(v) for v in perm_a[i])
        fb, pb = tuple(bool(v) for v in flips_b[i]), tuple(int(v) for v in perm_b[i])
        pg_b_list.append(apply_oh_to_vol(invert_oh_to_vol(pg_det[i, 0], fa, pa), fb, pb)[None, None])
        if bg_det is not None:
            bg_b_list.append(apply_oh_to_vol(invert_oh_to_vol(bg_det[i, 0], fa, pa), fb, pb)[None, None])
        if qg_det is not None:
            qg_b_list.append(apply_oh_to_Q(invert_oh_to_Q(qg_det[i], fa, pa), fb, pb)[None])
    phi_global_b = torch.cat(pg_b_list, dim=0)
    extra_kw = {}
    if bg_b_list:
        extra_kw["band_global"] = torch.cat(bg_b_list, dim=0)
    if qg_b_list:
        extra_kw["Q_global"] = torch.cat(qg_b_list, dim=0)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out_b = ema_model(
            pair_ct,
            phi_global=phi_global_b,
            fine_origin_cells=o_b_aug,
            phase_offset=c_cube_a.detach(),
            pair_target=True,
            **extra_kw,
        )
    return {
        "phi_96": out_b["phi_96"].detach(),
        "phi_192": out_b["phi_192"].detach(),
        "band": out_b["band"].detach(),
    }


def siamese_overlap_loss(
    out_a: dict[str, torch.Tensor],
    out_b: dict[str, torch.Tensor],
    ct_a: torch.Tensor,
    ct_b: torch.Tensor,
    batch: dict,
    *,
    beta: float = 0.10,
    band_weight: float = 0.25,
    coarse_cell_vx: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Exact unwrapped overlap consistency between Student Crop A and shifted, independently O_h-rotated
    & CT-augmented EMA Crop B sharing the same `phi_global` and `c_region` (`sign=+1`, `offset=0`)."""
    zero_g = out_a["phi_96"].float().sum() * 0.0 + out_a["phi_192"].float().sum() * 0.0 + out_a["band"].float().sum() * 0.0
    side = int(ct_a.shape[-1])
    half = side // 2
    if coarse_cell_vx is None:
        coarse_cell_vx = (2 * side) // int(out_a["phi_global"].shape[-1]) if "phi_global" in out_a else 16
    else:
        coarse_cell_vx = int(coarse_cell_vx)
    valid_list = batch["pair_valid"].tolist()
    o_a_list = batch["pair_o_a_world"].tolist()
    o_b_list = batch["pair_o_b_world"].tolist()
    flips_a = batch["pair_flips_a"].tolist()
    perm_a = batch["pair_perm_a"].tolist()
    flips_b = batch["pair_flips_b"].tolist()
    perm_b = batch["pair_perm_b"].tolist()

    l96_list, l192_list, lband_list = [], [], []
    n_paired = 0
    for i in range(int(ct_a.shape[0])):
        if not bool(valid_list[i]):
            continue
        d_vox = [coarse_cell_vx * (int(o_b_list[i][ax]) - int(o_a_list[i][ax])) for ax in range(3)]
        sl_a_192 = tuple(slice(max(0, dv), min(side, side + dv)) for dv in d_vox)
        sl_b_192 = tuple(slice(max(0, -dv), min(side, side - dv)) for dv in d_vox)
        if any(s.stop <= s.start for s in sl_a_192):
            continue
        sl_a_96 = tuple(slice(max(0, dv // 2), min(half, half + dv // 2)) for dv in d_vox)
        sl_b_96 = tuple(slice(max(0, -dv // 2), min(half, half - dv // 2)) for dv in d_vox)

        oa = (tuple(bool(v) for v in flips_a[i]), tuple(int(v) for v in perm_a[i]))
        ob = (tuple(bool(v) for v in flips_b[i]), tuple(int(v) for v in perm_b[i]))
        cta_w = invert_oh_to_vol(ct_a[i], *oa)[sl_a_192]
        ctb_w = invert_oh_to_vol(ct_b[i], *ob)[sl_b_192]
        valid_192 = (cta_w != 0) & (ctb_w != 0)
        v_f = valid_192.float()
        if float(v_f.sum()) < 1.0:
            continue

        bp_b = invert_oh_to_vol(out_b["band"][i, 0], *ob)[sl_b_192].float().sigmoid().detach()
        w_192 = bp_b.square() * v_f
        w_96 = F.avg_pool3d(w_192[None, None], 2)[0, 0]

        p96_a = invert_oh_to_vol(out_a["phi_96"][i, 0], *oa)[sl_a_96].float()
        p96_b = invert_oh_to_vol(out_b["phi_96"][i, 0], *ob)[sl_b_96].float().detach()
        l96 = (F.smooth_l1_loss(p96_a, p96_b, beta=beta, reduction="none") * w_96).sum() / w_96.sum().clamp_min(1.0)

        p192_a = invert_oh_to_vol(out_a["phi_192"][i, 0], *oa)[sl_a_192].float()
        p192_b = invert_oh_to_vol(out_b["phi_192"][i, 0], *ob)[sl_b_192].float().detach()
        l192 = (F.smooth_l1_loss(p192_a, p192_b, beta=beta, reduction="none") * w_192).sum() / w_192.sum().clamp_min(1.0)

        band_a = invert_oh_to_vol(out_a["band"][i, 0], *oa)[sl_a_192].float()
        lband = (F.binary_cross_entropy_with_logits(band_a, bp_b, reduction="none") * v_f).sum() / v_f.sum().clamp_min(1.0)

        l96_list.append(l96)
        l192_list.append(l192)
        lband_list.append(lband)
        n_paired += 1

    if n_paired == 0:
        z = zero_g
        return z, {
            "siamese_phi96_loss": z.detach(),
            "siamese_phi192_loss": z.detach(),
            "siamese_band_loss": z.detach(),
            "siamese_paired": ct_a.new_zeros((), dtype=torch.float32),
        }
    l96_m = torch.stack(l96_list).mean()
    l192_m = torch.stack(l192_list).mean()
    lband_m = torch.stack(lband_list).mean()
    total = l96_m + l192_m + float(band_weight) * lband_m
    return total, {
        "siamese_phi96_loss": l96_m.detach(),
        "siamese_phi192_loss": l192_m.detach(),
        "siamese_band_loss": lband_m.detach(),
        "siamese_paired": ct_a.new_tensor(n_paired / float(ct_a.shape[0]), dtype=torch.float32),
    }


@torch.no_grad()
def coarse_siamese_target(ema_coarse_fn, batch: dict, device: torch.device) -> torch.Tensor:
    """Run EMA `predict_coarse` on shifted, independently O_h-rotated & CT-augmented `coarse_pair_ct`."""
    ctx_b = batch["coarse_pair_ct"].to(device, non_blocking=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        phi_b = ema_coarse_fn(ctx_b)
    return phi_b.detach()


def coarse_siamese_loss(
    phi_global_a: torch.Tensor,
    phi_global_b: torch.Tensor,
    ctx_a: torch.Tensor,
    ctx_b: torch.Tensor,
    batch: dict,
    *,
    beta: float = 0.15,
    coarse_cell_vx: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Signed `(s in {+1,-1}, c)` Huber consistency between Student `phi_global_a` and shifted,
    independently O_h-rotated & CT-augmented EMA `phi_global_b` on their overlapping coarse cells.

    Excludes EMA B's outermost 1 token-cell border (when `grid >= 6 * shift_scale`) so Student A's
    outer edges are supervised by EMA B's well-supported interior without pulling A's interior toward B's border.
    """
    zero_g = phi_global_a.float().sum() * 0.0
    n_pairs = int(phi_global_b.shape[0])
    gd = int(phi_global_a.shape[-1])
    k_pool = int(ctx_a.shape[-1]) // gd
    phi_cell_vx = (2 * int(ctx_a.shape[-1])) // gd
    shift_cell_vx = phi_cell_vx if coarse_cell_vx is None else int(coarse_cell_vx)
    shift_scale = max(1, shift_cell_vx // phi_cell_vx)
    valid_list = batch["coarse_pair_valid"].tolist()
    shift_list = batch["coarse_pair_shift_cells"].tolist()
    flips_a = batch["coarse_pair_flips_a"].tolist()
    perm_a = batch["coarse_pair_perm_a"].tolist()
    flips_b = batch["coarse_pair_flips_b"].tolist()
    perm_b = batch["coarse_pair_perm_b"].tolist()

    # Precompute interior mask in EMA B's coarse grid (avoids B's one-sided boundary cells).
    b_int = torch.ones((gd, gd, gd), device=phi_global_a.device, dtype=torch.float32)
    if gd >= 6 * shift_scale:
        b_int[:shift_scale, :, :] = 0.0; b_int[-shift_scale:, :, :] = 0.0
        b_int[:, :shift_scale, :] = 0.0; b_int[:, -shift_scale:, :] = 0.0
        b_int[:, :, :shift_scale] = 0.0; b_int[:, :, -shift_scale:] = 0.0

    losses = []
    n_paired = 0
    for i in range(n_pairs):
        if not bool(valid_list[i]):
            continue
        dc = [int(v) * shift_scale for v in shift_list[i]]
        sl_a = tuple(slice(max(0, d), min(gd, gd + d)) for d in dc)
        sl_b = tuple(slice(max(0, -d), min(gd, gd - d)) for d in dc)
        if any(s.stop <= s.start for s in sl_a):
            continue
        oa = (tuple(bool(v) for v in flips_a[i]), tuple(int(v) for v in perm_a[i]))
        ob = (tuple(bool(v) for v in flips_b[i]), tuple(int(v) for v in perm_b[i]))
        va_24 = F.avg_pool3d((ctx_a[i : i + 1, None] != 0).float(), k_pool)[0, 0]
        vb_24 = F.avg_pool3d((ctx_b[i : i + 1, None] != 0).float(), k_pool)[0, 0]
        w_a = (invert_oh_to_vol(va_24, *oa)[sl_a] > 0.5).float()
        w_b = (invert_oh_to_vol(vb_24 * b_int, *ob)[sl_b] > 0.5).float()
        w = w_a * w_b
        if float(w.sum().detach()) < 8.0:
            continue
        pa = invert_oh_to_vol(phi_global_a[i, 0], *oa)[sl_a].float()
        pb = invert_oh_to_vol(phi_global_b[i, 0], *ob)[sl_b].float().detach()
        losses.append(signed_phase_fit_loss(pa, pb, w, beta=beta, integer_offset=False))
        n_paired += 1

    if n_paired == 0:
        return zero_g, {
            "coarse_siamese_loss": zero_g.detach(),
            "coarse_siamese_paired": phi_global_a.new_zeros((), dtype=torch.float32),
        }
    loss_m = torch.stack(losses).mean()
    return loss_m, {
        "coarse_siamese_loss": loss_m.detach(),
        "coarse_siamese_paired": phi_global_a.new_tensor(n_paired / float(n_pairs), dtype=torch.float32),
    }


def distill_teacher_target(
    teacher_model,
    ct: torch.Tensor,
    phi_global: torch.Tensor,
    c_cube: torch.Tensor,
    fine_origin_cells: torch.Tensor | tuple[int, int, int] | list[int] | None,
) -> dict[str, torch.Tensor]:
    """Run frozen 2-ViT coarse-pyramid teacher's fine branch only (reusing `phi_global` & `c_cube`, zero coarse ViT)."""
    with torch.no_grad(), torch.amp.autocast(
        device_type=ct.device.type, dtype=torch.bfloat16, enabled=(ct.device.type == "cuda")
    ):
        t_out = teacher_model(
            ct,
            phi_global=phi_global.detach(),
            fine_origin_cells=fine_origin_cells,
            phase_offset=c_cube.detach(),
            return_y24=True,
        )
    return {
        "y_24": t_out["y_24"].detach(),
        "phi_96": t_out["phi_96"].detach(),
        "phi_192": t_out["phi_192"].detach(),
        "band": t_out["band"].detach(),
        "Q": t_out["Q"].detach(),
    }


def distill_2vit_loss(
    out: dict[str, torch.Tensor],
    t_out: dict[str, torch.Tensor],
    ct: torch.Tensor,
    *,
    feat_weight: float = 1.0,
    phase_weight: float = 1.0,
    band_weight: float = 1.0,
    q_weight: float = 0.5,
    beta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Dense 2-ViT -> 1-ViT distillation on `y_24`, unwrapped `phi_96`/`phi_192`, `band`, and `Q`."""
    valid_192 = (ct != 0).float()[:, None]
    v_sum = valid_192.sum().clamp_min(1.0)
    bp_t = t_out["band"].float().sigmoid().detach()
    w_192 = bp_t.square() * valid_192
    w_96 = F.avg_pool3d(w_192, 2)
    valid_24 = (F.max_pool3d(valid_192, 8) > 0.5).float()

    l_feat = (
        F.smooth_l1_loss(out["y_24"].float(), t_out["y_24"].float().detach(), beta=0.5, reduction="none")
        .mean(dim=1, keepdim=True)
        * valid_24
    ).sum() / valid_24.sum().clamp_min(1.0)

    # Detach the coarse base of `phi_96` so distillation supervises `delta_phi_48` only and cannot
    # create a runaway feedback loop into `phi_global` (which the teacher itself conditions on).
    d48_up = trilinear_upsample_3d(out["delta_phi_48"].float(), out["phi_96"].shape[2:])
    phi96_s = (out["phi_96"].float().detach() - d48_up.detach()) + d48_up
    l_p96 = (
        F.smooth_l1_loss(phi96_s, t_out["phi_96"].float().detach(), beta=beta, reduction="none")
        * w_96
    ).sum() / w_96.sum().clamp_min(1.0)
    l_p192 = (
        F.smooth_l1_loss(out["phi_192"].float(), t_out["phi_192"].float().detach(), beta=beta, reduction="none")
        * w_192
    ).sum() / w_192.sum().clamp_min(1.0)
    l_phase = l_p96 + l_p192

    l_band = (
        F.binary_cross_entropy_with_logits(out["band"].float(), bp_t, reduction="none") * valid_192
    ).sum() / v_sum

    w_q = bp_t * valid_192
    l_q = (
        F.smooth_l1_loss(out["Q"].float(), t_out["Q"].float().detach(), beta=0.10, reduction="none")
        .mean(dim=1, keepdim=True)
        * w_q
    ).sum() / w_q.sum().clamp_min(1.0)

    total = (
        float(feat_weight) * l_feat
        + float(phase_weight) * l_phase
        + float(band_weight) * l_band
        + float(q_weight) * l_q
    )
    return total, {
        "distill_feat_loss": l_feat.detach(),
        "distill_phase_loss": l_phase.detach(),
        "distill_band_loss": l_band.detach(),
        "distill_q_loss": l_q.detach(),
    }


def coarse_band_q_loss(
    out: dict[str, torch.Tensor],
    ct: torch.Tensor,
    target_band: torch.Tensor,
    code: torch.Tensor,
    target_normal_zyx: torch.Tensor,
    *,
    t_distill: dict[str, torch.Tensor] | None = None,
    distill_scale: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Supervise `band_coarse_24` and `Q_coarse_24` on the 24³ grid via 8× pooled GT (+ optional teacher)."""
    bc = out["band_coarse_24"].float()
    qc = out["Q_coarse_24"].float()
    k = int(ct.shape[-1]) // int(bc.shape[-1])

    labeled = (code != 0).float()[:, None]
    lab_24 = F.avg_pool3d(labeled, k)
    tb_24 = F.avg_pool3d((target_band.float() / 255.0)[:, None] * labeled, k) / lab_24.clamp_min(1e-6)
    wb_24 = (lab_24 > 1e-4).float()
    l_cb = (F.binary_cross_entropy_with_logits(bc, tb_24, reduction="none") * wb_24).sum() / wb_24.sum().clamp_min(1.0)

    n_valid = (target_normal_zyx.float().square().sum(dim=1, keepdim=True) > 0.25).float()
    nv_24 = F.avg_pool3d(n_valid, k)
    q_gt = normal_to_Q(target_normal_zyx)
    q_24 = F.avg_pool3d(q_gt * n_valid, k) / nv_24.clamp_min(1e-6)
    wq_24 = (nv_24 > 1e-4).float()
    l_cq = (q_frobenius_sq(qc - q_24) * wq_24[:, 0]).sum() / wq_24.sum().clamp_min(1.0)

    if t_distill is not None and float(distill_scale) > 0.0:
        ds = float(distill_scale)
        valid_192 = (ct != 0).float()[:, None]
        v_24 = F.avg_pool3d(valid_192, k)
        m_24 = (v_24 > 1e-4).float()
        bp_t = t_distill["band"].float().sigmoid().detach()
        tb_d24 = F.avg_pool3d(bp_t * valid_192, k) / v_24.clamp_min(1e-6)
        l_cb = l_cb + ds * (
            F.binary_cross_entropy_with_logits(bc, tb_d24, reduction="none") * m_24
        ).sum() / m_24.sum().clamp_min(1.0)
        wq_192 = bp_t * valid_192
        wqd_24 = F.avg_pool3d(wq_192, k)
        tq_d24 = F.avg_pool3d(t_distill["Q"].float().detach() * wq_192, k) / wqd_24.clamp_min(1e-6)
        mq_24 = (wqd_24 > 0.01).float()
        l_cq = l_cq + ds * (q_frobenius_sq(qc - tq_d24) * mq_24[:, 0]).sum() / mq_24.sum().clamp_min(1.0)

    total = l_cb + l_cq
    return total, {
        "coarse_band_loss": l_cb.detach(),
        "coarse_q_loss": l_cq.detach(),
    }


def coarse_q_loss(
    Q_coarse: torch.Tensor,
    pts: torch.Tensor,
    normals: torch.Tensor,
    valid: torch.Tensor,
    cube_idx: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Unpooled direct surface-normal supervision for `Q_coarse` at exact continuous GT sheet points.

    Trilinearly samples `Q_coarse` (`24³` inner subblock of `48³` `Q_global`) directly at the exact
    unpooled GT sheet coordinates `(pts, normals)` without any `avg_pool3d` fold smearing.
    """
    pred_q = sample_grouped_3d(Q_coarse.float(), cube_idx, pts, coord_shape=coord_shape)
    q_gt = normal_to_Q(normals.float(), channel_dim=-1)
    w = valid.float()
    err = q_frobenius_sq(pred_q - q_gt, channel_dim=-1)
    loss = (err * w).sum() / w.sum().clamp_min(1.0) + Q_coarse.float().sum() * 0.0
    return loss, {"coarse_q_loss": loss.detach()}


def coarse_int_lock_loss(
    phi_coarse: torch.Tensor,
    pts: torch.Tensor,
    valid: torch.Tensor,
    cube_idx: torch.Tensor,
    wrap_ids: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int],
    sheet_meta=None,
    beta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Lock 48³ coarse `phi_coarse` (inner subblock) onto exact integer sheet levels `k ∈ ℤ`.

    Uses the exact same `_integer_targets` + `_stable_levels` assignment as fine `surface_localization_loss`
    so certified adjacent wraps receive distinct consecutive integers while unstable patches train constancy.
    """
    center = sample_grouped_3d(phi_coarse.float(), cube_idx, pts, coord_shape=coord_shape)[..., 0]
    target, mask = _integer_targets(
        center, valid, cube_idx, wrap_ids, int(phi_coarse.shape[0]), sheet_meta=sheet_meta
    )
    membership = cube_idx[None] == torch.arange(int(phi_coarse.shape[0]), device=phi_coarse.device)[:, None]
    stable = _stable_levels(center, target, mask, membership, cube_idx, wrap_ids)
    mean = (center * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
    err = center - torch.where(stable[:, None], target, mean)
    per_pt = F.smooth_l1_loss(err, torch.zeros_like(err), beta=float(beta), reduction="none")
    sums, counts = _sheet_balanced_sums(per_pt, mask, membership)
    loss = ddp_weighted_means(sums[None], counts[None])[0] + phi_coarse[0, 0, 0, 0, 0].float() * 0.0
    with torch.no_grad():
        frac = (center - torch.round(center)).abs()
        f_sums, f_counts = _sheet_balanced_sums(frac, mask, membership)
        frac_mae = ddp_weighted_means(f_sums[None], f_counts[None])[0]
    return loss, {
        "coarse_int_lock_loss": loss.detach(),
        "coarse_int_frac_mae": frac_mae.detach(),
    }


def coarse_context_int_lock_loss(
    phi_global: torch.Tensor,
    points: torch.Tensor,
    side: int,
    *,
    beta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Smooth periodic integer locking of `phi_global` (48³) across the full 384³ context box.

    Evaluates `sin(pi * phi) / pi` (exact `phi - round(phi)` near integers, smooth C^inf everywhere)
    at all `context_q_points` GT sheet centroids across the full 2x regional volume.
    """
    b = int(phi_global.shape[0])
    coords = points[..., :3].contiguous()
    ph = sample_grouped_3d(
        phi_global.float(), torch.arange(b, device=phi_global.device), coords, coord_shape=(2 * side,) * 3
    )[..., 0]
    w = points[..., 6].float().clamp_min(0.0)
    per_err = torch.sin(math.pi * ph) / math.pi
    per_pt = F.smooth_l1_loss(per_err, torch.zeros_like(per_err), beta=float(beta), reduction="none")
    loss = (per_pt * w).sum() / w.sum().clamp_min(1.0) + phi_global.float().sum() * 0.0
    return loss, {"coarse_context_int_lock_loss": loss.detach()}


def coarse_context_q_loss(
    Q_global: torch.Tensor,
    points: torch.Tensor,
    side: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Supervise `Q_global` (48³ or 24³) across the full 2× regional box at `points: (B, P, 7)`
    (`z, y, x, nz, ny, nx, valid` in `[0, 2*side)` O_h-transformed coordinates)."""
    b = int(Q_global.shape[0])
    coords = points[..., :3].contiguous()
    pred_q = sample_grouped_3d(
        Q_global.float(), torch.arange(b, device=Q_global.device), coords, coord_shape=(2 * side,) * 3
    )
    nrm = points[..., 3:6].float()
    w = points[..., 6].float().clamp_min(0.0)
    q_gt = normal_to_Q(nrm, channel_dim=-1)
    err = q_frobenius_sq(pred_q - q_gt, channel_dim=-1)
    denom = w.sum()
    loss = (err * w).sum() / denom.clamp_min(1.0) + Q_global.float().sum() * 0.0
    return loss, {"coarse_context_q_loss": loss.detach()}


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
        if "phi_global" in out and int(out["phi_global"].shape[-1]) == 2 * (int(ct.shape[-1]) // int(cfg.get("token_patch_size", 8))):
            pg = out["phi_global"].detach().float()
            pg_lo = trilinear_upsample_3d(F.avg_pool3d(pg, 2), tuple(pg.shape[2:]))
            metrics["coarse_d48_rms"] = (pg - pg_lo).square().mean().sqrt()
    return (
        cfg["winding_weight"] * winding + cfg["placement_weight"] * place + cfg["crossing_weight"] * cross
        + cfg["integer_slope_weight"] * slope + cfg["snap_slope_weight"] * snap
    ), metrics
