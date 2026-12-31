"""Cross-crop consistency losses: shifted face EMA teacher, fine & coarse Siamese overlap, and context labels."""
from __future__ import annotations

from functools import lru_cache

import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d
from ..model import (
    apply_oh_to_Q,
    apply_oh_to_vol,
    invert_oh_to_Q,
    invert_oh_to_vol,
    sample_grouped_3d,
)
from ..neighbors import sheet_position


def uses_face_teacher(cfg):
    return bool(
        cfg.get("face_consistency_weight")
        or cfg.get("face_count_weight")
        or cfg.get("face_signed_weight")
        or cfg.get("context_winding_weight")
    )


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
    phase = _face_slice(out["phi_192"][0, 0], view, teacher=True).clone(memory_format=torch.contiguous_format)
    band = _face_slice(out["band"][0, 0], view, teacher=True).float().sigmoid()
    valid = _face_slice(view["ct"][0], view, teacher=True) != 0
    target = phase, band.square() * valid
    if not include_context:
        return target

    w = out["band"].float().sigmoid().square() * (view["ct"][:, None] != 0)
    confidence = F.avg_pool3d(w, 8)
    turns = F.avg_pool3d(w * out["phi_192"].float(), 8) / confidence.clamp_min(1.0e-8)
    return (*target, (turns[0, 0], confidence[0, 0]))


@lru_cache(maxsize=8)
def _face_partners(size, device):
    generator = torch.Generator(device="cpu").manual_seed(202632)
    order = torch.randperm(size, generator=generator, device="cpu")
    partner = torch.empty_like(order)
    partner[order] = order.roll(1)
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
    return (pair_weights * error).sum() / pair_weights.sum().clamp_min(1.0)


def context_label_loss(phi_context, pairs, side):
    """Sparse within-component spans on annotated surfaces, independent of view or winding sign."""
    batch = len(phi_context)
    samples = sample_grouped_3d(
        phi_context,
        torch.arange(batch, device=phi_context.device),
        pairs[..., :6].reshape(batch, -1, 3).contiguous(),
        coord_shape=(2 * side,) * 3,
    )
    a, b = samples.reshape(batch, -1, 2).unbind(-1)
    span = pairs[..., 6]
    valid = span >= 0
    error = ((a - b).abs() - span).abs()
    return (error * valid).sum() / valid.sum().clamp_min(1), valid.any(1).float().mean()


def _direction_loss(student, teacher, weights, shifts):
    """Use one relative sign per view, then measure signed changes along each shifted axis."""
    def centered(x):
        return x - (x * weights).sum() / weights.sum().clamp_min(1.0e-8)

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
        mid = (len(err) + 2) // 2
        outer = slice(mid, None)
        for start in (slice(2, mid), slice(mid - 1, mid)):
            pair_w = w[start] * w[outer]
            loss = (pair_w * (err[outer] - err[start]).abs()).sum() / pair_w.sum().clamp_min(1.0e-8)
            losses.append(loss)
        endpoint = w[mid] * w[-1]
        for field, spans in ((s.detach(), predicted), (t, reference)):
            spans.append((endpoint * (field[-1] - field[mid]).abs()).sum() / endpoint.sum().clamp_min(1.0e-8))
    return tuple(torch.stack(values).mean() for values in (losses, predicted, reference))


def context_winding_losses(phi_context, context_ct, view, target, *, directional):
    """Match relative turns across the shifted EMA volume, including the outer half."""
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
    """Gauge-invariant signed `(s in {+1,-1}, c)` or `(s in {+1,-1}, k in Z)` weighted Huber loss."""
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
def _outer_span_metrics(
    student: torch.Tensor, teacher: torch.Tensor, weights: torch.Tensor, shifts
) -> tuple[torch.Tensor, torch.Tensor]:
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
    w_sum = w.sum(dim=-1)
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
    position = (error * weights).sum() / weights.sum().clamp_min(1.0)
    if global_phi is None:
        return position, position.new_zeros(())

    base = trilinear_upsample_3d(global_phi[:1], phi.shape[-3:])
    base = _face_slice(base[0, 0], view, teacher=False)
    count = face_count_loss(student + (base - base.detach()), teacher, weights)
    return position, count


def face_consistency_loss(phi, ct, view, target):
    """Periodic position loss without winding supervision."""
    return face_consistency_losses(phi, ct, view, target)[0]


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
    """Run EMA fine refiner on shifted, independently O_h-rotated & CT-augmented `pair_ct`."""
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
    """Exact unwrapped overlap consistency between Student Crop A and shifted EMA Crop B."""
    zero_g = (
        out_a["phi_96"].float().sum() * 0.0
        + out_a["phi_192"].float().sum() * 0.0
        + out_a["band"].float().sum() * 0.0
    )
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
    """Signed `(s in {+1,-1}, c)` Huber consistency between Student `phi_global_a` and shifted EMA `phi_global_b`."""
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

    b_int = torch.ones((gd, gd, gd), device=phi_global_a.device, dtype=torch.float32)
    if gd >= 6 * shift_scale:
        b_int[:shift_scale, :, :] = 0.0
        b_int[-shift_scale:, :, :] = 0.0
        b_int[:, :shift_scale, :] = 0.0
        b_int[:, -shift_scale:, :] = 0.0
        b_int[:, :, :shift_scale] = 0.0
        b_int[:, :, -shift_scale:] = 0.0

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
