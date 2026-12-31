"""Unified DDP training loop for AtlasV9Model.

Key design invariants:
  - Four base parameter groups plus a separately clipped 192³ head for split supervision.
  - Zero mid-run `requires_grad` toggling: during `steps 1..backbone_warmup_delay_steps`,
    sets `lr = 0.0` AND `p.grad = None` (not `zero_()`) before `opt.step()` so AdamW keeps
    `state["step"] = 0` and applies zero decoupled weight decay.
  - Dedicated frozen `ema_model` eval copy with EMA decay warmup `min(ema, (1+step)/(10+step))`
    used for validation and optionally for multiview consistency.
  - Logs returned gradient norms per group, deduplicates val cubes before forward pass,
    skips duplicate validation rows on resume and versions the extraction score for `best.pt`.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import gc
import hashlib
import json
import math
import os
import pickle
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

from vesuvius.neural_tracing.winding_models.atlas_surface import context_metrics, losses_v15, neighbors, val_overlap, val_pairs
from vesuvius.neural_tracing.winding_models.atlas_surface.air_labels import air_background_loss, air_mask
from vesuvius.neural_tracing.winding_models.atlas_surface.ct_augmentation import NativeCTAugment
from vesuvius.neural_tracing.winding_models.atlas_surface.context_figures import save_context_figure
from vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids import (
    draw_sheet_contours_on_ax,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
    AtlasV9Dataset,
    collate_v9_batch,
    materialize_quad_targets,
    pick_best_audit_slices,
    rasterize_sheet_slice_masks_from_targets,
    save_dataset_target_audit_figure,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
    band_and_orient_loss,
    band_and_orient_sums,
    ddp_weighted_means,
    evaluate_hfiber_cube,
    evaluate_implicit_cube,
    fiber_label_loss,
    fiber_label_metrics,
    fiber_sheet_ortho_loss,
    fiber_targets,
    hfiber_supervision_loss,
    integer_crossing_slope_loss,
    multiview_consistency_loss,
    phase_crossing_loss,
    phase_geom_reg_loss,
    phase_geom_reg_sums,
    phase_gt_loss,
    precompute_uncert_pair_bounds,
    phase_monotonicity_sums,
    phase_refinement,
    band_ridge_integer_loss,
    phasor_refinement_loss,
    sheet_integer_loss,
    snap_slope_loss,
    supervised_band_positive,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    CT_NORM_MODES,
    DEFAULT_CT_NORM,
    AtlasV9Model,
    ResidualPhaseHead,
    V15,
    build_v9_model,
    align_phase_circular_3d,
    eigendecomp_Q_3x3,
    invert_oh_to_vol,
    normal_to_Q,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import (
    save_v9_flattened_sheets_figure,
)
from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d


# ---------------------------------------------------------------------------
# Schedule, EMA Warmup, Grad-None Delay & Selection Score Helpers
# ---------------------------------------------------------------------------


def compute_lr_scales(
    step: int,
    total_steps: int,
    *,
    warmup: int = 200,
    warmup_start: int = 0,
    backbone_delay: int = 300,
    backbone_ramp: int = 500,
    min_scale: float = 0.05,
    schedule: str = "cosine",
    decay_steps: int = 0,
    decay_power: float = 0.9,
) -> tuple[float, float]:
    """Return `(dec_head_scale, bb_dp_scale)` at 1-indexed `step`.

    - `schedule="cosine"`: linear warmup, then cosine decay to `min_scale` over the whole run.
    - `schedule="wsd"`: linear warmup, then constant `1.0` until `total_steps - decay_steps`,
      then cosine decay to `min_scale` over the final `decay_steps` (`decay_steps=0` stays constant).
    - `schedule="wsd_poly"`: as `wsd`, with polynomial decay `(1 - progress) ** decay_power`.
    """
    s = max(1, int(step))
    tot = max(1, int(total_steps))
    w_start = max(0, int(warmup_start))
    w = max(1, int(warmup))
    w_end = min(w_start + w, tot)
    sched = str(schedule)
    d_steps = max(0, int(decay_steps))
    decay_start = max(w_end, tot - d_steps)

    def _post_warmup(cur: int, start: int) -> float:
        if sched in ("wsd", "wsd_poly"):
            if d_steps <= 0 or cur <= decay_start:
                return 1.0
            prog = float(cur - decay_start) / float(max(tot - decay_start, 1))
        else:
            prog = float(cur - start) / float(max(tot - start, 1))
        if sched == "wsd_poly":
            return float(min_scale) + (1.0 - float(min_scale)) * (1.0 - min(1.0, prog)) ** float(decay_power)
        return float(min_scale) + (1.0 - float(min_scale)) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    if s <= w_start:
        dh_scale = 0.0
    elif s <= w_end:
        dh_scale = float(s - w_start) / float(max(1, w_end - w_start))
    else:
        dh_scale = _post_warmup(s, w_end)

    delay = max(0, int(backbone_delay))
    ramp = max(1, int(backbone_ramp))
    if s <= delay:
        bb_scale = 0.0
    elif s <= delay + ramp:
        bb_scale = float(s - delay) / float(ramp)
    else:
        bb_scale = _post_warmup(s, delay + ramp)
    return dh_scale, bb_scale


def compute_ramp_scale(step: int, start_step: int, ramp_steps: int) -> float:
    """Linear ramp from 0.0 at `step <= start_step` to 1.0 at `step >= start_step + ramp_steps`."""
    if step <= int(start_step):
        return 0.0
    if int(ramp_steps) <= 0:
        return 1.0
    return min(1.0, float(step - int(start_step)) / float(ramp_steps))


def compute_distill_scale(step: int, hold_steps: int, decay_steps: int) -> float:
    """Annealed distillation schedule: 1.0 through `hold_steps`, linear decay to 0.0 over `decay_steps`."""
    s, hold, dec = int(step), int(hold_steps), int(decay_steps)
    if s <= hold:
        return 1.0
    if dec <= 0 or s >= hold + dec:
        return 0.0
    return max(0.0, 1.0 - float(s - hold) / float(dec))


def zero_delayed_backbone_grads(opt: torch.optim.Optimizer) -> None:
    """Set `p.grad = None` (NOT `zero_()`) for any param group with `lr == 0.0`.

    Guarantees PyTorch AdamW completely skips those params during warmup delay:
    `state["step"] == 0`, `exp_avg == 0`, `exp_avg_sq == 0`, zero decoupled weight decay.
    """
    for pg in opt.param_groups:
        if float(pg["lr"]) <= 0.0:
            for p in pg["params"]:
                p.grad = None


MAX_BAD_STEPS = 20  # consecutive non-finite steps before training stops with an error


def clip_group_grads(opt: torch.optim.Optimizer, max_norm: float) -> tuple[dict[str, torch.Tensor], bool]:
    """Clip each active param group to `max_norm`; returns the pre-clip norms by group and whether all are finite.

    A NaN/Inf gradient makes its group's norm non-finite. DDP has already averaged the gradients, so every rank sees
    the same norms and takes the same decision. The check waits for the GPU once per step."""
    norms = {pg["name"]: torch.nn.utils.clip_grad_norm_(pg["params"], max_norm).detach().float()
             for pg in opt.param_groups if float(pg["lr"]) > 0.0}
    ok = bool(torch.stack([torch.isfinite(n) for n in norms.values()]).all()) if norms else True
    return norms, ok


def _disable_thp() -> None:
    """Avoid synchronous huge-page compaction in this Linux rank and its child workers."""
    if sys.platform != "linux":
        return
    import ctypes

    # PR_SET_THP_DISABLE is inherited across fork and exec. No host settings change.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(41, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"PR_SET_THP_DISABLE failed: {os.strerror(err)}")


@torch.no_grad()
def _v9_worker_init_fn(_worker_id: int) -> None:
    """Pin DataLoader worker intra-op threads to 1 so many workers never oversubscribe CPU/OpenMP."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def update_ema_model(
    ema_model: nn.Module,
    src_model: nn.Module,
    step: int,
    max_decay: float = 0.999,
) -> float:
    """Update frozen `ema_model` in-place with EMA decay warmup `min(max_decay, (1+step)/(10+step))`."""
    decay = min(float(max_decay), float(1 + int(step)) / float(10 + int(step)))
    weight = 1.0 - decay
    ema_same: list[torch.Tensor] = []
    src_same: list[torch.Tensor] = []
    for p_ema, p_src in zip(ema_model.parameters(), src_model.parameters()):
        if p_ema.dtype == p_src.dtype and p_ema.device == p_src.device:
            ema_same.append(p_ema.data)
            src_same.append(p_src.data)
        else:
            p_ema.data.lerp_(p_src.data.to(device=p_ema.device, dtype=p_ema.dtype), weight)
    if ema_same:
        torch._foreach_lerp_(ema_same, src_same, weight)
    buf_ema: list[torch.Tensor] = []
    buf_src: list[torch.Tensor] = []
    for b_ema, b_src in zip(ema_model.buffers(), src_model.buffers()):
        if b_ema.dtype == b_src.dtype and b_ema.device == b_src.device:
            buf_ema.append(b_ema.data)
            buf_src.append(b_src.data)
        else:
            b_ema.data.copy_(b_src.data)
    if buf_ema:
        torch._foreach_copy_(buf_ema, buf_src)
    return decay


def broadcast_model_state_ddp(model: nn.Module, src: int = 0) -> None:
    """Broadcast all parameters and buffers of `model` from `src` so student and EMA start identical across ranks."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p.data, src=src)
        for b in model.buffers():
            dist.broadcast(b.data, src=src)


# Bump whenever target semantics or the checkpoint selection rule changes.
SELECTION_VERSION = 3
ANCHORED_SELECTION = 4


def _resume_selection(ck: dict, version: int = SELECTION_VERSION) -> tuple[float, bool]:
    if ck.get("selection_version") != version:
        return math.inf, True
    return float(ck["best_score"]), False


def _save_checkpoint(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _link_checkpoint(src: Path, dst: Path) -> None:
    """Give a just-saved checkpoint a second name. Saves replace files, so the names never change each other."""
    tmp = dst.with_suffix(".tmp.pt")
    tmp.unlink(missing_ok=True)
    os.link(src, tmp)
    os.replace(tmp, dst)


def _group_line(label: str, vm: dict[str, float], groups: dict) -> str:
    """One line of per-group recalls; groups without two certified wraps show surface recall instead."""
    parts = []
    for name in sorted({g for names in groups.values() for g in names}):
        key = "cert_anchor_recall" if f"{name}_cert_anchor_recall" in vm else "extract_recall"
        count = sum(name in names for names in groups.values())
        parts.append(f"{name}({count}) {'anchor' if key.startswith('cert') else 'surface'}={vm.get(f'{name}_{key}', math.nan):.2%}")
    return f"[GROUPS {label}] " + " | ".join(parts)


def compute_best_selection_score(vm: dict[str, float], version: int = SELECTION_VERSION) -> float:
    """V4 ranks unique crossings at the signed certified winding. V3 retains v2 geometry weights.

    The raw single-head field is scored without any band-dependent offset.
    A continuous fit to labels (err_true_cert) is never eligible for ranking.
    """
    if version == ANCHORED_SELECTION:
        recall = vm.get("cert_anchor_recall", float("nan"))
        if not math.isfinite(recall):
            raise ValueError("Anchored selection requires validation with distinct certified levels")
        return 1. - recall
    err = vm.get("err_true", float("nan"))
    cert = vm.get("cert_extract_err", float("nan"))
    if not math.isfinite(err):
        return 999.0
    score = .5 * (err + cert) if math.isfinite(cert) else err
    recall = vm.get("gt_recall", 0.)
    score += 4.0 * (1.0 - (recall if math.isfinite(recall) else 0.))
    # Measured against annotated surfaces and known gaps, independent of band logits.
    precision = vm.get("iso_precision_sup", float("nan"))
    if math.isfinite(precision):
        score += 2.0 * (1.0 - precision)
    for key in ("wrap_count_mae", "gt_k_coll_rate"):
        value = vm.get(key, 0.)
        if math.isfinite(value):
            score += 2.0 * value
    return float(score)


def _orientation_metric(metrics: dict[str, float]) -> str:
    parts = []
    if "orient_deg_err" in metrics:
        parts.append(f" deg={metrics['orient_deg_err']:.1f}")
    if "coarse_band_dice" in metrics:
        parts.append(f" c_dice={metrics['coarse_band_dice']:.3f}")
    if "coarse_q_deg" in metrics:
        parts.append(f" c_deg={metrics['coarse_q_deg']:.1f}")
    if "coarse_int_err" in metrics:
        parts.append(f" c_int={metrics['coarse_int_err']:.3f}")
    return "".join(parts)


def _validation_line(label: str, vm: dict[str, float], score: float, version: int = SELECTION_VERSION) -> str:
    def metric(name):
        return vm.get(name, float("nan"))

    band_stats = ""
    if "band_dice" in vm:
        band_stats = (f"masked_rec={metric('masked_extract_recall'):.2%} "
                      f"masked_err={metric('masked_extract_err'):.2f}vx dice={metric('band_dice'):.3f} ")
    return (
        f"[VAL {label}] unmasked_rec={metric('extract_recall'):.2%} err={metric('extract_err'):.2f}vx "
        f"miss={metric('extract_miss_rate'):.2%} sheet_p50={metric('sheet_median_p50'):.2f}vx "
        f"sheet_p90={metric('sheet_median_p90'):.2f}vx | cert_err={metric('cert_extract_err'):.2f}vx "
        f"cert_rec={metric('cert_extract_recall'):.2%} wc_acc={metric('wrap_count_exact_acc'):.2%} "
        f"anchor_rec={metric('cert_anchor_recall'):.2%} signed_acc={metric('cert_signed_acc'):.2%} "
        f"all_ids={metric('cert_all_ids'):.2%} "
        f"wc_mae={metric('wrap_count_mae'):.3f} kcol={metric('gt_k_coll_rate'):.3%} "
        f"order_viol={metric('gt_order_viol'):.3%} iso_sup={metric('iso_precision_sup'):.3f} "
        f"sel_v{version}={score:.3f} | {band_stats}oracle={metric('err_true_cert'):.2f}vx"
        f"{_orientation_metric(vm)}"
    )


# ---------------------------------------------------------------------------
# Visualization (3x4 v9 diagnostic audit figure)
# ---------------------------------------------------------------------------


def save_v9_val_figure(
    out_path: Path,
    ct_np: np.ndarray,
    code_np: np.ndarray,
    target_band_np: np.ndarray,
    target_normal_np: np.ndarray,
    band_p_np: np.ndarray | None,
    Q_t: torch.Tensor | None,
    phi_al_np: np.ndarray,
    dp48_np: np.ndarray | None,
    dp96_np: np.ndarray | None,
    sheet_pts_np: np.ndarray,
    sheet_nrm_np: np.ndarray,
    sheet_val_np: np.ndarray,
    sheet_wid_np: np.ndarray,
    title: str,
    *,
    z_slice: int | None = None,
    y_slice: int | None = None,
    save_targets_path: Path | None = None,
    targets_title: str | None = None,
) -> tuple[int, int]:
    """Save crisp `clear_audits`-grade Prediction-vs-Target figure and optionally its
    paired 2x3 Target Audit figure (`save_targets_path`) at the exact same `(z_sl, y_sl)`.

    Row 0: Raw CT | XY and XZ with integer contours | Predicted band or GT band with contours
    Without Q, the second row shows phase, distance to integer, periodic phase and slope.
    With Q we use the following panels.
    Row 1: Q orientation (full slice without a band prediction) | GT normals | sin(2 pi phi) | |grad_vx phi|
    Row 2: Extraction phase | Q anisotropy | delta_phi_48 | delta_phi_96
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    auto_z, auto_y = pick_best_audit_slices(ct_np, code_np, sheet_pts_np, sheet_val_np, sheet_wid_np)
    z_sl = int(z_slice) if z_slice is not None else auto_z
    y_sl = int(y_slice) if y_slice is not None else auto_y

    if save_targets_path is not None:
        save_dataset_target_audit_figure(
            save_targets_path,
            {
                "ct": ct_np,
                "target_band": target_band_np,
                "code": code_np,
                "target_normal": target_normal_np,
                "sheet_pts_zyx": sheet_pts_np,
                "sheet_normals": sheet_nrm_np,
                "sheet_valid": sheet_val_np,
                "sheet_wrap_id": sheet_wid_np,
            },
            quads_by_sheet=None,
            title=targets_title,
            z_slice=z_sl,
            y_slice=y_sl,
        )

    vmin, vmax = np.percentile(ct_np, [2, 98])
    fg = ct_np > 0
    pf_fg = phi_al_np[fg]
    pf_fg = pf_fg[np.isfinite(pf_fg)]
    if pf_fg.size > 0:
        k_lo = int(math.ceil(float(np.percentile(pf_fg, 0.2))))
        k_hi = int(math.floor(float(np.percentile(pf_fg, 99.8))))
        if k_hi - k_lo + 1 > 48:
            k_med = int(round(float(np.median(pf_fg))))
            k_lo = max(k_lo, k_med - 24)
            k_hi = min(k_hi, k_lo + 47)
        levels = list(range(k_lo, k_hi + 1)) if k_hi >= k_lo else []
    else:
        levels = []
    cmap_turbo = plt.get_cmap("turbo")
    level_colors = [
        cmap_turbo(0.08 + 0.84 * i / max(len(levels) - 1, 1)) for i in range(len(levels))
    ]

    # Reconstruct crisp thin GT sheet masks directly from the exact batch tensors
    masks_xy = rasterize_sheet_slice_masks_from_targets(
        target_band_np, sheet_pts_np, sheet_nrm_np, sheet_val_np, slice_axis=0, slice_idx=z_sl
    )
    masks_xz = rasterize_sheet_slice_masks_from_targets(
        target_band_np, sheet_pts_np, sheet_nrm_np, sheet_val_np, slice_axis=1, slice_idx=y_sl
    )
    wids_list = [int(v) for v in sheet_wid_np.tolist()]

    rows = 2 if Q_t is None else 3
    fig, axes = plt.subplots(rows, 4, figsize=(22.0, 5.2 * rows))

    # Row 0: CT, integer contours and band reference.
    axes[0, 0].imshow(ct_np[z_sl], cmap="gray", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title(f"1. Raw CT ONLY (XY Z={z_sl}) — reference", fontsize=10)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(ct_np[z_sl], cmap="gray", vmin=vmin, vmax=vmax)
    if levels:
        try:
            axes[0, 1].contour(
                np.ma.masked_where(ct_np[z_sl] == 0, phi_al_np[z_sl]),
                levels=levels, colors=level_colors, linewidths=1.8, alpha=0.95,
            )
        except ValueError:
            pass
    draw_sheet_contours_on_ax(axes[0, 1], masks_xy, wids_list, lw=0.9, add_labels=True, fontsize=8.0)
    axes[0, 1].set_title(f"2. XY (Z={z_sl}): Pred phi=k + GT k badges", fontsize=10)
    axes[0, 1].axis("off")

    axes[0, 2].imshow(ct_np[:, y_sl, :], cmap="gray", vmin=vmin, vmax=vmax)
    if levels:
        try:
            axes[0, 2].contour(
                np.ma.masked_where(ct_np[:, y_sl, :] == 0, phi_al_np[:, y_sl, :]),
                levels=levels, colors=level_colors, linewidths=1.8, alpha=0.95,
            )
        except ValueError:
            pass
    draw_sheet_contours_on_ax(axes[0, 2], masks_xz, wids_list, lw=0.9, add_labels=True, fontsize=8.0)
    axes[0, 2].set_title(f"3. XZ (Y={y_sl}): Pred phi=k + GT k badges (3D)", fontsize=10)
    axes[0, 2].axis("off")

    tb_xy = target_band_np[z_sl].astype(np.float32) / 255.0
    band_image = tb_xy if band_p_np is None else band_p_np[z_sl]
    band_label = "GT band" if band_p_np is None else "Pred band_p"
    axes[0, 3].imshow(band_image, cmap="magma", vmin=0.0, vmax=1.0)
    if levels:
        try:
            axes[0, 3].contour(
                np.ma.masked_where(ct_np[z_sl] == 0, phi_al_np[z_sl]),
                levels=levels, colors="cyan", linewidths=1.1, alpha=0.9,
            )
        except ValueError:
            pass
    c3_xy = ((code_np[z_sl] == 3) & (ct_np[z_sl] > 0)).astype(np.float32)
    if c3_xy.any():
        axes[0, 3].contour(c3_xy, levels=[0.5], colors=["lime"], linewidths=1.3, linestyles="dashed")
    axes[0, 3].set_title(f"4. {band_label} + phi=k (cyan) + GT code=3 (lime)", fontsize=10)
    axes[0, 3].axis("off")

    if Q_t is None:
        plane = phi_al_np[z_sl]
        im = axes[1, 0].imshow(plane, cmap="turbo")
        fig.colorbar(im, ax=axes[1, 0], fraction=0.046)
        axes[1, 0].set_title(f"5. Phase @ Z={z_sl}", fontsize=10)
        axes[1, 0].axis("off")
        im = axes[1, 1].imshow(np.abs(plane - np.rint(plane)), cmap="magma", vmin=0, vmax=.5)
        fig.colorbar(im, ax=axes[1, 1], fraction=0.046)
        axes[1, 1].set_title("6. Distance to integer (turns)", fontsize=10)
        axes[1, 1].axis("off")
    else:
        # Row 1: Predicted and target orientation, periodic phase and gradient magnitude.
        bg_gray = np.clip((ct_np[z_sl].astype(np.float32) - vmin) / max(vmax - vmin, 1.0), 0.0, 1.0) * 0.35
        with torch.no_grad():
            Q_sl = Q_t[:, z_sl].float().cpu()  # (5, H, W)
            n_sl, aniso_sl, _, _ = eigendecomp_Q_3x3(Q_sl, channel_dim=0)
            n_sl_np = np.clip(np.abs(np.transpose(n_sl.numpy(), (1, 2, 0))), 0.0, 1.0)
            aniso_np = aniso_sl.numpy()
        if band_p_np is None:
            vis_q = n_sl_np
            q_label = "full field"
        else:
            vis_q = np.stack([bg_gray, bg_gray, bg_gray], axis=-1)
            q_ribbon = band_p_np[z_sl] > 0.25
            vis_q[q_ribbon] = n_sl_np[q_ribbon]
            q_label = "on band_p > 0.25"
        axes[1, 0].imshow(vis_q)
        axes[1, 0].set_title(f"5. Pred |eigvec(Q)| RGB (ZYX) {q_label}", fontsize=10)
        axes[1, 0].axis("off")

        gt_n_rgb = np.clip(np.abs(np.transpose(target_normal_np[:, z_sl].astype(np.float32) / 127.0, (1, 2, 0))), 0.0, 1.0)
        vis_gtn = np.stack([bg_gray, bg_gray, bg_gray], axis=-1)
        vis_gtn[tb_xy > 0.33] = gt_n_rgb[tb_xy > 0.33]
        axes[1, 1].imshow(vis_gtn)
        axes[1, 1].set_title("6. GT |target_normal| RGB (ZYX) on d1 < 2 vx", fontsize=10)
        axes[1, 1].axis("off")

    axes[1, 2].imshow(np.sin(2.0 * np.pi * phi_al_np[z_sl]), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axes[1, 2].set_title(f"7. sin(2 pi phi) @ Z={z_sl}", fontsize=10)
    axes[1, 2].axis("off")

    gz, gy, gx = np.gradient(phi_al_np)
    gmag = np.sqrt(gz * gz + gy * gy + gx * gx)
    im_gm = axes[1, 3].imshow(gmag[z_sl], cmap="plasma", vmin=0.0, vmax=0.20)
    fig.colorbar(im_gm, ax=axes[1, 3], fraction=0.046)
    axes[1, 3].set_title(f"8. |grad_vx phi| @ Z={z_sl} (stall <0.025)", fontsize=10)
    axes[1, 3].axis("off")

    if Q_t is not None:
        # Row 2: Aligned phase phi, Q anisotropy, delta_phi_48, delta_phi_96
        im_ph = axes[2, 0].imshow(phi_al_np[z_sl], cmap="turbo")
        fig.colorbar(im_ph, ax=axes[2, 0], fraction=0.046)
        axes[2, 0].set_title(f"9. Phase phi @ Z={z_sl} (monotonicity check)", fontsize=10)
        axes[2, 0].axis("off")

        im_an = axes[2, 1].imshow(aniso_np, cmap="viridis", vmin=0.0, vmax=1.0)
        fig.colorbar(im_an, ax=axes[2, 1], fraction=0.046)
        axes[2, 1].set_title(f"10. Q anisotropy (lam1 - lam2) @ Z={z_sl}", fontsize=10)
        axes[2, 1].axis("off")

        if dp48_np is None or dp96_np is None:
            plane = phi_al_np[z_sl]
            panels = (
                (np.abs(plane - np.rint(plane)), "11. Distance to integer (turns)", 0.5),
                (np.hypot(*np.gradient(plane)), "12. In-plane slope (turns/voxel)", 0.2),
            )
            for ax, (values, label, vmax) in zip(axes[2, 2:], panels):
                im = ax.imshow(values, cmap="magma", vmin=0, vmax=vmax)
                fig.colorbar(im, ax=ax, fraction=0.046)
                ax.set_title(label, fontsize=10)
                ax.axis("off")
        else:
            z48 = min(dp48_np.shape[0] - 1, max(0, int(round(z_sl * dp48_np.shape[0] / max(ct_np.shape[0], 1)))))
            lim48 = max(0.05, float(np.percentile(np.abs(dp48_np), 99.5)))
            im_48 = axes[2, 2].imshow(dp48_np[z48], cmap="RdBu_r", vmin=-lim48, vmax=lim48)
            fig.colorbar(im_48, ax=axes[2, 2], fraction=0.046)
            axes[2, 2].set_title(f"11. delta_phi_48 (rms={float(np.sqrt(np.mean(dp48_np**2))):.3f})", fontsize=10)
            axes[2, 2].axis("off")

            z96 = min(dp96_np.shape[0] - 1, max(0, int(round(z_sl * dp96_np.shape[0] / max(ct_np.shape[0], 1)))))
            lim96 = max(0.05, float(np.percentile(np.abs(dp96_np), 99.5)))
            im_96 = axes[2, 3].imshow(dp96_np[z96], cmap="RdBu_r", vmin=-lim96, vmax=lim96)
            fig.colorbar(im_96, ax=axes[2, 3], fraction=0.046)
            axes[2, 3].set_title(f"12. delta_phi_96 (rms={float(np.sqrt(np.mean(dp96_np**2))):.3f})", fontsize=10)
            axes[2, 3].axis("off")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return z_sl, y_sl


def save_v9_multiview_audit_figure(
    out_path: Path,
    ct1_np: np.ndarray,
    ct2_np: np.ndarray,
    phi1_96_t: torch.Tensor,
    phi2_96_t: torch.Tensor,
    shift_zyx: torch.Tensor,
    flips2: torch.Tensor,
    perm2: torch.Tensor,
    title: str,
) -> None:
    """Save a crisp 1x4 multiview geometry & phase-consistency audit on a training pair:
      [0] View 1 CT on overlap | [1] View 2 invert_oh(CT) on overlap |
      [2] |CT1 - invert_oh(CT2)| (must be CT-aug-only, zero edge shift!) |
      [3] |phi1 - align(phi2)| error map on overlap
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    flips_t = tuple(bool(x) for x in flips2.tolist())
    perm_t = tuple(int(x) for x in perm2.tolist())
    sz, sy, sx = (int(x) for x in shift_zyx.tolist())

    ct2_al = invert_oh_to_vol(torch.from_numpy(ct2_np), flips_t, perm_t).numpy()
    s = int(ct1_np.shape[0])
    s1_z, s2_z = slice(max(0, sz), min(s, s + sz)), slice(max(0, -sz), min(s, s - sz))
    s1_y, s2_y = slice(max(0, sy), min(s, s + sy)), slice(max(0, -sy), min(s, s - sy))
    s1_x, s2_x = slice(max(0, sx), min(s, s + sx)), slice(max(0, -sx), min(s, s - sx))

    c1_ov = ct1_np[s1_z, s1_y, s1_x]
    c2_ov = ct2_al[s2_z, s2_y, s2_x]
    if min(c1_ov.shape) < 8:
        return

    # Align phi2_96 into view-1 overlap and compute best sign + offset residual
    p1 = phi1_96_t[0, 0].detach().float().cpu()
    p2 = invert_oh_to_vol(phi2_96_t[0, 0].detach().float().cpu(), flips_t, perm_t)
    s96 = int(p1.shape[0])
    hz, hy, hx = sz // 2, sy // 2, sx // 2
    p1_ov = p1[max(0, hz) : min(s96, s96 + hz), max(0, hy) : min(s96, s96 + hy), max(0, hx) : min(s96, s96 + hx)].numpy()
    p2_ov = p2[max(0, -hz) : min(s96, s96 - hz), max(0, -hy) : min(s96, s96 - hy), max(0, -hx) : min(s96, s96 - hx)].numpy()
    if p1_ov.shape != p2_ov.shape or p1_ov.size == 0:
        return
    d_pos = p1_ov - p2_ov
    d_neg = p1_ov + p2_ov
    r_pos = np.abs(d_pos - np.median(d_pos))
    r_neg = np.abs(d_neg - np.median(d_neg))
    err_phi = r_pos if float(r_pos.mean()) <= float(r_neg.mean()) else r_neg

    z_c = c1_ov.shape[0] // 2
    z_p = err_phi.shape[0] // 2
    vmin, vmax = np.percentile(c1_ov, [2, 98])
    ct_diff = np.abs(c1_ov[z_c].astype(np.float32) - c2_ov[z_c].astype(np.float32))

    fig, axes = plt.subplots(1, 4, figsize=(21.0, 5.2))
    axes[0].imshow(c1_ov[z_c], cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"1. View 1 CT overlap (Z={z_c}, shift={sz,sy,sx})", fontsize=9.5)
    axes[0].axis("off")

    axes[1].imshow(c2_ov[z_c], cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"2. View 2 inv_oh(CT) (flips={flips_t}, perm={perm_t})", fontsize=9.5)
    axes[1].axis("off")

    im_d = axes[2].imshow(ct_diff, cmap="inferno", vmin=0.0, vmax=max(40.0, float(np.percentile(ct_diff, 98))))
    fig.colorbar(im_d, ax=axes[2], fraction=0.046)
    axes[2].set_title(f"3. |CT1 - inv_oh(CT2)| (mean={float(ct_diff.mean()):.1f}, zero edge shift!)", fontsize=9.5)
    axes[2].axis("off")

    im_e = axes[3].imshow(err_phi[z_p], cmap="plasma", vmin=0.0, vmax=0.5)
    fig.colorbar(im_e, ax=axes[3], fraction=0.046)
    axes[3].set_title(f"4. |phi1 - align(phi2)| (mae={float(err_phi.mean()):.3f} wraps)", fontsize=9.5)
    axes[3].axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


@torch.no_grad()
def fiber_audit_slices(
    fiber_pred: torch.Tensor, fiber_code: torch.Tensor, z_slice: int, y_slice: int, flips, perm, thin: dict | None = None,
    *, slab: int = 4,
) -> dict[str, dict[str, np.ndarray]]:
    """The two audit planes (XY at z_slice, XZ at y_slice) of one cube's fibre prediction (12, Z, Y, X) and of its
    training targets, built from the label code (4, Z, Y, X) in 3D exactly as the loss builds them (`fiber_targets`,
    with the sample's O_h `flips`/`perm` and the `thin` settings): pred, t_h, t_v (presence targets), w_h, w_v (label
    probabilities, the fibre bodies), axis (3, ...) and ignore (unlabelled, or a dropped line piece of either family).
    Presence (targets, ignore, predicted P) also comes as `*_proj`: the maximum over the slab of +-`slab` voxels around
    the plane, since a 1-voxel centre line seldom stays within one slice."""
    dev = fiber_pred.device
    t = fiber_targets(fiber_code.to(dev)[None], [list(flips)], [list(perm)], thin)
    t = {k: v[0] for k, v in t.items()}
    t["ignore"] = ~(t["valid_h"] & t["valid_v"])
    t["pred"] = fiber_pred.float()
    t["p_pred"] = fiber_pred[:2].float().sigmoid()
    keys = ("pred", "t_h", "t_v", "w_h", "w_v", "axis", "ignore")
    proj = ("t_h", "t_v", "ignore", "p_pred")
    z, y = int(z_slice), int(y_slice)
    zs = slice(max(z - slab, 0), z + slab + 1)
    ys = slice(max(y - slab, 0), y + slab + 1)
    out = {
        "xy": {k: t[k][..., z, :, :].float().cpu().numpy() for k in keys},
        "xz": {k: t[k][..., :, y, :].float().cpu().numpy() for k in keys},
    }
    for k in proj:
        out["xy"][f"{k}_proj"] = t[k][..., zs, :, :].float().amax(dim=-3).cpu().numpy()
        out["xz"][f"{k}_proj"] = t[k][..., :, ys, :].float().amax(dim=-2).cpu().numpy()
    out["slab"] = int(slab)
    return out


def save_fiber_figure(
    out_path: Path,
    ct_np: np.ndarray,
    slices: dict[str, dict[str, np.ndarray]],
    title: str,
    *,
    z_slice: int,
    y_slice: int,
) -> None:
    """Fibre head audit from `fiber_audit_slices`, one row per plane (XY at z_slice, XZ at y_slice):
    CT | presence targets H (magenta) / V (green), ignored voxels grey | predicted P(H) / P(V) | label axis over the
    fibre bodies | predicted axis. Axis panels colour the axis of the more likely family by |component|
    (R = crop z, G = y, B = x), brightness = that family's probability."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vmin, vmax = np.percentile(ct_np, [2, 98])
    fig, axs = plt.subplots(2, 5, figsize=(26, 10.8))
    slab = int(slices.get("slab", 0))
    for r, (plane, sl, ct_sl) in enumerate((
        ("xy", int(z_slice), ct_np[int(z_slice)]),
        ("xz", int(y_slice), ct_np[:, int(y_slice)]),
    )):
        d = {k: torch.from_numpy(v) for k, v in slices[plane].items()}
        pred = d["pred"]
        p_h, p_v = pred[0].sigmoid(), pred[1].sigmoid()
        ax_h, _, _, _ = eigendecomp_Q_3x3(pred[2:7], channel_dim=0)
        ax_v, _, _, _ = eigendecomp_Q_3x3(pred[7:12], channel_dim=0)

        def presence_rgba(ph: torch.Tensor, pv: torch.Tensor, ignore: torch.Tensor | None, alpha: float) -> np.ndarray:
            ph, pv = ph.numpy().clip(0, 1), pv.numpy().clip(0, 1)
            rgba = np.zeros((*ph.shape, 4), dtype=np.float32)
            rgba[..., 0] = ph
            rgba[..., 1] = pv
            rgba[..., 2] = ph
            rgba[..., 3] = alpha * np.maximum(ph, pv)
            if ignore is not None:
                rgba[ignore.numpy() > 0.5] = (0.6, 0.6, 0.6, 0.8)
            return rgba

        def axis_rgb(ph: torch.Tensor, pv: torch.Tensor, a_h: torch.Tensor, a_v: torch.Tensor) -> np.ndarray:
            a = torch.where((ph >= pv).unsqueeze(0), a_h, a_v).abs()
            p = torch.maximum(ph, pv).clamp(0, 1)
            return np.moveaxis((a * p.unsqueeze(0)).numpy(), 0, -1).clip(0, 1)

        n_ign = float(d["ignore"].mean())
        proj_note = f", max over +-{slab} slices" if slab else ""
        name = f"{plane.upper()} {'z' if plane == 'xy' else 'y'}={sl}"
        axs[r, 0].imshow(ct_sl, cmap="gray", vmin=vmin, vmax=vmax)
        axs[r, 0].set_title(f"CT {name}")
        axs[r, 1].imshow(ct_sl, cmap="gray", vmin=vmin, vmax=vmax)
        axs[r, 1].imshow(presence_rgba(d["t_h_proj"], d["t_v_proj"], d["ignore_proj"], 0.95))
        axs[r, 1].set_title(f"Target H magenta / V green{proj_note}; grey ignored ({n_ign:.2%})")
        axs[r, 2].imshow(ct_sl, cmap="gray", vmin=vmin, vmax=vmax)
        axs[r, 2].imshow(presence_rgba(d["p_pred_proj"][0], d["p_pred_proj"][1], None, 0.75))
        axs[r, 2].set_title(f"Predicted P(H) magenta / P(V) green{proj_note}")
        axs[r, 3].imshow(axis_rgb(d["w_h"], d["w_v"], d["axis"], d["axis"]))
        axs[r, 3].set_title("Label axis on fibre bodies |z,y,x| -> RGB")
        axs[r, 4].imshow(axis_rgb(p_h, p_v, ax_h, ax_v))
        axs[r, 4].set_title("Predicted axis (likelier family) |z,y,x| -> RGB")
        for a in axs[r]:
            a.set_xticks([])
            a.set_yticks([])
            a.title.set_fontsize(10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


def fiber_thin_kwargs(cfg: dict) -> dict | None:
    """`fiber_labels.thin_fiber_mask` settings when the config trains on thinned fibre centre lines, else None."""
    if not bool(cfg.get("fiber_thin", False)):
        return None
    return {
        "sigma": float(cfg.get("fiber_thin_sigma", 2.0)),
        "half_width": float(cfg.get("fiber_thin_half_width", 0.6)),
        "min_voxels": int(cfg.get("fiber_thin_min_voxels", 5)),
        "heat_sigma": float(cfg.get("fiber_thin_heat_sigma", 0.0)),
        "tent": float(cfg.get("fiber_thin_tent", 0.0)),
    }


def _fiber_metric_text(m: dict) -> str:
    keys = ("fiber_dice_h", "fiber_dice_v", "fiber_body_dice_h", "fiber_body_dice_v",
            "fiber_axis_deg_h", "fiber_axis_deg_v", "fiber_ridge_prec_h",
            "fiber_ridge_prec_v", "fiber_ridge_rec_h", "fiber_ridge_rec_v")
    return " | " + " ".join(f"{k[6:]}={m[k]:.2f}" for k in keys if k in m) if any(k in m for k in keys) else ""


def _audit_delta(out, index, key):
    if key not in out:
        return None
    return out[key][index, 0].detach().float().cpu().numpy()


def _audit_phase(out: dict[str, torch.Tensor], index: int, band_p: torch.Tensor | None) -> torch.Tensor:
    if "phi_192" in out:
        return out["phi_192"][index:index + 1]
    up = trilinear_upsample_3d(out["phi_96"][index:index + 1].float(), band_p.shape[-3:])
    return align_phase_circular_3d(up, band_p)[0]


def _context_kwargs(batch, device, indices=slice(None)):
    if "context_ct" not in batch:
        return {}
    kw = {"context_ct": batch["context_ct"][indices].to(device, non_blocking=True)}
    if "fine_origin_cells" in batch:
        kw["fine_origin_cells"] = batch["fine_origin_cells"][indices].to(device, non_blocking=True)
    return kw


@torch.no_grad()
def _log_train_batch_audit(
    model: nn.Module,
    ema_model: nn.Module,
    batch: dict,
    device: torch.device,
    vis_dir: Path,
    step: int,
    *,
    multiview_only: bool = False,
    context_figures: bool = False,
    fiber_thin: dict | None = None,
) -> None:
    """Save crisp human-verifiable TRAINING batch target + prediction (+ multiview) audits on rank 0."""
    b_size = int(batch["ct"].shape[0])
    # Pick the batch item with the most certified wraps (fallback to 0)
    best_ci, best_nc = 0, -1
    for ci in range(b_size):
        sel_c = batch["sheet_cube_idx"] == ci
        wids = batch["sheet_wrap_id"][sel_c].tolist()
        nc = len({int(v) for v in wids if int(v) >= 0})
        if nc > best_nc:
            best_nc, best_ci = nc, ci
    if multiview_only and bool(batch["mv_has_pair"].item()):
        best_ci = int(batch["mv_cube_idx"].item())

    ct_pick = batch["ct"][best_ci : best_ci + 1].to(device, non_blocking=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        inputs = _context_kwargs(batch, device, slice(best_ci, best_ci + 1))
        if context_figures and not multiview_only:
            inputs["predict_context"] = True
        out = model(ct_pick, **inputs)
    band_p = out["band"].sigmoid() if "band" in out else None
    bp_i = band_p[0, 0].detach().float().cpu().numpy() if band_p is not None else None
    phi_al = _audit_phase(out, 0, band_p)

    scr = str(batch["scroll"][best_ci])
    lx, ly, lz = batch["low_xyz"][best_ci].tolist()
    sel = batch["sheet_cube_idx"] == best_ci
    s_wid_np = batch["sheet_wrap_id"][sel].numpy()
    cert_ks = sorted({int(v) for v in s_wid_np.tolist() if int(v) >= 0})

    if not multiview_only:
        z_sl, y_sl = save_v9_val_figure(
            vis_dir / f"train_{step:06d}_{scr}_z{lz}_preds.png",
            batch["ct"][best_ci].cpu().numpy(),
            batch["code"][best_ci].cpu().numpy(),
            batch["target_band"][best_ci].cpu().numpy(),
            batch["target_normal"][best_ci].cpu().numpy(),
            bp_i,
            out["Q"][0].detach().float() if "Q" in out else None,
            phi_al[0, 0].detach().float().cpu().numpy(),
            _audit_delta(out, 0, "delta_phi_48"),
            _audit_delta(out, 0, "delta_phi_96"),
            batch["sheet_pts_zyx"][sel].numpy(),
            batch["sheet_normals"][sel].numpy(),
            batch["sheet_valid"][sel].numpy(),
            s_wid_np,
            f"TRAIN Step {step} Preds vs Aug Targets | {scr} ({lx},{ly},{lz}) | certified k={cert_ks}",
            save_targets_path=vis_dir / f"train_{step:06d}_{scr}_z{lz}_targets.png",
            targets_title=f"TRAIN Step {step} Augmented Target Audit (O_h + CT aug) | {scr} ({lx},{ly},{lz}) | k={cert_ks}",
        )
        if "phi_context" in out or "phi_global" in out:
            phi_ctx_t = out["phi_context"] if "phi_context" in out else out["phi_global"]
            foc = batch["fine_origin_cells"][best_ci].tolist() if "fine_origin_cells" in batch else None
            ctx_kw: dict = {"fine_origin_cells": foc} if foc is not None else {}
            if "band_global" in out and "Q_global" in out:
                ctx_kw["band_context"] = out["band_global"][0, 0].detach().float().sigmoid().cpu().numpy()
                ctx_kw["Q_context"] = out["Q_global"][0].detach().float().cpu().numpy()
            res_txt = ""
            if "phi_coarse_24" in out:
                d48_r = float(out["delta_phi_48"][0].detach().float().square().mean().sqrt())
                if "delta_phi_24" in out:
                    d24_r = float(out["delta_phi_24"][0].detach().float().square().mean().sqrt())
                    res_txt = f"   /   d24={d24_r:.3f} d48={d48_r:.3f}"
                else:
                    res_txt = f"   /   d48={d48_r:.3f}"
                if foc is not None:
                    res_txt += f" ori={tuple(foc)}"
            save_context_figure(
                vis_dir / f"train_{step:06d}_{scr}_z{lz}_context.png",
                batch["ct"][best_ci].cpu().numpy(), phi_al[0, 0].detach().float().cpu().numpy(),
                batch["context_ct"][best_ci].cpu().numpy(), phi_ctx_t[0, 0].detach().float().cpu().numpy(),
                f"TRAIN   /   Step {step:,}   /   {scr}   ({lx}, {ly}, {lz}){res_txt}", z_sl, y_sl,
                **ctx_kw)
        if "fiber" in out and "fiber_code" in batch:
            save_fiber_figure(
                vis_dir / f"train_{step:06d}_{scr}_z{lz}_fibers.png",
                batch["ct"][best_ci].cpu().numpy(),
                fiber_audit_slices(
                    out["fiber"][0], batch["fiber_code"][best_ci], z_sl, y_sl,
                    batch["fiber_flips"][best_ci].tolist(), batch["fiber_perm"][best_ci].tolist(), fiber_thin,
                ),
                f"TRAIN Step {step} Fibres | {scr} ({lx},{ly},{lz}) | O_h perm {batch['fiber_perm'][best_ci].tolist()}",
                z_slice=z_sl,
                y_slice=y_sl,
            )

    if not getattr(model, "geometry_v15", False) and bool(batch["mv_has_pair"].item()):
        mv_ci = int(batch["mv_cube_idx"].item())
        ct1_t = batch["ct"][mv_ci : mv_ci + 1].to(device, non_blocking=True)
        mv_ct_t = batch["mv_ct_pair"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            p1_96 = out["phi_96"][0:1] if mv_ci == best_ci else model(ct1_t, phase_only=True)["phi_96"]
            p2_96 = ema_model(mv_ct_t, phase_only=True)["phi_96"]
        mv_scr = str(batch["scroll"][mv_ci])
        mlx, mly, mlz = batch["low_xyz"][mv_ci].tolist()
        save_v9_multiview_audit_figure(
            vis_dir / f"train_{step:06d}_{mv_scr}_z{mlz}_multiview.png",
            batch["ct"][mv_ci].numpy(),
            batch["mv_ct_pair"][0].numpy(),
            p1_96,
            p2_96,
            batch["mv_shift_zyx"],
            batch["mv_flips2"],
            batch["mv_perm2"],
            f"TRAIN Step {step} Multiview Alignment & Phase Audit | {mv_scr} ({mlx},{mly},{mlz})",
        )


# ---------------------------------------------------------------------------
# DDP Forward Wrapper & Validation Loop
# ---------------------------------------------------------------------------


class _V9TrainStepModule(nn.Module):
    """Single-forward DDP wrapper for the shared geometry targets and versioned phase objectives."""

    def __init__(self, model: AtlasV9Model, *, compile_loss: bool = False):
        super().__init__()
        self.model = model
        self._compile_loss = bool(compile_loss)
        self._band_orient_sums = (
            torch.compile(band_and_orient_sums) if compile_loss else band_and_orient_sums
        )
        self._mono_sums = torch.compile(phase_monotonicity_sums) if compile_loss else phase_monotonicity_sums
        self._mono_sums_96 = torch.compile(phase_monotonicity_sums) if compile_loss else phase_monotonicity_sums
        self._geom_reg_sums = torch.compile(phase_geom_reg_sums) if compile_loss else phase_geom_reg_sums
        self._int_slope_96 = (
            torch.compile(integer_crossing_slope_loss) if compile_loss else integer_crossing_slope_loss
        )
        self._int_slope_192 = (
            torch.compile(integer_crossing_slope_loss) if compile_loss else integer_crossing_slope_loss
        )
        self._band_ridge_int = (
            torch.compile(band_ridge_integer_loss) if compile_loss else band_ridge_integer_loss
        )
        self._snap_slope = torch.compile(snap_slope_loss) if compile_loss else snap_slope_loss
        self._fiber_ortho = (
            torch.compile(fiber_sheet_ortho_loss) if compile_loss else fiber_sheet_ortho_loss
        )

    def _air_loss(self, out: dict, batch: dict, code: torch.Tensor, target_band: torch.Tensor, cfg: dict
                  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Air (`air_labels.air_mask`) as background for the sheet band and for H/V fibre presence and body."""
        dev, weight = code.device, float(cfg["air_weight"])
        labelled = (code == 1) | (code == 2)
        fib = batch["fiber_code"][:, :2].to(dev, non_blocking=True) != 255 if "fiber_code" in batch else None
        near = labelled | fib.any(1) if fib is not None else labelled
        ct, fiber_p = batch["air_ct"].to(dev, non_blocking=True), batch["air_fiber_p"].to(dev, non_blocking=True)
        air = torch.stack([air_mask(ct[b], fiber_p[b], batch["air_levels"][b], near[b]) for b in range(ct.shape[0])])
        n_air = air.sum().clamp_min(1)

        def mean_p(logits: torch.Tensor) -> torch.Tensor:
            return (logits.detach().float().sigmoid() * air[:, None]).sum() / (n_air * logits.shape[1])

        # Total weight of each crop's band labels, as in `band_and_orient_sums`.
        t = target_band.float() / 255.0
        w = torch.where(code == 2, 1.0 + (float(cfg["band_sep_weight"]) - 1.0) * (1.0 - t).square(), 0.0)
        w = w + (code == 1).float() + float(cfg["band_bg_weight"]) * (code == 3).float()
        l_band = air_background_loss(out["band"], air & (code == 0), w.sum(dim=(1, 2, 3))[:, None], weight)  # 3 = already bg
        total = float(cfg["band_loss_weight"]) * l_band
        m = {"air_share": air.float().mean(), "air_band_loss": l_band.detach(), "air_band_p": mean_p(out["band"])}
        if "fiber" in out and fib is not None and float(cfg["fiber_loss_weight"]) > 0.0:
            n_fib = fib.sum(dim=(2, 3, 4)).float()
            l_fib = float(cfg["fiber_bce_weight"]) * air_background_loss(out["fiber"][:, :2], air, n_fib, weight)
            if out["fiber"].shape[1] >= 14 and float(cfg["fiber_body_weight"]) > 0.0:
                l_fib = l_fib + float(cfg["fiber_body_weight"]) * air_background_loss(
                    out["fiber"][:, 12:14], air, n_fib, weight)
            total = total + float(cfg["fiber_loss_weight"]) * l_fib
            m.update(air_fiber_loss=l_fib.detach(), air_fiber_p=mean_p(out["fiber"][:, :2]))
        return total, m

    def forward(
        self,
        batch: dict,
        device: torch.device,
        cfg: dict,
        *,
        band_guided_scale: float = 1.0,
        mv_scale: float = 1.0,
        winding_aux_scale: float = 1.0,
        context_supervision_scale: float = 1.0,
        fine_scale: float = 1.0,
        ema_model: AtlasV9Model | None = None,
        ema_coarse_fn=None,
        distill_teacher: AtlasV9Model | None = None,
        distill_scale: float = 0.0,
        run_siamese: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if "ct_aug_plan" in batch:
            raise RuntimeError("Apply the deferred CT augmentation before passing the batch to the student")
        ct = batch["ct"].to(device, non_blocking=True)
        pseudo_loss_w = float(cfg.get("pseudo_loss_weight", 1.0))
        use_pseudo_w = (
            pseudo_loss_w != 1.0
            and (bool(cfg.get("densified_manifest")) or bool(cfg.get("pseudo_manifests")))
        )
        p_vox = batch["pseudo_voxel"].to(device, non_blocking=True) if (use_pseudo_w and "pseudo_voxel" in batch) else None
        s_weights = None
        sheet_meta_all = None
        sheet_meta_in = None
        c_shape = (int(ct.shape[1]), int(ct.shape[2]), int(ct.shape[3]))

        pts_src = batch["sheet_pts_zyx"]
        nrm_src = batch["sheet_normals"]
        val_src = batch["sheet_valid"]
        cidx_src = batch["sheet_cube_idx"]
        wid_src = batch["sheet_wrap_id"]
        uncert_pair_bounds = None
        # Extract sheet metadata and conservative pair bounds before GPU work.
        if not cidx_src.is_cuda:
            cidx_cpu = cidx_src.tolist()
            wid_cpu = wid_src.tolist()
            vcnt_cpu = val_src.sum(dim=1).tolist()
            sw_cpu = (
                [pseudo_loss_w if p else 1.0 for p in batch["sheet_is_pseudo"].tolist()]
                if (use_pseudo_w and "sheet_is_pseudo" in batch)
                else None
            )
            sheet_meta_all = (cidx_cpu, wid_cpu, vcnt_cpu, sw_cpu)
            hi_cpu = torch.tensor([c_shape[0] - 1, c_shape[1] - 1, c_shape[2] - 1], dtype=pts_src.dtype)
            in_cpu = val_src & ((pts_src >= 0) & (pts_src <= hi_cpu)).all(dim=-1)
            sheet_meta_in = (cidx_cpu, wid_cpu, in_cpu.sum(dim=1).tolist(), sw_cpu)
            uncert_pair_bounds = precompute_uncert_pair_bounds(
                pts_src, nrm_src, val_src, sheet_meta_all, int(ct.shape[0]),
                max_uncert_pair_dist_vx=50. * cfg.get("geometry_scale", 1.),
            )
        s_pts = pts_src.to(device, non_blocking=True)
        s_val = val_src.to(device, non_blocking=True)
        s_cidx = cidx_src.to(device, non_blocking=True)
        s_wid = wid_src.to(device, non_blocking=True)
        if use_pseudo_w and "sheet_is_pseudo" in batch:
            s_weights = torch.where(
                batch["sheet_is_pseudo"].to(device, non_blocking=True),
                pseudo_loss_w,
                1.0,
            ).to(torch.float32)
        s_nrm = nrm_src.to(device, non_blocking=True)
        sheets = (s_pts, s_nrm, s_val, s_cidx, s_wid)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")), \
                torch.profiler.record_function("atlas/model_forward"):
            if cfg.get("architecture") == V15:
                view = batch.get("face_teacher")
                is_coarse_2x = bool(cfg.get("coarse_pyramid_2x") or cfg.get("coarse_unet_2x"))
                predict_context = bool(
                    not is_coarse_2x and (cfg.get("context_winding_weight") or cfg.get("context_label_weight"))
                )
                target = (losses_v15.face_target(ema_model, view, include_context=bool(cfg.get("context_winding_weight")))
                          if view is not None else None)
                condition = neighbors.training_condition(batch, ct, ema_model)
                context = _context_kwargs(batch, device)
                if predict_context:
                    context["predict_context"] = True
                use_distill = (
                    distill_teacher is not None
                    and float(cfg.get("distill_weight", 0.)) * float(distill_scale) > 0.0
                )
                if use_distill:
                    context["return_y24"] = True
                out = self.model(ct, neighbor=condition, **context)
            else:
                use_distill = False
                out = self.model(ct)

        # Run the no-grad teachers before the dense losses allocate their
        # saved tensors. Only small detached target dicts survive.
        out_b = None
        if (run_siamese and cfg.get("architecture") == V15 and float(cfg.get("siamese_overlap_weight", 0.)) > 0.
                and "pair_ct" in batch):
            out_b = losses_v15.siamese_pair_target(
                ema_model, out["phi_global"], out["c_cube"], batch, device,
                band_global_a=out.get("band_global"), Q_global_a=out.get("Q_global"),
            )
        phi_global_b = None
        if (run_siamese and cfg.get("architecture") == V15 and float(cfg.get("coarse_siamese_weight", 0.)) > 0.
                and "coarse_pair_ct" in batch):
            c_fn = ema_coarse_fn if ema_coarse_fn is not None else ema_model.predict_coarse
            phi_global_b = losses_v15.coarse_siamese_target(c_fn, batch, device)
        t_distill = None
        if use_distill:
            t_distill = losses_v15.distill_teacher_target(
                distill_teacher, ct, out["phi_global"], out["c_cube"], context.get("fine_origin_cells")
            )

        t_norm = batch["target_normal"].to(device, non_blocking=True)
        t_band = batch["target_band"].to(device, non_blocking=True)
        code = batch["code"].to(device, non_blocking=True)
        l_band, l_orient, m_bo = band_and_orient_loss(
            out["band"], out["Q"], t_band, code, t_norm,
            sums_fn=self._band_orient_sums,
            separation_weight=float(cfg.get("band_sep_weight", 10.0)),
            background_weight=float(cfg.get("band_bg_weight", 0.15)),
            band_pos_weight=float(cfg.get("band_pos_weight", 1.0)),
            pseudo_voxel=p_vox,
            pseudo_weight=pseudo_loss_w if p_vox is not None else 1.0,
        )
        if cfg.get("architecture") == V15:
            geom, metrics = losses_v15.geometry_loss(
                out, ct, code, sheets, sheet_meta_in, uncert_pair_bounds, cfg,
                slope_fn=self._int_slope_192, snap_fn=self._snap_slope,
            )
            total = cfg["band_weight"] * l_band + cfg["orientation_weight"] * l_orient + geom
            if losses_v15.uses_face_teacher(cfg):
                count_weight = cfg.get("face_count_weight", 0.) * mv_scale * winding_aux_scale
                signed_face_weight = cfg.get("face_signed_weight", 0.) * mv_scale
                face_loss = count_loss = signed_face_loss = total.new_zeros(())
                if target is not None:
                    if cfg.get("face_consistency_weight") or count_weight:
                        face_loss, count_loss = losses_v15.face_consistency_losses(
                            out["phi_192"], ct, view, target, global_phi=out["phi_96"] if count_weight else None)
                    if cfg.get("face_signed_weight"):
                        signed_face_loss = losses_v15.face_signed_loss(
                            out["phi_192"], ct, view, target, global_phi=out["phi_96"])
                weight = cfg["face_consistency_weight"] * mv_scale
                if cfg.get("face_consistency_weight"):
                    total = total + weight * face_loss
                metrics.update(face_loss=face_loss.detach(), face_weight=total.new_tensor(weight),
                               face_paired=total.new_tensor(float(target is not None)))
                if cfg.get("face_signed_weight"):
                    total = total + signed_face_weight * signed_face_loss
                    metrics.update(face_signed_loss=signed_face_loss.detach(),
                                   face_signed_weight=total.new_tensor(signed_face_weight))
                if cfg.get("face_count_weight"):
                    total = total + count_weight * count_loss
                    metrics.update(face_count_loss=count_loss.detach(), face_count_weight=total.new_tensor(count_weight))
                if predict_context:
                    use_signed_ctx = bool(cfg.get("context_signed_loss", False))
                    if cfg.get("context_winding_weight"):
                        context_weight = cfg["context_winding_weight"] * mv_scale * winding_aux_scale
                        directional = bool(cfg.get("context_direction_weight"))
                        if use_signed_ctx:
                            if target is not None:
                                context_loss, predicted, reference = losses_v15.context_signed_winding_losses(
                                    out["phi_context"], context["context_ct"], view, target[2])
                            else:
                                context_loss = out["phi_context"].sum() * 0.
                                predicted = reference = context_loss.detach()
                            total = total + context_weight * context_loss
                            diagonal = view is not None and sum(map(abs, losses_v15._shifts(view))) > 1
                            metrics.update(context_winding_loss=context_loss.detach(),
                                           context_winding_weight=total.new_tensor(context_weight),
                                           outer_pred=predicted.detach(), outer_ref=reference.detach(),
                                           face_diagonal=total.new_tensor(float(diagonal)))
                        else:
                            if target is not None:
                                context_loss, direction = losses_v15.context_winding_losses(
                                    out["phi_context"], context["context_ct"], view, target[2], directional=directional)
                            else:
                                context_loss = out["phi_context"].sum() * 0.
                                direction = (context_loss,) * 3
                            total = total + context_weight * context_loss
                            metrics.update(context_winding_loss=context_loss.detach(),
                                           context_winding_weight=total.new_tensor(context_weight))
                            if directional:
                                direction_loss, predicted, reference = direction
                                dw = cfg["context_direction_weight"] * context_supervision_scale
                                total = total + dw * direction_loss
                                diagonal = view is not None and sum(map(abs, losses_v15._shifts(view))) > 1
                                metrics.update(context_direction_loss=direction_loss.detach(),
                                               context_direction_weight=total.new_tensor(dw),
                                               outer_pred=predicted.detach(), outer_ref=reference.detach(),
                                               face_diagonal=total.new_tensor(float(diagonal)))
            if cfg.get("context_label_weight"):
                phi_ctx_field = out["phi_global"] if "phi_global" in out else out["phi_context"]
                lw = cfg["context_label_weight"] * context_supervision_scale
                if bool(cfg.get("context_signed_loss", False)):
                    label_loss, coverage = losses_v15.context_signed_label_loss(
                        phi_ctx_field, batch["context_points"].to(device, non_blocking=True), ct.shape[-1])
                else:
                    label_loss, coverage = losses_v15.context_label_loss(
                        phi_ctx_field, batch["context_pairs"].to(device, non_blocking=True), ct.shape[-1])
                total = total + lw * label_loss
                metrics.update(context_label_loss=label_loss.detach(),
                               context_label_weight=total.new_tensor(lw), context_labeled=coverage)
            if out_b is not None:
                siam_w = float(cfg["siamese_overlap_weight"]) * mv_scale
                siam_loss, sm = losses_v15.siamese_overlap_loss(
                    out, out_b, ct, batch["pair_ct"].to(device, non_blocking=True), batch,
                    band_weight=float(cfg.get("siamese_band_weight", 0.25)),
                    coarse_cell_vx=2 * int(cfg.get("token_patch_size", 8)),
                )
                total = total + siam_w * siam_loss
                metrics.update(sm)
                metrics["siamese_overlap_weight"] = total.new_tensor(siam_w)
            if phi_global_b is not None:
                csiam_w = float(cfg["coarse_siamese_weight"]) * mv_scale
                csiam_loss, csm = losses_v15.coarse_siamese_loss(
                    out["phi_global"], phi_global_b, context["context_ct"],
                    batch["coarse_pair_ct"].to(device, non_blocking=True), batch,
                    coarse_cell_vx=2 * int(cfg.get("token_patch_size", 8)),
                )
                total = total + csiam_w * csiam_loss
                metrics.update(csm)
                metrics["coarse_siamese_weight"] = total.new_tensor(csiam_w)
            if t_distill is not None:
                dist_w = float(cfg["distill_weight"]) * float(distill_scale)
                dist_loss, dm = losses_v15.distill_2vit_loss(
                    out, t_distill, ct,
                    feat_weight=float(cfg.get("distill_feat_weight", 1.0)),
                    phase_weight=float(cfg.get("distill_phase_weight", 1.0)),
                    band_weight=float(cfg.get("distill_band_weight", 1.0)),
                    q_weight=float(cfg.get("distill_q_weight", 0.5)),
                )
                total = total + dist_w * dist_loss
                metrics.update(dm)
                metrics["distill_weight"] = total.new_tensor(dist_w)
            if (bool(cfg.get("coarse_band_q", False)) or bool(cfg.get("coarse_48_heads", False))) and float(cfg.get("coarse_band_q_weight", 0.0)) > 0.0:
                cbq_loss, cbqm = losses_v15.coarse_band_q_loss(
                    out, ct, t_band, code, t_norm,
                    t_distill=t_distill,
                    distill_scale=(float(cfg.get("distill_weight", 0.0)) * float(distill_scale)),
                )
                total = total + float(cfg["coarse_band_q_weight"]) * cbq_loss
                metrics.update(cbqm)
            if (bool(cfg.get("coarse_48_heads", False)) or bool(cfg.get("coarse_band_q", False))) and float(cfg.get("coarse_q_weight", 0.0)) > 0.0 and "Q_coarse_24" in out:
                cq_loss, cqm = losses_v15.coarse_q_loss(
                    out["Q_coarse_24"], *sheets[:4], coord_shape=tuple(int(v) for v in ct.shape[-3:]),
                )
                total = total + float(cfg["coarse_q_weight"]) * cq_loss
                metrics.update(cqm)
            if bool(cfg.get("coarse_48_heads", False)) and float(cfg.get("coarse_int_lock_weight", 0.0)) > 0.0 and "phi_coarse_24" in out:
                cil_loss, cilm = losses_v15.coarse_int_lock_loss(
                    out["phi_coarse_24"], sheets[0], sheets[2], sheets[3], sheets[4],
                    coord_shape=tuple(int(v) for v in ct.shape[-3:]), sheet_meta=sheet_meta_in,
                )
                total = total + float(cfg["coarse_int_lock_weight"]) * cil_loss
                metrics.update(cilm)
            if (bool(cfg.get("coarse_band_q", False)) or bool(cfg.get("coarse_48_heads", False))) and float(cfg.get("coarse_context_q_weight", 0.0)) > 0.0 and "context_q_points" in batch:
                ccq_loss, ccqm = losses_v15.coarse_context_q_loss(
                    out["Q_global"], batch["context_q_points"].to(device, non_blocking=True), ct.shape[-1],
                )
                total = total + float(cfg["coarse_context_q_weight"]) * ccq_loss
                metrics.update(ccqm)
            if bool(cfg.get("coarse_48_heads", False)) and float(cfg.get("coarse_context_int_lock_weight", 0.0)) > 0.0 and "context_q_points" in batch and "phi_global" in out:
                ccil_loss, ccilm = losses_v15.coarse_context_int_lock_loss(
                    out["phi_global"], batch["context_q_points"].to(device, non_blocking=True), ct.shape[-1],
                )
                total = total + float(cfg["coarse_context_int_lock_weight"]) * ccil_loss
                metrics.update(ccilm)
            if t_distill is not None:
                del t_distill
            seam = neighbors.overlap_loss(out["phi_192"], condition)
            metrics["overlap_loss"] = seam.detach()
            metrics["conditioned"] = condition[:, 2].flatten(1).amax(1).mean()
            return total + cfg["overlap_weight"] * seam, {**m_bo, **metrics}

        band_p = out["band"].sigmoid()
        auxiliary = (
            float(cfg.get("band_loss_weight", 1.5)) * l_band
            + float(cfg.get("orient_loss_weight", 2.0)) * l_orient
        )

        m_air: dict[str, torch.Tensor] = {}
        if "air_ct" in batch:
            l_air, m_air = self._air_loss(out, batch, code, t_band, cfg)
            auxiliary = auxiliary + l_air

        fine_residual = phase_refinement(out["delta_phi_48"], out["delta_phi_96"], None)
        coarse_weight = (1 - fine_scale) * cfg["phase_deep_sup_weight"] + fine_scale * cfg["phase_deep_sup_final"]
        l_phase_gt, m_pgt = phase_gt_loss(
            out["phi_96"], out["phi_24_c"], *sheets,
            coord_shape=c_shape,
            beta=0.10,
            localization_weight=fine_scale * cfg["phase_localization_weight"],
            fractional_weight=fine_scale * cfg["phase_fractional_weight"],
            deep_sup_weight=coarse_weight,
            fine_residual=fine_residual,
            phi_192=None,
            sheet_weights=s_weights,
            sheet_meta=sheet_meta_all,
            uncert_pair_bounds=uncert_pair_bounds,
        )

        l_geom, m_geom = phase_geom_reg_loss(
            out["phi_96"],
            out.get("delta_phi_48"),
            out.get("delta_phi_96"),
            out["Q"],
            band_p,
            ct,
            d2_weight=float(cfg.get("phase_d2_weight", 0.15)),
            pyr_res_weight=(1 - fine_scale) * cfg["phase_pyr_res_weight"] + fine_scale * cfg["phase_pyr_res_final"],
            tan_weight=float(cfg.get("phase_tan_weight", 0.50)),
            gfloor_weight=float(cfg.get("phase_gfloor_weight", 0.30)),
            airgap_laplacian_weight=float(cfg.get("phase_airgap_laplacian_weight", 0.0)),
            macro_mono_weight=float(cfg.get("phase_macro_mono_weight", 0.0)),
            macro_mono_rel_margin=float(cfg.get("phasor_mono_rel_margin", 0.05)),
            macro_mono_local_weight=float(cfg.get("phasor_mono_local_weight", 0.005)),
            band_guided_scale=band_guided_scale,
            h_vx=2.0,
            sums_fn=self._geom_reg_sums,
        )

        # Synchronized 1-pair/batch independent-O_h + even-shift frozen ema_model consistency
        eff_mv_w = float(cfg.get("multiview_loss_weight", 0.50)) * float(mv_scale)
        if eff_mv_w > 0.0 and ema_model is not None and bool(batch["mv_has_pair"].item()):
            mv_ci = int(batch["mv_cube_idx"].item())
            mv_ct = batch["mv_ct_pair"].to(device, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                phi2_96 = ema_model(mv_ct, phase_only=True)["phi_96"].detach()
            l_mv, m_mv = multiview_consistency_loss(
                out["phi_96"][mv_ci : mv_ci + 1],
                phi2_96,
                ct[mv_ci : mv_ci + 1],
                mv_ct,
                batch["mv_shift_zyx"],
                batch["mv_flips2"],
                batch["mv_perm2"],
                beta=0.10,
            )
        elif eff_mv_w > 0:
            l_mv = out["phi_96"].sum() * 0.0
            m_mv = {"mv_loss": l_mv.detach(), "mv_mae": out["phi_96"].new_full((), float("nan"))}
        else:
            l_mv = out["phi_96"].new_zeros(())
            m_mv = {}

        if eff_mv_w > 0:
            valid_mv = torch.isfinite(m_mv["mv_mae"]).float()
            l_mv = ddp_weighted_means(l_mv, valid_mv)

        total = (
            auxiliary
            + float(cfg.get("phase_gt_loss_weight", 2.0)) * l_phase_gt
            + l_geom
            + eff_mv_w * l_mv
            + 0.0 * out["phi_96"].sum()
        )
        crossing_weight = float(cfg.get("phase_crossing_weight", 0.0))
        if crossing_weight:
            up = trilinear_upsample_3d(out["phi_96"].float(), c_shape)
            aligned, _, _ = align_phase_circular_3d(up, band_p)
            crossing, metrics = phase_crossing_loss(
                aligned, out["phi_24_c"], *sheets,
                sheet_weights=s_weights, sheet_meta=sheet_meta_in,
            )
            m_pgt.update(metrics)
            total = total + crossing_weight * crossing
        if "phasor_delta_96" in out:
            l_phasor, m_phasor = phasor_refinement_loss(
                out["base_96"],
                out["phasor_delta_96"],
                s_pts,
                s_val,
                s_cidx,
                s_wid,
                ct,
                Q_pred=out["Q"],
                band_p=band_p,
                phasor_grid=int(cfg["pooled_phasor_grid"]),
                d2_weight=float(cfg["phasor_d2_weight"]),
                airgap_d2_boost=float(cfg.get("phasor_airgap_d2_boost", 3.0)),
                tan_weight=float(cfg.get("phasor_tan_weight", 0.0)) * float(band_guided_scale),
                mono_weight=float(cfg["phasor_mono_weight"]),
                mono_rel_margin=float(cfg.get("phasor_mono_rel_margin", 0.05)),
                mono_local_weight=float(cfg.get("phasor_mono_local_weight", 0.005)),
                sheet_weights=s_weights,
                sheet_meta=sheet_meta_in,
            )
            total = total + float(cfg["phasor_loss_weight"]) * l_phasor
            m_pgt.update(m_phasor)
        mono_weight = float(cfg.get("phase_monotonicity_weight", 0.0))
        if "phasor_delta_96" in out and mono_weight:
            base = out.get("base_192")
            if base is None:
                base = trilinear_upsample_3d(out["phi_96"].detach(), c_shape)
            means = ddp_weighted_means(*self._mono_sums(
                base[:, 0], out["phi_192"][:, 0], ct, cfg["phase_monotonicity_margin"],
            ))
            mono, reversal = means[:2].unbind()
            m_pgt["mono192"] = mono.detach()
            m_pgt["reverse192"] = reversal.detach()
            total = total + mono_weight * mono
        coarse_mono_weight = float(cfg.get("phase_coarse_mono_weight", 0.0))
        if coarse_mono_weight > 0.0 and "phi_24_c" in out:
            c_margin = float(cfg.get("phase_coarse_mono_margin", 0.015))
            c24_96 = trilinear_upsample_3d(out["phi_24_c"].detach(), out["phi_96"].shape[-3:])
            ct_96 = (-torch.nn.functional.max_pool3d(-((ct > 0).float()[:, None]), 2, 2))[:, 0] > 0.5
            cm96 = ddp_weighted_means(*self._mono_sums_96(
                c24_96[:, 0], out["phi_96"][:, 0], ct_96, c_margin, h_vx=2.0
            ))
            c_mono96, c_rev96 = cm96[:2].unbind()
            m_pgt["c_mono96"] = c_mono96.detach()
            m_pgt["c_rev96"] = c_rev96.detach()
            total = total + coarse_mono_weight * c_mono96
            if "phi_192" in out:
                c24_192 = trilinear_upsample_3d(out["phi_24_c"].detach(), c_shape)
                cm192 = ddp_weighted_means(*self._mono_sums(
                    c24_192[:, 0], out["phi_192"][:, 0], ct, c_margin
                ))
                c_mono192, c_rev192 = cm192[:2].unbind()
                m_pgt["c_mono192"] = c_mono192.detach()
                m_pgt["c_rev192"] = c_rev192.detach()
                total = total + coarse_mono_weight * c_mono192
        hf_weight = float(cfg.get("hfiber_loss_weight", 0.0))
        if hf_weight > 0.0:
            hf_pts = batch.get("hfiber_pts_zyx")
            if hf_pts is None:
                hf_pts = torch.zeros((0, 48, 3), dtype=torch.float32)
                hf_tan = torch.zeros((0, 48, 3), dtype=torch.float32)
                hf_val = torch.zeros((0, 48), dtype=torch.bool)
                hf_cidx = torch.zeros((0,), dtype=torch.long)
            else:
                hf_tan = batch["hfiber_tangents"]
                hf_val = batch["hfiber_valid"]
                hf_cidx = batch["hfiber_cube_idx"]
            l_hf, m_hf = hfiber_supervision_loss(
                out["phi_96"],
                out["band"],
                out["Q"],
                hf_pts,
                hf_tan,
                hf_val,
                hf_cidx,
                coord_shape=c_shape,
                phi_192=out.get("phi_192"),
                const_weight=float(cfg.get("hfiber_const_weight", 1.0)),
                int_weight=float(cfg.get("hfiber_int_weight", 0.5)),
                int_on_phi96=bool(cfg.get("hfiber_int_on_phi96", False)),
                band_weight=float(cfg.get("hfiber_band_weight", 0.25)),
                tan_weight=float(cfg.get("hfiber_tan_weight", 0.25)),
                beta=float(cfg.get("hfiber_beta", 0.10)),
            )
            total = total + hf_weight * l_hf
            m_pgt.update(m_hf)
        fiber_weight = float(cfg.get("fiber_loss_weight", 0.0))
        if fiber_weight > 0.0 and "fiber" in out:
            if "fiber_code" in batch:
                with torch.profiler.record_function("atlas/fiber_loss"):
                    l_fib, m_fib = fiber_label_loss(
                        out["fiber"],
                        batch["fiber_code"].to(device, non_blocking=True),
                        batch["fiber_flips"],
                        batch["fiber_perm"],
                        bce_weight=float(cfg.get("fiber_bce_weight", 1.0)),
                        dice_weight=float(cfg.get("fiber_dice_weight", 1.0)),
                        dir_weight=float(cfg.get("fiber_dir_weight", 1.0)),
                        pos_weight_max=float(cfg.get("fiber_bce_pos_weight_max", 1.0)),
                        fg_weight=float(cfg.get("fiber_fg_weight", 0.0)),
                        body_weight=float(cfg.get("fiber_body_weight", 0.0)),
                        body_dice_weight=float(cfg.get("fiber_body_dice_weight", 0.5)),
                        thin=fiber_thin_kwargs(cfg),
                        presence_loss=str(cfg.get("fiber_presence_loss", "bce")),
                        compile_terms=self._compile_loss,
                    )
                    m_pgt.update(m_fib)
            else:
                l_fib = 0.0 * out["fiber"].float().sum()  # keeps the head in the graph for DDP
            total = total + fiber_weight * l_fib
        fiber_ortho_weight = float(cfg.get("fiber_ortho_weight", 0.0))
        if fiber_ortho_weight > 0.0 and "fiber" in out:
            l_fo, m_fo = self._fiber_ortho(out["Q"], out["fiber"], band_p, ct)
            total = total + fiber_ortho_weight * l_fo
            m_pgt.update(m_fo)
        int_slope_weight = float(cfg.get("phase_int_slope_weight", 0.0))
        if int_slope_weight > 0.0:
            # One slope floor where integer levels pass, on the base phase and on the final phase.
            int_slope_floor = float(cfg.get("phase_int_slope_floor", 0.012))
            l_int_slope, flat_96 = self._int_slope_96(out["phi_96"], ct, floor_vx=int_slope_floor)
            m_geom["int_slope_flat96"] = flat_96
            if out.get("phi_192") is not None:
                l_int_slope_192, flat_192 = self._int_slope_192(out["phi_192"], ct, floor_vx=int_slope_floor)
                l_int_slope = l_int_slope + l_int_slope_192
                m_geom["int_slope_flat192"] = flat_192
            total = total + int_slope_weight * l_int_slope
            m_geom["int_slope_loss"] = l_int_slope.detach()
        sheet_int_weight = float(cfg.get("sheet_int_192_weight", 0.0))
        if sheet_int_weight > 0.0 and out.get("phi_192") is not None:
            l_sheet_int, m_sheet_int = sheet_integer_loss(
                out["phi_192"], s_cidx, s_pts, s_val, coord_shape=c_shape, sheet_weights=s_weights
            )
            total = total + sheet_int_weight * l_sheet_int
            m_pgt.update(m_sheet_int)
            m_pgt["sheet_int_loss"] = l_sheet_int.detach()
        gt192_weight = float(cfg.get("phase_gt_192_weight", 0.0))
        if gt192_weight > 0.0 and out.get("phi_192") is not None:
            # The labelled phase loss again, on the final 192^3 phase in its direct mode: sheets with known wrap ids
            # share one integer offset (so a sheet one wrap off is pulled back), the others go to their nearest integer.
            l_gt192, m_gt192 = phase_gt_loss(
                out["phi_96"], out["phi_24_c"], *sheets,
                coord_shape=c_shape,
                beta=0.10,
                fractional_weight=fine_scale * cfg["phase_fractional_weight"],
                deep_sup_weight=0.0,
                phi_192=out["phi_192"],
                sheet_weights=s_weights,
                sheet_meta=sheet_meta_all,
                uncert_pair_bounds=uncert_pair_bounds,
            )
            total = total + gt192_weight * l_gt192
            m_pgt.update({f"g192_{k}": v for k, v in m_gt192.items()})
        ridge_weight = float(cfg.get("band_ridge_int_weight", 0.0))
        if ridge_weight > 0.0 and out.get("phi_192") is not None:
            l_ridge, m_ridge = self._band_ridge_int(out["phi_192"], band_p, ct)
            total = total + ridge_weight * l_ridge
            m_pgt.update(m_ridge)
            m_pgt["ridge_int_loss"] = l_ridge.detach()
        if "snap_192" in out:
            m_pgt["snap_rms"] = out["snap_192"].detach().float().pow(2).mean().sqrt()
            snap_slope_weight = float(cfg.get("snap_slope_weight", 0.0))
            if snap_slope_weight > 0.0:
                l_ss, m_ss = self._snap_slope(out["snap_192"], out["phi_192_pre_snap"], ct, ratio=float(cfg.get("snap_slope_ratio", 0.3)))
                total = total + snap_slope_weight * l_ss
                m_pgt.update(m_ss)
                m_pgt["snap_slope_loss"] = l_ss.detach()
        m_pgt.update(m_air)
        m_all: dict[str, torch.Tensor] = {}
        for md in (m_bo, m_pgt, m_geom, m_mv):
            m_all.update(md)
        m_all["fine_rms"] = fine_residual.detach().square().mean().sqrt()
        return total, m_all


def render_val_figures(job: dict) -> None:
    """Render one validation cube's figures from CPU data (see `_val_figure_job`)."""
    if "pair" in job:
        val_pairs.save_pair_figure(**job["pair"])
        return
    vis_dir, place = job["vis_dir"], job["place"]
    stem = f"val_{job['step']:06d}_{job['label']}_{place}"
    tgt_path = vis_dir / f"val_targets_{job['label']}_{place}.png"
    z_sl, y_sl = save_v9_val_figure(vis_dir / f"{stem}_preds.png", *job["preds_args"],
                                 save_targets_path=None if tgt_path.exists() else tgt_path,
                                 targets_title=job["targets_title"])
    if job.get("context") is not None:
        save_context_figure(vis_dir / f"{stem}_context.png", *job["context"], z_sl, y_sl, **job.get("context_kw", {}))
    save_v9_flattened_sheets_figure(vis_dir / f"{stem}_sheets.png", *job["sheets_args"],
                                    band_p_np=job["band_p"], z_slice=z_sl)
    if job["fiber"] is not None:
        *fiber_args, z, y = job["fiber"]
        save_fiber_figure(vis_dir / f"{stem}_fibers.png", *fiber_args, z_slice=z, y_slice=y)


def _start_val_figures(job: dict, path: Path) -> subprocess.Popen:
    """Render `job` in a separate CPU process, so that the GPUs do not wait for matplotlib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(job, f, protocol=pickle.HIGHEST_PROTOCOL)
    return subprocess.Popen(
        [sys.executable, "-m", "vesuvius.neural_tracing.winding_models.atlas_surface.render_val_figures", str(path)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )


def _val_figure_job(vis_dir: Path, step: int, batch: dict, ci: int, sel, out: dict, out_i: int,
                    bp_i, q_i, cube_m: dict, fiber_thin: dict | None) -> dict:
    """Copy to the CPU everything the figures of one validation cube need."""
    lx, ly, lz = batch["low_xyz"][ci].tolist()
    scr, src = str(batch["scroll"][ci]), str(batch["val_source"][ci])
    where = f"{scr} ({lx},{ly},{lz}) [{src}]"
    ct, code = batch["ct"][ci].numpy(), batch["code"][ci].numpy()
    s_pts, s_nrm = batch["sheet_pts_zyx"][sel].numpy(), batch["sheet_normals"][sel].numpy()
    s_val, s_wid = batch["sheet_valid"][sel].numpy(), batch["sheet_wrap_id"][sel].numpy()
    band_p = bp_i[0].detach().float().cpu().numpy() if bp_i is not None else None
    phi_al = _audit_phase(out, out_i, bp_i[None] if bp_i is not None else None)[0, 0].detach().float().cpu().numpy()
    fiber = None
    if "fiber" in out and "fiber_code" in batch:
        fz, fy = pick_best_audit_slices(ct, code, s_pts, s_val, s_wid)
        slices = fiber_audit_slices(out["fiber"][out_i], batch["fiber_code"][ci], fz, fy,
                                    batch["fiber_flips"][ci].tolist(), batch["fiber_perm"][ci].tolist(), fiber_thin)
        fiber = (ct, slices, f"VAL Step {step} Fibres | {where}{_fiber_metric_text(cube_m)}", fz, fy)
    certified = sorted({int(v) for v in s_wid.tolist() if int(v) >= 0})
    phi_ctx_val = out.get("phi_context", out.get("phi_global"))
    ctx_val_kw: dict = {}
    if phi_ctx_val is not None and ("Q_global" in out or "band_global" in out):
        if "band_global" in out:
            ctx_val_kw["band_context"] = out["band_global"][out_i, 0].detach().float().sigmoid().cpu().numpy()
        if "Q_global" in out:
            ctx_val_kw["Q_context"] = out["Q_global"][out_i].detach().float().cpu().numpy()
        c_parts = []
        if "coarse_band_dice" in cube_m:
            c_parts.append(f"c_dice={cube_m['coarse_band_dice']:.3f}")
        if "coarse_q_deg" in cube_m:
            c_parts.append(f"c_deg={cube_m['coarse_q_deg']:.1f}°")
        if "coarse_int_err" in cube_m:
            c_parts.append(f"c_int={cube_m['coarse_int_err']:.3f}")
        if c_parts:
            ctx_val_kw["coarse_metrics_text"] = "  ".join(c_parts)
    return {
        "vis_dir": vis_dir, "step": step, "place": f"{scr}_z{lz}",
        "preds_args": (
            ct, code, batch["target_band"][ci].numpy(),
            batch["target_normal"][ci].numpy(), band_p, q_i.detach().float().cpu() if q_i is not None else None,
            phi_al, _audit_delta(out, out_i, "delta_phi_48"), _audit_delta(out, out_i, "delta_phi_96"),
            s_pts, s_nrm, s_val, s_wid,
            f"VAL Step {step} Preds vs Targets | {where} | cert={cube_m['cert_extract_err']:.2f}vx "
            f"wc_acc={cube_m['wrap_count_exact_acc']:.2f} "
            f"iso_p={cube_m['iso_precision_sup']:.2f}{_orientation_metric(cube_m)}",
        ),
        "targets_title": f"VAL Target Audit | {where} | certified k={certified}",
        "sheets_args": (ct, phi_al, f"VAL Step {step} Flattened Sheets | {where}"),
        "context": (ct, phi_al, batch["context_ct"][ci].numpy(),
                    phi_ctx_val[out_i, 0].detach().float().cpu().numpy(),
                    f"VAL   /   Step {step:,}   /   {where}"
                    + (f"   /   d24={cube_m['delta_24_rms']:.3f} d48={cube_m['delta_48_rms']:.3f}"
                       if "delta_24_rms" in cube_m
                       else (f"   /   d48={cube_m['delta_48_rms']:.3f}" if "delta_48_rms" in cube_m else "")))
                   if phi_ctx_val is not None else None,
        "context_kw": ctx_val_kw,
        "band_p": band_p,
        "fiber": fiber,
    }


def pick_val_figures(windows: list[dict], names: list[str], n_fixed: int, n_rotating: int, turn: int,
                     seed: int = 0) -> dict[tuple[str, tuple[int, int, int]], str]:
    """Choose the validation windows to draw: `{(scroll, low_xyz): file label}`.

    The first `n_fixed` windows with two or more certified wraps are drawn every time. The others take turns in a fixed
    shuffled order, `n_rotating` per validation, so each is drawn once before any repeats.
    """
    keys = [
        (names[int(w["scroll_idx"])], tuple(int(v) for v in w["low_xyz"])) for w in windows
        if len({int(k) for k in (w.get("wrap_ids") or {}).values() if int(k) >= 0}) >= 2
    ]
    keys = list(dict.fromkeys(keys))
    picked = {key: f"cube{i}" for i, key in enumerate(keys[:n_fixed])}
    rest = keys[n_fixed:]
    order = np.random.default_rng(seed).permutation(len(rest))
    for i in range(min(n_rotating, len(rest))):
        key = rest[order[(turn * n_rotating + i) % len(rest)]]
        picked[key] = f"other{i}_x{key[1][0]}_y{key[1][1]}"
    return picked


def context_indices(windows, names, count, side_groups):
    """A fixed, shuffled subset of unique certified windows, excluding auxiliary holdouts."""
    candidates = [w for w in windows if not side_groups.intersection(w.get("val_groups") or ())]
    keys = pick_val_figures(candidates, names, 0, count, turn=0)
    indices = []
    for i, w in enumerate(windows):
        key = (names[int(w["scroll_idx"])], tuple(w["low_xyz"]))
        if keys.pop(key, None) is not None:
            indices.append(i)
    return indices


@torch.no_grad()
def run_validation(
    ema_model: AtlasV9Model,
    val_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    step: int,
    *,
    max_batches: int = 64,
    n_vis_cubes: int = 4,
    ema_compiled: nn.Module | None = None,
    compiled_batch_sizes: tuple[int, ...] = (),
    monotonicity_margin: float | None = None,
    is_ddp: bool = False,
    is_main: bool = True,
    fiber_thin: dict | None = None,
    figure_procs: list | None = None,
    figure_labels: dict | None = None,
    cube_groups: dict | None = None,
    side_groups: frozenset = frozenset(),
    pairs: dict | None = None,
    pair_labels: dict | None = None,
    report_half_tolerance: bool = False,
    context_probe: bool = False,
    context_figures: bool = False,
    context_preview_dir: Path | None = None,
) -> dict[str, float]:
    """Run deduplicated uncheatable validation on frozen `ema_model` (optionally DDP-sharded) and save visual figures.

    Per-cube metrics go to `out_dir/val_cubes/<step>.json`. With a `figure_procs` list the figures render in separate
    processes, which are appended to it; otherwise they render before this returns. `figure_labels` (see
    `pick_val_figures`) names the cubes to draw, on whichever rank holds them; without it rank 0 draws its first
    `n_vis_cubes`. The cubes in `pairs` (see `val_pairs`) are predicted again given their neighbour, and those named in
    `pair_labels` drawn.

    `cube_groups` maps `(scroll, low_xyz)` to names such as `curved`; each name also gets its own
    `<name>_cert_anchor_recall` and `<name>_extract_recall`. Cubes of a group in `side_groups` count only towards those
    two, so they never affect the selection score.
    """
    ema_model.eval()
    if ema_compiled is not None:
        ema_compiled.eval()
    vis_dir = out_dir / "vis_val"
    vis_done = 0
    fallback_vis_jobs: list[dict] = []

    def _figures(job: dict, label: str) -> None:
        job["label"] = label
        if figure_procs is None:
            render_val_figures(job)
        else:
            figure_procs.append(_start_val_figures(job, vis_dir / f".job_{step:06d}_{label}.pkl"))

    seen_cubes: set[tuple[str, tuple[int, int, int]]] = set()
    local_records: list[tuple[tuple[str, tuple[int, int, int]], float, float, dict[str, float], list[float]]] = []

    def _predictions():
        """Yield `(batch, kept cubes, their keys, ct, model output)`, with the next batch already running on the GPU.

        Scoring waits for results cube by cube, so the consumer runs on its own CUDA stream between yields.
        """
        cuda = device.type == "cuda"
        model_stream = torch.cuda.current_stream(device) if cuda else None
        score_stream = torch.cuda.Stream(device, priority=-1) if cuda else None
        ready = None

        def _hand_over(item: tuple) -> tuple:
            if cuda:
                torch.cuda.set_stream(score_stream)
                score_stream.wait_event(item[-1])
            return item[:-1]

        def _take_back() -> None:
            if cuda:
                score_stream.synchronize()  # before the yielded tensors can be freed and reused
                torch.cuda.set_stream(model_stream)

        try:
            for b_idx, batch in enumerate(val_loader):
                if b_idx >= int(max_batches):
                    break
                # Deduplicate fallback val cubes BEFORE forward pass!
                keep_ci: list[int] = []
                keep_keys: list[tuple[str, tuple[int, int, int]]] = []
                for ci in range(int(batch["ct"].shape[0])):
                    ckey = (str(batch["scroll"][ci]), tuple(int(v) for v in batch["low_xyz"][ci].tolist()))
                    if ckey not in seen_cubes:
                        seen_cubes.add(ckey)
                        keep_ci.append(ci)
                        keep_keys.append(ckey)
                if not keep_ci:
                    continue

                ct_all = batch["ct"][keep_ci].to(device, non_blocking=True)
                infer_mod = (
                    ema_compiled
                    if (ema_compiled is not None and len(keep_ci) in compiled_batch_sizes)
                    else ema_model
                )
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cuda):
                    inputs = _context_kwargs(batch, device, keep_ci)
                    if context_probe:
                        if context_preview_dir is not None and is_main and b_idx == 0:
                            inputs["predict_context"] = True
                        out = context_metrics.paired_forward(ema_model, ct_all, **inputs)
                    else:
                        # Coarse pyramid / coarse unet already return phi_global/band_global/Q_global in out,
                        # so skip predict_context=True to avoid triggering a second torch.compile graph on Val 1.
                        has_native_coarse = bool(
                            getattr(ema_model, "coarse_pyramid_2x", False)
                            or getattr(ema_model, "coarse_unet_2x", False)
                        )
                        if (
                            context_figures
                            and not has_native_coarse
                            and (infer_mod is ema_compiled or figure_labels is None
                                 or any(k in figure_labels for k in keep_keys))
                        ):
                            inputs["predict_context"] = True
                        out = infer_mod(ct_all, **inputs)
                started = (batch, keep_ci, keep_keys, ct_all, out, model_stream.record_event() if cuda else None)
                if ready is not None:
                    yield _hand_over(ready)
                    _take_back()
                ready = started
            if ready is not None:
                yield _hand_over(ready)
                _take_back()
        finally:
            if cuda:
                torch.cuda.set_stream(model_stream)

    for batch, keep_ci, keep_keys, ct_all, out in _predictions():
        band_p_all = out["band"].sigmoid() if "band" in out else None

        for out_i, ci in enumerate(keep_ci):
            t_band = batch["target_band"][ci].to(device, non_blocking=True)
            code = batch["code"][ci].to(device, non_blocking=True)
            q_i = out["Q"][out_i] if "Q" in out else None
            t_norm = batch["target_normal"][ci].to(device, non_blocking=True) if q_i is not None else None
            ct_i = ct_all[out_i]
            bp_i = band_p_all[out_i] if band_p_all is not None else None
            dn_i = dd_i = 0.
            if bp_i is not None:
                sup = (code == 1) | (code == 2)
                pred_pos = (bp_i[0] > 0.5) & sup
                gt_pos = supervised_band_positive(code, t_band)
                dn_i = float((2.0 * (pred_pos & gt_pos).sum()).item())
                dd_i = float((pred_pos.sum() + gt_pos.sum()).item())

            sel = batch["sheet_cube_idx"] == ci
            s_pts = batch["sheet_pts_zyx"][sel].to(device, non_blocking=True)
            s_nrm = batch["sheet_normals"][sel].to(device, non_blocking=True)
            s_val = batch["sheet_valid"][sel].to(device, non_blocking=True)
            s_wid = batch["sheet_wrap_id"][sel].to(device, non_blocking=True)

            def _score(o, i, medians=None, ct_i=ct_i, targets=(code, t_band, t_norm, s_pts, s_nrm, s_val, s_wid)):
                return evaluate_implicit_cube(
                    o["band"][i].sigmoid() if "band" in o else None,
                    o["Q"][i] if "Q" in o else None,
                    o["phi_96"][i],
                    o["delta_phi_48"][i] if "delta_phi_48" in o else None,
                    o["delta_phi_96"][i] if "delta_phi_96" in o else None,
                    ct_i,
                    *targets,
                    phi_192_single=o["phi_192"][i] if "phi_192" in o else None,
                    aligned_base_single=o["base_192"][i] if "base_192" in o else None,
                    displacement_single=o["displacement"][i] if "displacement" in o else None,
                    monotonicity_margin=monotonicity_margin,
                    sheet_medians=medians,
                    report_half_tolerance=report_half_tolerance,
                )

            patch_medians: list[float] = []
            cube_m = _score(out, out_i, patch_medians)
            if context_probe:
                ablated = _score(out["without_context"], out_i)
                cube_m.update(context_metrics.paired_metrics(out["context_attention"][out_i], cube_m, ablated))
            pair = (pairs or {}).get(keep_keys[out_i])
            if pair is not None:
                pair_m, fields = val_pairs.score_pair(ema_model, ct_i, out, out_i, cube_m, pair, _score)
                cube_m.update(pair_m)
                label = (pair_labels or {}).get(keep_keys[out_i])
                if label is not None:
                    scr, (lx, ly, lz) = keep_keys[out_i]
                    z_sl, y_sl = pick_best_audit_slices(
                        batch["ct"][ci].numpy(), batch["code"][ci].numpy(), batch["sheet_pts_zyx"][sel].numpy(),
                        batch["sheet_valid"][sel].numpy(), batch["sheet_wrap_id"][sel].numpy())
                    _figures({"pair": val_pairs.pair_figure_job(
                        vis_dir / f"pair_{step:06d}_{label}_{scr}_z{lz}.png", fields, pair_m,
                        f"VAL Step {step} neighbour conditioning | {scr} ({lx},{ly},{lz})", z_sl, y_sl)}, f"pair_{label}")
                del fields
            source = batch["val_source"][ci]
            if "phasor_delta_96" in out:
                cube_m["phasor_rms"] = float(out["phasor_delta_96"][out_i].square().mean().sqrt())
            if "phi_coarse_24" in out:
                d48_i = out["delta_phi_48"][out_i].detach().float()
                cube_m["delta_48_rms"] = float(d48_i.square().mean().sqrt())
                m48_v = float(getattr(ema_model, "coarse_delta_48_max_turns", 0.0))
                if m48_v > 0.0:
                    cube_m["delta_48_sat"] = float((d48_i.abs() > 0.9 * m48_v).float().mean())
                if "delta_phi_24" in out:
                    d24_i = out["delta_phi_24"][out_i].detach().float()
                    cube_m["delta_24_rms"] = float(d24_i.square().mean().sqrt())
                    m24_v = float(getattr(ema_model, "coarse_delta_24_max_turns", 0.0))
                    if m24_v > 0.0:
                        cube_m["delta_24_sat"] = float((d24_i.abs() > 0.9 * m24_v).float().mean())
            if "band_coarse_24" in out:
                bc_i = out["band_coarse_24"][out_i, 0].detach().float().sigmoid()
                k_cb = int(ct_i.shape[-1]) // int(bc_i.shape[-1])
                lab_c = torch.nn.functional.avg_pool3d((code != 0).float()[None, None], k_cb)[0, 0]
                tb_c = torch.nn.functional.avg_pool3d(((t_band.float() / 255.0) * (code != 0).float())[None, None], k_cb)[0, 0] / lab_c.clamp_min(1e-6)
                sup_c = lab_c > 0.1
                if bool(sup_c.any()):
                    p_pos = (bc_i > 0.5) & sup_c
                    g_pos = (tb_c > 0.5) & sup_c
                    den_c = float((p_pos.sum() + g_pos.sum()).item())
                    if den_c > 0.0:
                        cube_m["coarse_band_dice"] = float((2.0 * (p_pos & g_pos).sum()).item()) / den_c
            if "Q_coarse_24" in out and t_norm is not None:
                qc_i = out["Q_coarse_24"][out_i].detach().float()
                tn_f = t_norm.float() / 127.0
                nv_192 = tn_f.square().sum(dim=0) > 0.25
                if bool(nv_192.any()):
                    # Unpooled direct comparison at exact fine GT normal voxels (apples-to-apples with fine `deg`).
                    qc_192 = torch.nn.functional.interpolate(
                        qc_i[None], size=tuple(int(v) for v in ct_i.shape), mode="trilinear", align_corners=False
                    )[0].permute(1, 2, 3, 0)[nv_192]
                    n_pr_c, _, _, _ = eigendecomp_Q_3x3(qc_192, channel_dim=-1)
                    n_gt_c = torch.nn.functional.normalize(tn_f.permute(1, 2, 3, 0)[nv_192], dim=-1, eps=1e-6)
                    cos_c = (n_pr_c * n_gt_c).sum(dim=-1).abs().clamp(0.0, 1.0)
                    cube_m["coarse_q_deg"] = float((torch.acos(cos_c) * (180.0 / math.pi)).mean().item())
            if "phi_coarse_24" in out and bool(sel.any()):
                s_pts_c = batch["sheet_pts_zyx"][sel].to(device, non_blocking=True)
                s_val_c = batch["sheet_valid"][sel].to(device, non_blocking=True)
                if bool(s_val_c.any()):
                    pc_i = out["phi_coarse_24"][out_i : out_i + 1].detach().float()
                    cidx_0 = torch.zeros(int(s_pts_c.shape[0]), dtype=torch.long, device=device)
                    ph_s = losses_v15.sample_grouped_3d(pc_i, cidx_0, s_pts_c, coord_shape=tuple(int(v) for v in ct_i.shape))[..., 0]
                    frac_c = (ph_s - torch.round(ph_s)).abs()[s_val_c]
                    cube_m["coarse_int_err"] = float(frac_c.median().item())
            if "fiber" in out and "fiber_code" in batch:
                cube_m.update(fiber_label_metrics(
                    out["fiber"][out_i], batch["fiber_code"][ci].to(device, non_blocking=True),
                    batch["fiber_flips"][ci].tolist(), batch["fiber_perm"][ci].tolist(), fiber_thin,
                ))
            if "hfiber_cube_idx" in batch:
                hf_sel = batch["hfiber_cube_idx"] == ci
                if bool(hf_sel.any()):
                    phi_al_hf = _audit_phase(out, out_i, bp_i[None] if bp_i is not None else None)
                    hf_m = evaluate_hfiber_cube(
                        phi_al_hf[0],
                        bp_i,
                        batch["hfiber_pts_zyx"][hf_sel],
                        batch["hfiber_valid"][hf_sel],
                        coord_shape=tuple(int(v) for v in ct_i.shape),
                    )
                    cube_m.update(hf_m)
            for key in ("extract_recall", "extract_err", "wrap_count_exact_acc"):
                cube_m[f"{source}_{key}"] = cube_m[key]
            cube_m[f"{source}_cubes"] = 1.0
            for group in (cube_groups or {}).get(keep_keys[out_i], ()):
                for key in ("cert_anchor_recall", "extract_recall"):
                    cube_m[f"{group}_{key}"] = cube_m[key]
            local_records.append((keep_keys[out_i], dn_i, dd_i, dict(cube_m), patch_medians))

            if context_probe and context_preview_dir is not None and "phi_context" in out and out_i == 0:
                # Show one EMA preview on resume, reusing the first paired evaluation.
                scr, (lx, ly, lz) = keep_keys[out_i]
                save_context_figure(
                    context_preview_dir / f"val_{step:06d}_probe0_{scr}_z{lz}_context.png",
                    batch["ct"][ci].numpy(), out["phi_192"][out_i, 0].float().cpu().numpy(),
                    batch["context_ct"][ci].numpy(), out["phi_context"][out_i, 0].float().cpu().numpy(),
                    f"VAL   /   Step {step:,}   /   {scr}   ({lx}, {ly}, {lz})   /   EMA preview",
                    ct_i.shape[0] // 2, ct_i.shape[1] // 2)
            # Prioritize saving human-verifiable visual audits on rich multi-wrap certified cubes (rank 0)!
            if figure_labels is not None:
                label = figure_labels.get(keep_keys[out_i])
                if label is not None:
                    _figures(_val_figure_job(vis_dir, step, batch, ci, sel, out, out_i, bp_i, q_i, cube_m, fiber_thin),
                             label)
            elif is_main and vis_done < int(n_vis_cubes):
                n_cert_k = len({int(v) for v in batch["sheet_wrap_id"][sel].tolist() if int(v) >= 0})
                job_args = (vis_dir, step, batch, ci, sel, out, out_i, bp_i, q_i, cube_m, fiber_thin)
                if n_cert_k >= 2:
                    _figures(_val_figure_job(*job_args), f"cube{vis_done}")
                    vis_done += 1
                elif len(fallback_vis_jobs) < int(n_vis_cubes):
                    fallback_vis_jobs.append(_val_figure_job(*job_args))

    # Top up remaining vis slots with fallback cubes if val set had fewer than n_vis_cubes certified cubes
    if is_main:
        for job in fallback_vis_jobs:
            if vis_done >= int(n_vis_cubes):
                break
            _figures(job, f"cube{vis_done}")
            vis_done += 1

    if is_ddp:
        gathered: list[list] = [None] * dist.get_world_size()  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_records)
        all_records = [rec for rank_recs in gathered for rec in rank_recs]
    else:
        all_records = local_records

    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    dice_num, dice_den = 0.0, 0.0
    global_seen: set[tuple[str, tuple[int, int, int]]] = set()
    sheet_medians: list[float] = []
    cube_rows: list[dict] = []
    for ckey, dn_i, dd_i, cube_m, medians in all_records:
        if ckey in global_seen:
            continue
        global_seen.add(ckey)
        cube_rows.append({"scroll": ckey[0], "low_xyz": list(ckey[1]), "sheet_medians": medians, **cube_m})
        side = side_groups.intersection((cube_groups or {}).get(ckey, ()))
        if side:
            cube_m = {f"{g}_{key}": cube_m[key] for g in side for key in ("cert_anchor_recall", "extract_recall")}
            medians, dn_i, dd_i = [], 0.0, 0.0
        sheet_medians.extend(medians)
        dice_num += dn_i
        dice_den += dd_i
        for ek, ev in cube_m.items():
            if math.isfinite(ev):
                sums[ek] = sums.get(ek, 0.0) + ev
                counts[ek] = counts.get(ek, 0) + 1

    res = {k: sums[k] / max(counts[k], 1) for k in sums}
    for key in ("axis_min_step", "warp_min_step"):
        if any(key in rec and not (0 < rec[key] < math.inf) for _, _, _, rec, _ in all_records):
            raise RuntimeError(f"Non-finite or non-increasing {key} in ordered validation output")
        if key in res:
            res[key] = min(r[3][key] for r in all_records)
    res["n_sheet_patches"] = float(len(sheet_medians))
    if sheet_medians:
        p50, p90 = np.percentile(sheet_medians, [50, 90])
        res.update(sheet_median_p50=float(p50), sheet_median_p90=float(p90))
    if "band_coverage" in counts:
        res["band_dice"] = dice_num / max(dice_den, 1.0)
    for key in counts:
        if key.endswith("_cubes"):
            res[key] = float(counts[key])
    res["n_val_cubes"] = float(len(global_seen))
    res["n_cert_cubes"] = float(counts.get("err_true_cert", 0))
    res["n_extract_cubes"] = float(counts.get("extract_recall", 0))
    if figure_procs is not None:
        figure_procs[:] = [proc for proc in figure_procs if proc.poll() is None]
    if is_main:
        cubes_dir = out_dir / "val_cubes"
        cubes_dir.mkdir(parents=True, exist_ok=True)
        (cubes_dir / f"{step:06d}.json").write_text(json.dumps(cube_rows))
    return res


def load_v9_config(cfg_path: Path | None, *, resume: str = "", extra_defaults: dict | None = None) -> dict:
    """Resolve a run config. `extra_defaults` adds keys (with defaults) for a trainer that has settings of its own."""
    defaults = {
        "out": "/scratch/sean/winding_atlas/runs/atlas_joint_192_v14",
        "resume": "",
        "warm_start": "",
        "resume_reset_best": False,
        "pooled_phasor_grid": 0,
        "pooled_phasor_max_turns": 0.55,
        "phase_snap_width": 0,          # >0: full-resolution SheetSnapHead of this width on top of the phasor refinement
        "phase_snap_max_turns": 0.3,
        "phase_snap_extra_dilations": [],  # further dilated layers of the snap head, e.g. [8, 16]
        "phase_snap_triton": False,  # snap head 3³ convolutions through kernels.convolution.conv333_cl (same weights)
        "snap_lr": 3.0e-4,
        "phase_gt_192_weight": 0.0,     # phase_gt_loss also on phi_192 (direct mode: known wrap ids with one integer offset)
        "sheet_int_192_weight": 0.0,    # every label point of a sheet on one integer of phi_192 (sheet_integer_loss)
        "band_ridge_int_weight": 0.0,
        "snap_slope_weight": 0.0,       # the snap correction may change the slope across sheets by at most snap_slope_ratio
        "snap_slope_ratio": 0.3,   # some integer of phi_192 on every band ridge, labelled or not (band_ridge_integer_loss)
        "phasor_loss_weight": 1.0,
        "phasor_d2_weight": 1.5,
        "phasor_airgap_d2_boost": 3.0,
        "phasor_tan_weight": 0.0,
        "phasor_mono_weight": 8.0,
        "phasor_mono_rel_margin": 0.05,
        "phasor_mono_local_weight": 0.005,
        "localizer_lr": 3.0e-4,
        "init_backbone": "dinovol",
        "vit_attention_mode": "full",
        "freeze_down_projection": False,
        "down_projection_arch": "dinovol",
        "token_patch_size": 8,
        "extra_vit_blocks": 0,
        "extra_backbone_lr": None,
        "decoder_96_only": False,
        "decoder_width_96": 64,
        "decoder_width_192": 32,
        "decoder_ctx_48": False,
        "decoder_ctx_96": False,
        "phase_head_res": False,
        "ct_norm": DEFAULT_CT_NORM,
        "index_path": "/scratch/sean/winding_atlas/window_index_192_v9_highz_cert.json",
        "cache_dir": "/scratch/sean/volume_cache",
        "cache_writes": False,
        "side": 192,
        "jitter_vx": 20,
        "points_per_sheet": 256,
        "multi_sheet_prob": 0.85,
        "certified_window_prob": None,
        "scroll_balance_alpha": 0.5,
        "scroll_balance_min_count": 0,
        "densified_manifest": "",
        "pseudo_manifests": [],
        "pseudo_prob": 0.0,
        "pseudo_prob_final": None,
        "pseudo_anneal_start_step": 0,
        "pseudo_anneal_end_step": 0,
        "pseudo_loss_weight": 0.5,
        "pseudo_scroll_balance_alpha": 0.5,
        "pseudo_scroll_balance_min_count": 0,
        "pseudo_unseen_boost": 2.0,
        "pseudo_enable_code3": True,
        "hfiber_cache_dirs": [],
        "hfiber_max_fibers": 48,
        "hfiber_points_per_fiber": 48,
        "hfiber_min_pts": 12,
        "hfiber_loss_weight": 0.0,
        "hfiber_const_weight": 1.0,
        "hfiber_int_weight": 0.5,
        "hfiber_int_on_phi96": False,
        "hfiber_band_weight": 0.25,
        "hfiber_tan_weight": 0.25,
        "hfiber_beta": 0.10,
        # Dense AFV fibre labels (`build_fiber_labels.py`) and the fibre head. The head and its loss stay apart from the
        # band, phase, integer and snap objectives: vertical fibres do not lie on the sheet surface.
        "fiber_label_dir": None,
        "air_levels": {},  # scroll -> [air, papyrus] grey level (`air_labels.py`); listed scrolls get air as background
        "air_afv_dir": None,  # AFV labels (`build_fiber_labels.py` output) that keep air away from fibres
        "air_weight": 0.15,  # weight of an air voxel relative to a labelled voxel, like band_bg_weight
        "fiber_head": False,
        "fiber_loss_weight": 0.0,
        "fiber_bce_weight": 1.0,
        "fiber_dice_weight": 1.0,
        "fiber_dir_weight": 1.0,
        "fiber_bce_pos_weight_max": 1.0,
        "fiber_presence_loss": "bce",  # "l1": T * |p - tent| in voxels (needs fiber_thin_tent > 0)
        "fiber_head_extra_dilations": [],  # residual 3³ convs added to the fibre head, zero at start
        "fiber_decoder": False,  # parallel multi-scale 96³->192³ fibre decoder tapping y_96, skip1, skip0, ct_std
        "fiber_decoder_checkpoint": True,  # gradient-checkpoint the 192³ stage of FiberDecoder
        "fiber_out_channels": None,  # override output channels (default 14 when fiber_decoder/body, else 12)
        "fiber_fg_weight": 0.0,  # > 0: per-voxel presence BCE weight (1 + fg_weight * target)
        "fiber_body_weight": 0.0,  # > 0: supervise channels 12:14 against fibre bodies (p_h, p_v)
        "fiber_body_dice_weight": 0.5,  # soft Dice weight inside the fibre body loss
        "fiber_ortho_weight": 0.0,  # > 0: dense n . t_H = 0 orthogonality between sheet Q and H-fibre Q_h
        "cuda_memory_fraction": None,
        "cudnn_benchmark": False,
        "compile_mode": None,
        "fiber_thin": False,
        "fiber_thin_sigma": 2.0,
        "fiber_thin_heat_sigma": 0.0,
        "fiber_thin_tent": 0.0,  # > 0: presence target max(0, 1 - d/T) around the thinned lines (truncated distance)
        "fiber_thin_half_width": 0.6,
        "fiber_thin_min_voxels": 5,
        "fiber_lr": None,
        "steps": 15000,
        "batch": 2,
        "accum": 1,
        "workers": 12,
        "prefetch_factor": 4,
        "worker_cache_mb": 256,
        "surface_cache_mb": 256,
        "disable_thp": False,
        "val_workers": 4,
        "val_batches": 64,
        "n_vis_cubes": 4,
        "n_vis_rotating": 0,
        "n_val_pairs": 0,
        "n_vis_pairs": 3,
        "val_overlap_pairs": 0,
        "val_async_figures": True,
        "multiview_every_n_batches": 1,
        "grad_checkpointing": False,
        "compile_model": False,
        "channels_last_3d": True,
        "down_projection_lr": 3.0e-5,
        "backbone_lr": 2.0e-5,
        "decoder_lr": 2.0e-4,
        "head_lr": 3.0e-4,
        "weight_decay": 1.0e-4,
        "grad_clip_norm": 1.0,
        "resume_reset_opt": False,
        "lr_schedule": "cosine",
        "lr_decay_steps": 0,
        "lr_decay_power": 0.9,
        "warmup": 200,
        "lr_warmup_start_step": 0,
        "trunk_warmup_delay_steps": 0,
        "trunk_warmup_ramp_steps": 500,
        "backbone_warmup_delay_steps": 300,
        "backbone_warmup_ramp_steps": 500,
        "band_loss_weight": 1.5,
        "band_pos_weight": 1.0,
        "band_sep_weight": 10.0,
        "band_bg_weight": 0.15,
        "orient_loss_weight": 2.0,
        "phase_gt_loss_weight": 2.0,
        "phase_deep_sup_weight": 0.25,
        "phase_deep_sup_final": 0.025,
        "phase_pyr_res_final": 0.002,
        "phase_fine_start_step": 3000,
        "phase_fine_ramp_steps": 1000,
        "phase_localization_weight": 0.05,
        "phase_fractional_weight": 0.25,
        "phase_crossing_weight": 0.0,
        "phase_monotonicity_weight": 0.0,
        "phase_monotonicity_margin": 0.01,
        "phase_coarse_mono_weight": 0.0,
        "phase_coarse_mono_margin": 0.015,
        "phase_d2_weight": 0.15,
        "phase_airgap_laplacian_weight": 0.0,
        "phase_macro_mono_weight": 0.0,
        "phase_int_slope_weight": 0.0,
        "phase_int_slope_floor": 0.012,
        "phase_pyr_res_weight": 0.02,
        "phase_tan_weight": 0.50,
        "phase_gfloor_weight": 0.30,
        "band_guided_phase_start_step": 500,
        "band_guided_phase_ramp_steps": 500,
        "multiview_loss_weight": 0.50,
        "multiview_start_step": 1000,
        "multiview_ramp_steps": 1000,
        "ema": 0.999,
        "seed": 202609,
        "log_every": 10,
        "val_every": 500,
        "ckpt_every": 1000,
        "val_on_start": True,
    }
    defaults.update(extra_defaults or {})
    user_cfg = json.loads(cfg_path.read_text()) if cfg_path is not None else {}
    v15 = user_cfg.get("architecture") == V15
    removed = set()
    if v15:
        # Keep the v15 config and its serialized checkpoint free of inert legacy knobs.
        removed = {
            k for k in defaults
            if (k.startswith(("phase_", "phasor_", "hfiber_", "fiber_", "air_", "multiview_", "pseudo_",
                              "band_guided_")) and not k.startswith("phase_snap_") and k != "phase_head_res")
            or k in {"band_loss_weight", "orient_loss_weight", "band_pos_weight", "band_ridge_int_weight",
                     "sheet_int_192_weight", "densified_manifest"}
        }
        defaults.update(losses_v15.DEFAULTS, architecture=V15, neighbor_batch_prob=0., neighbor_stride=128,
                        face_start_step=0, face_ramp_steps=300,
                        winding_aux_start_step=0, winding_aux_ramp_steps=0,
                        context_supervision_start_step=0, context_supervision_ramp_steps=0, face_diagonal_prob=0.,
                        quad_backend="cpu", context_2x=False, context_phase_head=False,
                        context_lr=1.e-4, context_head_lr=None, native_ct_aug=None, context_val_cubes=0,
                        coarse_pyramid_2x=False, coarse_unet_2x=False, coarse_band_q=False,
                        coarse_48_heads=False, coarse_48_channels=96, coarse_48_delta_max_turns=1.0,
                        val_side_groups_every=0, val_skip_groups=[],
                        coarse_delta_24_max_turns=2.0, coarse_delta_48_max_turns=1.0,
                        coarse_random_origin=True, coarse_origin_margin_cells=1, coarse_lr=1.e-4,
                        coarse_grad_checkpointing=False, siamese_max_shift_cells=6,
                        coarse_siamese_max_shift_cells=8, siamese_every=1, checkpoint_save_attention=False,
                        checkpoint_save_projections="none", triton_attention_48=False, triton_stem_grad=False,
                        triton_encoder_grad=False, triton_decoder_grad=False, cuda_winograd=False,
                        triton_head_projection=False, compile_phasor=False,
                        decoder_grad_checkpointing=True, distill_teacher_ckpt="",
                        distill_hold_steps=1500, distill_decay_steps=1500)
    if cfg_path is not None:
        unknown = sorted(set(user_cfg) - (set(defaults) - removed))
        if unknown:
            raise ValueError(f"Unknown / inert config keys in {cfg_path}: {unknown}")
        defaults.update(user_cfg)
    if str(defaults["ct_norm"]) not in CT_NORM_MODES:
        raise ValueError(f"Unsupported ct_norm={defaults['ct_norm']!r}; expected one of {CT_NORM_MODES}")
    if str(defaults["lr_schedule"]) not in ("cosine", "wsd", "wsd_poly"):
        raise ValueError(f"Unsupported lr_schedule={defaults['lr_schedule']!r}; expected 'cosine', 'wsd' or 'wsd_poly'")
    if int(defaults["lr_decay_steps"]) < 0:
        raise ValueError("lr_decay_steps must be >= 0")
    if not (math.isfinite(defaults["lr_decay_power"]) and defaults["lr_decay_power"] > 0):
        raise ValueError("lr_decay_power must be finite and > 0")
    for key in ("phase_airgap_laplacian_weight", "phase_macro_mono_weight", "phase_int_slope_weight"):
        if not math.isfinite(defaults[key]) or defaults[key] < 0:
            raise ValueError(f"Invalid {key}")
    if not (math.isfinite(defaults["phase_int_slope_floor"]) and defaults["phase_int_slope_floor"] > 0):
        raise ValueError("Invalid phase_int_slope_floor")
    weight, margin = defaults["phase_monotonicity_weight"], defaults["phase_monotonicity_margin"]
    if not (math.isfinite(weight) and weight >= 0 and math.isfinite(margin) and margin > 0):
        raise ValueError("Monotonicity requires a finite nonnegative weight and positive margin")
    c_w, c_m = defaults["phase_coarse_mono_weight"], defaults["phase_coarse_mono_margin"]
    if not (math.isfinite(c_w) and c_w >= 0 and math.isfinite(c_m) and c_m > 0):
        raise ValueError("Coarse monotonicity requires a finite nonnegative weight and positive margin")
    crossing = defaults["phase_crossing_weight"]
    if not math.isfinite(crossing) or crossing < 0:
        raise ValueError("phase_crossing_weight must be finite and nonnegative")
    plw = float(defaults["pseudo_loss_weight"])
    if not (math.isfinite(plw) and 0.0 < plw <= 1.0):
        raise ValueError(f"pseudo_loss_weight must be in (0, 1], got {plw}")
    pp = float(defaults["pseudo_prob"])
    if not (math.isfinite(pp) and 0.0 <= pp <= 1.0):
        raise ValueError(f"pseudo_prob must be in [0, 1], got {pp}")
    if defaults["pseudo_prob_final"] is not None:
        ppf = float(defaults["pseudo_prob_final"])
        if not (math.isfinite(ppf) and 0.0 <= ppf <= 1.0):
            raise ValueError(f"pseudo_prob_final must be in [0, 1], got {ppf}")
    prob = defaults["certified_window_prob"]
    if prob is not None and (type(prob) not in (int, float) or not 0 <= prob <= 1):
        raise ValueError("certified_window_prob must be a probability or null")
    if defaults["pooled_phasor_grid"]:
        g = defaults["pooled_phasor_grid"]
        if type(g) is not int or g < 4 or g % 2 or defaults["side"] < 2 * g or defaults["side"] % g:
            raise ValueError(f"pooled_phasor_grid must be an even integer >= 4 dividing side={defaults['side']}")
        for key in (
            "localizer_lr",
            "pooled_phasor_max_turns",
            "phasor_loss_weight",
            "phasor_d2_weight",
            "phasor_airgap_d2_boost",
            "phasor_tan_weight",
            "phasor_mono_weight",
            "phasor_mono_rel_margin",
            "phasor_mono_local_weight",
        ):
            if not math.isfinite(defaults[key]) or defaults[key] < 0:
                raise ValueError(f"Invalid {key}")
        if not defaults["localizer_lr"] or not defaults["pooled_phasor_max_turns"] or (not v15 and not defaults["phasor_loss_weight"]):
            raise ValueError("Pooled phasor head needs positive localizer_lr, pooled_phasor_max_turns and phasor_loss_weight")
    elif weight:
        raise ValueError("Monotonicity requires pooled_phasor_grid")
    if float(defaults["fiber_thin_heat_sigma"]) > 0 and float(defaults["fiber_thin_tent"]) > 0:
        raise ValueError("Choose fiber_thin_heat_sigma or fiber_thin_tent, not both")
    if str(defaults["fiber_presence_loss"]) not in ("bce", "l1"):
        raise ValueError(f"fiber_presence_loss must be 'bce' or 'l1', got {defaults['fiber_presence_loss']!r}")
    if str(defaults["fiber_presence_loss"]) == "l1" and not (
            bool(defaults["fiber_thin"]) and float(defaults["fiber_thin_tent"]) > 0):
        raise ValueError("fiber_presence_loss 'l1' needs tent targets: fiber_thin true and fiber_thin_tent > 0")
    if not (math.isfinite(float(defaults["air_weight"])) and float(defaults["air_weight"]) >= 0.0):
        raise ValueError(f"Invalid air_weight: {defaults['air_weight']!r}")
    if defaults["air_levels"] and not defaults["air_afv_dir"]:
        raise ValueError("air_levels needs air_afv_dir (the AFV fibre labels)")
    if bool(defaults["fiber_decoder"]) and not bool(defaults["fiber_head"]):
        raise ValueError("fiber_decoder requires fiber_head=true")
    for key in ("fiber_fg_weight", "fiber_body_weight", "fiber_body_dice_weight", "fiber_ortho_weight"):
        if not math.isfinite(defaults[key]) or float(defaults[key]) < 0.0:
            raise ValueError(f"Invalid {key}: {defaults[key]!r}")
    for key in ("trunk_warmup_delay_steps", "trunk_warmup_ramp_steps"):
        if type(defaults[key]) is not int or defaults[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if not math.isfinite(float(defaults["grad_clip_norm"])) or float(defaults["grad_clip_norm"]) < 0.0:
        raise ValueError(f"grad_clip_norm must be finite and >= 0, got {defaults['grad_clip_norm']!r}")
    if resume:
        defaults["resume"] = resume
        defaults["warm_start"] = ""
    if defaults["warm_start"]:
        if defaults["resume"]:
            raise ValueError("Choose either warm_start or resume")
        if not Path(defaults["warm_start"]).is_file():
            raise FileNotFoundError(f"Warm-start checkpoint does not exist: {defaults['warm_start']}")
    if defaults["resume"] and not Path(defaults["resume"]).is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {defaults['resume']}")
    if v15:
        losses_v15.validate_config(defaults)
        for key in ("face_start_step", "face_ramp_steps", "winding_aux_start_step", "winding_aux_ramp_steps",
                    "context_supervision_start_step", "context_supervision_ramp_steps"):
            if type(defaults[key]) is not int or defaults[key] < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if losses_v15.uses_face_teacher(defaults) and not defaults["native_ct_aug"]:
            raise ValueError("Shifted EMA losses require native_ct_aug and context_2x")
        if defaults["context_winding_weight"] and defaults["side"] < 32:
            raise ValueError("context_winding_weight requires side >= 32")
        diag = defaults["face_diagonal_prob"]
        if type(diag) not in (int, float) or not 0 <= diag <= 1:
            raise ValueError("face_diagonal_prob must be in [0,1]")
        if type(defaults["context_2x"]) is not bool:
            raise ValueError("context_2x must be a boolean")
        if type(defaults["coarse_pyramid_2x"]) is not bool:
            raise ValueError("coarse_pyramid_2x must be a boolean")
        if type(defaults["coarse_unet_2x"]) is not bool:
            raise ValueError("coarse_unet_2x must be a boolean")
        is_coarse_2x_cfg = bool(defaults["coarse_pyramid_2x"] or defaults["coarse_unet_2x"])
        if defaults["context_direction_weight"] or diag:
            if not defaults["context_winding_weight"] or defaults["side"] < 64:
                raise ValueError("Extended context supervision requires context_winding_weight and side >= 64")
        if defaults["context_label_weight"]:
            if is_coarse_2x_cfg:
                if defaults["side"] < 32:
                    raise ValueError("Coarse full-box label supervision requires side >= 32")
            elif not defaults["context_winding_weight"] or defaults["side"] < 64:
                raise ValueError("Extended context supervision requires context_winding_weight and side >= 64")
        if sum(bool(defaults[k]) for k in ("context_2x", "coarse_pyramid_2x", "coarse_unet_2x")) > 1:
            raise ValueError("context_2x, coarse_pyramid_2x and coarse_unet_2x are mutually exclusive")
        if defaults["checkpoint_save_projections"] not in ("none", "outputs", "outputs_qkv", "mlp"):
            raise ValueError("checkpoint_save_projections must be 'none', 'outputs', 'outputs_qkv' or 'mlp'")
        decoder_ckpt = defaults["decoder_grad_checkpointing"]
        if type(decoder_ckpt) is not bool and decoder_ckpt not in ("selective", "spatial"):
            raise ValueError("decoder_grad_checkpointing must be a boolean, 'selective' or 'spatial'")
        for key in ("checkpoint_save_attention", "triton_attention_48", "triton_stem_grad", "triton_encoder_grad",
                    "triton_decoder_grad", "cuda_winograd", "triton_head_projection", "compile_phasor"):
            if type(defaults[key]) is not bool:
                raise ValueError(f"{key} must be a boolean")
        if defaults["coarse_pyramid_2x"] and defaults["context_2x"]:
            raise ValueError("coarse_pyramid_2x and context_2x are mutually exclusive")
        if type(defaults["context_phase_head"]) is not bool:
            raise ValueError("context_phase_head must be a boolean")
        if defaults["context_phase_head"] and not defaults["context_2x"]:
            raise ValueError("context_phase_head requires context_2x")
        if defaults["context_head_lr"] is not None:
            if not math.isfinite(defaults["context_head_lr"]) or defaults["context_head_lr"] <= 0:
                raise ValueError("context_head_lr must be finite and positive")
        if type(defaults["context_val_cubes"]) is not int or defaults["context_val_cubes"] < 0:
            raise ValueError("context_val_cubes must be a nonnegative integer")
        if defaults["context_val_cubes"] and not defaults["context_2x"]:
            raise ValueError("context_val_cubes requires context_2x")
        if defaults["native_ct_aug"] is not None:
            if not (defaults["context_2x"] or defaults["coarse_pyramid_2x"] or defaults["coarse_unet_2x"]):
                raise ValueError("native_ct_aug requires context_2x, coarse_pyramid_2x or coarse_unet_2x")
            NativeCTAugment(defaults["native_ct_aug"])  # Validate recipes before model or data loading.
        if defaults["context_2x"]:
            if defaults["vit_attention_mode"] != "full" or defaults["side"] % 16 or defaults["geometry_scale"] != 1:
                raise ValueError("2× context needs full attention, fine targets and side divisible by 16")
            if defaults["neighbor_batch_prob"] or defaults["n_val_pairs"] or defaults["overlap_weight"]:
                raise ValueError("Disable neighbor_batch_prob, n_val_pairs and overlap_weight for 2× context")
            if not math.isfinite(defaults["context_lr"]) or defaults["context_lr"] <= 0:
                raise ValueError("context_lr must be finite and positive")
        if defaults["coarse_pyramid_2x"] or defaults["coarse_unet_2x"]:
            if defaults["side"] < 32 or defaults["side"] % 32 or defaults["geometry_scale"] != 1:
                raise ValueError("Coarse pyramid/unet needs fine targets and side >= 32 divisible by 32")
            if defaults["neighbor_batch_prob"] or defaults["n_val_pairs"] or defaults["overlap_weight"]:
                raise ValueError("Disable neighbor_batch_prob, n_val_pairs and overlap_weight for coarse_pyramid_2x / coarse_unet_2x")
            if not math.isfinite(defaults["coarse_lr"]) or defaults["coarse_lr"] <= 0:
                raise ValueError("coarse_lr must be finite and positive")
            for k in ("coarse_delta_24_max_turns", "coarse_delta_48_max_turns"):
                if not math.isfinite(defaults[k]) or defaults[k] < 0:
                    raise ValueError(f"Invalid {k}={defaults[k]!r}")
            if type(defaults["coarse_random_origin"]) is not bool:
                raise ValueError("coarse_random_origin must be a boolean")
            if type(defaults["coarse_grad_checkpointing"]) is not bool:
                raise ValueError("coarse_grad_checkpointing must be a boolean")
            p_sz = int(defaults.get("token_patch_size", 8))
            if p_sz not in (8, 12):
                raise ValueError(f"Unsupported token_patch_size={p_sz!r}; expected 8 or 12")
            max_margin = (defaults["side"] // p_sz) // 4
            m_cells = defaults["coarse_origin_margin_cells"]
            if type(m_cells) is not int or not (1 <= m_cells <= max_margin):
                raise ValueError(f"coarse_origin_margin_cells must be an int in [1, {max_margin}]")
        n_ov = defaults.get("val_overlap_pairs", 0)
        if type(n_ov) is not int or n_ov < 0:
            raise ValueError(f"val_overlap_pairs must be a non-negative integer, got {n_ov!r}")
        if n_ov > 0:
            if not (defaults["coarse_pyramid_2x"] or defaults["coarse_unet_2x"]):
                raise ValueError("val_overlap_pairs requires coarse_pyramid_2x=True or coarse_unet_2x=True")
            p_sz = int(defaults.get("token_patch_size", 8))
            if defaults["side"] % (8 * p_sz) != 0:
                raise ValueError(f"val_overlap_pairs requires side divisible by {8 * p_sz}")
        if defaults["coarse_unet_2x"] and defaults["pooled_phasor_grid"] and defaults["pooled_phasor_grid"] < 4:
            raise ValueError("coarse_unet_2x requires pooled_phasor_grid == 0 or an even integer >= 4")
        if defaults["siamese_overlap_weight"]:
            if not (defaults["coarse_pyramid_2x"] or defaults["coarse_unet_2x"]) or defaults["side"] < 64:
                raise ValueError("siamese_overlap_weight requires coarse_pyramid_2x or coarse_unet_2x and side >= 64")
            if type(defaults["siamese_max_shift_cells"]) is not int or defaults["siamese_max_shift_cells"] < 1:
                raise ValueError("siamese_max_shift_cells must be a positive integer")
        if defaults["coarse_siamese_weight"]:
            if not (defaults["coarse_pyramid_2x"] or defaults["coarse_unet_2x"]) or defaults["side"] < 32:
                raise ValueError("coarse_siamese_weight requires coarse_pyramid_2x or coarse_unet_2x and side >= 32")
            if type(defaults["coarse_siamese_max_shift_cells"]) is not int or defaults["coarse_siamese_max_shift_cells"] < 1:
                raise ValueError("coarse_siamese_max_shift_cells must be a positive integer")
        if type(defaults["siamese_every"]) is not int or defaults["siamese_every"] < 1:
            raise ValueError("siamese_every must be a positive integer")
        if defaults["coarse_48_heads"] and not defaults["coarse_pyramid_2x"]:
            raise ValueError("coarse_48_heads requires coarse_pyramid_2x=True")
        if defaults["coarse_band_q"] and not (defaults["coarse_unet_2x"] or defaults["coarse_48_heads"]):
            raise ValueError("coarse_band_q requires coarse_unet_2x=True or coarse_48_heads=True")
        if defaults["coarse_q_weight"] and not (defaults["coarse_48_heads"] or defaults["coarse_band_q"]):
            raise ValueError("coarse_q_weight requires coarse_48_heads=True or coarse_band_q=True")
        if defaults["coarse_context_q_weight"] and not (defaults["coarse_48_heads"] or defaults["coarse_band_q"]):
            raise ValueError("coarse_context_q_weight requires coarse_48_heads=True or coarse_band_q=True")
        if (defaults["coarse_int_lock_weight"] or defaults["coarse_context_int_lock_weight"]) and not defaults["coarse_48_heads"]:
            raise ValueError("coarse_int_lock_weight / coarse_context_int_lock_weight require coarse_48_heads=True")
        if defaults["distill_weight"]:
            if not defaults["coarse_unet_2x"]:
                raise ValueError("distill_weight requires coarse_unet_2x=True")
            if not str(defaults["distill_teacher_ckpt"]).strip():
                raise ValueError("distill_weight > 0 requires distill_teacher_ckpt")
            if type(defaults["distill_hold_steps"]) is not int or defaults["distill_hold_steps"] < 0:
                raise ValueError("distill_hold_steps must be a nonnegative integer")
            if type(defaults["distill_decay_steps"]) is not int or defaults["distill_decay_steps"] < 0:
                raise ValueError("distill_decay_steps must be a nonnegative integer")
        if defaults["quad_backend"] not in ("cpu", "cuda"):
            raise ValueError("quad_backend must be cpu or cuda")
        prob, stride = defaults["neighbor_batch_prob"], defaults["neighbor_stride"]
        if type(prob) not in (float, int) or not 0 <= prob <= 1:
            raise ValueError("neighbor_batch_prob must be in [0,1]")
        if type(stride) is not int or stride % 2 or not 0 < stride < defaults["side"]:
            raise ValueError("neighbor_stride must be even, positive and smaller than side")
        return {k: v for k, v in defaults.items() if k not in removed}
    return defaults


def build_train_dataset(cfg: dict, index_data: dict, *, start_step: int = 0, rank: int = 0) -> AtlasV9Dataset:
    """Training dataset for a resolved config; `start_step` offsets the sample stream so a resumed run continues it."""
    batch_size = int(cfg["batch"])
    accum = int(cfg["accum"])
    sample_offset = start_step * batch_size * accum
    return AtlasV9Dataset(
        index_data,
        "train",
        cache_dir=str(cfg["cache_dir"]),
        cache_writes=bool(cfg.get("cache_writes", False)),
        worker_cache_mb=int(cfg["worker_cache_mb"]),
        surface_cache_mb=int(cfg["surface_cache_mb"]),
        side=int(cfg["side"]),
        jitter_vx=int(cfg["jitter_vx"]),
        points_per_sheet=int(cfg["points_per_sheet"]),
        multi_sheet_prob=float(cfg["multi_sheet_prob"]),
        certified_window_prob=cfg["certified_window_prob"],
        scroll_balance_alpha=float(cfg["scroll_balance_alpha"]),
        scroll_balance_min_count=int(cfg["scroll_balance_min_count"]),
        epoch_length=max((int(cfg["steps"]) - start_step) * batch_size * accum + 256, 10_000),
        batch_size=batch_size,
        accum=accum,
        multiview_every_n_batches=int(cfg.get("multiview_every_n_batches", 0)),
        neighbor_batch_prob=cfg.get("neighbor_batch_prob", 0.),
        context_2x=bool(cfg.get("context_2x", False) or cfg.get("coarse_pyramid_2x", False) or cfg.get("coarse_unet_2x", False)),
        coarse_random_origin=bool(
            (cfg.get("coarse_pyramid_2x", False) or cfg.get("coarse_unet_2x", False))
            and cfg.get("coarse_random_origin", True)
        ),
        coarse_origin_margin_cells=int(cfg.get("coarse_origin_margin_cells", 1)),
        token_patch_size=int(cfg.get("token_patch_size", 8)),
        siamese_fine_pair=bool(float(cfg.get("siamese_overlap_weight", 0.0)) > 0.0),
        siamese_max_shift_cells=int(cfg.get("siamese_max_shift_cells", 6)),
        coarse_siamese_pair=bool(float(cfg.get("coarse_siamese_weight", 0.0)) > 0.0),
        coarse_siamese_max_shift_cells=int(cfg.get("coarse_siamese_max_shift_cells", 8)),
        defer_ct_aug=cfg.get("native_ct_aug") is not None,
        face_teacher=losses_v15.uses_face_teacher(cfg),
        face_diagonal_prob=cfg.get("face_diagonal_prob", 0.),
        context_labels=bool(cfg.get("context_label_weight")),
        context_signed_labels=bool(cfg.get("context_signed_loss", False)),
        context_border_margin=(
            (2 * int(cfg.get("token_patch_size", 8)) - 1) / 2.0
            if (cfg.get("coarse_pyramid_2x", False) or cfg.get("coarse_unet_2x", False))
            else 15.5
        ),
        context_max_points=512 if (cfg.get("coarse_pyramid_2x", False) or cfg.get("coarse_unet_2x", False)) else 256,
        context_q_points=bool(float(cfg.get("coarse_context_q_weight", 0.0)) > 0.0 or float(cfg.get("coarse_context_int_lock_weight", 0.0)) > 0.0),
        neighbor_stride=cfg.get("neighbor_stride", 0),
        defer_quads=cfg.get("quad_backend") == "cuda",
        base_seed=int(cfg["seed"]),
        rank=rank,
        sample_offset=sample_offset,
        densified_manifest=str(cfg.get("densified_manifest", "")) or None,
        pseudo_manifests=list(cfg.get("pseudo_manifests", [])) or None,
        pseudo_prob=float(cfg.get("pseudo_prob", 0.)),
        pseudo_prob_final=cfg.get("pseudo_prob_final"),
        pseudo_anneal_start_step=int(cfg.get("pseudo_anneal_start_step", 0)),
        pseudo_anneal_end_step=int(cfg.get("pseudo_anneal_end_step", 0)),
        pseudo_scroll_balance_alpha=float(cfg.get("pseudo_scroll_balance_alpha", 0.5)),
        pseudo_scroll_balance_min_count=int(cfg.get("pseudo_scroll_balance_min_count", 0)),
        pseudo_unseen_boost=float(cfg.get("pseudo_unseen_boost", 2.)),
        pseudo_enable_code3=bool(cfg.get("pseudo_enable_code3", True)),
        hfiber_cache_dirs=list(cfg["hfiber_cache_dirs"]) if cfg.get("hfiber_cache_dirs") else None,
        hfiber_max_fibers=int(cfg.get("hfiber_max_fibers", 48)),
        hfiber_points_per_fiber=int(cfg.get("hfiber_points_per_fiber", 48)),
        hfiber_min_pts=int(cfg.get("hfiber_min_pts", 12)),
        fiber_label_dir=cfg.get("fiber_label_dir"),
        air_levels=cfg.get("air_levels", {}),
        air_afv_dir=cfg.get("air_afv_dir"),
    )


def build_val_dataset(cfg: dict, index_data: dict) -> AtlasV9Dataset:
    """Validation dataset for a resolved config (all validation windows, fixed order)."""
    return AtlasV9Dataset(
        index_data,
        "val",
        context_2x=bool(cfg.get("context_2x", False) or cfg.get("coarse_pyramid_2x", False) or cfg.get("coarse_unet_2x", False)),
        token_patch_size=int(cfg.get("token_patch_size", 8)),
        cache_dir=str(cfg["cache_dir"]),
        cache_writes=bool(cfg.get("cache_writes", False)),
        worker_cache_mb=min(int(cfg["worker_cache_mb"]), 512),
        surface_cache_mb=int(cfg["surface_cache_mb"]),
        side=int(cfg["side"]),
        points_per_sheet=int(cfg["points_per_sheet"]),
        base_seed=int(cfg["seed"]),
        hfiber_cache_dirs=list(cfg["hfiber_cache_dirs"]) if cfg.get("hfiber_cache_dirs") else None,
        hfiber_max_fibers=int(cfg.get("hfiber_max_fibers", 48)),
        hfiber_points_per_fiber=int(cfg.get("hfiber_points_per_fiber", 48)),
        hfiber_min_pts=int(cfg.get("hfiber_min_pts", 12)),
        fiber_label_dir=cfg.get("fiber_label_dir"),
    )


def _grown_fiber_layers(model: AtlasV9Model, sd: dict) -> dict:
    """The fibre head's residual layers (`heads.fiber.extra.*`) that the state dict `sd` lacks, as zeros: a checkpoint
    saved before the head grew. Zero residual layers leave the head's outputs unchanged."""
    if "fiber" not in model.heads or not hasattr(model.heads["fiber"], "extra"):
        return {}
    extra = model.heads["fiber"].extra.state_dict(prefix="heads.fiber.extra.")
    if any(k in sd for k in extra):
        return {}
    return {k: torch.zeros_like(v) for k, v in extra.items()}


def _clone_context_phase_head(model: AtlasV9Model, sd: dict) -> dict:
    """Initialize a newly added `heads.phi_context` as an exact copy of `heads.phi_24` (zero step-0 output change)."""
    if "phi_context" not in model.heads:
        return {}
    if any(k.startswith("heads.phi_context.") for k in sd):
        return {}
    cloned = {}
    for k, v in sd.items():
        if k.startswith("heads.phi_24."):
            cloned["heads.phi_context." + k[len("heads.phi_24."):]] = v.clone()
    return cloned


def _extend_fiber_opt_state(saved: dict, opt: torch.optim.Optimizer) -> dict:
    """Make an older optimizer state dict loadable when `heads.fiber.extra` or a trailing `phi_context` group is added."""
    groups = [dict(g) for g in saved["param_groups"]]
    if (len(groups) + 1 == len(opt.param_groups)
            and opt.param_groups[-1].get("name") == "phi_context"
            and all(g.get("name") == og.get("name") and len(g["params"]) == len(og["params"])
                    for g, og in zip(groups, opt.param_groups[:-1]))):
        next_id = 1 + max(i for g in groups for i in g["params"])
        n_new = len(opt.param_groups[-1]["params"])
        new_group = {k: v for k, v in opt.param_groups[-1].items() if k != "params"}
        new_group["params"] = list(range(next_id, next_id + n_new))
        groups.append(new_group)
        return {"state": saved["state"], "param_groups": groups}
    if len(groups) != len(opt.param_groups) or groups[-1].get("name") != "fiber" or opt.param_groups[-1]["name"] != "fiber":
        return saved
    n_old, n_new = len(groups[-1]["params"]), len(opt.param_groups[-1]["params"])
    if n_new <= n_old:
        return saved
    next_id = 1 + max(i for g in groups for i in g["params"])
    groups[-1]["params"] = list(groups[-1]["params"]) + list(range(next_id, next_id + n_new - n_old))
    return {"state": saved["state"], "param_groups": groups}


def _drop_trailing_fiber_channels(sd: dict[str, torch.Tensor], layer: str, n_new: int) -> None:
    """Cut the fibre output layer `layer` in the state dict `sd` to its first `n_new` channels, in place, if it has more.

    The fibre layouts only append channels (12: presence + axes, 14: + H/V body, 15: + any-fibre), so channel i means
    the same in each and the kept outputs do not change. Other channel counts are left alone."""
    n_old = int(sd[f"{layer}bias"].shape[0]) if f"{layer}bias" in sd else 0
    if (n_new, n_old) not in ((12, 14), (12, 15), (14, 15)):
        return
    for name in ("weight", "bias"):
        sd[layer + name] = sd[layer + name][:n_new].clone()
    print(f"Warm start: kept fibre output channels 0-{n_new - 1} of the checkpoint's {n_old}", flush=True)


def _widen_192_warm_start(model: AtlasV9Model, sd: dict[str, torch.Tensor]) -> None:
    """Expand a 64/32-ch (96³/192³) checkpoint into a wider unified `CleanTrilinearDecoder` (e.g. c1=128, c0=64),
    optionally block-diagonal-merging a trained `FiberDecoder` into channels `[c1_old:c1_old+c1_fib]` at 96³ and
    `[c0_old:c0_old+c0_fib]` at 192³.

    Guarantees bit-for-bit identical winding outputs (`band`, `Q`, `phi_*`, `phasor`, `snap`) — and when 96³ is also
    widened to accommodate `FiberDecoder`'s 96³ branch, bit-for-bit identical 15-ch `fiber` outputs too — on step 0,
    while giving all heads direct bidirectional crosstalk at both 96³ and 192³ from step 1 onward.
    """
    model_sd = model.state_dict()
    if "decoder.block_192.first.weight" not in sd or "decoder.block_192.first.weight" not in model_sd:
        return
    c1_old = (
        int(sd["decoder.proj_96.0.weight"].shape[1])
        if "decoder.proj_96.0.weight" in sd
        else int(sd["decoder.block_96.first.weight"].shape[0])
    )
    c1_new = int(model.widths[2])
    c0_old = int(sd["decoder.block_192.first.weight"].shape[0])
    c0_new = int(model_sd["decoder.block_192.first.weight"].shape[0])
    if c1_new <= c1_old and c0_new <= c0_old:
        return

    has_fib_dec = (
        "heads.fiber.block_192.first.weight" in sd
        and "heads.fiber.skip0_proj.0.weight" in sd
        and "heads.fiber.out_proj.weight" in sd
    )
    has_fib_96 = (
        has_fib_dec
        and "heads.fiber.block_96.first.weight" in sd
        and "heads.fiber.ctx_96.c1.0.weight" in sd
        and "heads.fiber.proj_96.0.weight" in sd
    )
    c1_fib = int(sd["heads.fiber.block_96.first.weight"].shape[0]) if has_fib_96 else 0
    c0_fib = int(sd["heads.fiber.block_192.first.weight"].shape[0]) if has_fib_dec else 0
    merge_fib_96 = has_fib_96 and (c1_old + c1_fib <= c1_new) and ("decoder.block_96_ext.first.weight" in model_sd)
    merge_fib_192 = has_fib_dec and (c0_old + c0_fib <= c0_new)

    # 0) Optional 96³ widening (c1_old -> c1_new): transfer FiberDecoder's 96³ branch & block-diagonal-merge ctx_96.
    if c1_new > c1_old:
        ext_map = (
            ("decoder.y96_ext_proj.", "heads.fiber.y96_proj."),
            ("decoder.skip1_ext_proj.", "heads.fiber.skip1_proj."),
            ("decoder.block_96_ext.", "heads.fiber.block_96."),
        )
        for dst_pref, src_pref in ext_map:
            for k, v in model_sd.items():
                if not k.startswith(dst_pref):
                    continue
                fk = src_pref + k[len(dst_pref):]
                sd[k] = sd[fk].clone() if (merge_fib_96 and fk in sd and tuple(sd[fk].shape) == tuple(v.shape)) else v.clone()
        if "decoder.ctx_96.c1.0.weight" in model_sd:
            for layer in ("c1", "c2"):
                kw = f"decoder.ctx_96.{layer}.0.weight"
                dst_w = torch.zeros_like(model_sd[kw])
                if kw in sd and tuple(sd[kw].shape[:2]) == (c1_old, c1_old):
                    dst_w[:c1_old, :c1_old].copy_(sd[kw])
                else:
                    dst_w[:c1_old, :c1_old].copy_(model_sd[kw][:c1_old, :c1_old])
                if merge_fib_96:
                    dst_w[c1_old : c1_old + c1_fib, c1_old : c1_old + c1_fib].copy_(
                        sd[f"heads.fiber.ctx_96.{layer}.0.weight"]
                    )
                sd[kw] = dst_w
                for suf in ("1.weight", "1.bias"):
                    kn = f"decoder.ctx_96.{layer}.{suf}"
                    dst_n = model_sd[kn].clone()
                    if kn in sd and int(sd[kn].shape[0]) == c1_old:
                        dst_n[:c1_old].copy_(sd[kn])
                    if merge_fib_96:
                        dst_n[c1_old : c1_old + c1_fib].copy_(sd[f"heads.fiber.ctx_96.{layer}.{suf}"])
                    sd[kn] = dst_n
        dp96_k = "heads.delta_phi_96.weight"
        if dp96_k in sd and dp96_k in model_sd and tuple(sd[dp96_k].shape) != tuple(model_sd[dp96_k].shape):
            dst_dp = torch.zeros_like(model_sd[dp96_k])
            dst_dp[:, :c1_old].copy_(sd[dp96_k])
            sd[dp96_k] = dst_dp
    else:
        # Keep zero-init decoder.ctx_96 fresh if absent in source checkpoint.
        for k, v in model_sd.items():
            if k.startswith("decoder.ctx_96.") and k not in sd:
                sd[k] = v.clone()

    # 1) proj_96 (c1_new -> c0_new) & skip0_proj (33 -> c0_new)
    kp = "decoder.proj_96.0.weight"
    dst_p = torch.zeros_like(model_sd[kp])
    dst_p[:c0_old, :c1_old].copy_(sd[kp])
    if merge_fib_96 and merge_fib_192:
        dst_p[c0_old : c0_old + c0_fib, c1_old : c1_old + c1_fib].copy_(sd["heads.fiber.proj_96.0.weight"])
    elif merge_fib_192:
        dst_p[c0_old : c0_old + c0_fib, :c1_old].copy_(model_sd[kp][c0_old : c0_old + c0_fib, :c1_old])
    sd[kp] = dst_p
    for suf in ("1.weight", "1.bias"):
        k = f"decoder.proj_96.{suf}"
        dst = model_sd[k].clone()
        dst[:c0_old].copy_(sd[k])
        if merge_fib_96 and merge_fib_192:
            dst[c0_old : c0_old + c0_fib].copy_(sd[f"heads.fiber.proj_96.{suf}"])
        elif merge_fib_192:
            # Gentle initial scale when FiberDecoder's 96³ branch was not merged.
            dst[c0_old : c0_old + c0_fib].fill_(0.1 if suf == "1.weight" else 0.0)
        sd[k] = dst

    for suf in ("0.weight", "1.weight", "1.bias"):
        k = f"decoder.skip0_proj.{suf}"
        dst = model_sd[k].clone()
        dst[:c0_old].copy_(sd[k])
        if merge_fib_192:
            dst[c0_old : c0_old + c0_fib].copy_(sd[f"heads.fiber.skip0_proj.{suf}"])
        sd[k] = dst

    # 2) block_192: block-diagonal merge [sheet 0:c0_old | fiber c0_old:c0_old+c0_fib], zero off-diagonals
    if c0_new > c0_old:
        for conv_name in ("first", "skip"):
            k = f"decoder.block_192.{conv_name}.weight"
            src_d = sd[k]  # (c0_old, 2*c0_old, ...)
            dst = torch.zeros_like(model_sd[k]) if merge_fib_192 else model_sd[k].clone()
            dst[:c0_old].zero_()
            dst[:c0_old, :c0_old].copy_(src_d[:, :c0_old])
            dst[:c0_old, c0_new : c0_new + c0_old].copy_(src_d[:, c0_old : 2 * c0_old])
            if merge_fib_192:
                src_f = sd[f"heads.fiber.block_192.{conv_name}.weight"]
                dst[c0_old : c0_old + c0_fib, c0_old : c0_old + c0_fib].copy_(src_f[:, :c0_fib])
                dst[c0_old : c0_old + c0_fib, c0_new + c0_old : c0_new + c0_old + c0_fib].copy_(
                    src_f[:, c0_fib : 2 * c0_fib]
                )
            sd[k] = dst

        for norm_name in ("norm_first", "norm_second"):
            for suf in ("weight", "bias"):
                k = f"decoder.block_192.{norm_name}.{suf}"
                dst = model_sd[k].clone()
                dst[:c0_old].copy_(sd[k])
                if merge_fib_192:
                    dst[c0_old : c0_old + c0_fib].copy_(sd[f"heads.fiber.block_192.{norm_name}.{suf}"])
                sd[k] = dst

        k2 = "decoder.block_192.second.weight"
        dst2 = torch.zeros_like(model_sd[k2]) if merge_fib_192 else model_sd[k2].clone()
        dst2[:c0_old].zero_()
        dst2[:c0_old, :c0_old].copy_(sd[k2])
        if merge_fib_192:
            dst2[c0_old : c0_old + c0_fib, c0_old : c0_old + c0_fib].copy_(sd["heads.fiber.block_192.second.weight"])
        sd[k2] = dst2

        # 3) Winding heads reading feat (c0_new ch): preserve [0:c0_old], zero [c0_old:c0_new]
        for hk in ("heads.band.weight", "heads.Q.0.weight", "heads.phasor.ev_proj.weight"):
            if hk in sd and hk in model_sd and tuple(sd[hk].shape) != tuple(model_sd[hk].shape):
                dst = torch.zeros_like(model_sd[hk])
                dst[:, :c0_old].copy_(sd[hk])
                sd[hk] = dst
        sk = "heads.snap.inp.weight"
        if sk in sd and sk in model_sd and tuple(sd[sk].shape) != tuple(model_sd[sk].shape):
            # Input order is cat([feat(0:c0_new), cos, sin, bp]) -> move old trailing 3 channels to [c0_new:c0_new+3].
            dst = torch.zeros_like(model_sd[sk])
            dst[:, :c0_old].copy_(sd[sk][:, :c0_old])
            dst[:, c0_new : c0_new + 3].copy_(sd[sk][:, c0_old : c0_old + 3])
            sd[sk] = dst

        # 4) Unified 1x1 fiber head: copy trained FiberDecoder.out_proj into [c0_old:c0_old+c0_fib]
        if merge_fib_192 and "heads.fiber.weight" in model_sd:
            _drop_trailing_fiber_channels(sd, "heads.fiber.out_proj.", int(model_sd["heads.fiber.bias"].shape[0]))
            w_out = sd["heads.fiber.out_proj.weight"]
            b_out = sd["heads.fiber.out_proj.bias"]
            if tuple(b_out.shape) == tuple(model_sd["heads.fiber.bias"].shape):
                w_dst = torch.zeros_like(model_sd["heads.fiber.weight"])
                w_dst[:, c0_old : c0_old + c0_fib].copy_(w_out)
                for fk in [k for k in list(sd) if k.startswith("heads.fiber.")]:
                    sd.pop(fk)
                sd["heads.fiber.weight"] = w_dst
                sd["heads.fiber.bias"] = b_out.clone()


def _warm_start_from_ema(model: AtlasV9Model, ck: dict) -> None:
    """Load EMA weights, keeping fresh randomly-initialized/shape-changed v14 heads."""
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in ck["ema_model"].items()}
    if getattr(model, "geometry_v15", False):
        if getattr(model, "coarse_unet_2x", False) and not ck.get("cfg", {}).get("coarse_unet_2x"):
            # Warm-start 1-ViT coarse_unet_2x from coarse_pyramid_2x or single-scale v15:
            # transfer backbone + coarse_scale_embed + coarse_token_features + heads.phi_coarse,
            # clone backbone.down_projection -> decoder.encoder (pretrained DINOvol+WSM 3D CNN),
            # transfer all shape-matching decoder blocks AND pretrained fine heads (band, Q, snap).
            # Keep 24³ coarse-fusion bottleneck and delta_phi_48 fresh (zero-init) so step-0 phase stays clean.
            new_sd = model.state_dict()
            transferred = []
            for k in list(new_sd):
                if k.startswith("backbone.") and k in sd and tuple(sd[k].shape) == tuple(new_sd[k].shape):
                    new_sd[k] = sd[k].clone()
                    transferred.append("backbone")
                elif k == "coarse_scale_embed" and k in sd and tuple(sd[k].shape) == tuple(new_sd[k].shape):
                    new_sd[k] = sd[k].clone()
                    transferred.append("coarse_scale_embed")
                elif k.startswith("coarse_token_features."):
                    src_k = "decoder." + k[len("coarse_token_features."):]
                    if src_k in sd and tuple(sd[src_k].shape) == tuple(new_sd[k].shape):
                        new_sd[k] = sd[src_k].clone()
                        transferred.append("coarse_token_features")
                elif k.startswith("heads.phi_coarse."):
                    src_k = k if k in sd else ("heads.phi_24." + k[len("heads.phi_coarse."):])
                    if src_k in sd and tuple(sd[src_k].shape) == tuple(new_sd[k].shape):
                        new_sd[k] = sd[src_k].clone()
                        transferred.append("heads.phi_coarse")
                elif k.startswith(("heads.band.", "heads.Q.", "heads.phasor.", "heads.snap.")):
                    if k in sd and tuple(sd[k].shape) == tuple(new_sd[k].shape):
                        new_sd[k] = sd[k].clone()
                        transferred.append("heads." + k.split(".")[1])
                elif k.startswith("decoder.encoder."):
                    src_k = "backbone.down_projection." + k[len("decoder.encoder."):]
                    if src_k in sd and tuple(sd[src_k].shape) == tuple(new_sd[k].shape):
                        new_sd[k] = sd[src_k].clone()
                        transferred.append("decoder.encoder")
                elif k.startswith("decoder.") and k in sd and tuple(sd[k].shape) == tuple(new_sd[k].shape):
                    new_sd[k] = sd[k].clone()
                    transferred.append("decoder." + k.split(".")[1])
            print(
                f"Warm start (coarse_unet_2x): transferred {sorted(set(transferred))}; "
                f"24³ coarse fusion + delta_phi_48 start fresh",
                flush=True,
            )
            model.load_state_dict(new_sd, strict=True)
            return
        if getattr(model, "coarse_pyramid_2x", False) and not ck.get("cfg", {}).get("coarse_pyramid_2x"):
            # Warm-start coarse-to-fine pyramid from a single-scale (or legacy context_2x) v15 checkpoint:
            # initialize heads.phi_coarse from trained heads.phi_24, zero-init coarse_scale_embed & delta_phi_24.
            for k in [k for k in list(sd) if k.startswith(("context_encoder.", "heads.phi_context."))]:
                sd.pop(k)
            if "coarse_scale_embed" not in sd:
                sd["coarse_scale_embed"] = model.coarse_scale_embed.detach().clone()
            if not any(k.startswith("heads.phi_coarse.") for k in sd):
                for k in [k for k in list(sd) if k.startswith("heads.phi_24.")]:
                    sd["heads.phi_coarse." + k[len("heads.phi_24."):]] = sd.pop(k).clone()
            if not any(k.startswith("heads.delta_phi_24.") for k in sd):
                sd.update(model.heads["delta_phi_24"].state_dict(prefix="heads.delta_phi_24."))
        if getattr(model, "coarse_48_heads", False) and not ck.get("cfg", {}).get("coarse_48_heads"):
            # Warm-start 48³ coarse phi/band/Q heads from a 24³ coarse_pyramid_2x checkpoint:
            # keep all existing weights and initialize coarse_48_decoder + zero-init 48³ readout heads fresh.
            added_c48: list[str] = []
            if model.coarse_48_decoder is not None and not any(k.startswith("coarse_48_decoder.") for k in sd):
                sd.update(model.coarse_48_decoder.state_dict(prefix="coarse_48_decoder."))
                added_c48.append("coarse_48_decoder")
            for h_name in ("delta_phi_coarse_48", "band_coarse", "Q_coarse"):
                pref = f"heads.{h_name}."
                if h_name in model.heads and not any(k.startswith(pref) for k in sd):
                    sd.update(model.heads[h_name].state_dict(prefix=pref))
                    added_c48.append(f"heads.{h_name}")
            if added_c48:
                print(f"Warm start (coarse_48_heads): initialized fresh {added_c48} (zero-init parity)", flush=True)
        # Only a single-scale source may omit the entire context branch.
        # A partially saved branch must still fail strict loading.
        if (model.context_encoder is not None and not ck.get("cfg", {}).get("context_2x")
                and not any(k.startswith("context_encoder.") for k in sd)):
            sd.update(model.context_encoder.state_dict(prefix="context_encoder."))
        # v15 migrates the matching no-fiber model. Fail on any other structural mismatch.
        if "heads.delta_phi_96.weight" in sd:
            sd.pop("heads.delta_phi_96.weight")
            sd["decoder.neighbor.weight"] = torch.zeros_like(model.decoder.neighbor.weight)
        sd.update(_clone_context_phase_head(model, sd))
        model.load_state_dict(sd, strict=True)
        return
    _widen_192_warm_start(model, sd)
    if getattr(model.decoder, "ctx_48", None) is not None and not any(k.startswith("decoder.ctx_48.") for k in sd):
        sd.update(model.decoder.ctx_48.state_dict(prefix="decoder.ctx_48."))
    if getattr(model.decoder, "ctx_96", None) is not None and not any(k.startswith("decoder.ctx_96.") for k in sd):
        sd.update(model.decoder.ctx_96.state_dict(prefix="decoder.ctx_96."))
    for ph_name in ("phi_24", "delta_phi_48"):
        if ph_name in model.heads and isinstance(model.heads[ph_name], ResidualPhaseHead):
            old_k = f"heads.{ph_name}.weight"
            lin_k = f"heads.{ph_name}.linear.weight"
            if old_k in sd and lin_k not in sd:
                ph_sd = model.heads[ph_name].state_dict(prefix=f"heads.{ph_name}.")
                ph_sd[lin_k] = sd.pop(old_k).clone()
                sd.update(ph_sd)
    if int(getattr(model, "extra_vit_blocks", 0)) > 0:
        base_d = int(getattr(model, "_base_vit_depth", 10))
        for bi in range(base_d, len(model.backbone.blocks)):
            pref = f"backbone.blocks.{bi}."
            if not any(k.startswith(pref) for k in sd):
                sd.update(model.backbone.blocks[bi].state_dict(prefix=pref))
    if "phasor" in model.heads and not any(k.startswith("heads.phasor.") for k in sd):
        sd.update(model.heads["phasor"].state_dict(prefix="heads.phasor."))
    if "fiber" in model.heads:
        fib_sd = model.heads["fiber"].state_dict(prefix="heads.fiber.")
        for layer in ("heads.fiber.", "heads.fiber.out_proj."):   # unified 1x1 head / FiberDecoder
            if f"{layer}bias" in fib_sd:
                _drop_trailing_fiber_channels(sd, layer, int(fib_sd[f"{layer}bias"].shape[0]))
        saved_fib = {k: v for k, v in sd.items() if k.startswith("heads.fiber.")}
        grown = _grown_fiber_layers(model, sd)
        if not saved_fib:
            sd.update(fib_sd)
        elif grown and set(saved_fib) | set(grown) == set(fib_sd):
            sd.update(grown)
        elif set(saved_fib) != set(fib_sd) or any(tuple(saved_fib[k].shape) != tuple(fib_sd[k].shape) for k in fib_sd):
            print("Warm start: the checkpoint's fibre head does not fit this model; it starts from RANDOM weights",
                  flush=True)
            for k in list(saved_fib):
                sd.pop(k)
            sd.update(fib_sd)
    if "snap" in model.heads and not any(k.startswith("heads.snap.") for k in sd):
        sd.update(model.heads["snap"].state_dict(prefix="heads.snap."))
    elif "snap" in model.heads and hasattr(model.heads["snap"], "extra") and not any(k.startswith("heads.snap.extra.") for k in sd):
        # A trained snap head gains wider-reach layers: start them at zero, so the residual layers add nothing and the
        # model starts with the checkpoint's outputs.
        sd.update({k: torch.zeros_like(v) for k, v in model.heads["snap"].extra.state_dict(prefix="heads.snap.extra.").items()})
    if getattr(model, "decoder_96_only", False):
        # Allow warm-starting a 96³-only model from a full-192³ checkpoint by dropping removed
        # 192³ decoder layers and re-initializing shape-changed 96³ heads while preserving shared weights.
        model_sd = model.state_dict()
        sd = {
            k: (sd[k] if (k in sd and tuple(sd[k].shape) == tuple(v.shape)) else v)
            for k, v in model_sd.items()
        }
    model.load_state_dict(sd, strict=True)


def _has_logged_val_step(log_path: Path, step: int, version: int = SELECTION_VERSION) -> bool:
    if not log_path.is_file():
        return False
    for line in log_path.read_text().splitlines():
        try:
            rec = json.loads(line)
            if (rec.get("kind") == "val" and rec.get("selection_version") == version
                    and int(rec.get("step", -1)) == int(step)):
                return True
        except Exception:
            continue
    return False


def _v15_train_metrics(avg):
    face = (f"face_loss={avg['face_loss']:.5f} face_weight={avg['face_weight']:.5f} "
            f"face_paired={avg['face_paired']:.1%} " if "face_loss" in avg else "")
    if "face_signed_loss" in avg:
        face += f"face_signed_loss={avg['face_signed_loss']:.5f} face_signed_weight={avg['face_signed_weight']:.5f} "
    if "face_count_loss" in avg:
        face += f"face_count_loss={avg['face_count_loss']:.5f} face_count_weight={avg['face_count_weight']:.5f} "
    if "context_winding_loss" in avg:
        face += (f"context_winding_loss={avg['context_winding_loss']:.5f} "
                 f"context_winding_weight={avg['context_winding_weight']:.5f} ")
    if "context_direction_loss" in avg:
        face += (f"context_direction_loss={avg['context_direction_loss']:.5f} "
                 f"context_direction_weight={avg['context_direction_weight']:.5f} "
                 f"outer_pred={avg['outer_pred']:.3f} outer_ref={avg['outer_ref']:.3f} "
                 f"face_diagonal={avg['face_diagonal']:.1%} ")
    elif "outer_pred" in avg:
        face += (f"outer_pred={avg['outer_pred']:.3f} outer_ref={avg['outer_ref']:.3f} "
                 f"face_diagonal={avg['face_diagonal']:.1%} ")
    if "context_label_loss" in avg:
        face += (f"context_label_loss={avg['context_label_loss']:.5f} "
                 f"context_label_weight={avg['context_label_weight']:.5f} "
                 f"context_labeled={avg['context_labeled']:.1%} ")
    if "delta_48_rms" in avg:
        s48 = f" d48_sat={avg['delta_48_sat']:.1%}" if "delta_48_sat" in avg else ""
        if "delta_24_rms" in avg:
            s24 = f" d24_sat={avg['delta_24_sat']:.1%}" if "delta_24_sat" in avg else ""
            face += (
                f"coarse_w={avg.get('coarse_winding_loss', 0.0):.4f} "
                f"d24_rms={avg['delta_24_rms']:.3f}{s24} d48_rms={avg['delta_48_rms']:.3f}{s48} "
            )
        else:
            face += (
                f"coarse_w={avg.get('coarse_winding_loss', 0.0):.4f} "
                f"d48_rms={avg['delta_48_rms']:.3f}{s48} "
            )
    if "siamese_phi96_loss" in avg:
        face += (
            f"siam96={avg['siamese_phi96_loss']:.4f} siam192={avg['siamese_phi192_loss']:.4f} "
            f"siam_b={avg['siamese_band_loss']:.4f} siam_w={avg.get('siamese_overlap_weight', 0.0):.3f} "
            f"siam_p={avg.get('siamese_paired', 0.0):.0%} "
        )
    if "coarse_siamese_loss" in avg:
        face += (
            f"csiam={avg['coarse_siamese_loss']:.4f} csiam_w={avg.get('coarse_siamese_weight', 0.0):.3f} "
            f"csiam_p={avg.get('coarse_siamese_paired', 0.0):.0%} "
        )
    if "distill_feat_loss" in avg:
        face += (
            f"dist_f={avg['distill_feat_loss']:.4f} dist_p={avg['distill_phase_loss']:.4f} "
            f"dist_b={avg['distill_band_loss']:.4f} dist_q={avg['distill_q_loss']:.4f} "
            f"dist_w={avg.get('distill_weight', 0.0):.3f} "
        )
    if "coarse_band_loss" in avg:
        face += f"cb={avg['coarse_band_loss']:.4f} "
    if "coarse_q_loss" in avg:
        face += f"cq={avg['coarse_q_loss']:.4f} "
    if "coarse_context_q_loss" in avg:
        face += f"cctx_q={avg['coarse_context_q_loss']:.4f} "
    if "coarse_int_lock_loss" in avg:
        face += f"cint={avg['coarse_int_lock_loss']:.4f}(f={avg.get('coarse_int_frac_mae', 0.0):.3f}) "
    if "coarse_context_int_lock_loss" in avg:
        face += f"cctx_int={avg['coarse_context_int_lock_loss']:.4f} "
    if "coarse_d48_rms" in avg:
        face += f"cd48_rms={avg['coarse_d48_rms']:.3f} "
    pgrad = (
        f"phase_grad(c/24/48)={avg.get('gn_phi_coarse', 0):.4g}/{avg.get('gn_delta_phi_24', 0):.4g}/{avg.get('gn_delta_phi_48', 0):.4g} "
        if "delta_24_rms" in avg
        else (
            f"phase_grad(c/48)={avg.get('gn_phi_coarse', 0):.4g}/{avg.get('gn_delta_phi_48', 0):.4g} "
            if "delta_48_rms" in avg
            else f"phase_grad(24/48)={avg.get('gn_phi_24', 0):.4g}/{avg.get('gn_delta_phi_48', 0):.4g} "
        )
    )
    return (
        f"conditioned={avg['conditioned']:.1%} overlap={avg['overlap_loss']:.5f} {face}"
        f"winding={avg['winding_loss']:.4f} placement={avg['placement_loss']:.4f} "
        f"scaled={avg['scaled_fraction']:.2%} crossing={avg['crossing_loss']:.5f} "
        f"bracket1={avg['cross_bracket']:.2%} slope={avg['integer_slope_loss']:.4f} "
        f"flat={avg['flat_fraction']:.3%} snap_slope={avg['snap_slope_loss']:.4f} "
        f"{pgrad}"
        f"grad_phasor={avg.get('gn_phasor', 0):.4g} grad_snap={avg.get('gn_sna', 0):.4g} "
    )


def _legacy_train_metrics(cfg, avg):
    grad_192 = ""
    if cfg["phase_crossing_weight"]:
        grad_192 += (f"cross_center={avg['cross_center']:.5f} cross_side={avg['cross_side']:.5f} "
                     f"bracket1={avg['cross_bracket']:.2%} ")
    if cfg["pooled_phasor_grid"]:
        grad_192 += (
            f"grad_phasor={avg.get('gn_phasor', 0):.4g} "
            f"ph_place={avg.get('phasor_place', float('nan')):.3f} "
            f"ph_mae={avg.get('phasor_int_mae', float('nan')):.3f} "
            f"ph_d2={avg.get('phasor_d2', float('nan')):.4f} "
            f"ph_tan={avg.get('phasor_tan', float('nan')):.4f} "
            f"ph_rms={avg.get('phasor_rms', float('nan')):.3f} "
            f"ph_max={avg.get('phasor_max', float('nan')):.3f} "
            f"ph_rev={avg.get('phasor_rev', float('nan')):.3%} "
        )
    if cfg["phase_monotonicity_weight"]:
        grad_192 += (f"mono192={avg.get('mono192', float('nan')):.4f} "
                     f"reverse192={avg.get('reverse192', float('nan')):.3%} ")
    if cfg.get("phase_macro_mono_weight", 0.0):
        grad_192 += f"b_rev={avg.get('base_macro_rev', float('nan')):.3%} "
    if cfg.get("phase_airgap_laplacian_weight", 0.0):
        grad_192 += f"lap_gap={avg.get('phase_airgap_lap', float('nan')):.4f} "
    if cfg.get("phase_int_slope_weight", 0.0):
        grad_192 += (
            f"islope={avg.get('int_slope_loss', float('nan')):.4f} "
            f"flat(96/192)={avg.get('int_slope_flat96', float('nan')):.3%}/"
            f"{avg.get('int_slope_flat192', float('nan')):.3%} "
        )
    if cfg.get("sheet_int_192_weight", 0.0) or cfg.get("phase_snap_width", 0):
        grad_192 += (
            f"sheet_int={avg.get('sheet_int_loss', float('nan')):.4f} "
            f"sheet_mae={avg.get('sheet_int_mae', float('nan')):.4f} "
            f"sheet_in01={avg.get('sheet_int_within01', float('nan')):.2%} "
            f"snap_rms={avg.get('snap_rms', float('nan')):.4f} "
            f"snap_slope={avg.get('snap_slope_loss', float('nan')):.4f} "
            f"snap_viol={avg.get('snap_slope_viol', float('nan')):.2%} "
        )
    if cfg.get("phase_gt_192_weight", 0.0):
        grad_192 += (
            f"gt192={avg.get('g192_phase_gt_loss', float('nan')):.4f} "
            f"gt192_mae={avg.get('g192_phase_case_a_mae', float('nan')):.4f} "
        )
    if cfg.get("band_ridge_int_weight", 0.0):
        grad_192 += (
            f"ridge_int={avg.get('ridge_int_loss', float('nan')):.4f} "
            f"ridge_mae={avg.get('ridge_frac_mae', float('nan')):.4f} "
            f"ridge_share={avg.get('ridge_share', float('nan')):.3%} "
        )
    if cfg.get("phase_coarse_mono_weight", 0.0):
        grad_192 += (f"c_rev96={avg.get('c_rev96', float('nan')):.3%} "
                     f"c_rev192={avg.get('c_rev192', float('nan')):.3%} ")
    if "air_share" in avg:
        grad_192 += (
            f"air(share={avg['air_share']:.2%},band={avg['air_band_loss']:.4f}/{avg['air_band_p']:.3f},"
            f"fib={avg.get('air_fiber_loss', float('nan')):.4f}/{avg.get('air_fiber_p', float('nan')):.3f}) "
        )
    if cfg.get("hfiber_loss_weight", 0.0):
        grad_192 += (
            f"hf(c={avg.get('hfiber_const_loss', 0.0):.3f},"
            f"i={avg.get('hfiber_int_loss', 0.0):.3f},"
            f"b={avg.get('hfiber_band_loss', 0.0):.3f},"
            f"t={avg.get('hfiber_tan_loss', 0.0):.3f}) "
        )
    if cfg.get("fiber_loss_weight", 0.0):
        pres = str(cfg.get("fiber_presence_loss", "bce"))
        fib_extra = ""
        if "fiber_body_bce" in avg:
            fib_extra += f",body={avg['fiber_body_bce']:.3f}/{avg.get('fiber_body_dice', float('nan')):.3f}"
        if "fiber_ortho_loss" in avg:
            fib_extra += f",ortho={avg['fiber_ortho_loss']:.4f}/{avg.get('fiber_ortho_nt2', float('nan')):.3f}"
        grad_192 += (
            f"fib({pres}={avg.get(f'fiber_{pres}', float('nan')):.4f},"
            f"dice={avg.get('fiber_dice_loss', float('nan')):.3f},"
            f"dir={avg.get('fiber_dir', float('nan')):.3f}{fib_extra}) "
        )
    head_stats = (
        f"fine_rms={avg.get('fine_rms',0):.5f} "
        f"phase_grad(24/48/96)={avg.get('gn_phi_24',0):.4g}/{avg.get('gn_delta_phi_48',0):.4g}/{avg.get('gn_delta_phi_96',0):.4g} "
    )
    phase_stats = (
        f"pgt={avg.get('phase_gt_loss',0):.3f} a_mae={avg.get('phase_case_a_mae',0):.3f} "
        f"frac={avg.get('phase_fractional_loss',0):.3f} d2={avg.get('phase_d2_loss',0):.4f} "
        f"loc={avg.get('phase_localization_loss',0):.3f} "
    )
    grad_192 += f"tan={avg.get('phase_tan_loss',0):.4f} gf={avg.get('phase_gfloor_loss',0):.3f} "
    mv_stats = f"mv={avg['mv_mae']:.3f} " if "mv_mae" in avg else ""
    return phase_stats + head_stats + grad_192 + mv_stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--reset-opt", action="store_true", help="Resume model/EMA/step with a fresh AdamW optimizer.")
    args = ap.parse_args()

    cfg = load_v9_config(args.config, resume=args.resume)
    if args.reset_opt:
        cfg["resume_reset_opt"] = True
    v15 = cfg.get("architecture") == V15
    selection_version = ANCHORED_SELECTION if v15 else SELECTION_VERSION
    if cfg["disable_thp"]:
        _disable_thp()

    sys.stdout.reconfigure(line_buffering=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    if cfg.get("cuda_memory_fraction") and torch.cuda.is_available():
        # vc_reader's CUDA transforms (CT normalisation, fibre-line components) allocate from CUDA's own pool, outside
        # PyTorch's cache; without a cap the cache can take the whole card and those calls fail with out of memory.
        torch.cuda.set_per_process_memory_fraction(float(cfg["cuda_memory_fraction"]), torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    # cuDNN autotuning: crops have fixed shapes, and without it cuDNN falls back to a direct kernel without tensor cores
    # for the backward of dilated 3³ convolutions (snap head: 205 -> 68 ms per 192³ crop on a 5090).
    torch.backends.cudnn.benchmark = bool(cfg.get("cudnn_benchmark", False))
    torch.manual_seed(int(cfg["seed"]) + rank)

    device = torch.device(f"cuda:{local_rank}" if is_ddp else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(cfg["out"])
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    index_data = json.loads(Path(cfg["index_path"]).read_bytes())
    if cfg.get("geometry_scale", 1.) != 1. / index_data.get("surface_downsample", 1):
        raise ValueError("geometry_scale must match the index surface_downsample")
    if is_main:
        print(
            f"Atlas index ready (world={world_size}, side={cfg['side']}): "
            f"train={len(index_data['train_windows'])}, val={len(index_data['val_windows'])}",
            flush=True,
        )

    has_resume = bool(cfg["resume"])
    warm_start = cfg["warm_start"]
    rebaseline = False
    model = build_v9_model(
        cfg,
        init_backbone=("none" if has_resume or warm_start else str(cfg["init_backbone"])),
        grad_checkpointing=bool(cfg["grad_checkpointing"]),
    ).to(device)
    if device.type == "cuda" and bool(cfg.get("channels_last_3d", True)):
        model.enable_channels_last_3d()

    start_step = 0
    best_score = 999.0
    best_stitch_score = 999.0
    resumed_opt_sd = None
    resumed_ema_sd = None
    if warm_start:
        if any((out_dir / name).exists() for name in ("log.jsonl", "last.pt", "best.pt")):
            raise FileExistsError(f"Use a fresh warm-start directory or --resume from last.pt: {out_dir}")
        source = torch.load(warm_start, weights_only=True, map_location="cpu", mmap=True)
        _warm_start_from_ema(model, source)
        if is_main:
            print(f"Warm-started from {warm_start} EMA at step {source['step']} with fresh optimizer and schedule")
        del source
    if has_resume:
        ck = torch.load(cfg["resume"], map_location="cpu", weights_only=False)
        start_step = int(ck.get("step", 0))
        sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in ck["model"].items()}
        grown = _grown_fiber_layers(model, sd)
        sd.update(grown)
        cloned_ctx_head = _clone_context_phase_head(model, sd)
        sd.update(cloned_ctx_head)
        model.load_state_dict(sd, strict=True)
        best_score, rebaseline = _resume_selection(ck, selection_version)
        best_stitch_score = float(ck.get("best_stitch_score", 999.0))
        if bool(cfg.get("resume_reset_best", False)):
            # A resume into a new run directory otherwise inherits the source run's best score.
            best_score = 999.0
            best_stitch_score = 999.0
        if rebaseline and any((out_dir / name).exists() for name in ("best.pt", "last.pt")):
            raise FileExistsError(f"Selection changed. Use a new output directory or resume its last.pt: {out_dir}")
        reset_opt = bool(cfg.get("resume_reset_opt", False))
        resumed_opt_sd = None if reset_opt else ck.get("opt")
        resumed_ema_sd = ck.get("ema_model")
        if is_main:
            opt_note = " with FRESH optimizer" if reset_opt else ""
            print(f"Resumed from {cfg['resume']} at step {start_step} (best_score={best_score:.3f}){opt_note}", flush=True)
            if grown:
                print(f"Fibre head gained {len(grown)} zero-initialised tensors ({sorted(grown)}); model, EMA and "
                      f"optimizer state of all other parameters resumed", flush=True)
            if cloned_ctx_head:
                print(f"Cloned heads.phi_24 -> heads.phi_context ({len(cloned_ctx_head)} tensors) for exact step-0 parity",
                      flush=True)

    if is_main:
        (out_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2))

    # Synchronize fresh rank-seeded weights from rank 0 BEFORE copying EMA so all ranks
    # share identical initial student and teacher weights at initial validation.
    if is_ddp and not has_resume:
        broadcast_model_state_ddp(model, src=0)

    # Dedicated frozen EMA eval copy (never mutate live model via apply_to inside DDP!)
    ema_model = copy.deepcopy(model).eval()
    ema_model.requires_grad_(False)
    if resumed_ema_sd is not None:
        esd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in resumed_ema_sd.items()}
        esd.update(_grown_fiber_layers(ema_model, esd))
        esd.update(_clone_context_phase_head(ema_model, esd))
        ema_model.load_state_dict(esd, strict=True)
        resumed_ema_sd = None

    # Optional frozen 2-ViT coarse-pyramid teacher for annealed dense distillation (freed once decay reaches 0).
    distill_teacher: AtlasV9Model | None = None
    if (
        v15
        and float(cfg.get("distill_weight", 0.0)) > 0.0
        and str(cfg.get("distill_teacher_ckpt", "")).strip()
        and compute_distill_scale(start_step + 1, int(cfg["distill_hold_steps"]), int(cfg["distill_decay_steps"])) > 0.0
    ):
        t_path = str(cfg["distill_teacher_ckpt"])
        t_ck = torch.load(t_path, map_location="cpu", weights_only=False)
        t_cfg = dict(t_ck["cfg"])
        t_cfg["grad_checkpointing"] = False
        t_cfg["coarse_grad_checkpointing"] = False
        t_cfg["triton_attention_48"] = bool(cfg.get("triton_attention_48", False))
        t_cfg["triton_stem_grad"] = False
        t_cfg["triton_encoder_grad"] = False
        t_cfg["triton_decoder_grad"] = False
        t_cfg["cuda_winograd"] = False
        distill_teacher = build_v9_model(t_cfg, init_backbone="none", grad_checkpointing=False).to(device).eval()
        t_sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in t_ck["ema_model"].items()}
        distill_teacher.load_state_dict(t_sd, strict=True)
        distill_teacher.requires_grad_(False)
        if device.type == "cuda" and bool(cfg.get("channels_last_3d", True)):
            distill_teacher.enable_channels_last_3d()
        if is_main:
            print(
                f"Loaded frozen 2-ViT distillation teacher from {t_path} (step {t_ck.get('step')}); "
                f"hold={cfg['distill_hold_steps']} decay={cfg['distill_decay_steps']}",
                flush=True,
            )
        del t_ck, t_sd

    use_compile = bool(cfg.get("compile_model", False)) and device.type == "cuda"
    if use_compile:
        if is_ddp and v15:
            # The bucket splitter can return Python integers as graph outputs,
            # which AOTAutograd expects to be FX nodes. Compile the intact
            # model, leaving gradient synchronization to ordinary DDP.
            torch._dynamo.config.optimize_ddp = False
        # compile_mode: None (default) or a torch.compile mode such as "max-autotune-no-cudagraphs".
        compile_kw = {"mode": cfg["compile_mode"]} if cfg.get("compile_mode") else {}
        model = torch.compile(model, **compile_kw)
        ema_model = torch.compile(ema_model, **compile_kw)

    base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    ema_base = ema_model._orig_mod if hasattr(ema_model, "_orig_mod") else ema_model
    ema_coarse_fn = (
        torch.compile(ema_base.predict_coarse, **compile_kw)
        if (use_compile and v15 and float(cfg.get("coarse_siamese_weight", 0.0)) > 0.0)
        else (ema_base.predict_coarse if (v15 and float(cfg.get("coarse_siamese_weight", 0.0)) > 0.0) else None)
    )
    groups = base_model.parameter_groups(
        down_projection_lr=float(cfg["down_projection_lr"]),
        backbone_lr=float(cfg["backbone_lr"]),
        extra_backbone_lr=None if cfg.get("extra_backbone_lr") is None else float(cfg["extra_backbone_lr"]),
        decoder_lr=float(cfg["decoder_lr"]),
        head_lr=float(cfg["head_lr"]),
        localizer_lr=float(cfg["localizer_lr"]),
        snap_lr=float(cfg.get("snap_lr", 3.0e-4)),
        context_lr=float(cfg.get("context_lr", 1.e-4)),
        context_head_lr=None if cfg.get("context_head_lr") is None else float(cfg["context_head_lr"]),
        coarse_lr=float(cfg.get("coarse_lr", 1.e-4)),
        fiber_lr=None if cfg.get("fiber_lr") is None else float(cfg["fiber_lr"]),
    )
    base_lrs = {g["name"]: float(g["lr"]) for g in groups}
    opt = torch.optim.AdamW(groups, weight_decay=float(cfg["weight_decay"]), fused=torch.cuda.is_available())
    if resumed_opt_sd is not None:
        opt.load_state_dict(_extend_fiber_opt_state(resumed_opt_sd, opt))
        for pg in opt.param_groups:
            pg["weight_decay"] = float(cfg["weight_decay"])
        resumed_opt_sd = None

    wrapper = _V9TrainStepModule(model, compile_loss=use_compile)
    ddp_runner = (
        DDP(
            wrapper,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        if is_ddp
        else wrapper
    )

    if is_main:
        pcounts = {g["name"]: round(sum(p.numel() for p in g["params"]) / 1e6, 2) for g in groups}
        version = f"v14 (phasor {cfg['pooled_phasor_grid']}³)" if cfg["pooled_phasor_grid"] else "v14 (pyramid)"
        if v15:
            version = "v15 (geometry)"
        if cfg.get("decoder_96_only"):
            version += " [96³ slim]"
        print(
            f"=== Atlas {version} params (M): {pcounts} | ct_norm={cfg['ct_norm']} | "
            f"lr_sched={cfg['lr_schedule']}(decay={cfg['lr_decay_steps']}) | steps={start_step}->{cfg['steps']} ===",
            flush=True,
        )
        if cfg.get("phase_macro_mono_weight", 0.0) or cfg.get("phase_airgap_laplacian_weight", 0.0):
            print(
                f"Base air-gap regularizers: macro_mono={cfg['phase_macro_mono_weight']} "
                f"(rel_margin={cfg['phasor_mono_rel_margin']} local={cfg['phasor_mono_local_weight']}) "
                f"airgap_lap={cfg['phase_airgap_laplacian_weight']}",
                flush=True,
            )
        if v15:
            print(f"Global winding weight={cfg['winding_weight']} placement={cfg['placement_weight']} "
                  f"crossing={cfg['crossing_weight']} margin={cfg['crossing_margin']} turns/vx")
        elif not cfg["multiview_loss_weight"] and not cfg["multiview_every_n_batches"]:
            print("Multiview disabled (no paired crops or EMA training passes)", flush=True)
        if cfg.get("phase_crossing_weight"):
            print(f"Aligned phase crossing weight={cfg['phase_crossing_weight']} margin=0.02 wraps/vx", flush=True)
        if cfg.get("phase_monotonicity_weight"):
            print(f"Refinement monotonicity weight={cfg['phase_monotonicity_weight']} "
                  f"margin={cfg['phase_monotonicity_margin']} wraps/vx", flush=True)
        if not v15 and cfg["pooled_phasor_grid"]:
            print(
                f"PooledPhasorHead grid={cfg['pooled_phasor_grid']}³ max_turns={cfg['pooled_phasor_max_turns']} "
                f"w={cfg['phasor_loss_weight']} d2={cfg['phasor_d2_weight']}(gap_boost={cfg['phasor_airgap_d2_boost']}) "
                f"tan={cfg['phasor_tan_weight']} mono={cfg['phasor_mono_weight']} "
                f"(rel_margin={cfg['phasor_mono_rel_margin']} local={cfg['phasor_mono_local_weight']}) "
                f"trunk_delay={cfg['trunk_warmup_delay_steps']} trunk_ramp={cfg['trunk_warmup_ramp_steps']}",
                flush=True,
            )

    batch_size = int(cfg["batch"])
    accum = int(cfg["accum"])
    train_ds = build_train_dataset(cfg, index_data, start_step=start_step, rank=rank)
    augment_ct = NativeCTAugment(cfg["native_ct_aug"]) if cfg.get("native_ct_aug") else None
    if is_main and (train_ds._densified_by_win or train_ds._pseudo_items):
        p_scrolls = len({it["scroll"] for it in train_ds._pseudo_items})
        print(
            f"[PSEUDO] densified_windows={len(train_ds._densified_by_win)} | "
            f"standalone_cubes={len(train_ds._pseudo_items)} ({p_scrolls} scrolls) | "
            f"p_pseudo={cfg['pseudo_prob']}->{cfg['pseudo_prob_final']} | "
            f"pseudo_loss_weight={cfg['pseudo_loss_weight']} | code3={cfg['pseudo_enable_code3']} | "
            f"min_count(human={cfg['scroll_balance_min_count']},pseudo={cfg['pseudo_scroll_balance_min_count']})",
            flush=True,
        )
    train_pf = int(cfg.get("prefetch_factor", 4)) if int(cfg["workers"]) > 0 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(cfg["workers"]),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        collate_fn=collate_v9_batch,
        persistent_workers=int(cfg["workers"]) > 0,
        prefetch_factor=train_pf,
        worker_init_fn=_v9_worker_init_fn if int(cfg["workers"]) > 0 else None,
    )

    val_ds_full = build_val_dataset(cfg, index_data)
    max_val_cubes = min(len(val_ds_full), int(cfg["val_batches"]) * batch_size)
    val_nw = int(cfg["val_workers"])
    val_groups = {
        (index_data["scrolls"][w["scroll_idx"]]["scroll"], tuple(int(v) for v in w["low_xyz"])): tuple(w["val_groups"])
        for w in index_data["val_windows"] if w.get("val_groups")
    }
    side_groups = frozenset(index_data.get("side_val_groups", ()))
    val_side_every = int(cfg.get("val_side_groups_every", 0))
    val_skip_groups = frozenset(str(g) for g in (cfg.get("val_skip_groups") or ()))

    # Split val indices into core (sel_v4 + all primary groups) vs auxiliary side_groups (unnumbered, etc.),
    # dropping any explicitly skipped groups (e.g. legacy old_labels).
    all_val_indices = [
        i_w for i_w in range(max_val_cubes)
        if not val_skip_groups.intersection(index_data["val_windows"][i_w].get("val_groups") or ())
    ]
    if val_side_every > 0 and side_groups:
        core_val_indices: list[int] = []
        side_val_indices: list[int] = []
        for i_w in all_val_indices:
            w_i = index_data["val_windows"][i_w]
            gs_i = w_i.get("val_groups") or ()
            if side_groups.intersection(gs_i):
                side_val_indices.append(i_w)
            else:
                core_val_indices.append(i_w)
    else:
        core_val_indices = all_val_indices
        side_val_indices = []

    def _load_or_cache_val_shard(indices: list[int], tag: str) -> list[dict]:
        if not indices:
            return []
        local_idx = indices[rank::world_size] if is_ddp else indices
        if not local_idx:
            return []
        cache_file: Path | None = None
        cdir_s = str(cfg.get("cache_dir", "")).strip()
        if cdir_s:
            idx_p = Path(str(cfg["index_path"]))
            st_m = idx_p.stat() if idx_p.is_file() else None
            key_str = json.dumps([
                str(idx_p.resolve()),
                int(st_m.st_mtime) if st_m else 0,
                int(st_m.st_size) if st_m else 0,
                int(cfg["side"]),
                bool(val_ds_full.context_2x),
                int(cfg["points_per_sheet"]),
                int(cfg.get("token_patch_size", 8)),
                int(max_val_cubes),
                int(batch_size),
                int(rank),
                int(world_size),
                tag,
                len(local_idx),
                sorted(val_skip_groups),
            ])
            h = hashlib.sha1(key_str.encode()).hexdigest()[:16]
            c_dir = Path(cdir_s) / "val_shard_cache"
            c_dir.mkdir(parents=True, exist_ok=True)
            cache_file = c_dir / f"val_{tag}_r{rank}of{world_size}_{h}.pt"
            if cache_file.is_file():
                try:
                    t_c0 = time.monotonic()
                    loaded = torch.load(cache_file, map_location="cpu", weights_only=False)
                    if is_main:
                        print(f"[VAL CACHE] Loaded {tag} shard ({len(loaded)} batches/rank) from NVMe in {time.monotonic()-t_c0:.1f}s", flush=True)
                    return loaded
                except Exception as e:
                    if is_main:
                        print(f"[VAL CACHE] Ignoring corrupt cache {cache_file.name}: {e}", flush=True)
        t_l0 = time.monotonic()
        loader = DataLoader(
            Subset(val_ds_full, local_idx),
            batch_size=batch_size,
            shuffle=False,
            num_workers=val_nw,
            pin_memory=False,
            collate_fn=collate_v9_batch,
            persistent_workers=False,
            prefetch_factor=2 if val_nw > 0 else None,
            worker_init_fn=_v9_worker_init_fn if val_nw > 0 else None,
        )
        batches = list(loader)
        if is_main:
            print(f"[VAL CACHE] Materialized {tag} shard ({len(batches)} batches/rank) in {time.monotonic()-t_l0:.1f}s", flush=True)
        if cache_file is not None:
            try:
                tmp_c = cache_file.with_suffix(f".tmp.{os.getpid()}.pt")
                torch.save(batches, tmp_c)
                tmp_c.replace(cache_file)
            except Exception as e:
                if is_main:
                    print(f"[VAL CACHE] Failed to persist {cache_file.name}: {e}", flush=True)
        return batches

    val_core_cache: list[dict] | None = None
    val_side_cache: list[dict] | None = None

    def _get_val_batches(include_side: bool = True) -> list[dict]:
        nonlocal val_core_cache, val_side_cache
        if val_core_cache is None:
            val_core_cache = _load_or_cache_val_shard(core_val_indices, "core" if side_val_indices else "all")
        if not include_side or not side_val_indices:
            return val_core_cache
        if val_side_cache is None:
            val_side_cache = _load_or_cache_val_shard(side_val_indices, "side")
        return val_core_cache + val_side_cache

    val_compiled_bs = (1, batch_size) if use_compile else ()
    figure_procs: list | None = [] if cfg["val_async_figures"] else None

    if int(cfg["n_val_pairs"]) > 0 and not v15:
        raise ValueError("n_val_pairs needs the neighbour-conditioned v15 architecture")
    val_pair_windows = val_pairs.pair_windows(index_data["val_windows"][:max_val_cubes], int(cfg["n_val_pairs"]))
    val_pair_cts: dict | None = None

    def _pair_options(at_step: int) -> dict:
        nonlocal val_pair_cts
        if not val_pair_windows:
            return {}
        names = [s["scroll"] for s in index_data["scrolls"]]
        if val_pair_cts is None:
            held = range(v_start, v_end) if is_ddp else range(max_val_cubes)
            mine = {(int(w["scroll_idx"]), *w["low_xyz"]) for w in (index_data["val_windows"][i] for i in held)}
            val_pair_cts = val_pairs.read_pairs(
                val_ds_full, [w for w in val_pair_windows if (int(w["scroll_idx"]), *w["low_xyz"]) in mine],
                int(cfg["neighbor_stride"]))
        n_vis = int(cfg["n_vis_pairs"])
        labels = pick_val_figures(val_pair_windows, names, min(1, n_vis), max(0, n_vis - 1),
                                  at_step // int(cfg["val_every"]))
        return {"pairs": val_pair_cts, "pair_labels": labels}

    def _figure_labels(at_step: int) -> dict | None:
        if int(cfg["n_vis_rotating"]) <= 0:
            return None
        vis_wins = [index_data["val_windows"][i] for i in core_val_indices]
        return pick_val_figures(vis_wins, [s["scroll"] for s in index_data["scrolls"]],
                                int(cfg["n_vis_cubes"]), int(cfg["n_vis_rotating"]), at_step // int(cfg["val_every"]))
    n_val_ov = int(cfg.get("val_overlap_pairs", 0))
    val_ov_windows = (
        val_overlap.select_overlap_windows(index_data["val_windows"][:max_val_cubes], n_val_ov, side_groups=side_groups)
        if n_val_ov > 0
        else []
    )
    val_ov_cache: list[dict] | None = None

    def _run_val_overlap() -> tuple[dict[str, float], float]:
        nonlocal val_ov_cache
        if not val_ov_windows:
            return {}, 0.0
        if val_ov_cache is None:
            shard = val_ov_windows[rank::world_size] if is_ddp else val_ov_windows
            val_ov_cache = val_overlap.read_overlap_pairs(
                val_ds_full, shard, token_patch_size=int(cfg.get("token_patch_size", 8)),
            )
        return val_overlap.run_overlap_validation(ema_base, val_ov_cache, device, is_ddp=is_ddp)
    context_figures = bool(
        cfg.get("coarse_pyramid_2x") or cfg.get("coarse_unet_2x")
        or cfg.get("context_winding_weight") or cfg.get("context_label_weight")
    )
    probe_count = cfg.get("context_val_cubes", 0)
    probe_batches = None

    def _context_probe(at_step):
        nonlocal probe_batches
        if not probe_count:
            return
        if probe_batches is None:
            indices = context_indices(index_data["val_windows"][:max_val_cubes],
                                      [s["scroll"] for s in index_data["scrolls"]], probe_count, side_groups)
            if not indices:
                raise ValueError("No eligible certified windows for context diagnostics")
            # Isolate loader seeding from training. Each rank caches only its assigned validation cubes.
            probe_batches = list(DataLoader(
                Subset(val_ds_full, indices[rank::world_size]), batch_size=batch_size,
                num_workers=min(val_nw, 4), collate_fn=collate_v9_batch, worker_init_fn=_v9_worker_init_fn,
                generator=torch.Generator().manual_seed(int(cfg["seed"]) + rank)))
        if device.type == "cuda":
            torch.cuda.empty_cache()
        probe = run_validation(ema_base, probe_batches, device, out_dir / "context", at_step,
                               max_batches=len(probe_batches), n_vis_cubes=0, is_ddp=is_ddp,
                               is_main=is_main, context_probe=True,
                               context_preview_dir=(out_dir / "vis_val" if context_figures and at_step == start_step
                                                    else None))
        if is_main:
            row = {k: v for k, v in probe.items() if k.startswith("ctx_")}
            with (out_dir / "context.jsonl").open("a") as stream_out:
                stream_out.write(json.dumps({"step": at_step, **row}, allow_nan=False) + "\n")
            print(context_metrics.summary_line(at_step, row), flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    track_slopes = bool(
        cfg.get("phase_monotonicity_weight")
        or cfg.get("phasor_mono_weight", 0.0)
        or cfg.get("phase_macro_mono_weight", 0.0)
    )
    mono_margin = cfg["phase_monotonicity_margin"] if track_slopes else None

    log_path = out_dir / "log.jsonl"
    run_start_val = rebaseline or (cfg["val_on_start"] and not _has_logged_val_step(log_path, start_step, selection_version))
    if is_ddp:
        flag_t = torch.tensor([1 if (is_main and run_start_val) else 0], device=device)
        dist.broadcast(flag_t, src=0)
        run_start_val = bool(flag_t.item())
    if run_start_val:
        vm = run_validation(
            ema_base, _get_val_batches(), device, out_dir, start_step,
            max_batches=int(cfg["val_batches"]),
            n_vis_cubes=int(cfg.get("n_vis_cubes", 4)),
            ema_compiled=(ema_model if use_compile else None),
            compiled_batch_sizes=val_compiled_bs,
            monotonicity_margin=mono_margin,
            is_ddp=is_ddp,
            is_main=is_main,
            fiber_thin=fiber_thin_kwargs(cfg),
            figure_procs=figure_procs,
            figure_labels=_figure_labels(start_step),
            context_figures=context_figures,
            cube_groups=val_groups, side_groups=side_groups,
            report_half_tolerance=cfg.get("geometry_scale") == .5,
            **_pair_options(start_step),
        )
        ov_m, ov_dt = _run_val_overlap()
        if ov_m:
            vm.update(ov_m)
        if is_main:
            sel_s = compute_best_selection_score(vm, selection_version)
            if warm_start:
                # Save the new head and fresh optimizer before the first update.
                best_score = sel_s
                if "ov_stitch_score" in vm:
                    best_stitch_score = float(vm["ov_stitch_score"])
                baseline = dict(step=0, model=base_model.state_dict(), ema_model=ema_base.state_dict(),
                                opt=opt.state_dict(), cfg=cfg, selection_version=selection_version,
                                best_score=sel_s, best_stitch_score=best_stitch_score, val=vm)
                _save_checkpoint(out_dir / "best.pt", baseline)
                _save_checkpoint(out_dir / "last.pt", baseline)
                if "ov_stitch_score" in vm:
                    _link_checkpoint(out_dir / "last.pt", out_dir / "best_stitch.pt")
            if rebaseline:
                # This continuation starts a new comparison series at the resumed
                # EMA. Preserve the original checkpoint in its source directory.
                best_score = sel_s
                if "ov_stitch_score" in vm:
                    best_stitch_score = float(vm["ov_stitch_score"])
                baseline = dict(ck, selection_version=selection_version, best_score=sel_s,
                                best_stitch_score=best_stitch_score, val=vm, cfg=cfg)
                _save_checkpoint(out_dir / "best.pt", baseline)
                _save_checkpoint(out_dir / "last.pt", baseline)
                if "ov_stitch_score" in vm:
                    _link_checkpoint(out_dir / "last.pt", out_dir / "best_stitch.pt")
                print(f"Rebased selection v{selection_version} at {start_step}: {sel_s:.3f}", flush=True)
            print(_validation_line(f"{start_step:06d} start", vm, sel_s, selection_version), flush=True)
            if val_groups:
                print(_group_line(f"{start_step:06d}", vm, val_groups), flush=True)
            if val_pair_windows:
                print(val_pairs.pair_line(start_step, vm), flush=True)
            if ov_m:
                print(val_overlap.overlap_line(f"{start_step:06d} start", vm, ov_dt), flush=True)
            with open(log_path, "a") as lf:
                lf.write(json.dumps({"kind": "val", "selection_version": selection_version, "step": start_step, "sel_score": sel_s, **vm}) + "\n")
    if is_ddp:
        dist.barrier()

    if run_start_val or has_resume:
        _context_probe(start_step)
    stream = iter(train_loader)
    t_log = time.time()
    data_t = 0.0
    acc_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_m_t: dict[str, list[torch.Tensor]] = {}
    acc_n = 0
    total_steps = int(cfg["steps"])
    inv_accum = 1.0 / float(accum)
    logged_first_mv = False

    # Opt-in profile of a few steady training steps (single process): ATLAS_PROFILE_DIR=<dir> writes kernel tables and
    # a Chrome trace there, then stops training.
    prof_dir = os.environ.get("ATLAS_PROFILE_DIR", "")
    prof = None
    if prof_dir and not is_ddp:
        Path(prof_dir).mkdir(parents=True, exist_ok=True)
        prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=int(os.environ.get("ATLAS_PROFILE_WAIT", "25")), warmup=3, active=5),
            record_shapes=bool(os.environ.get("ATLAS_PROFILE_SHAPES")),
        )
        prof.start()

    grad_clip_norm = float(cfg.get("grad_clip_norm", 1.0))
    grad_clip_max = grad_clip_norm if grad_clip_norm > 0.0 else float("inf")
    bad_steps = 0
    model.train()
    for step in range(start_step + 1, total_steps + 1):
        if prof is not None and prof.step_num >= int(os.environ.get("ATLAS_PROFILE_WAIT", "25")) + 8:
            prof.stop()
            ka = prof.key_averages()
            for sort in ("self_cuda_time_total", "cuda_time_total", "cpu_time_total"):
                (Path(prof_dir) / f"table_{sort}.txt").write_text(ka.table(sort_by=sort, row_limit=120, max_name_column_width=110))
            prof.export_chrome_trace(str(Path(prof_dir) / "trace.json"))
            print(f"Profile written to {prof_dir}", flush=True)
            break
        lr_sched = str(cfg.get("lr_schedule", "cosine"))
        lr_decay = int(cfg.get("lr_decay_steps", 0))
        dh_scale, bb_scale = compute_lr_scales(
            step,
            total_steps,
            warmup=int(cfg["warmup"]),
            warmup_start=int(cfg.get("lr_warmup_start_step", 0)),
            backbone_delay=int(cfg["backbone_warmup_delay_steps"]),
            backbone_ramp=int(cfg["backbone_warmup_ramp_steps"]),
            schedule=lr_sched,
            decay_steps=lr_decay,
            decay_power=float(cfg["lr_decay_power"]),
        )
        trunk_delay = int(cfg["trunk_warmup_delay_steps"])
        if trunk_delay > 0:
            _, trunk_scale = compute_lr_scales(
                step,
                total_steps,
                warmup=int(cfg["warmup"]),
                warmup_start=int(cfg.get("lr_warmup_start_step", 0)),
                backbone_delay=trunk_delay,
                backbone_ramp=int(cfg["trunk_warmup_ramp_steps"]),
                schedule=lr_sched,
                decay_steps=lr_decay,
                decay_power=float(cfg["lr_decay_power"]),
            )
        else:
            trunk_scale = dh_scale
        for pg in opt.param_groups:
            name = pg["name"]
            if name in ("down_projection", "backbone"):
                sc = bb_scale
            elif name in ("decoder", "heads"):
                sc = trunk_scale
            else:
                sc = dh_scale
            pg["lr"] = base_lrs[name] * sc

        if v15:
            d_scale = (
                compute_distill_scale(step, int(cfg["distill_hold_steps"]), int(cfg["distill_decay_steps"]))
                if float(cfg.get("distill_weight", 0.0)) > 0.0
                else 0.0
            )
            if distill_teacher is not None and d_scale <= 0.0:
                distill_teacher = None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if is_main:
                    print(f"[DISTILL] Annealing complete at step {step}; freed 2-ViT teacher from GPU", flush=True)
            siam_every = int(cfg.get("siamese_every", 1))
            loss_options = dict(
                ema_model=ema_model if cfg["siamese_overlap_weight"] else ema_base,
                ema_coarse_fn=ema_coarse_fn,
                mv_scale=compute_ramp_scale(step, cfg["face_start_step"], cfg["face_ramp_steps"]),
                winding_aux_scale=compute_ramp_scale(
                    step, cfg["winding_aux_start_step"], cfg["winding_aux_ramp_steps"]),
                context_supervision_scale=compute_ramp_scale(
                    step, cfg["context_supervision_start_step"], cfg["context_supervision_ramp_steps"]),
                distill_teacher=distill_teacher,
                distill_scale=d_scale,
                run_siamese=((step - 1) % siam_every == 0),
            )
        else:
            loss_options = dict(
                band_guided_scale=compute_ramp_scale(
                    step, cfg["band_guided_phase_start_step"], cfg["band_guided_phase_ramp_steps"]
                ),
                mv_scale=compute_ramp_scale(step, cfg["multiview_start_step"], cfg["multiview_ramp_steps"]),
                fine_scale=compute_ramp_scale(step, cfg["phase_fine_start_step"], cfg["phase_fine_ramp_steps"]),
                ema_model=ema_model,
            )

        opt.zero_grad(set_to_none=True)
        for micro_i in range(accum):
            sync_ctx = (
                ddp_runner.no_sync()
                if (is_ddp and micro_i < accum - 1)
                else contextlib.nullcontext()
            )
            t0 = time.time()
            try:
                batch = next(stream)
            except StopIteration:
                stream = iter(train_loader)
                batch = next(stream)
            waited = time.time() - t0
            if waited > 5.0:
                print(f"[DATA rank={rank} step={step}] waited {waited:.2f}s for a batch", flush=True)
            data_t += waited

            if augment_ct is not None:
                with torch.profiler.record_function("atlas/ct_augmentation"):
                    augment_ct(batch, device)
                    if batch.get("face_teacher") is not None:
                        augment_ct(batch["face_teacher"], batch["ct"].device)
            if "quad_inputs" in batch:
                with torch.profiler.record_function("atlas/quad_targets"):
                    materialize_quad_targets(batch, device, cfg.get("geometry_scale", 1.))
            with sync_ctx:
                with torch.profiler.record_function("atlas/forward_and_losses"):
                    loss, m_all = ddp_runner(batch, device, cfg, **loss_options)
                with torch.profiler.record_function("atlas/backward"):
                    (loss * inv_accum).backward()
            if use_compile and step == start_step + 1 and micro_i == 0:
                # First-use compilation can leave large CUDA tensors in Python
                # reference cycles. Release them before the next microbatch and
                # before AdamW allocates its state. Keep GC out of steady state.
                gc.collect()
            # Keep metric accumulation on GPU -> zero per-step .item() CUDA sync stalls!
            acc_loss_t = acc_loss_t + loss.detach().float() * inv_accum
            for k, v in m_all.items():
                acc_m_t.setdefault(k, []).append(v.detach().float())

        # Keep AdamW step=0 & zero weight decay on delayed backbone/down_projection groups!
        zero_delayed_backbone_grads(opt)

        group_norms, grads_ok = clip_group_grads(opt, grad_clip_max)
        for name, gn in group_norms.items():
            acc_m_t.setdefault(f"gn_{name[:3]}", []).append(gn)

        for name in ("phi_24", "phi_coarse", "delta_phi_24", "delta_phi_48", "delta_phi_96", "phasor"):
            if name not in base_model.heads:
                continue
            norms = [p.grad.detach().float().norm() for p in base_model.heads[name].parameters()
                     if p.grad is not None]
            if norms:
                acc_m_t.setdefault(f"gn_{name}", []).append(torch.stack(norms).norm())
        if grads_ok:
            bad_steps = 0
            opt.step()
            update_ema_model(
                ema_base,
                base_model,
                step=step,
                max_decay=float(cfg["ema"]),
            )
        else:
            # A NaN/Inf step would destroy the weights, the Adam state and the EMA: leave all three as they are.
            bad_steps += 1
            if is_main:
                bad = [k for k, v in group_norms.items() if not bool(torch.isfinite(v))]
                print(f"[NONFINITE step={step}] skipped the update ({bad_steps} in a row), groups={bad} "
                      f"loss={float(loss):.4g} scroll={batch.get('scroll')}", flush=True)
            if bad_steps >= MAX_BAD_STEPS:
                raise RuntimeError(f"{bad_steps} steps in a row had non-finite gradients (last step {step})")
        acc_n += 1
        if prof is not None:
            prof.step()

        # Log crisp human-verifiable TRAINING batch target + prediction (+ multiview) audits on rank 0
        # Use eager `base_model` / `ema_base` so B=1 audit never triggers torch.compile recompilation!
        if is_main:
            is_train_vis = (step == start_step + 1) or (step % int(cfg["val_every"]) == 0) or (step == total_steps)
            if is_train_vis:
                _log_train_batch_audit(base_model, ema_base, batch, device, out_dir / "vis_train", step,
                                       fiber_thin=fiber_thin_kwargs(cfg), context_figures=context_figures)
                if bool(batch["mv_has_pair"].item()):
                    logged_first_mv = True
            elif not v15 and (not logged_first_mv) and bool(batch["mv_has_pair"].item()):
                _log_train_batch_audit(
                    base_model, ema_base, batch, device, out_dir / "vis_train", step, multiview_only=True
                )
                logged_first_mv = True

        if step % int(cfg["log_every"]) == 0:
            # A slow input queue on another rank appears as a collective wait on rank 0.
            max_wait = torch.tensor(data_t, device=device)
            if is_ddp:
                dist.all_reduce(max_wait, op=dist.ReduceOp.MAX)
                if v15:
                    keys = ("conditioned", "overlap_loss")
                    if losses_v15.uses_face_teacher(cfg):
                        keys += ("face_loss", "face_weight", "face_paired")
                    if cfg["face_signed_weight"]:
                        keys += ("face_signed_loss", "face_signed_weight")
                    if cfg["face_count_weight"]:
                        keys += ("face_count_loss", "face_count_weight")
                    if cfg["context_winding_weight"]:
                        keys += ("context_winding_loss", "context_winding_weight")
                        if cfg["context_signed_loss"]:
                            keys += ("outer_pred", "outer_ref", "face_diagonal")
                    if cfg["context_direction_weight"] and not cfg["context_signed_loss"]:
                        keys += ("context_direction_loss", "context_direction_weight", "outer_pred", "outer_ref",
                                 "face_diagonal")
                    if cfg["context_label_weight"]:
                        keys += ("context_label_loss", "context_label_weight", "context_labeled")
                    if cfg["coarse_siamese_weight"]:
                        keys += ("coarse_siamese_loss", "coarse_siamese_weight", "coarse_siamese_paired")
                    if cfg.get("coarse_band_q_weight", 0.0):
                        keys += ("coarse_band_loss", "coarse_q_loss")
                    if cfg.get("coarse_q_weight", 0.0):
                        keys += ("coarse_q_loss",)
                    if cfg.get("coarse_context_q_weight", 0.0):
                        keys += ("coarse_context_q_loss",)
                    if cfg.get("coarse_int_lock_weight", 0.0):
                        keys += ("coarse_int_lock_loss", "coarse_int_frac_mae")
                    if cfg.get("coarse_context_int_lock_weight", 0.0):
                        keys += ("coarse_context_int_lock_loss",)
                    if cfg.get("coarse_48_heads", False):
                        keys += ("coarse_d48_rms",)
                    keys = tuple(k for k in keys if k in acc_m_t)
                    if keys:
                        stats = torch.stack([torch.stack(acc_m_t[k]).mean() for k in keys])
                        dist.all_reduce(stats)
                        for key, value in zip(keys, stats / world_size):
                            acc_m_t[key] = [value]
            if is_main:
                dt = max(time.time() - t_log, 1e-3)
                crops_s = (acc_n * batch_size * accum * world_size) / dt
                vram_g = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                avg: dict[str, float] = {}
                for k, vs in acc_m_t.items():
                    if not vs:
                        continue
                    stk = torch.stack(vs)
                    fin = torch.isfinite(stk)
                    if bool(fin.any()):
                        avg[k] = float(stk[fin].mean().item())
                loss_avg = float(acc_loss_t.item()) / max(acc_n, 1)
                detail = _v15_train_metrics(avg) if v15 else _legacy_train_metrics(cfg, avg)
                band_stats = f"band={avg['band_loss']:.3f} " if "band_loss" in avg else ""
                q_stats = f"Q={avg['orient_loss']:.3f} " if "orient_loss" in avg else ""
                ext_gn = f",ext={avg.get('gn_ext',0):.2f}" if "gn_ext" in avg else ""
                ctx_gn = f",ctx={avg['gn_con']:.6f}" if "gn_con" in avg else ""
                chd_gn = f",chd={avg['gn_phi']:.4f}" if "gn_phi" in avg else ""
                fib_gn = f",fib={avg.get('gn_fib',0):.2f}" if "gn_fib" in avg else ""
                print(
                    f"[IT {step:6d}] loss={loss_avg:.3f} {band_stats}"
                    f"{q_stats}{detail}"
                    f"| gn(dec={avg.get('gn_dec',0):.2f},hd={avg.get('gn_hea',0):.2f},"
                    f"dp={avg.get('gn_dow',0):.2f},bb={avg.get('gn_bac',0):.2f}{ext_gn}{fib_gn}{ctx_gn}{chd_gn}) | "
                    f"{crops_s:.2f} crops/s data_max={max_wait.item()/dt:.2f} vram={vram_g:.1f}G",
                    flush=True,
                )
            t_log = time.time()
            data_t = 0.0
            acc_loss_t.zero_()
            acc_m_t.clear()
            acc_n = 0

        if step % int(cfg["val_every"]) == 0 or step == total_steps:
            t_val0 = time.monotonic()
            inc_side = (val_side_every <= 0) or (step % val_side_every == 0) or (step == total_steps)
            vm = run_validation(
                ema_base, _get_val_batches(include_side=inc_side), device, out_dir, step,
                max_batches=int(cfg["val_batches"]),
                n_vis_cubes=int(cfg.get("n_vis_cubes", 4)),
                ema_compiled=(ema_model if use_compile else None),
                compiled_batch_sizes=val_compiled_bs,
                monotonicity_margin=mono_margin,
                is_ddp=is_ddp,
                is_main=is_main,
                fiber_thin=fiber_thin_kwargs(cfg),
                figure_procs=figure_procs,
                figure_labels=_figure_labels(step),
                context_figures=context_figures,
                cube_groups=val_groups, side_groups=side_groups,
                report_half_tolerance=cfg.get("geometry_scale") == .5,
                **_pair_options(step),
            )
            val_dt = time.monotonic() - t_val0
            ov_m, ov_dt = _run_val_overlap()
            if ov_m:
                vm.update(ov_m)
            if is_main:
                sel_s = compute_best_selection_score(vm, selection_version)
                print(f"{_validation_line(f'{step:06d}', vm, sel_s, selection_version)} ({val_dt:.1f}s)", flush=True)
                if val_groups:
                    print(_group_line(f"{step:06d}", vm, val_groups), flush=True)
                if val_pair_windows:
                    print(val_pairs.pair_line(step, vm), flush=True)
                if ov_m:
                    print(val_overlap.overlap_line(step, vm, ov_dt), flush=True)
                with open(log_path, "a") as lf:
                    lf.write(json.dumps({"kind": "val", "selection_version": selection_version, "step": step, "sel_score": sel_s, **vm}) + "\n")
                ema_base = ema_model._orig_mod if hasattr(ema_model, "_orig_mod") else ema_model
                stitch_s = float(vm["ov_stitch_score"]) if "ov_stitch_score" in vm else None
                payload = {
                    "step": step,
                    "model": base_model.state_dict(),
                    "ema_model": ema_base.state_dict(),
                    "opt": opt.state_dict(),
                    "selection_version": selection_version,
                    "best_score": min(best_score, sel_s),
                    "best_stitch_score": min(best_stitch_score, stitch_s) if stitch_s is not None else best_stitch_score,
                    "val": vm,
                    "cfg": cfg,
                }
                _save_checkpoint(out_dir / "last.pt", payload)
                if sel_s < best_score:
                    best_score = sel_s
                    _link_checkpoint(out_dir / "last.pt", out_dir / "best.pt")
                if stitch_s is not None and stitch_s < best_stitch_score:
                    best_stitch_score = stitch_s
                    _link_checkpoint(out_dir / "last.pt", out_dir / "best_stitch.pt")
                if step % int(cfg["ckpt_every"]) == 0:
                    _link_checkpoint(out_dir / "last.pt", out_dir / f"ckpt_{step:06d}.pt")
            if is_ddp:
                dist.barrier()
            _context_probe(step)
            # Validation leaves PyTorch's cache near the card's capacity; vc_reader's CUDA transforms (CT normalisation,
            # fibre-line components) allocate outside that cache and fail without free memory.
            if device.type == "cuda":
                torch.cuda.empty_cache()
            # Reset step timer after validation+checkpoint so next [IT] log reflects pure train throughput
            t_log = time.time()
            data_t = 0.0

    for proc in figure_procs or ():
        proc.wait()
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
