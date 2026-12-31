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

from vesuvius.neural_tracing.winding_models.wsm import neighbors, val_overlap, val_pairs
from vesuvius.neural_tracing.winding_models.wsm.augmentation.ct import NativeCTAugment
from vesuvius.neural_tracing.winding_models.wsm.losses import (
    coarse as coarse_losses,
    consistency as consistency_losses,
    geometry as geometry_losses,
)
from vesuvius.neural_tracing.winding_models.wsm.context_figures import save_context_figure
from vesuvius.neural_tracing.winding_models.wsm.certify_wrap_ids import (
    draw_sheet_contours_on_ax,
)
from vesuvius.neural_tracing.winding_models.wsm.dataset import (
    AtlasV9Dataset,
    collate_v9_batch,
    materialize_quad_targets,
    pick_best_audit_slices,
    rasterize_sheet_slice_masks_from_targets,
    save_dataset_target_audit_figure,
)
from vesuvius.neural_tracing.winding_models.wsm.losses.band_orient import (
    band_and_orient_loss,
    band_and_orient_sums,
    supervised_band_positive,
)
from vesuvius.neural_tracing.winding_models.wsm.eval import evaluate_implicit_cube
from vesuvius.neural_tracing.winding_models.wsm.losses.phase import (
    integer_crossing_slope_loss,
    precompute_uncert_pair_bounds,
    snap_slope_loss,
)
from vesuvius.neural_tracing.winding_models.wsm.model import (
    CT_NORM_MODES,
    DEFAULT_CT_NORM,
    AtlasV9Model,
    V15,
    build_v9_model,
    sample_grouped_3d,
    align_phase_circular_3d,
    eigendecomp_Q_3x3,
)
from vesuvius.neural_tracing.winding_models.wsm.tiled_stitch import (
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
    batch: dict,
    device: torch.device,
    vis_dir: Path,
    step: int,
    *,
    context_figures: bool = False,
) -> None:
    """Save crisp human-verifiable TRAINING batch target + prediction audits on rank 0."""
    b_size = int(batch["ct"].shape[0])
    # Pick the batch item with the most certified wraps (fallback to 0)
    best_ci, best_nc = 0, -1
    for ci in range(b_size):
        sel_c = batch["sheet_cube_idx"] == ci
        wids = batch["sheet_wrap_id"][sel_c].tolist()
        nc = len({int(v) for v in wids if int(v) >= 0})
        if nc > best_nc:
            best_nc, best_ci = nc, ci

    ct_pick = batch["ct"][best_ci : best_ci + 1].to(device, non_blocking=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        inputs = _context_kwargs(batch, device, slice(best_ci, best_ci + 1))
        if context_figures:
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
        if "Q_global" in out:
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


# ---------------------------------------------------------------------------
# DDP Forward Wrapper & Validation Loop
# ---------------------------------------------------------------------------


class _V9TrainStepModule(nn.Module):
    """Single-forward DDP wrapper for Atlas v15 geometry and coarse-to-fine objectives."""

    def __init__(self, model: AtlasV9Model, *, compile_loss: bool = False):
        super().__init__()
        self.model = model
        self._compile_loss = bool(compile_loss)
        self._band_orient_sums = (
            torch.compile(band_and_orient_sums) if compile_loss else band_and_orient_sums
        )
        self._int_slope_192 = (
            torch.compile(integer_crossing_slope_loss) if compile_loss else integer_crossing_slope_loss
        )
        self._snap_slope = torch.compile(snap_slope_loss) if compile_loss else snap_slope_loss

    def forward(
        self,
        batch: dict,
        device: torch.device,
        cfg: dict,
        *,
        mv_scale: float = 1.0,
        winding_aux_scale: float = 1.0,
        context_supervision_scale: float = 1.0,
        ema_model: AtlasV9Model | None = None,
        ema_coarse_fn=None,
        run_siamese: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if "ct_aug_plan" in batch:
            raise RuntimeError("Apply the deferred CT augmentation before passing the batch to the student")
        ct = batch["ct"].to(device, non_blocking=True)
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
            sheet_meta_all = (cidx_cpu, wid_cpu, vcnt_cpu, None)
            hi_cpu = torch.tensor([c_shape[0] - 1, c_shape[1] - 1, c_shape[2] - 1], dtype=pts_src.dtype)
            in_cpu = val_src & ((pts_src >= 0) & (pts_src <= hi_cpu)).all(dim=-1)
            sheet_meta_in = (cidx_cpu, wid_cpu, in_cpu.sum(dim=1).tolist(), None)
            uncert_pair_bounds = precompute_uncert_pair_bounds(
                pts_src, nrm_src, val_src, sheet_meta_all, int(ct.shape[0]),
                max_uncert_pair_dist_vx=50. * cfg.get("geometry_scale", 1.),
            )
        s_pts = pts_src.to(device, non_blocking=True)
        s_val = val_src.to(device, non_blocking=True)
        s_cidx = cidx_src.to(device, non_blocking=True)
        s_wid = wid_src.to(device, non_blocking=True)
        s_nrm = nrm_src.to(device, non_blocking=True)
        sheets = (s_pts, s_nrm, s_val, s_cidx, s_wid)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")), \
                torch.profiler.record_function("atlas/model_forward"):
            view = batch.get("face_teacher")
            target = (consistency_losses.face_target(ema_model, view, include_context=bool(cfg.get("context_winding_weight")))
                      if view is not None else None)
            condition = neighbors.training_condition(batch, ct, ema_model)
            context = _context_kwargs(batch, device)
            out = self.model(ct, neighbor=condition, **context)

        # Run the no-grad teachers before the dense losses allocate their
        # saved tensors. Only small detached target dicts survive.
        out_b = None
        if (run_siamese and float(cfg.get("siamese_overlap_weight", 0.)) > 0.
                and "pair_ct" in batch):
            out_b = consistency_losses.siamese_pair_target(
                ema_model, out["phi_global"], out["c_cube"], batch, device,
                Q_global_a=out.get("Q_global"),
            )
        phi_global_b = None
        if (run_siamese and float(cfg.get("coarse_siamese_weight", 0.)) > 0.
                and "coarse_pair_ct" in batch):
            c_fn = ema_coarse_fn if ema_coarse_fn is not None else ema_model.predict_coarse
            phi_global_b = consistency_losses.coarse_siamese_target(c_fn, batch, device)

        t_norm = batch["target_normal"].to(device, non_blocking=True)
        t_band = batch["target_band"].to(device, non_blocking=True)
        code = batch["code"].to(device, non_blocking=True)
        l_band, l_orient, m_bo = band_and_orient_loss(
            out["band"], out["Q"], t_band, code, t_norm,
            sums_fn=self._band_orient_sums,
            separation_weight=float(cfg.get("band_sep_weight", 10.0)),
            background_weight=float(cfg.get("band_bg_weight", 0.15)),
        )
        geom, metrics = geometry_losses.geometry_loss(
            out, ct, code, sheets, sheet_meta_in, uncert_pair_bounds, cfg,
            slope_fn=self._int_slope_192, snap_fn=self._snap_slope,
        )
        total = cfg["band_weight"] * l_band + cfg["orientation_weight"] * l_orient + geom
        if consistency_losses.uses_face_teacher(cfg):
            count_weight = cfg.get("face_count_weight", 0.) * mv_scale * winding_aux_scale
            signed_face_weight = cfg.get("face_signed_weight", 0.) * mv_scale
            face_loss = count_loss = signed_face_loss = total.new_zeros(())
            if target is not None:
                if cfg.get("face_consistency_weight") or count_weight:
                    face_loss, count_loss = consistency_losses.face_consistency_losses(
                        out["phi_192"], ct, view, target, global_phi=out["phi_96"] if count_weight else None)
                if cfg.get("face_signed_weight"):
                    signed_face_loss = consistency_losses.face_signed_loss(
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
        if cfg.get("context_label_weight"):
            phi_ctx_field = out["phi_global"]
            lw = cfg["context_label_weight"] * context_supervision_scale
            if bool(cfg.get("context_signed_loss", False)):
                label_loss, coverage = consistency_losses.context_signed_label_loss(
                    phi_ctx_field, batch["context_points"].to(device, non_blocking=True), ct.shape[-1])
            else:
                label_loss, coverage = consistency_losses.context_label_loss(
                    phi_ctx_field, batch["context_pairs"].to(device, non_blocking=True), ct.shape[-1])
            total = total + lw * label_loss
            metrics.update(context_label_loss=label_loss.detach(),
                           context_label_weight=total.new_tensor(lw), context_labeled=coverage)
        if out_b is not None:
            siam_w = float(cfg["siamese_overlap_weight"]) * mv_scale
            siam_loss, sm = consistency_losses.siamese_overlap_loss(
                out, out_b, ct, batch["pair_ct"].to(device, non_blocking=True), batch,
                band_weight=float(cfg.get("siamese_band_weight", 0.25)),
                coarse_cell_vx=16,
            )
            total = total + siam_w * siam_loss
            metrics.update(sm)
            metrics["siamese_overlap_weight"] = total.new_tensor(siam_w)
        if phi_global_b is not None:
            csiam_w = float(cfg["coarse_siamese_weight"]) * mv_scale
            csiam_loss, csm = consistency_losses.coarse_siamese_loss(
                out["phi_global"], phi_global_b, context["context_ct"],
                batch["coarse_pair_ct"].to(device, non_blocking=True), batch,
                coarse_cell_vx=16,
            )
            total = total + csiam_w * csiam_loss
            metrics.update(csm)
            metrics["coarse_siamese_weight"] = total.new_tensor(csiam_w)
        if bool(cfg.get("coarse_48_heads", False)) and float(cfg.get("coarse_q_weight", 0.0)) > 0.0 and "Q_coarse_24" in out:
            cq_loss, cqm = coarse_losses.coarse_q_loss(
                out["Q_coarse_24"], *sheets[:4], coord_shape=tuple(int(v) for v in ct.shape[-3:]),
            )
            total = total + float(cfg["coarse_q_weight"]) * cq_loss
            metrics.update(cqm)
        if bool(cfg.get("coarse_48_heads", False)) and float(cfg.get("coarse_int_lock_weight", 0.0)) > 0.0 and "phi_coarse_24" in out:
            cil_loss, cilm = coarse_losses.coarse_int_lock_loss(
                out["phi_coarse_24"], sheets[0], sheets[2], sheets[3], sheets[4],
                coord_shape=tuple(int(v) for v in ct.shape[-3:]), sheet_meta=sheet_meta_in,
            )
            total = total + float(cfg["coarse_int_lock_weight"]) * cil_loss
            metrics.update(cilm)
        if bool(cfg.get("coarse_48_heads", False)) and float(cfg.get("coarse_context_q_weight", 0.0)) > 0.0 and "context_q_points" in batch:
            ccq_loss, ccqm = coarse_losses.coarse_context_q_loss(
                out["Q_global"], batch["context_q_points"].to(device, non_blocking=True), ct.shape[-1],
            )
            total = total + float(cfg["coarse_context_q_weight"]) * ccq_loss
            metrics.update(ccqm)
        if bool(cfg.get("coarse_48_heads", False)) and float(cfg.get("coarse_context_int_lock_weight", 0.0)) > 0.0 and "context_q_points" in batch and "phi_global" in out:
            ccil_loss, ccilm = coarse_losses.coarse_context_int_lock_loss(
                out["phi_global"], batch["context_q_points"].to(device, non_blocking=True), ct.shape[-1],
            )
            total = total + float(cfg["coarse_context_int_lock_weight"]) * ccil_loss
            metrics.update(ccilm)
        seam = neighbors.overlap_loss(out["phi_192"], condition)
        metrics["overlap_loss"] = seam.detach()
        metrics["conditioned"] = condition[:, 2].flatten(1).amax(1).mean()
        return total + cfg["overlap_weight"] * seam, {**m_bo, **metrics}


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


def _start_val_figures(job: dict, path: Path) -> subprocess.Popen:
    """Render `job` in a separate CPU process, so that the GPUs do not wait for matplotlib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(job, f, protocol=pickle.HIGHEST_PROTOCOL)
    code = (
        "import os, pickle, sys; "
        "from vesuvius.neural_tracing.winding_models.wsm.train import render_val_figures; "
        "p = sys.argv[1]; "
        "job = pickle.load(open(p, 'rb')); os.unlink(p); render_val_figures(job)"
    )
    cmd = [sys.executable]
    if sys.flags.no_site:
        cmd.append("-S")
    cmd.extend(["-c", code, str(path)])
    return subprocess.Popen(
        cmd,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )


def _val_figure_job(vis_dir: Path, step: int, batch: dict, ci: int, sel, out: dict, out_i: int,
                    bp_i, q_i, cube_m: dict) -> dict:
    """Copy to the CPU everything the figures of one validation cube need."""
    lx, ly, lz = batch["low_xyz"][ci].tolist()
    scr, src = str(batch["scroll"][ci]), str(batch["val_source"][ci])
    where = f"{scr} ({lx},{ly},{lz}) [{src}]"
    ct, code = batch["ct"][ci].numpy(), batch["code"][ci].numpy()
    s_pts, s_nrm = batch["sheet_pts_zyx"][sel].numpy(), batch["sheet_normals"][sel].numpy()
    s_val, s_wid = batch["sheet_valid"][sel].numpy(), batch["sheet_wrap_id"][sel].numpy()
    band_p = bp_i[0].detach().float().cpu().numpy() if bp_i is not None else None
    phi_al = _audit_phase(out, out_i, bp_i[None] if bp_i is not None else None)[0, 0].detach().float().cpu().numpy()
    certified = sorted({int(v) for v in s_wid.tolist() if int(v) >= 0})
    phi_ctx_val = out.get("phi_context", out.get("phi_global"))
    ctx_val_kw: dict = {}
    if phi_ctx_val is not None and "Q_global" in out:
        ctx_val_kw["Q_context"] = out["Q_global"][out_i].detach().float().cpu().numpy()
        c_parts = []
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
    is_ddp: bool = False,
    is_main: bool = True,
    figure_procs: list | None = None,
    figure_labels: dict | None = None,
    cube_groups: dict | None = None,
    side_groups: frozenset = frozenset(),
    pairs: dict | None = None,
    pair_labels: dict | None = None,
    report_half_tolerance: bool = False,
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
                    sheet_medians=medians,
                    report_half_tolerance=report_half_tolerance,
                )

            patch_medians: list[float] = []
            cube_m = _score(out, out_i, patch_medians)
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
                    ph_s = sample_grouped_3d(pc_i, cidx_0, s_pts_c, coord_shape=tuple(int(v) for v in ct_i.shape))[..., 0]
                    frac_c = (ph_s - torch.round(ph_s)).abs()[s_val_c]
                    cube_m["coarse_int_err"] = float(frac_c.median().item())
            for key in ("extract_recall", "extract_err", "wrap_count_exact_acc"):
                cube_m[f"{source}_{key}"] = cube_m[key]
            cube_m[f"{source}_cubes"] = 1.0
            for group in (cube_groups or {}).get(keep_keys[out_i], ()):
                for key in ("cert_anchor_recall", "extract_recall"):
                    cube_m[f"{group}_{key}"] = cube_m[key]
            local_records.append((keep_keys[out_i], dn_i, dd_i, dict(cube_m), patch_medians))

            # Prioritize saving human-verifiable visual audits on rich multi-wrap certified cubes (rank 0)!
            if figure_labels is not None:
                label = figure_labels.get(keep_keys[out_i])
                if label is not None:
                    _figures(_val_figure_job(vis_dir, step, batch, ci, sel, out, out_i, bp_i, q_i, cube_m),
                             label)
            elif is_main and vis_done < int(n_vis_cubes):
                n_cert_k = len({int(v) for v in batch["sheet_wrap_id"][sel].tolist() if int(v) >= 0})
                job_args = (vis_dir, step, batch, ci, sel, out, out_i, bp_i, q_i, cube_m)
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
    """Resolve an Atlas v15 training config (also accepts `None` for defaults)."""
    defaults = {
        "architecture": V15,
        "out": "/scratch/sean/winding_atlas/runs/atlas_v15",
        "resume": "",
        "warm_start": "",
        "resume_reset_best": False,
        "pooled_phasor_grid": 16,
        "pooled_phasor_max_turns": 0.55,
        "phase_snap_width": 16,
        "phase_snap_max_turns": 0.3,
        "phase_snap_extra_dilations": [],
        "phase_snap_triton": False,
        "snap_lr": 3.0e-4,
        "localizer_lr": 3.0e-4,
        "init_backbone": "dinovol",
        "freeze_down_projection": False,
        "extra_vit_blocks": 0,
        "extra_backbone_lr": None,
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
        "cuda_memory_fraction": None,
        "cudnn_benchmark": False,
        "compile_mode": None,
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
        "val_side_groups_every": 0,
        "val_skip_groups": [],
        "n_vis_cubes": 4,
        "n_vis_rotating": 0,
        "n_val_pairs": 0,
        "n_vis_pairs": 3,
        "val_overlap_pairs": 0,
        "val_async_figures": True,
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
        "band_sep_weight": 10.0,
        "band_bg_weight": 0.15,
        "ema": 0.999,
        "seed": 202609,
        "log_every": 10,
        "val_every": 500,
        "ckpt_every": 1000,
        "val_on_start": True,
        **geometry_losses.DEFAULTS,
        "neighbor_batch_prob": 0.,
        "neighbor_stride": 128,
        "face_start_step": 0,
        "face_ramp_steps": 300,
        "winding_aux_start_step": 0,
        "winding_aux_ramp_steps": 0,
        "context_supervision_start_step": 0,
        "context_supervision_ramp_steps": 0,
        "face_diagonal_prob": 0.,
        "quad_backend": "cpu",
        "native_ct_aug": None,
        "coarse_pyramid_2x": False,
        "coarse_48_heads": False,
        "coarse_48_channels": 96,
        "coarse_48_delta_max_turns": 1.0,
        "coarse_delta_24_max_turns": 2.0,
        "coarse_delta_48_max_turns": 1.0,
        "coarse_random_origin": True,
        "coarse_origin_margin_cells": 1,
        "coarse_lr": 1.e-4,
        "coarse_grad_checkpointing": False,
        "siamese_max_shift_cells": 6,
        "coarse_siamese_max_shift_cells": 8,
        "siamese_every": 1,
        "checkpoint_save_attention": False,
        "checkpoint_save_projections": "none",
        "triton_attention_48": False,
        "triton_stem_grad": False,
        "triton_encoder_grad": False,
        "triton_decoder_grad": False,
        "cuda_winograd": False,
        "triton_head_projection": False,
        "compile_phasor": False,
        "decoder_grad_checkpointing": True,
    }
    defaults.update(extra_defaults or {})
    user_cfg = json.loads(cfg_path.read_text()) if cfg_path is not None else {}
    if cfg_path is not None:
        unknown = sorted(set(user_cfg) - set(defaults))
        if unknown:
            raise ValueError(f"Unknown / inert config keys in {cfg_path}: {unknown}")
        defaults.update(user_cfg)
    if defaults.get("architecture") != V15:
        raise ValueError(f"Unsupported architecture={defaults.get('architecture')!r}; expected {V15!r}")
    if str(defaults["ct_norm"]) not in CT_NORM_MODES:
        raise ValueError(f"Unsupported ct_norm={defaults['ct_norm']!r}; expected one of {CT_NORM_MODES}")
    if str(defaults["lr_schedule"]) not in ("cosine", "wsd", "wsd_poly"):
        raise ValueError(f"Unsupported lr_schedule={defaults['lr_schedule']!r}; expected 'cosine', 'wsd' or 'wsd_poly'")
    if int(defaults["lr_decay_steps"]) < 0:
        raise ValueError("lr_decay_steps must be >= 0")
    if not (math.isfinite(defaults["lr_decay_power"]) and defaults["lr_decay_power"] > 0):
        raise ValueError("lr_decay_power must be finite and > 0")
    prob = defaults["certified_window_prob"]
    if prob is not None and (type(prob) not in (int, float) or not 0 <= prob <= 1):
        raise ValueError("certified_window_prob must be a probability or null")
    g = defaults["pooled_phasor_grid"]
    if type(g) is not int or g < 4 or g % 2 or defaults["side"] < 2 * g or defaults["side"] % g:
        raise ValueError(f"pooled_phasor_grid must be an even integer >= 4 dividing side={defaults['side']}")
    for key in ("localizer_lr", "pooled_phasor_max_turns"):
        if not math.isfinite(defaults[key]) or defaults[key] <= 0:
            raise ValueError(f"Invalid {key}")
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
    geometry_losses.validate_config(defaults)
    for key in ("face_start_step", "face_ramp_steps", "winding_aux_start_step", "winding_aux_ramp_steps",
                "context_supervision_start_step", "context_supervision_ramp_steps"):
        if type(defaults[key]) is not int or defaults[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if consistency_losses.uses_face_teacher(defaults) and not defaults["native_ct_aug"]:
        raise ValueError("Shifted EMA losses require native_ct_aug")
    diag = defaults["face_diagonal_prob"]
    if type(diag) not in (int, float) or not 0 <= diag <= 1:
        raise ValueError("face_diagonal_prob must be in [0,1]")
    if type(defaults["coarse_pyramid_2x"]) is not bool:
        raise ValueError("coarse_pyramid_2x must be a boolean")
    if defaults["context_label_weight"] and (not defaults["coarse_pyramid_2x"] or defaults["side"] < 32):
        raise ValueError("Coarse full-box label supervision requires coarse_pyramid_2x and side >= 32")
    if defaults["checkpoint_save_projections"] not in ("none", "outputs", "outputs_qkv", "mlp"):
        raise ValueError("checkpoint_save_projections must be 'none', 'outputs', 'outputs_qkv' or 'mlp'")
    decoder_ckpt = defaults["decoder_grad_checkpointing"]
    if type(decoder_ckpt) is not bool and decoder_ckpt not in ("selective", "spatial"):
        raise ValueError("decoder_grad_checkpointing must be a boolean, 'selective' or 'spatial'")
    for key in ("checkpoint_save_attention", "triton_attention_48", "triton_stem_grad", "triton_encoder_grad",
                "triton_decoder_grad", "cuda_winograd", "triton_head_projection", "compile_phasor"):
        if type(defaults[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if defaults["native_ct_aug"] is not None:
        if not defaults["coarse_pyramid_2x"]:
            raise ValueError("native_ct_aug requires coarse_pyramid_2x")
        NativeCTAugment(defaults["native_ct_aug"])  # Validate recipes before model or data loading.
    if defaults["coarse_pyramid_2x"]:
        if defaults["side"] < 32 or defaults["side"] % 32 or defaults["geometry_scale"] != 1:
            raise ValueError("Coarse pyramid needs fine targets and side >= 32 divisible by 32")
        if defaults["neighbor_batch_prob"] or defaults["n_val_pairs"] or defaults["overlap_weight"]:
            raise ValueError("Disable neighbor_batch_prob, n_val_pairs and overlap_weight for coarse_pyramid_2x")
        if not math.isfinite(defaults["coarse_lr"]) or defaults["coarse_lr"] <= 0:
            raise ValueError("coarse_lr must be finite and positive")
        for k in ("coarse_delta_24_max_turns", "coarse_delta_48_max_turns"):
            if not math.isfinite(defaults[k]) or defaults[k] < 0:
                raise ValueError(f"Invalid {k}={defaults[k]!r}")
        if type(defaults["coarse_random_origin"]) is not bool:
            raise ValueError("coarse_random_origin must be a boolean")
        if type(defaults["coarse_grad_checkpointing"]) is not bool:
            raise ValueError("coarse_grad_checkpointing must be a boolean")
        max_margin = (defaults["side"] // 8) // 4
        m_cells = defaults["coarse_origin_margin_cells"]
        if type(m_cells) is not int or not (1 <= m_cells <= max_margin):
            raise ValueError(f"coarse_origin_margin_cells must be an int in [1, {max_margin}]")
    n_ov = defaults.get("val_overlap_pairs", 0)
    if type(n_ov) is not int or n_ov < 0:
        raise ValueError(f"val_overlap_pairs must be a non-negative integer, got {n_ov!r}")
    if n_ov > 0:
        if not defaults["coarse_pyramid_2x"]:
            raise ValueError("val_overlap_pairs requires coarse_pyramid_2x=True")
        if defaults["side"] % 64 != 0:
            raise ValueError("val_overlap_pairs requires side divisible by 64")
    if defaults["siamese_overlap_weight"]:
        if not defaults["coarse_pyramid_2x"] or defaults["side"] < 64:
            raise ValueError("siamese_overlap_weight requires coarse_pyramid_2x and side >= 64")
        if type(defaults["siamese_max_shift_cells"]) is not int or defaults["siamese_max_shift_cells"] < 1:
            raise ValueError("siamese_max_shift_cells must be a positive integer")
    if defaults["coarse_siamese_weight"]:
        if not defaults["coarse_pyramid_2x"] or defaults["side"] < 32:
            raise ValueError("coarse_siamese_weight requires coarse_pyramid_2x and side >= 32")
        if type(defaults["coarse_siamese_max_shift_cells"]) is not int or defaults["coarse_siamese_max_shift_cells"] < 1:
            raise ValueError("coarse_siamese_max_shift_cells must be a positive integer")
    if type(defaults["siamese_every"]) is not int or defaults["siamese_every"] < 1:
        raise ValueError("siamese_every must be a positive integer")
    if defaults["coarse_48_heads"] and not defaults["coarse_pyramid_2x"]:
        raise ValueError("coarse_48_heads requires coarse_pyramid_2x=True")
    if (defaults["coarse_q_weight"] or defaults["coarse_context_q_weight"]
            or defaults["coarse_int_lock_weight"] or defaults["coarse_context_int_lock_weight"]) and not defaults["coarse_48_heads"]:
        raise ValueError("coarse_48 losses require coarse_48_heads=True")
    if defaults["quad_backend"] not in ("cpu", "cuda"):
        raise ValueError("quad_backend must be cpu or cuda")
    prob, stride = defaults["neighbor_batch_prob"], defaults["neighbor_stride"]
    if type(prob) not in (float, int) or not 0 <= prob <= 1:
        raise ValueError("neighbor_batch_prob must be in [0,1]")
    if type(stride) is not int or stride % 2 or not 0 < stride < defaults["side"]:
        raise ValueError("neighbor_stride must be even, positive and smaller than side")
    return defaults


def build_train_dataset(cfg: dict, index_data: dict, *, start_step: int = 0, rank: int = 0) -> AtlasV9Dataset:
    """Training dataset for a resolved config; `start_step` offsets the sample stream so a resumed run continues it."""
    batch_size = int(cfg["batch"])
    accum = int(cfg["accum"])
    sample_offset = start_step * batch_size * accum
    is_coarse = bool(cfg.get("coarse_pyramid_2x", False))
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
        multiview_every_n_batches=0,
        neighbor_batch_prob=cfg.get("neighbor_batch_prob", 0.),
        context_2x=is_coarse,
        coarse_random_origin=bool(is_coarse and cfg.get("coarse_random_origin", True)),
        coarse_origin_margin_cells=int(cfg.get("coarse_origin_margin_cells", 1)),
        siamese_fine_pair=bool(float(cfg.get("siamese_overlap_weight", 0.0)) > 0.0),
        siamese_max_shift_cells=int(cfg.get("siamese_max_shift_cells", 6)),
        coarse_siamese_pair=bool(float(cfg.get("coarse_siamese_weight", 0.0)) > 0.0),
        coarse_siamese_max_shift_cells=int(cfg.get("coarse_siamese_max_shift_cells", 8)),
        defer_ct_aug=cfg.get("native_ct_aug") is not None,
        face_teacher=consistency_losses.uses_face_teacher(cfg),
        face_diagonal_prob=cfg.get("face_diagonal_prob", 0.),
        context_labels=bool(cfg.get("context_label_weight")),
        context_signed_labels=bool(cfg.get("context_signed_loss", False)),
        context_border_margin=7.5 if is_coarse else 15.5,
        context_max_points=512 if is_coarse else 256,
        context_q_points=bool(float(cfg.get("coarse_context_q_weight", 0.0)) > 0.0 or float(cfg.get("coarse_context_int_lock_weight", 0.0)) > 0.0),
        neighbor_stride=cfg.get("neighbor_stride", 0),
        defer_quads=cfg.get("quad_backend") == "cuda",
        base_seed=int(cfg["seed"]),
        rank=rank,
        sample_offset=sample_offset,
    )


def build_val_dataset(cfg: dict, index_data: dict) -> AtlasV9Dataset:
    """Validation dataset for a resolved config (all validation windows, fixed order)."""
    return AtlasV9Dataset(
        index_data,
        "val",
        context_2x=bool(cfg.get("coarse_pyramid_2x", False)),
        cache_dir=str(cfg["cache_dir"]),
        cache_writes=bool(cfg.get("cache_writes", False)),
        worker_cache_mb=min(int(cfg["worker_cache_mb"]), 512),
        surface_cache_mb=int(cfg["surface_cache_mb"]),
        side=int(cfg["side"]),
        points_per_sheet=int(cfg["points_per_sheet"]),
        base_seed=int(cfg["seed"]),
    )


def _warm_start_from_ema(model: AtlasV9Model, ck: dict) -> None:
    """Load EMA weights for v15 warm-starts (single-scale -> coarse_pyramid_2x -> coarse_48_heads)."""
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in ck["ema_model"].items()}
    if getattr(model, "coarse_pyramid_2x", False) and not ck.get("cfg", {}).get("coarse_pyramid_2x"):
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
        added_c48: list[str] = []
        if model.coarse_48_decoder is not None and not any(k.startswith("coarse_48_decoder.") for k in sd):
            sd.update(model.coarse_48_decoder.state_dict(prefix="coarse_48_decoder."))
            added_c48.append("coarse_48_decoder")
        for h_name in ("delta_phi_coarse_48", "Q_coarse"):
            pref = f"heads.{h_name}."
            if h_name in model.heads and not any(k.startswith(pref) for k in sd):
                sd.update(model.heads[h_name].state_dict(prefix=pref))
                added_c48.append(f"heads.{h_name}")
        if added_c48:
            print(f"Warm start (coarse_48_heads): initialized fresh {added_c48} (zero-init parity)", flush=True)
    if "heads.delta_phi_96.weight" in sd:
        sd.pop("heads.delta_phi_96.weight")
        sd["decoder.neighbor.weight"] = torch.zeros_like(model.decoder.neighbor.weight)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--reset-opt", action="store_true", help="Resume model/EMA/step with a fresh AdamW optimizer.")
    args = ap.parse_args()

    cfg = load_v9_config(args.config, resume=args.resume)
    if args.reset_opt:
        cfg["resume_reset_opt"] = True
    selection_version = ANCHORED_SELECTION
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
        model.load_state_dict(sd, strict=True)
        best_score, rebaseline = _resume_selection(ck, selection_version)
        best_stitch_score = float(ck.get("best_stitch_score", 999.0))
        if bool(cfg.get("resume_reset_best", False)):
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
        ema_model.load_state_dict(esd, strict=True)
        resumed_ema_sd = None

    use_compile = bool(cfg.get("compile_model", False)) and device.type == "cuda"
    if use_compile:
        if is_ddp:
            # The bucket splitter can return Python integers as graph outputs,
            # which AOTAutograd expects to be FX nodes. Compile the intact
            # model, leaving gradient synchronization to ordinary DDP.
            torch._dynamo.config.optimize_ddp = False
        compile_kw = {"mode": cfg["compile_mode"]} if cfg.get("compile_mode") else {}
        model = torch.compile(model, **compile_kw)
        ema_model = torch.compile(ema_model, **compile_kw)

    base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    ema_base = ema_model._orig_mod if hasattr(ema_model, "_orig_mod") else ema_model
    ema_coarse_fn = (
        torch.compile(ema_base.predict_coarse, **compile_kw)
        if (use_compile and float(cfg.get("coarse_siamese_weight", 0.0)) > 0.0)
        else (ema_base.predict_coarse if float(cfg.get("coarse_siamese_weight", 0.0)) > 0.0 else None)
    )
    groups = base_model.parameter_groups(
        down_projection_lr=float(cfg["down_projection_lr"]),
        backbone_lr=float(cfg["backbone_lr"]),
        extra_backbone_lr=None if cfg.get("extra_backbone_lr") is None else float(cfg["extra_backbone_lr"]),
        decoder_lr=float(cfg["decoder_lr"]),
        head_lr=float(cfg["head_lr"]),
        localizer_lr=float(cfg["localizer_lr"]),
        snap_lr=float(cfg.get("snap_lr", 3.0e-4)),
        coarse_lr=float(cfg.get("coarse_lr", 1.e-4)),
    )
    base_lrs = {g["name"]: float(g["lr"]) for g in groups}
    opt = torch.optim.AdamW(groups, weight_decay=float(cfg["weight_decay"]), fused=torch.cuda.is_available())
    if resumed_opt_sd is not None:
        opt.load_state_dict(resumed_opt_sd)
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
        print(
            f"=== Atlas v15 (geometry) params (M): {pcounts} | ct_norm={cfg['ct_norm']} | "
            f"lr_sched={cfg['lr_schedule']}(decay={cfg['lr_decay_steps']}) | steps={start_step}->{cfg['steps']} ===",
            flush=True,
        )
        print(f"Global winding weight={cfg['winding_weight']} placement={cfg['placement_weight']} "
              f"crossing={cfg['crossing_weight']} margin={cfg['crossing_margin']} turns/vx")

    batch_size = int(cfg["batch"])
    accum = int(cfg["accum"])
    train_ds = build_train_dataset(cfg, index_data, start_step=start_step, rank=rank)
    augment_ct = NativeCTAugment(cfg["native_ct_aug"]) if cfg.get("native_ct_aug") else None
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

    val_pair_windows = val_pairs.pair_windows(index_data["val_windows"][:max_val_cubes], int(cfg["n_val_pairs"]))
    val_pair_cts: dict | None = None

    def _pair_options(at_step: int) -> dict:
        nonlocal val_pair_cts
        if not val_pair_windows:
            return {}
        names = [s["scroll"] for s in index_data["scrolls"]]
        if val_pair_cts is None:
            held = all_val_indices[rank::world_size] if is_ddp else all_val_indices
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
            val_ov_cache = val_overlap.read_overlap_pairs(val_ds_full, shard, token_patch_size=8)
        return val_overlap.run_overlap_validation(ema_base, val_ov_cache, device, is_ddp=is_ddp)
    context_figures = bool(cfg.get("coarse_pyramid_2x") or cfg.get("context_label_weight"))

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
            is_ddp=is_ddp,
            is_main=is_main,
            figure_procs=figure_procs,
            figure_labels=_figure_labels(start_step),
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

    stream = iter(train_loader)
    t_log = time.time()
    data_t = 0.0
    acc_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_m_t: dict[str, list[torch.Tensor]] = {}
    acc_n = 0
    total_steps = int(cfg["steps"])
    inv_accum = 1.0 / float(accum)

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

        siam_every = int(cfg.get("siamese_every", 1))
        loss_options = dict(
            ema_model=ema_model if cfg["siamese_overlap_weight"] else ema_base,
            ema_coarse_fn=ema_coarse_fn,
            mv_scale=compute_ramp_scale(step, cfg["face_start_step"], cfg["face_ramp_steps"]),
            winding_aux_scale=compute_ramp_scale(
                step, cfg["winding_aux_start_step"], cfg["winding_aux_ramp_steps"]),
            context_supervision_scale=compute_ramp_scale(
                step, cfg["context_supervision_start_step"], cfg["context_supervision_ramp_steps"]),
            run_siamese=((step - 1) % siam_every == 0),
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

        # Log crisp human-verifiable TRAINING batch target + prediction audits on rank 0
        # Use eager `base_model` so B=1 audit never triggers torch.compile recompilation!
        if is_main:
            is_train_vis = (step == start_step + 1) or (step % int(cfg["val_every"]) == 0) or (step == total_steps)
            if is_train_vis:
                _log_train_batch_audit(base_model, batch, device, out_dir / "vis_train", step,
                                       context_figures=context_figures)

        if step % int(cfg["log_every"]) == 0:
            # A slow input queue on another rank appears as a collective wait on rank 0.
            max_wait = torch.tensor(data_t, device=device)
            if is_ddp:
                dist.all_reduce(max_wait, op=dist.ReduceOp.MAX)
                keys = ("conditioned", "overlap_loss")
                if consistency_losses.uses_face_teacher(cfg):
                    keys += ("face_loss", "face_weight", "face_paired")
                if cfg["face_signed_weight"]:
                    keys += ("face_signed_loss", "face_signed_weight")
                if cfg["face_count_weight"]:
                    keys += ("face_count_loss", "face_count_weight")
                if cfg["context_label_weight"]:
                    keys += ("context_label_loss", "context_label_weight", "context_labeled")
                if cfg["coarse_siamese_weight"]:
                    keys += ("coarse_siamese_loss", "coarse_siamese_weight", "coarse_siamese_paired")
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
                detail = _v15_train_metrics(avg)
                band_stats = f"band={avg['band_loss']:.3f} " if "band_loss" in avg else ""
                q_stats = f"Q={avg['orient_loss']:.3f} " if "orient_loss" in avg else ""
                ext_gn = f",ext={avg.get('gn_ext',0):.2f}" if "gn_ext" in avg else ""
                print(
                    f"[IT {step:6d}] loss={loss_avg:.3f} {band_stats}"
                    f"{q_stats}{detail}"
                    f"| gn(dec={avg.get('gn_dec',0):.2f},hd={avg.get('gn_hea',0):.2f},"
                    f"dp={avg.get('gn_dow',0):.2f},bb={avg.get('gn_bac',0):.2f}{ext_gn}) | "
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
                is_ddp=is_ddp,
                is_main=is_main,
                figure_procs=figure_procs,
                figure_labels=_figure_labels(step),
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
            # Validation leaves PyTorch's cache near the card's capacity; vc_reader's CUDA transforms allocate outside it.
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
