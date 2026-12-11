"""Unified DDP training loop for AtlasV9Model (3-head full-cube winding & surface model).

Key design invariants:
  - Clean init from base DINOvol (`deeper_embed_norm_backend="auto"`), 4 param groups
    (`down_projection`, `backbone`, `decoder`, `heads`).
  - Zero mid-run `requires_grad` toggling: during `steps 1..backbone_warmup_delay_steps`,
    sets `lr = 0.0` AND `p.grad = None` (not `zero_()`) before `opt.step()` so AdamW keeps
    `state["step"] = 0` and applies zero decoupled weight decay.
  - Dedicated frozen `ema_model` eval copy with EMA decay warmup `min(ema, (1+step)/(10+step))`
    used directly for both synchronized 1-pair/batch independent-O_h multiview (`l_mv`) and val.
  - Logs returned gradient norms per group, deduplicates val cubes before forward pass,
    skips duplicate validation rows on resume and versions the extraction score for `best.pt`.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

from vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids import (
    draw_sheet_contours_on_ax,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
    AtlasV9Dataset,
    collate_v9_batch,
    pick_best_audit_slices,
    rasterize_sheet_slice_masks_from_targets,
    save_dataset_target_audit_figure,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
    band_and_orient_loss,
    band_and_orient_sums,
    ddp_weighted_means,
    evaluate_implicit_cube,
    multiview_consistency_loss,
    phase_geom_reg_loss,
    phase_gt_loss,
    phase_refinement,
    supervised_band_positive,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    AtlasV9Model,
    align_phase_circular_3d,
    eigendecomp_Q_3x3,
    invert_oh_to_vol,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import (
    save_v9_flattened_sheets_figure,
)
from vesuvius.neural_tracing.winding_models.triton_kernels import trilinear_upsample_3d


# ---------------------------------------------------------------------------
# Schedule, EMA Warmup, Grad-None Delay & Selection Score Helpers
# ---------------------------------------------------------------------------


def compute_lr_scales(
    step: int,
    total_steps: int,
    *,
    warmup: int = 200,
    backbone_delay: int = 300,
    backbone_ramp: int = 500,
    min_scale: float = 0.05,
) -> tuple[float, float]:
    """Return `(dec_head_scale, bb_dp_scale)` at 1-indexed `step`.

    - `decoder` & `heads`: linear warmup `1..warmup`, then cosine decay to `min_scale`.
    - `down_projection` & `backbone`: strictly `0.0` during `1..backbone_delay`, linear ramp
      `0 -> 1` over `backbone_delay+1 .. backbone_delay+backbone_ramp`, then cosine decay.
    """
    s = max(1, int(step))
    tot = max(1, int(total_steps))
    w = max(1, min(int(warmup), tot))
    if s <= w:
        dh_scale = float(s) / float(w)
    else:
        prog = float(s - w) / float(max(tot - w, 1))
        dh_scale = float(min_scale) + (1.0 - float(min_scale)) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    delay = max(0, int(backbone_delay))
    ramp = max(1, int(backbone_ramp))
    if s <= delay:
        bb_scale = 0.0
    elif s <= delay + ramp:
        bb_scale = float(s - delay) / float(ramp)
    else:
        prog_b = float(s - delay - ramp) / float(max(tot - delay - ramp, 1))
        bb_scale = float(min_scale) + (1.0 - float(min_scale)) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog_b)))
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
SELECTION_VERSION = 2


def _resume_selection(ck: dict) -> tuple[float, bool]:
    if ck.get("selection_version") != SELECTION_VERSION:
        return math.inf, True
    return float(ck["best_score"]), False


def _save_checkpoint(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def compute_best_selection_score(vm: dict[str, float]) -> float:
    """Lower-is-better extraction-aware `best.pt` selection score.

    Combines certified accuracy, band-masked extraction error & recall (without GT offset refit),
    band Dice, supervised & near-band crossing precision, wrap count MAE, and collision rate.
    Undefined `iso_precision_near` (e.g. empty band prediction) is penalized as 0.0, not 1.0.
    """
    err_cert = vm.get("masked_cert_err", vm.get("err_true_cert", float("nan")))
    ext_err = vm.get("extract_err", float("nan"))
    err_true = vm.get("err_true", float("nan"))
    has_cert = math.isfinite(err_cert)
    has_ext = math.isfinite(ext_err)
    if has_cert and has_ext:
        base_err = 0.5 * err_cert + 0.5 * ext_err
    elif has_ext:
        base_err = ext_err
    elif has_cert:
        base_err = err_cert
    elif math.isfinite(err_true):
        base_err = err_true
    else:
        return 999.0

    score = float(base_err)

    has_full_val = ("extract_recall" in vm) or ("extract_err" in vm) or ("band_dice" in vm)
    if ("extract_recall" in vm) or ("extract_err" in vm):
        ext_rec = vm.get("extract_recall", float("nan"))
        if not math.isfinite(ext_rec):
            ext_rec = 0.0
        score += 4.0 * max(0.0, 1.0 - float(ext_rec))

    band_dice = vm.get("band_dice", float("nan"))
    if math.isfinite(band_dice):
        score += 2.0 * max(0.0, 1.0 - float(band_dice))

    iso_sup = vm.get("iso_precision_sup", float("nan"))
    if math.isfinite(iso_sup):
        score += 2.0 * max(0.0, 1.0 - float(iso_sup))

    if "iso_precision_near" in vm:
        iso_near = vm["iso_precision_near"]
        if not math.isfinite(iso_near):
            iso_near = 0.0
    else:
        iso_near = 0.0 if has_full_val else 1.0
    score += 2.0 * max(0.0, 1.0 - float(iso_near))

    wc_mae = vm.get("wrap_count_mae", 0.0)
    if not math.isfinite(wc_mae):
        wc_mae = 0.0
    k_coll = vm.get("gt_k_coll_rate", 0.0)
    if not math.isfinite(k_coll):
        k_coll = 0.0
    score += 2.0 * float(wc_mae) + 2.0 * float(k_coll)
    return float(score)


# ---------------------------------------------------------------------------
# Visualization (3x4 v9 diagnostic audit figure)
# ---------------------------------------------------------------------------


def save_v9_val_figure(
    out_path: Path,
    ct_np: np.ndarray,
    code_np: np.ndarray,
    target_band_np: np.ndarray,
    target_normal_np: np.ndarray,
    band_p_np: np.ndarray,
    Q_t: torch.Tensor,
    phi_al_np: np.ndarray,
    dp48_np: np.ndarray,
    dp96_np: np.ndarray,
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
    """Save crisp `clear_audits`-grade Prediction-vs-Target figure (3x4) and optionally its
    paired 2x3 Target Audit figure (`save_targets_path`) at the exact same `(z_sl, y_sl)`.

    Row 0: [0] Raw untouched CT | [1] XY CT + pred phi=k + GT k badges | [2] XZ CT + pred phi=k + GT k badges | [3] Pred band_p + phi=k + GT code=3 cavity outline
    Row 1: [0] Pred |eigvec(Q)| RGB ribbons (band_p > 0.25) | [1] GT |target_normal| RGB ribbons (d1 < 2 vx) | [2] sin(2 pi phi) | [3] |grad_vx phi|
    Row 2: [0] Aligned phase phi (turbo) | [1] Q anisotropy | [2] delta_phi_48 | [3] delta_phi_96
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

    fig, axes = plt.subplots(3, 4, figsize=(22.0, 15.6))

    # Row 0: Untouched CT | XY CT + pred phi=k + GT k badges | XZ CT + pred phi=k + GT k badges | Pred band_p + code=3 outline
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

    axes[0, 3].imshow(band_p_np[z_sl], cmap="magma", vmin=0.0, vmax=1.0)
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
    axes[0, 3].set_title("4. Pred band_p + phi=k (cyan) + GT code=3 (lime)", fontsize=10)
    axes[0, 3].axis("off")

    # Row 1: Pred |eigvec(Q)| ribbons vs GT |target_normal| ribbons (side-by-side!), sin(2pi phi), |grad_vx phi|
    bg_gray = np.clip((ct_np[z_sl].astype(np.float32) - vmin) / max(vmax - vmin, 1.0), 0.0, 1.0) * 0.35
    with torch.no_grad():
        Q_sl = Q_t[:, z_sl].float().cpu()  # (5, H, W)
        n_sl, aniso_sl, _, _ = eigendecomp_Q_3x3(Q_sl, channel_dim=0)
        n_sl_np = np.clip(np.abs(np.transpose(n_sl.numpy(), (1, 2, 0))), 0.0, 1.0)
        aniso_np = aniso_sl.numpy()
    vis_q = np.stack([bg_gray, bg_gray, bg_gray], axis=-1)
    q_ribbon = band_p_np[z_sl] > 0.25
    vis_q[q_ribbon] = n_sl_np[q_ribbon]
    axes[1, 0].imshow(vis_q)
    axes[1, 0].set_title("5. Pred |eigvec(Q)| RGB (ZYX) on band_p > 0.25", fontsize=10)
    axes[1, 0].axis("off")

    tb_xy = target_band_np[z_sl].astype(np.float32) / 255.0
    gt_n_rgb = np.clip(np.abs(np.transpose(target_normal_np[:, z_sl].astype(np.float32) / 127.0, (1, 2, 0))), 0.0, 1.0)
    vis_gtn = np.stack([bg_gray, bg_gray, bg_gray], axis=-1)
    vis_gtn[tb_xy > 0.33] = gt_n_rgb[tb_xy > 0.33]
    axes[1, 1].imshow(vis_gtn)
    axes[1, 1].set_title("6. GT |target_normal| RGB (ZYX) on d1 < 2 vx", fontsize=10)
    axes[1, 1].axis("off")

    axes[1, 2].imshow(np.sin(2.0 * np.pi * phi_al_np[z_sl]), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axes[1, 2].set_title(f"7. sin(2 pi phi_aligned) @ Z={z_sl}", fontsize=10)
    axes[1, 2].axis("off")

    gz, gy, gx = np.gradient(phi_al_np)
    gmag = np.sqrt(gz * gz + gy * gy + gx * gx)
    im_gm = axes[1, 3].imshow(gmag[z_sl], cmap="plasma", vmin=0.0, vmax=0.20)
    fig.colorbar(im_gm, ax=axes[1, 3], fraction=0.046)
    axes[1, 3].set_title(f"8. |grad_vx phi| @ Z={z_sl} (stall <0.025)", fontsize=10)
    axes[1, 3].axis("off")

    # Row 2: Aligned phase phi, Q anisotropy, delta_phi_48, delta_phi_96
    im_ph = axes[2, 0].imshow(phi_al_np[z_sl], cmap="turbo")
    fig.colorbar(im_ph, ax=axes[2, 0], fraction=0.046)
    axes[2, 0].set_title(f"9. Aligned phase phi @ Z={z_sl} (monotonicity check)", fontsize=10)
    axes[2, 0].axis("off")

    im_an = axes[2, 1].imshow(aniso_np, cmap="viridis", vmin=0.0, vmax=1.0)
    fig.colorbar(im_an, ax=axes[2, 1], fraction=0.046)
    axes[2, 1].set_title(f"10. Q anisotropy (lam1 - lam2) @ Z={z_sl}", fontsize=10)
    axes[2, 1].axis("off")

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
def _log_train_batch_audit(
    model: nn.Module,
    ema_model: nn.Module,
    batch: dict,
    device: torch.device,
    vis_dir: Path,
    step: int,
    *,
    multiview_only: bool = False,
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
        out = model(ct_pick)
    bp_i = out["band"][0, 0].sigmoid().detach().float().cpu().numpy()
    d, h, w = (int(v) for v in ct_pick.shape[1:])
    phi_192 = trilinear_upsample_3d(out["phi_96"][0:1].float(), (d, h, w))
    phi_al, _, _ = align_phase_circular_3d(phi_192, out["band"][0:1].sigmoid(), band_thresh=0.50)

    scr = str(batch["scroll"][best_ci])
    lx, ly, lz = batch["low_xyz"][best_ci].tolist()
    sel = batch["sheet_cube_idx"] == best_ci
    s_wid_np = batch["sheet_wrap_id"][sel].numpy()
    cert_ks = sorted({int(v) for v in s_wid_np.tolist() if int(v) >= 0})

    if not multiview_only:
        save_v9_val_figure(
            vis_dir / f"train_{step:06d}_{scr}_z{lz}_preds.png",
            batch["ct"][best_ci].numpy(),
            batch["code"][best_ci].numpy(),
            batch["target_band"][best_ci].numpy(),
            batch["target_normal"][best_ci].numpy(),
            bp_i,
            out["Q"][0].detach().float(),
            phi_al[0, 0].detach().float().cpu().numpy(),
            out["delta_phi_48"][0, 0].detach().float().cpu().numpy(),
            out["delta_phi_96"][0, 0].detach().float().cpu().numpy(),
            batch["sheet_pts_zyx"][sel].numpy(),
            batch["sheet_normals"][sel].numpy(),
            batch["sheet_valid"][sel].numpy(),
            s_wid_np,
            f"TRAIN Step {step} Preds vs Aug Targets | {scr} ({lx},{ly},{lz}) | certified k={cert_ks}",
            save_targets_path=vis_dir / f"train_{step:06d}_{scr}_z{lz}_targets.png",
            targets_title=f"TRAIN Step {step} Augmented Target Audit (O_h + CT aug) | {scr} ({lx},{ly},{lz}) | k={cert_ks}",
        )

    if bool(batch["mv_has_pair"].item()):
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
    """Single-forward DDP wrapper computing the v9 objectives."""

    def __init__(self, model: AtlasV9Model, *, compile_loss: bool = False):
        super().__init__()
        self.model = model
        self._band_orient_sums = (
            torch.compile(band_and_orient_sums) if compile_loss else band_and_orient_sums
        )

    def forward(
        self,
        batch: dict,
        device: torch.device,
        cfg: dict,
        *,
        band_guided_scale: float,
        mv_scale: float,
        fine_scale: float = 1.0,
        ema_model: AtlasV9Model | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ct = batch["ct"].to(device, non_blocking=True)
        t_band = batch["target_band"].to(device, non_blocking=True)
        code = batch["code"].to(device, non_blocking=True)
        t_norm = batch["target_normal"].to(device, non_blocking=True)
        s_pts = batch["sheet_pts_zyx"].to(device, non_blocking=True)
        s_nrm = batch["sheet_normals"].to(device, non_blocking=True)
        s_val = batch["sheet_valid"].to(device, non_blocking=True)
        s_cidx = batch["sheet_cube_idx"].to(device, non_blocking=True)
        s_wid = batch["sheet_wrap_id"].to(device, non_blocking=True)
        c_shape = (int(ct.shape[1]), int(ct.shape[2]), int(ct.shape[3]))

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = self.model(ct)

        band_p = out["band"].sigmoid()

        # 1 & 2) Band BCE + Orientation Tensor Q Frobenius MSE
        l_band, l_orient, m_bo = band_and_orient_loss(
            out["band"],
            out["Q"],
            t_band,
            code,
            t_norm,
            sums_fn=self._band_orient_sums,
            separation_weight=float(cfg.get("band_sep_weight", 10.0)),
            background_weight=float(cfg.get("band_bg_weight", 0.15)),
            band_pos_weight=float(cfg.get("band_pos_weight", 1.0)),
        )

        # Auxiliary localization sees the final phase value but routes gradients
        # only through the fine corrections. No extra decoder or dense 192³ phase.
        fine_residual = phase_refinement(out["delta_phi_48"], out["delta_phi_96"])
        coarse_weight = (1 - fine_scale) * cfg["phase_deep_sup_weight"] + fine_scale * cfg["phase_deep_sup_final"]

        l_phase_gt, m_pgt = phase_gt_loss(
            out["phi_96"],
            out["phi_24_c"],
            s_pts,
            s_nrm,
            s_val,
            s_cidx,
            s_wid,
            coord_shape=c_shape,
            beta=0.10,
            deep_sup_weight=coarse_weight,
            fine_residual=fine_residual,
            localization_weight=fine_scale * cfg["phase_localization_weight"],
            fractional_weight=fine_scale * cfg["phase_fractional_weight"],
        )

        # 4) Geometric phase regularizers in physical 192^3 voxel units (h = 2.0)
        l_geom, m_geom = phase_geom_reg_loss(
            out["phi_96"],
            out["delta_phi_48"],
            out["delta_phi_96"],
            out["Q"],
            band_p,
            ct,
            d2_weight=float(cfg.get("phase_d2_weight", 0.15)),
            pyr_res_weight=(1 - fine_scale) * cfg["phase_pyr_res_weight"] + fine_scale * cfg["phase_pyr_res_final"],
            tan_weight=float(cfg.get("phase_tan_weight", 0.50)),
            gfloor_weight=float(cfg.get("phase_gfloor_weight", 0.30)),
            band_guided_scale=band_guided_scale,
            h_vx=2.0,
        )

        # 5) Synchronized 1-pair/batch independent-O_h + even-shift frozen ema_model consistency
        eff_mv_w = float(cfg.get("multiview_loss_weight", 0.50)) * float(mv_scale)
        if eff_mv_w > 0.0 and ema_model is not None and bool(batch["mv_has_pair"].item()):
            mv_ci = int(batch["mv_cube_idx"].item())
            mv_ct = batch["mv_ct_pair"].to(device, non_blocking=True)  # (1, S, S, S)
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
        else:
            l_mv = out["phi_96"].sum() * 0.0
            m_mv = {"mv_loss": l_mv.detach(), "mv_mae": out["phi_96"].new_full((), float("nan"))}

        if eff_mv_w > 0:
            valid_mv = torch.isfinite(m_mv["mv_mae"]).float()
            l_mv = ddp_weighted_means(l_mv, valid_mv)

        total = (
            float(cfg.get("band_loss_weight", 1.5)) * l_band
            + float(cfg.get("orient_loss_weight", 2.0)) * l_orient
            + float(cfg.get("phase_gt_loss_weight", 2.0)) * l_phase_gt
            + l_geom
            + eff_mv_w * l_mv
            # Zero-cost DDP guard ensuring all 3 heads are touched even on degenerate cubes
            + 0.0 * (out["band"].sum() + out["Q"].sum() + out["phi_96"].sum() + out["phi_24_c"].sum())
        )
        m_all: dict[str, torch.Tensor] = {}
        for md in (m_bo, m_pgt, m_geom, m_mv):
            m_all.update(md)
        m_all["fine_rms"] = fine_residual.detach().square().mean().sqrt()
        return total, m_all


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
) -> dict[str, float]:
    """Run deduplicated uncheatable validation on frozen `ema_model` (optionally DDP-sharded) and save visual figures."""
    ema_model.eval()
    if ema_compiled is not None:
        ema_compiled.eval()
    vis_dir = out_dir / "vis_val"
    vis_done = 0
    fallback_vis_items: list[dict] = []
    seen_cubes: set[tuple[str, tuple[int, int, int]]] = set()
    local_records: list[tuple[tuple[str, tuple[int, int, int]], float, float, dict[str, float]]] = []

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= int(max_batches):
            break
        # Deduplicate fallback val cubes BEFORE forward pass!
        b_size = int(batch["ct"].shape[0])
        keep_ci: list[int] = []
        keep_keys: list[tuple[str, tuple[int, int, int]]] = []
        for ci in range(b_size):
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
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = infer_mod(ct_all)
        band_p_all = out["band"].sigmoid()

        for out_i, ci in enumerate(keep_ci):
            t_band = batch["target_band"][ci].to(device, non_blocking=True)
            code = batch["code"][ci].to(device, non_blocking=True)
            t_norm = batch["target_normal"][ci].to(device, non_blocking=True)
            ct_i = ct_all[out_i]
            bp_i = band_p_all[out_i]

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

            cube_m = evaluate_implicit_cube(
                bp_i,
                out["Q"][out_i],
                out["phi_96"][out_i],
                out["delta_phi_48"][out_i],
                out["delta_phi_96"][out_i],
                ct_i,
                code,
                t_band,
                t_norm,
                s_pts,
                s_nrm,
                s_val,
                s_wid,
            )
            source = batch["val_source"][ci]
            for key in ("extract_recall", "extract_err", "wrap_count_exact_acc"):
                cube_m[f"{source}_{key}"] = cube_m[key]
            cube_m[f"{source}_cubes"] = 1.0
            local_records.append((keep_keys[out_i], dn_i, dd_i, dict(cube_m)))

            # Prioritize saving human-verifiable visual audits on rich multi-wrap certified cubes (rank 0)!
            if is_main and vis_done < int(n_vis_cubes):
                s_wid_np = batch["sheet_wrap_id"][sel].numpy()
                n_cert_k = len({int(v) for v in s_wid_np.tolist() if int(v) >= 0})
                d, h, w = (int(v) for v in ct_i.shape)
                if n_cert_k >= 2:
                    phi_192 = trilinear_upsample_3d(out["phi_96"][out_i : out_i + 1].float(), (d, h, w))
                    phi_al, _, _ = align_phase_circular_3d(phi_192, bp_i[None], band_thresh=0.50)
                    lx, ly, lz = batch["low_xyz"][ci].tolist()
                    scr = str(batch["scroll"][ci])
                    tgt_path = vis_dir / f"val_targets_cube{vis_done}_{scr}_z{lz}.png"
                    z_sl, _ = save_v9_val_figure(
                        vis_dir / f"val_{step:06d}_cube{vis_done}_{scr}_z{lz}_preds.png",
                        batch["ct"][ci].numpy(),
                        batch["code"][ci].numpy(),
                        batch["target_band"][ci].numpy(),
                        batch["target_normal"][ci].numpy(),
                        bp_i[0].detach().float().cpu().numpy(),
                        out["Q"][out_i].detach().float(),
                        phi_al[0, 0].detach().float().cpu().numpy(),
                        out["delta_phi_48"][out_i, 0].detach().float().cpu().numpy(),
                        out["delta_phi_96"][out_i, 0].detach().float().cpu().numpy(),
                        batch["sheet_pts_zyx"][sel].numpy(),
                        batch["sheet_normals"][sel].numpy(),
                        batch["sheet_valid"][sel].numpy(),
                        s_wid_np,
                        f"VAL Step {step} Preds vs Targets | {scr} ({lx},{ly},{lz}) [{batch['val_source'][ci]}] | "
                        f"cert={cube_m['err_true_cert']:.2f}vx wc_acc={cube_m['wrap_count_exact_acc']:.2f} "
                        f"iso_p={cube_m['iso_precision_near']:.2f} deg={cube_m['orient_deg_err']:.1f}",
                        save_targets_path=(None if tgt_path.exists() else tgt_path),
                        targets_title=f"VAL Target Audit | {scr} ({lx},{ly},{lz}) [{batch['val_source'][ci]}] | certified k={sorted({int(v) for v in s_wid_np.tolist() if int(v) >= 0})}",
                    )
                    save_v9_flattened_sheets_figure(
                        vis_dir / f"val_{step:06d}_cube{vis_done}_{scr}_z{lz}_sheets.png",
                        batch["ct"][ci].numpy(),
                        phi_al[0, 0].detach().float().cpu().numpy(),
                        f"VAL Step {step} Flattened Sheets | {scr} ({lx},{ly},{lz}) [{batch['val_source'][ci]}]",
                        band_p_np=bp_i[0].detach().float().cpu().numpy(),
                        z_slice=z_sl,
                    )
                    vis_done += 1
                elif len(fallback_vis_items) < int(n_vis_cubes):
                    phi_192 = trilinear_upsample_3d(out["phi_96"][out_i : out_i + 1].float(), (d, h, w))
                    phi_al, _, _ = align_phase_circular_3d(phi_192, bp_i[None], band_thresh=0.50)
                    fallback_vis_items.append({
                        "ct": batch["ct"][ci].numpy(),
                        "code": batch["code"][ci].numpy(),
                        "target_band": batch["target_band"][ci].numpy(),
                        "target_normal": batch["target_normal"][ci].numpy(),
                        "band_p": bp_i[0].detach().float().cpu().numpy(),
                        "Q": out["Q"][out_i].detach().float().cpu(),
                        "phi_al": phi_al[0, 0].detach().float().cpu().numpy(),
                        "phi_96": out["phi_96"][out_i].detach().float().cpu(),
                        "dp48": out["delta_phi_48"][out_i, 0].detach().float().cpu().numpy(),
                        "dp96": out["delta_phi_96"][out_i, 0].detach().float().cpu().numpy(),
                        "s_pts": batch["sheet_pts_zyx"][sel].numpy(),
                        "s_nrm": batch["sheet_normals"][sel].numpy(),
                        "s_val": batch["sheet_valid"][sel].numpy(),
                        "s_wid": s_wid_np,
                        "scroll": str(batch["scroll"][ci]),
                        "low_xyz": batch["low_xyz"][ci].tolist(),
                        "val_source": str(batch["val_source"][ci]),
                        "cube_m": dict(cube_m),
                    })

    # Top up remaining vis slots with fallback cubes if val set had fewer than n_vis_cubes certified cubes
    if is_main:
        for fb in fallback_vis_items:
            if vis_done >= int(n_vis_cubes):
                break
            lx, ly, lz = fb["low_xyz"]
            scr = fb["scroll"]
            cm = fb["cube_m"]
            tgt_path = vis_dir / f"val_targets_cube{vis_done}_{scr}_z{lz}.png"
            z_sl, _ = save_v9_val_figure(
                vis_dir / f"val_{step:06d}_cube{vis_done}_{scr}_z{lz}_preds.png",
                fb["ct"], fb["code"], fb["target_band"], fb["target_normal"],
                fb["band_p"], fb["Q"], fb["phi_al"], fb["dp48"], fb["dp96"],
                fb["s_pts"], fb["s_nrm"], fb["s_val"], fb["s_wid"],
                f"VAL Step {step} Preds vs Targets | {scr} ({lx},{ly},{lz}) [{fb['val_source']}] | "
                f"cert={cm['err_true_cert']:.2f}vx wc_acc={cm['wrap_count_exact_acc']:.2f} "
                f"iso_p={cm['iso_precision_near']:.2f} deg={cm['orient_deg_err']:.1f}",
                save_targets_path=(None if tgt_path.exists() else tgt_path),
                targets_title=f"VAL Target Audit | {scr} ({lx},{ly},{lz}) [{fb['val_source']}]",
            )
            save_v9_flattened_sheets_figure(
                vis_dir / f"val_{step:06d}_cube{vis_done}_{scr}_z{lz}_sheets.png",
                fb["ct"],
                fb["phi_al"],
                f"VAL Step {step} Flattened Sheets | {scr} ({lx},{ly},{lz}) [{fb['val_source']}]",
                band_p_np=fb["band_p"],
                z_slice=z_sl,
            )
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
    for ckey, dn_i, dd_i, cube_m in all_records:
        if ckey in global_seen:
            continue
        global_seen.add(ckey)
        dice_num += dn_i
        dice_den += dd_i
        for ek, ev in cube_m.items():
            if math.isfinite(ev):
                sums[ek] = sums.get(ek, 0.0) + ev
                counts[ek] = counts.get(ek, 0) + 1

    res = {k: sums[k] / max(counts[k], 1) for k in sums}
    res["band_dice"] = dice_num / max(dice_den, 1.0)
    for key in counts:
        if key.endswith("_cubes"):
            res[key] = float(counts[key])
    res["n_val_cubes"] = float(len(global_seen))
    res["n_cert_cubes"] = float(counts.get("err_true_cert", 0))
    res["n_extract_cubes"] = float(counts.get("extract_recall", 0))
    return res


def load_v9_config(cfg_path: Path | None, *, resume: str = "") -> dict:
    defaults = {
        "out": "/scratch/sean/winding_atlas/runs/atlas_joint_192_v9_1",
        "resume": "",
        "init_backbone": "dinovol",
        "index_path": "/scratch/sean/winding_atlas/window_index_192_v9_highz_cert.json",
        "cache_dir": "/scratch/sean/volume_cache",
        "side": 192,
        "jitter_vx": 20,
        "points_per_sheet": 256,
        "multi_sheet_prob": 0.85,
        "scroll_balance_alpha": 0.5,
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
        "multiview_every_n_batches": 1,
        "grad_checkpointing": False,
        "compile_model": False,
        "channels_last_3d": True,
        "down_projection_lr": 3.0e-5,
        "backbone_lr": 2.0e-5,
        "decoder_lr": 2.0e-4,
        "head_lr": 3.0e-4,
        "weight_decay": 1.0e-4,
        "warmup": 200,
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
        "phase_d2_weight": 0.15,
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
    if cfg_path is not None:
        user_cfg = json.loads(cfg_path.read_text())
        unknown = sorted(set(user_cfg.keys()) - set(defaults.keys()))
        if unknown:
            raise ValueError(f"Unknown / inert config keys in {cfg_path}: {unknown}")
        defaults.update(user_cfg)
    if resume:
        defaults["resume"] = resume
    if defaults["resume"] and not Path(defaults["resume"]).is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {defaults['resume']}")
    return defaults


def _has_logged_val_step(log_path: Path, step: int) -> bool:
    if not log_path.is_file():
        return False
    for line in log_path.read_text().splitlines():
        try:
            rec = json.loads(line)
            if (rec.get("kind") == "val" and rec.get("selection_version") == SELECTION_VERSION
                    and int(rec.get("step", -1)) == int(step)):
                return True
        except Exception:
            continue
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    cfg = load_v9_config(args.config, resume=args.resume)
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
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(int(cfg["seed"]) + rank)

    device = torch.device(f"cuda:{local_rank}" if is_ddp else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(cfg["out"])
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    index_data = json.loads(Path(cfg["index_path"]).read_text())
    if is_main:
        print(
            f"v9 index ready (world={world_size}, side={cfg['side']}): "
            f"train={len(index_data['train_windows'])}, val={len(index_data['val_windows'])}",
            flush=True,
        )

    has_resume = bool(cfg["resume"])
    rebaseline = False
    model = AtlasV9Model(
        init_backbone=("none" if has_resume else str(cfg["init_backbone"])),
        grad_checkpointing=bool(cfg["grad_checkpointing"]),
    ).to(device)
    if device.type == "cuda" and bool(cfg.get("channels_last_3d", True)):
        model.enable_channels_last_3d()

    start_step = 0
    best_score = 999.0
    resumed_opt_sd = None
    resumed_ema_sd = None
    if has_resume:
        ck = torch.load(cfg["resume"], map_location="cpu", weights_only=False)
        sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in ck["model"].items()}
        model.load_state_dict(sd, strict=True)
        start_step = int(ck.get("step", 0))
        best_score, rebaseline = _resume_selection(ck)
        if rebaseline and any((out_dir / name).exists() for name in ("best.pt", "last.pt")):
            raise FileExistsError(f"Selection changed. Use a new output directory or resume its last.pt: {out_dir}")
        resumed_opt_sd = ck.get("opt")
        resumed_ema_sd = ck.get("ema_model")
        if is_main:
            print(f"Resumed v9 model from {cfg['resume']} at step {start_step} (best_score={best_score:.3f})", flush=True)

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
        model = torch.compile(model)
        ema_model = torch.compile(ema_model)

    base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    ema_base = ema_model._orig_mod if hasattr(ema_model, "_orig_mod") else ema_model
    groups = base_model.parameter_groups(
        down_projection_lr=float(cfg["down_projection_lr"]),
        backbone_lr=float(cfg["backbone_lr"]),
        decoder_lr=float(cfg["decoder_lr"]),
        head_lr=float(cfg["head_lr"]),
    )
    base_lrs = {g["name"]: float(g["lr"]) for g in groups}
    opt = torch.optim.AdamW(groups, weight_decay=float(cfg["weight_decay"]), fused=torch.cuda.is_available())
    if resumed_opt_sd is not None:
        opt.load_state_dict(resumed_opt_sd)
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
        print(f"=== Atlas v9 params (M): {pcounts} | steps={start_step}->{cfg['steps']} ===", flush=True)

    batch_size = int(cfg["batch"])
    accum = int(cfg["accum"])
    sample_offset = start_step * batch_size * accum
    train_ds = AtlasV9Dataset(
        index_data,
        "train",
        cache_dir=str(cfg["cache_dir"]),
        worker_cache_mb=int(cfg["worker_cache_mb"]),
        surface_cache_mb=int(cfg["surface_cache_mb"]),
        side=int(cfg["side"]),
        jitter_vx=int(cfg["jitter_vx"]),
        points_per_sheet=int(cfg["points_per_sheet"]),
        multi_sheet_prob=float(cfg["multi_sheet_prob"]),
        scroll_balance_alpha=float(cfg["scroll_balance_alpha"]),
        epoch_length=max((int(cfg["steps"]) - start_step) * batch_size * accum + 256, 10_000),
        batch_size=batch_size,
        multiview_every_n_batches=int(cfg["multiview_every_n_batches"]),
        base_seed=int(cfg["seed"]),
        rank=rank,
        sample_offset=sample_offset,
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

    val_ds_full = AtlasV9Dataset(
        index_data,
        "val",
        cache_dir=str(cfg["cache_dir"]),
        worker_cache_mb=min(int(cfg["worker_cache_mb"]), 512),
        surface_cache_mb=int(cfg["surface_cache_mb"]),
        side=int(cfg["side"]),
        points_per_sheet=int(cfg["points_per_sheet"]),
        base_seed=int(cfg["seed"]),
    )
    max_val_cubes = min(len(val_ds_full), int(cfg["val_batches"]) * batch_size)
    if is_ddp:
        # Contiguous shards so rank 0 owns [0..n0) and renders the exact same cube0..cube3 visual audits!
        base_n, rem = divmod(max_val_cubes, world_size)
        v_start = rank * base_n + min(rank, rem)
        v_end = v_start + base_n + (1 if rank < rem else 0)
        val_ds_local: torch.utils.data.Dataset = Subset(val_ds_full, list(range(v_start, v_end)))
    else:
        val_ds_local = Subset(val_ds_full, list(range(max_val_cubes)))
    val_nw = int(cfg["val_workers"])
    val_loader = DataLoader(
        val_ds_local,
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_nw,
        pin_memory=False,
        collate_fn=collate_v9_batch,
        persistent_workers=False,
        prefetch_factor=2 if val_nw > 0 else None,
        worker_init_fn=_v9_worker_init_fn if val_nw > 0 else None,
    )
    # Materialize deterministic val shard into CPU RAM on first val (~1.8 GB/rank) so subsequent vals have 0ms data load!
    val_cached_batches: list[dict] | None = None

    def _get_val_batches() -> list[dict]:
        nonlocal val_cached_batches
        if val_cached_batches is None:
            val_cached_batches = list(val_loader)
        return val_cached_batches

    val_compiled_bs = (1, batch_size) if use_compile else ()

    log_path = out_dir / "log.jsonl"
    run_start_val = rebaseline or (cfg["val_on_start"] and not _has_logged_val_step(log_path, start_step))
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
        )
        if is_main:
            sel_s = compute_best_selection_score(vm)
            if rebaseline:
                # This continuation starts a new comparison series at the resumed
                # EMA. Preserve the original checkpoint in its source directory.
                best_score = sel_s
                baseline = dict(ck, selection_version=SELECTION_VERSION, best_score=sel_s, val=vm, cfg=cfg)
                _save_checkpoint(out_dir / "best.pt", baseline)
                _save_checkpoint(out_dir / "last.pt", baseline)
                print(f"Rebased selection v{SELECTION_VERSION} at {start_step}: {sel_s:.3f}", flush=True)
            print(
                f"[VAL {start_step:06d} start] dice={vm.get('band_dice',0):.3f} deg={vm.get('orient_deg_err',0):.1f} | "
                f"ext_rec={vm.get('extract_recall',0):.2f} ext_err={vm.get('extract_err',0):.2f}vx "
                f"masked_cert={vm.get('masked_cert_err',float('nan')):.2f}vx "
                f"oracle={vm.get('err_true_cert',float('nan')):.2f}vx true={vm.get('err_true',0):.2f}vx "
                f"fine_gain={vm.get('fine_gain_vx',0):+.4f}vx "
                f"wc_acc={vm.get('wrap_count_exact_acc',0):.2f} wc_mae={vm.get('wrap_count_mae',0):.2f} | "
                f"iso_sup={vm.get('iso_precision_sup',0):.2f} iso_nr={vm.get('iso_precision_near',0):.2f} "
                f"stall={vm.get('band_stall_frac',0):.3f} dp48={vm.get('delta_phi_48_rms',0):.3f} dp96={vm.get('delta_phi_96_rms',0):.3f} "
                f"sel={sel_s:.3f}",
                flush=True,
            )
            with open(log_path, "a") as lf:
                lf.write(json.dumps({"kind": "val", "selection_version": SELECTION_VERSION, "step": start_step, "sel_score": sel_s, **vm}) + "\n")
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
    logged_first_mv = False

    model.train()
    for step in range(start_step + 1, total_steps + 1):
        dh_scale, bb_scale = compute_lr_scales(
            step,
            total_steps,
            warmup=int(cfg["warmup"]),
            backbone_delay=int(cfg["backbone_warmup_delay_steps"]),
            backbone_ramp=int(cfg["backbone_warmup_ramp_steps"]),
        )
        for pg in opt.param_groups:
            name = pg["name"]
            sc = bb_scale if name in ("down_projection", "backbone") else dh_scale
            pg["lr"] = base_lrs[name] * sc

        bg_scale = compute_ramp_scale(
            step, int(cfg["band_guided_phase_start_step"]), int(cfg["band_guided_phase_ramp_steps"])
        )
        mv_scale = compute_ramp_scale(
            step, int(cfg["multiview_start_step"]), int(cfg["multiview_ramp_steps"])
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

            with sync_ctx:
                loss, m_all = ddp_runner(
                    batch, device, cfg,
                    band_guided_scale=bg_scale,
                    mv_scale=mv_scale,
                    fine_scale=compute_ramp_scale(step, cfg["phase_fine_start_step"], cfg["phase_fine_ramp_steps"]),
                    ema_model=ema_model,
                )
                (loss * inv_accum).backward()
            # Keep metric accumulation on GPU -> zero per-step .item() CUDA sync stalls!
            acc_loss_t = acc_loss_t + loss.detach().float() * inv_accum
            for k, v in m_all.items():
                acc_m_t.setdefault(k, []).append(v.detach().float())

        # Keep AdamW step=0 & zero weight decay on delayed backbone/down_projection groups!
        zero_delayed_backbone_grads(opt)

        # Clip and accumulate per-group grad norms on GPU (zero per-step .item() sync!)
        for pg in opt.param_groups:
            if float(pg["lr"]) > 0.0:
                gn = torch.nn.utils.clip_grad_norm_(pg["params"], 1.0)
                acc_m_t.setdefault(f"gn_{pg['name'][:3]}", []).append(gn.detach().float())

        for name in ("phi_24", "delta_phi_48", "delta_phi_96"):
            grad = base_model.heads[name].weight.grad
            if grad is not None:
                acc_m_t.setdefault(f"gn_{name}", []).append(grad.detach().float().norm())
        opt.step()
        update_ema_model(
            ema_base,
            base_model,
            step=step,
            max_decay=float(cfg["ema"]),
        )
        acc_n += 1

        # Log crisp human-verifiable TRAINING batch target + prediction (+ multiview) audits on rank 0
        # Use eager `base_model` / `ema_base` so B=1 audit never triggers torch.compile recompilation!
        if is_main:
            is_train_vis = (step == start_step + 1) or (step % int(cfg["val_every"]) == 0) or (step == total_steps)
            if is_train_vis:
                _log_train_batch_audit(base_model, ema_base, batch, device, out_dir / "vis_train", step)
                if bool(batch["mv_has_pair"].item()):
                    logged_first_mv = True
            elif (not logged_first_mv) and bool(batch["mv_has_pair"].item()):
                _log_train_batch_audit(
                    base_model, ema_base, batch, device, out_dir / "vis_train", step, multiview_only=True
                )
                logged_first_mv = True

        if step % int(cfg["log_every"]) == 0:
            # A slow input queue on another rank appears as a collective wait on rank 0.
            max_wait = torch.tensor(data_t, device=device)
            if is_ddp:
                dist.all_reduce(max_wait, op=dist.ReduceOp.MAX)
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
                print(
                    f"[IT {step:6d}] loss={loss_avg:.3f} band={avg.get('band_loss',0):.3f} "
                    f"Q={avg.get('orient_loss',0):.3f} pgt={avg.get('phase_gt_loss',0):.3f} "
                    f"a_mae={avg.get('phase_case_a_mae',0):.3f} d2={avg.get('phase_d2_loss',0):.4f} "
                    f"loc={avg.get('phase_localization_loss',0):.3f} frac={avg.get('phase_fractional_loss',0):.3f} "
                    f"fine_rms={avg.get('fine_rms',0):.5f} "
                    f"phase_grad(24/48/96)={avg.get('gn_phi_24',0):.4g}/{avg.get('gn_delta_phi_48',0):.4g}/{avg.get('gn_delta_phi_96',0):.4g} "
                    f"tan={avg.get('phase_tan_loss',0):.4f} gf={avg.get('phase_gfloor_loss',0):.3f} "
                    f"mv={avg.get('mv_mae',0):.3f} | gn(dec={avg.get('gn_dec',0):.2f},hd={avg.get('gn_hea',0):.2f},"
                    f"dp={avg.get('gn_dow',0):.2f},bb={avg.get('gn_bac',0):.2f}) | "
                    f"{crops_s:.2f} crops/s data_max={max_wait.item()/dt:.2f} vram={vram_g:.1f}G",
                    flush=True,
                )
            t_log = time.time()
            data_t = 0.0
            acc_loss_t.zero_()
            acc_m_t.clear()
            acc_n = 0

        if step % int(cfg["val_every"]) == 0 or step == total_steps:
            vm = run_validation(
                ema_base, _get_val_batches(), device, out_dir, step,
                max_batches=int(cfg["val_batches"]),
                n_vis_cubes=int(cfg.get("n_vis_cubes", 4)),
                ema_compiled=(ema_model if use_compile else None),
                compiled_batch_sizes=val_compiled_bs,
                is_ddp=is_ddp,
                is_main=is_main,
            )
            if is_main:
                sel_s = compute_best_selection_score(vm)
                print(
                    f"[VAL {step:06d}] dice={vm.get('band_dice',0):.3f} deg={vm.get('orient_deg_err',0):.1f} | "
                    f"ext_rec={vm.get('extract_recall',0):.2f} ext_err={vm.get('extract_err',0):.2f}vx "
                    f"masked_cert={vm.get('masked_cert_err',float('nan')):.2f}vx "
                    f"oracle={vm.get('err_true_cert',float('nan')):.2f}vx true={vm.get('err_true',0):.2f}vx "
                    f"fine_gain={vm.get('fine_gain_vx',0):+.4f}vx "
                    f"wc_acc={vm.get('wrap_count_exact_acc',0):.2f} wc_mae={vm.get('wrap_count_mae',0):.2f} | "
                    f"iso_sup={vm.get('iso_precision_sup',0):.2f} iso_nr={vm.get('iso_precision_near',0):.2f} "
                    f"kcol={vm.get('gt_k_coll_rate',0):.3f} stall={vm.get('band_stall_frac',0):.3f} "
                    f"dp48={vm.get('delta_phi_48_rms',0):.3f} dp96={vm.get('delta_phi_96_rms',0):.3f} sel={sel_s:.3f}",
                    flush=True,
                )
                with open(log_path, "a") as lf:
                    lf.write(json.dumps({"kind": "val", "selection_version": SELECTION_VERSION, "step": step, "sel_score": sel_s, **vm}) + "\n")
                ema_base = ema_model._orig_mod if hasattr(ema_model, "_orig_mod") else ema_model
                payload = {
                    "step": step,
                    "model": base_model.state_dict(),
                    "ema_model": ema_base.state_dict(),
                    "opt": opt.state_dict(),
                    "selection_version": SELECTION_VERSION,
                    "best_score": min(best_score, sel_s),
                    "val": vm,
                    "cfg": cfg,
                }
                _save_checkpoint(out_dir / "last.pt", payload)
                if sel_s < best_score:
                    best_score = sel_s
                    _save_checkpoint(out_dir / "best.pt", payload)
                if step % int(cfg["ckpt_every"]) == 0:
                    _save_checkpoint(out_dir / f"ckpt_{step:06d}.pt", payload)
            if is_ddp:
                dist.barrier()
            # Reset step timer after validation+checkpoint so next [IT] log reflects pure train throughput
            t_log = time.time()
            data_t = 0.0

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
