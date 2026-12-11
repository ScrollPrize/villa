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
    skips duplicate `val_on_start` JSONL rows on resume, and selects `best.pt` on uncheatable
    certified + topological precision metrics.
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
from torch.utils.data import DataLoader

from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
    AtlasV9Dataset,
    collate_v9_batch,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
    band_and_orient_loss,
    evaluate_implicit_cube,
    multiview_consistency_loss,
    phase_geom_reg_loss,
    phase_gt_loss,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    AtlasV9Model,
    align_phase_circular_3d,
    eigendecomp_Q_3x3,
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


@torch.no_grad()
def update_ema_model(
    ema_model: nn.Module,
    src_model: nn.Module,
    step: int,
    max_decay: float = 0.999,
) -> float:
    """Update frozen `ema_model` in-place with EMA decay warmup `min(max_decay, (1+step)/(10+step))`."""
    decay = min(float(max_decay), float(1 + int(step)) / float(10 + int(step)))
    for p_ema, p_src in zip(ema_model.parameters(), src_model.parameters()):
        p_ema.data.lerp_(p_src.data.to(dtype=p_ema.dtype), 1.0 - decay)
    for b_ema, b_src in zip(ema_model.buffers(), src_model.buffers()):
        b_ema.data.copy_(b_src.data)
    return decay


def compute_best_selection_score(vm: dict[str, float]) -> float:
    """Lower-is-better uncheatable `best.pt` selection score combining certified accuracy & precision."""
    err_cert = vm.get("err_true_cert", float("nan"))
    base_err = err_cert if math.isfinite(err_cert) else vm.get("err_true", 999.0)
    if not math.isfinite(base_err):
        return 999.0
    wc_mae = vm.get("wrap_count_mae", 0.0)
    if not math.isfinite(wc_mae):
        wc_mae = 0.0
    iso_near = vm.get("iso_precision_near", 1.0)
    if not math.isfinite(iso_near):
        iso_near = 1.0
    k_coll = vm.get("gt_k_coll_rate", 0.0)
    if not math.isfinite(k_coll):
        k_coll = 0.0
    return float(base_err + 2.0 * wc_mae + 2.0 * max(0.0, 1.0 - iso_near) + 2.0 * k_coll)


# ---------------------------------------------------------------------------
# Visualization (3x4 v9 diagnostic audit figure)
# ---------------------------------------------------------------------------


def save_v9_val_figure(
    out_path: Path,
    ct_np: np.ndarray,
    code_np: np.ndarray,
    band_p_np: np.ndarray,
    Q_t: torch.Tensor,
    phi_al_np: np.ndarray,
    dp48_np: np.ndarray,
    dp96_np: np.ndarray,
    sheet_pts_np: np.ndarray,
    sheet_val_np: np.ndarray,
    sheet_wid_np: np.ndarray,
    title: str,
) -> None:
    """Save 3x4 v9 diagnostic figure: CT+contours, band_p, sin(2pi phi), Q eigenvector RGB + aniso,
    pyramid residuals (delta_phi_48, delta_phi_96), code map, and |grad_vx phi_96|."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mid = ct_np.shape[0] // 2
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
    cmap_tab = plt.get_cmap("tab20")
    level_colors = [cmap_tab(i % 20) for i in range(len(levels))]

    fig, axes = plt.subplots(3, 4, figsize=(20.0, 14.5))

    # Row 0: XY, XZ, YZ CT + phi_aligned=k contours + GT sheet clouds; band_p + contours
    slice_specs = [
        (0, ct_np[mid, :, :], phi_al_np[mid, :, :], 0, 2, 1, f"XY (Z={mid}) phi=k"),
        (1, ct_np[:, mid, :], phi_al_np[:, mid, :], 1, 2, 0, f"XZ (Y={mid}) phi=k"),
        (2, ct_np[:, :, mid], phi_al_np[:, :, mid], 2, 1, 0, f"YZ (X={mid}) phi=k"),
    ]
    for col, ct_sl, phi_sl, ax_s, ax_h, ax_v, stitle in slice_specs:
        ax = axes[0, col]
        ax.imshow(ct_sl, cmap="gray", vmin=vmin, vmax=vmax)
        if levels:
            try:
                ax.contour(np.ma.masked_where(ct_sl == 0, phi_sl), levels=levels, colors=level_colors, linewidths=1.8, alpha=0.95)
            except ValueError:
                pass
        for si in range(sheet_pts_np.shape[0]):
            gp = sheet_pts_np[si][sheet_val_np[si]]
            m = np.abs(gp[:, ax_s] - mid) <= 1.5
            if m.any():
                ec = "yellow" if int(sheet_wid_np[si]) >= 0 else "white"
                ax.scatter(gp[m, ax_h], gp[m, ax_v], s=10, facecolors="none", edgecolors=ec, linewidths=0.8, zorder=5)
        ax.set_title(stitle, fontsize=9)
        ax.axis("off")

    axes[0, 3].imshow(band_p_np[mid], cmap="magma", vmin=0.0, vmax=1.0)
    if levels:
        try:
            axes[0, 3].contour(np.ma.masked_where(ct_np[mid] == 0, phi_al_np[mid]), levels=levels, colors="cyan", linewidths=1.2, alpha=0.9)
        except ValueError:
            pass
    axes[0, 3].set_title(f"band_p + phi=k (Z={mid})", fontsize=9)
    axes[0, 3].axis("off")

    # Row 1: sin(2pi phi), Q principal eigenvector RGB + quiver, raw phi_aligned, anisotropy (lam1-lam2)
    axes[1, 0].imshow(np.sin(2.0 * np.pi * phi_al_np[mid]), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axes[1, 0].set_title(f"sin(2 pi phi_aligned) @ Z={mid}", fontsize=9)
    axes[1, 0].axis("off")

    with torch.no_grad():
        Q_sl = Q_t[:, mid].float().cpu()  # (5, H, W)
        n_sl, aniso_sl, _, _ = eigendecomp_Q_3x3(Q_sl, channel_dim=0)
        n_sl_np = n_sl.numpy()  # (3, H, W) in (z, y, x)
        aniso_np = aniso_sl.numpy()
    # Display |n| RGB (sign-invariant visualization matching RP^2!)
    axes[1, 1].imshow(np.clip(np.abs(np.transpose(n_sl_np, (1, 2, 0))), 0.0, 1.0))
    axes[1, 1].set_title(f"|eigvec(Q+I/3)| RGB (ZYX) @ Z={mid}", fontsize=9)
    axes[1, 1].axis("off")

    im_ph = axes[1, 2].imshow(phi_al_np[mid], cmap="turbo")
    fig.colorbar(im_ph, ax=axes[1, 2], fraction=0.046)
    axes[1, 2].set_title(f"Aligned phase phi @ Z={mid}", fontsize=9)
    axes[1, 2].axis("off")

    im_an = axes[1, 3].imshow(aniso_np, cmap="viridis", vmin=0.0, vmax=1.0)
    fig.colorbar(im_an, ax=axes[1, 3], fraction=0.046)
    axes[1, 3].set_title(f"Q anisotropy (lam1 - lam2) @ Z={mid}", fontsize=9)
    axes[1, 3].axis("off")

    # Row 2: delta_phi_48, delta_phi_96, code map, |grad_vx phi|
    m48 = dp48_np.shape[0] // 2
    lim48 = max(0.05, float(np.percentile(np.abs(dp48_np), 99.5)))
    im_48 = axes[2, 0].imshow(dp48_np[m48], cmap="RdBu_r", vmin=-lim48, vmax=lim48)
    fig.colorbar(im_48, ax=axes[2, 0], fraction=0.046)
    axes[2, 0].set_title(f"delta_phi_48 (rms={float(np.sqrt(np.mean(dp48_np**2))):.3f})", fontsize=9)
    axes[2, 0].axis("off")

    m96 = dp96_np.shape[0] // 2
    lim96 = max(0.05, float(np.percentile(np.abs(dp96_np), 99.5)))
    im_96 = axes[2, 1].imshow(dp96_np[m96], cmap="RdBu_r", vmin=-lim96, vmax=lim96)
    fig.colorbar(im_96, ax=axes[2, 1], fraction=0.046)
    axes[2, 1].set_title(f"delta_phi_96 (rms={float(np.sqrt(np.mean(dp96_np**2))):.3f})", fontsize=9)
    axes[2, 1].axis("off")

    axes[2, 2].imshow(ct_np[mid], cmap="gray", vmin=vmin, vmax=vmax)
    c_sl = code_np[mid]
    c3_cav = ((c_sl == 3) & (ct_np[mid] > 0)).astype(np.float32)
    c2_sep = (c_sl == 2).astype(np.float32)
    c1_bnd = (c_sl == 1).astype(np.float32)
    if c3_cav.any():
        axes[2, 2].contourf(c3_cav, levels=[0.5, 1.5], colors=[(1.0, 0.12, 0.12, 0.22)])
        axes[2, 2].contour(c3_cav, levels=[0.5], colors=["red"], linewidths=1.5)
    if c2_sep.any():
        axes[2, 2].contour(c2_sep, levels=[0.5], colors=["yellow"], linewidths=1.1)
    if c1_bnd.any():
        axes[2, 2].contour(c1_bnd, levels=[0.5], colors=["lime"], linewidths=0.9)
    axes[2, 2].set_title("GT code outlines (1=grn, 2=yel, 3_cav=red)", fontsize=9)
    axes[2, 2].axis("off")

    gz, gy, gx = np.gradient(phi_al_np)
    gmag = np.sqrt(gz * gz + gy * gy + gx * gx)
    im_gm = axes[2, 3].imshow(gmag[mid], cmap="plasma", vmin=0.0, vmax=0.20)
    fig.colorbar(im_gm, ax=axes[2, 3], fraction=0.046)
    axes[2, 3].set_title(f"|grad_vx phi| @ Z={mid} (stall <0.025)", fontsize=9)
    axes[2, 3].axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# DDP Forward Wrapper & Validation Loop
# ---------------------------------------------------------------------------


class _V9TrainStepModule(nn.Module):
    """Single-forward DDP wrapper computing the 5 orthogonal v9 losses."""

    def __init__(self, model: AtlasV9Model):
        super().__init__()
        self.model = model

    def forward(
        self,
        batch: dict,
        device: torch.device,
        cfg: dict,
        *,
        band_guided_scale: float,
        mv_scale: float,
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
            separation_weight=float(cfg.get("band_sep_weight", 10.0)),
            background_weight=float(cfg.get("band_bg_weight", 0.15)),
            band_pos_weight=float(cfg.get("band_pos_weight", 1.0)),
        )

        # 3) Pure phase-space GT supervision (Case A 3-step IRLS + 0.25x phi_24_c + Case B A3 bounds)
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
            deep_sup_weight=float(cfg.get("phase_deep_sup_weight", 0.25)),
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
            pyr_res_weight=float(cfg.get("phase_pyr_res_weight", 0.02)),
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
                phi2_96 = ema_model(mv_ct)["phi_96"].detach()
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
) -> dict[str, float]:
    """Run deduplicated uncheatable validation on frozen `ema_model` and save visual figures."""
    ema_model.eval()
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    dice_num, dice_den = 0.0, 0.0
    vis_done = 0
    seen_cubes: set[tuple[str, tuple[int, int, int]]] = set()

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= int(max_batches):
            break
        # Deduplicate fallback val cubes BEFORE forward pass!
        b_size = int(batch["ct"].shape[0])
        keep_ci: list[int] = []
        for ci in range(b_size):
            ckey = (str(batch["scroll"][ci]), tuple(int(v) for v in batch["low_xyz"][ci].tolist()))
            if ckey not in seen_cubes:
                seen_cubes.add(ckey)
                keep_ci.append(ci)
        if not keep_ci:
            continue

        ct_all = batch["ct"][keep_ci].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = ema_model(ct_all)
        band_p_all = out["band"].sigmoid()

        for out_i, ci in enumerate(keep_ci):
            t_band = batch["target_band"][ci].to(device, non_blocking=True)
            code = batch["code"][ci].to(device, non_blocking=True)
            t_norm = batch["target_normal"][ci].to(device, non_blocking=True)
            ct_i = ct_all[out_i]
            bp_i = band_p_all[out_i]

            sup = (code == 1) | (code == 2)
            pred_pos = (bp_i[0] > 0.5) & sup
            gt_pos = (t_band >= 128) & sup
            dice_num += float((2.0 * (pred_pos & gt_pos).sum()).item())
            dice_den += float((pred_pos.sum() + gt_pos.sum()).item())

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
            for ek, ev in cube_m.items():
                if math.isfinite(ev):
                    sums[ek] = sums.get(ek, 0.0) + ev
                    counts[ek] = counts.get(ek, 0) + 1

            if vis_done < int(n_vis_cubes):
                d, h, w = (int(v) for v in ct_i.shape)
                phi_192 = trilinear_upsample_3d(out["phi_96"][out_i : out_i + 1].float(), (d, h, w))
                phi_al, _, _ = align_phase_circular_3d(phi_192, bp_i[None], band_thresh=0.50)
                lx, ly, lz = batch["low_xyz"][ci].tolist()
                save_v9_val_figure(
                    out_dir / f"val_{step:06d}_cube{vis_done}.png",
                    batch["ct"][ci].numpy(),
                    batch["code"][ci].numpy(),
                    bp_i[0].detach().float().cpu().numpy(),
                    out["Q"][out_i].detach().float(),
                    phi_al[0, 0].detach().float().cpu().numpy(),
                    out["delta_phi_48"][out_i, 0].detach().float().cpu().numpy(),
                    out["delta_phi_96"][out_i, 0].detach().float().cpu().numpy(),
                    batch["sheet_pts_zyx"][sel].numpy(),
                    batch["sheet_valid"][sel].numpy(),
                    batch["sheet_wrap_id"][sel].numpy(),
                    f"v9 Step {step} | {batch['scroll'][ci]} ({lx},{ly},{lz}) [{batch['val_source'][ci]}] | "
                    f"cert={cube_m['err_true_cert']:.2f}vx wc_acc={cube_m['wrap_count_exact_acc']:.2f} "
                    f"iso_p={cube_m['iso_precision_near']:.2f} deg={cube_m['orient_deg_err']:.1f}",
                )
                vis_done += 1

    res = {k: sums[k] / max(counts[k], 1) for k in sums}
    res["band_dice"] = dice_num / max(dice_den, 1.0)
    res["n_val_cubes"] = float(len(seen_cubes))
    return res


def load_v9_config(cfg_path: Path | None) -> dict:
    defaults = {
        "out": "/scratch/sean/winding_atlas/runs/atlas_joint_192_v9",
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
        "val_workers": 8,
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
    if cfg_path and cfg_path.is_file():
        user_cfg = json.loads(cfg_path.read_text())
        unknown = sorted(set(user_cfg.keys()) - set(defaults.keys()))
        if unknown:
            raise ValueError(f"Unknown / inert config keys in {cfg_path}: {unknown}")
        defaults.update(user_cfg)
    return defaults


def _has_logged_val_step(log_path: Path, step: int) -> bool:
    if not log_path.is_file():
        return False
    for line in log_path.read_text().splitlines():
        try:
            rec = json.loads(line)
            if rec.get("kind") == "val" and int(rec.get("step", -1)) == int(step):
                return True
        except Exception:
            continue
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    cfg = load_v9_config(args.config)
    if args.resume:
        cfg["resume"] = args.resume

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
        (out_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    if is_ddp:
        dist.barrier()

    index_data = json.loads(Path(cfg["index_path"]).read_text())
    if is_main:
        print(
            f"v9 index ready (world={world_size}, side={cfg['side']}): "
            f"train={len(index_data['train_windows'])}, val={len(index_data['val_windows'])}",
            flush=True,
        )

    has_resume = bool(cfg.get("resume") and Path(cfg["resume"]).is_file())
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
        best_score = float(ck.get("best_score", 999.0))
        resumed_opt_sd = ck.get("opt")
        resumed_ema_sd = ck.get("ema_model")
        if is_main:
            print(f"Resumed v9 model from {cfg['resume']} at step {start_step} (best_score={best_score:.3f})", flush=True)

    # Dedicated frozen EMA eval copy (never mutate live model via apply_to inside DDP!)
    ema_model = copy.deepcopy(model).eval()
    ema_model.requires_grad_(False)
    if resumed_ema_sd is not None:
        esd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in resumed_ema_sd.items()}
        ema_model.load_state_dict(esd, strict=True)
        resumed_ema_sd = None

    if bool(cfg.get("compile_model", False)) and device.type == "cuda":
        model = torch.compile(model)
        ema_model = torch.compile(ema_model)

    base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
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

    wrapper = _V9TrainStepModule(model)
    ddp_runner = (
        DDP(wrapper, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)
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
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(cfg["workers"]),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        collate_fn=collate_v9_batch,
        persistent_workers=int(cfg["workers"]) > 0,
        prefetch_factor=2 if int(cfg["workers"]) > 0 else None,
    )

    val_loader = None
    if is_main:
        val_ds = AtlasV9Dataset(
            index_data,
            "val",
            cache_dir=str(cfg["cache_dir"]),
            side=int(cfg["side"]),
            points_per_sheet=int(cfg["points_per_sheet"]),
            base_seed=int(cfg["seed"]),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=int(cfg["val_workers"]),
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_v9_batch,
            persistent_workers=int(cfg["val_workers"]) > 0,
        )

    log_path = out_dir / "log.jsonl"
    if is_main and bool(cfg.get("val_on_start", True)) and not _has_logged_val_step(log_path, start_step):
        vm = run_validation(
            ema_model, val_loader, device, out_dir, start_step,
            max_batches=int(cfg["val_batches"]),
            n_vis_cubes=int(cfg.get("n_vis_cubes", 4)),
        )
        sel_s = compute_best_selection_score(vm)
        print(
            f"[VAL {start_step:06d} start] dice={vm.get('band_dice',0):.3f} deg={vm.get('orient_deg_err',0):.1f} | "
            f"cert={vm.get('err_true_cert',0):.2f}vx true={vm.get('err_true',0):.2f}vx "
            f"wc_acc={vm.get('wrap_count_exact_acc',0):.2f} wc_mae={vm.get('wrap_count_mae',0):.2f} | "
            f"iso_sup={vm.get('iso_precision_sup',0):.2f} iso_nr={vm.get('iso_precision_near',0):.2f} "
            f"stall={vm.get('band_stall_frac',0):.3f} dp48={vm.get('delta_phi_48_rms',0):.3f} dp96={vm.get('delta_phi_96_rms',0):.3f} "
            f"sel={sel_s:.3f}",
            flush=True,
        )
        with open(log_path, "a") as lf:
            lf.write(json.dumps({"kind": "val", "step": start_step, "sel_score": sel_s, **vm}) + "\n")
    if is_ddp:
        dist.barrier()

    stream = iter(train_loader)
    t_log = time.time()
    data_t = 0.0
    acc_loss = 0.0
    acc_m: dict[str, list[float]] = {}
    acc_n = 0
    total_steps = int(cfg["steps"])
    inv_accum = 1.0 / float(accum)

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
        step_loss = 0.0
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
            data_t += time.time() - t0

            with sync_ctx:
                loss, m_all = ddp_runner(
                    batch, device, cfg,
                    band_guided_scale=bg_scale,
                    mv_scale=mv_scale,
                    ema_model=ema_model,
                )
                (loss * inv_accum).backward()
            step_loss += float(loss.detach().item()) * inv_accum
            for k, v in m_all.items():
                fv = float(v.detach().item())
                if math.isfinite(fv):
                    acc_m.setdefault(k, []).append(fv)

        # Keep AdamW step=0 & zero weight decay on delayed backbone/down_projection groups!
        zero_delayed_backbone_grads(opt)

        # Clip and log per-group grad norms
        gnorms: dict[str, float] = {}
        for pg in opt.param_groups:
            if float(pg["lr"]) > 0.0:
                gn = torch.nn.utils.clip_grad_norm_(pg["params"], 1.0)
                gnorms[f"gn_{pg['name'][:3]}"] = float(gn.item())
        for k, v in gnorms.items():
            if math.isfinite(v):
                acc_m.setdefault(k, []).append(v)

        opt.step()
        update_ema_model(
            ema_model._orig_mod if hasattr(ema_model, "_orig_mod") else ema_model,
            base_model,
            step=step,
            max_decay=float(cfg["ema"]),
        )
        acc_loss += step_loss
        acc_n += 1

        if step % int(cfg["log_every"]) == 0:
            if is_main:
                dt = max(time.time() - t_log, 1e-3)
                crops_s = (acc_n * batch_size * accum * world_size) / dt
                vram_g = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                avg = {k: (sum(vs) / len(vs)) for k, vs in acc_m.items() if vs}
                print(
                    f"[IT {step:6d}] loss={acc_loss/max(acc_n,1):.3f} band={avg.get('band_loss',0):.3f} "
                    f"Q={avg.get('orient_loss',0):.3f} pgt={avg.get('phase_gt_loss',0):.3f} "
                    f"a_mae={avg.get('phase_case_a_mae',0):.3f} d2={avg.get('phase_d2_loss',0):.4f} "
                    f"tan={avg.get('phase_tan_loss',0):.4f} gf={avg.get('phase_gfloor_loss',0):.3f} "
                    f"mv={avg.get('mv_mae',0):.3f} | gn(dec={avg.get('gn_dec',0):.2f},hd={avg.get('gn_hea',0):.2f},"
                    f"dp={avg.get('gn_dow',0):.2f},bb={avg.get('gn_bac',0):.2f}) | "
                    f"{crops_s:.2f} crops/s data={data_t/dt:.2f} vram={vram_g:.1f}G",
                    flush=True,
                )
            t_log = time.time()
            data_t = 0.0
            acc_loss = 0.0
            acc_m.clear()
            acc_n = 0

        if step % int(cfg["val_every"]) == 0 or step == total_steps:
            if is_main:
                vm = run_validation(
                    ema_model, val_loader, device, out_dir, step,
                    max_batches=int(cfg["val_batches"]),
                    n_vis_cubes=int(cfg.get("n_vis_cubes", 4)),
                )
                sel_s = compute_best_selection_score(vm)
                print(
                    f"[VAL {step:06d}] dice={vm.get('band_dice',0):.3f} deg={vm.get('orient_deg_err',0):.1f} | "
                    f"cert={vm.get('err_true_cert',0):.2f}vx true={vm.get('err_true',0):.2f}vx "
                    f"wc_acc={vm.get('wrap_count_exact_acc',0):.2f} wc_mae={vm.get('wrap_count_mae',0):.2f} | "
                    f"iso_sup={vm.get('iso_precision_sup',0):.2f} iso_nr={vm.get('iso_precision_near',0):.2f} "
                    f"kcol={vm.get('gt_k_coll_rate',0):.3f} stall={vm.get('band_stall_frac',0):.3f} "
                    f"dp48={vm.get('delta_phi_48_rms',0):.3f} dp96={vm.get('delta_phi_96_rms',0):.3f} sel={sel_s:.3f}",
                    flush=True,
                )
                with open(log_path, "a") as lf:
                    lf.write(json.dumps({"kind": "val", "step": step, "sel_score": sel_s, **vm}) + "\n")
                ema_base = ema_model._orig_mod if hasattr(ema_model, "_orig_mod") else ema_model
                payload = {
                    "step": step,
                    "model": base_model.state_dict(),
                    "ema_model": ema_base.state_dict(),
                    "opt": opt.state_dict(),
                    "best_score": min(best_score, sel_s),
                    "val": vm,
                    "cfg": cfg,
                }
                tmp = out_dir / "last.tmp.pt"
                torch.save(payload, tmp)
                os.replace(tmp, out_dir / "last.pt")
                if sel_s < best_score:
                    best_score = sel_s
                    torch.save(payload, out_dir / "best.pt")
                if step % int(cfg["ckpt_every"]) == 0:
                    torch.save(payload, out_dir / f"ckpt_{step:06d}.pt")
            if is_ddp:
                dist.barrier()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
