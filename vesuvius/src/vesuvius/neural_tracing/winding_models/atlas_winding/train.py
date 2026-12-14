"""Train AtlasWindingModel on GPU 6 using the 28-scroll surface dataset + shared volume_cache.

Warm-starts from Qualzz20/atlas-mini-h (DINOvol + 3D U-Net) and uses frozen
scrollprize/winding_model_9um (EMA) + band-peak cross-checking + intra-wrap isophase +
cross-crop wrap-distance stability + supervised contrastive cosine sharpening.
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import copy
import contextlib
import datetime
import json
import math
import signal
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import functional as F
from torch.utils.data import DataLoader

from vesuvius.neural_tracing.winding_models.atlas_winding.dataset import (
    AtlasWindingDataset,
    build_or_load_window_index,
    load_scroll_sources,
)
from vesuvius.neural_tracing.winding_models.atlas_winding.losses import (
    band_normal_loss,
    contrastive_embedding_loss,
    isophase_and_stability_loss,
    shifted_crop_consistency_loss,
    unlabeled_self_supervision_loss,
    winding_count_and_teacher_loss,
)
from vesuvius.neural_tracing.winding_models.atlas_winding.model import (
    AtlasWindingModel,
    infer_teacher_phase,
    load_winding_teacher,
)


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp.pt")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def save_val_figure(
    out_path: Path,
    ct_3d: np.ndarray,
    out: dict[str, torch.Tensor],
    pts_zyx: np.ndarray,
    pts_sid: np.ndarray,
    pts_valid: np.ndarray,
    step: int,
    target_normal: np.ndarray | None = None,
) -> None:
    """Save 3x4 diagnostic figure: CT, band, normals+quiver, GT normal err,
    phase, sin(2pi*phi), n·grad(phi) alignment, local wrap spacing,
    click cosine sim, neighbor-wrap overlay, embedding PCA, and XZ cross-section.
    """
    band = out["band"][0, 0].sigmoid().float().cpu().numpy()
    normal = out["normal"][0].float().cpu().numpy()  # (3, Z, Y, X) in (nx, ny, nz)
    n_norm = np.linalg.norm(normal, axis=0, keepdims=True)
    normal = normal / np.maximum(n_norm, 1e-6)
    phase = out["phase"][0, 0].float().cpu().numpy()
    emb = out["embedding"][0].float().cpu().numpy()  # (D, Z, Y, X)

    # 3D phase gradient in (x, y, z) to match normal channel order
    gz, gy, gx = np.gradient(phase.astype(np.float32))
    g_xyz = np.stack([gx, gy, gz], axis=0)
    g_mag = np.linalg.norm(g_xyz, axis=0)
    g_hat = g_xyz / np.maximum(g_mag[None], 1e-6)
    n_dot_g = (normal * g_hat).sum(axis=0)  # (Z, Y, X) in [-1, 1]
    spacing_vx = 1.0 / np.maximum(g_mag, 1e-3)

    # Pick z-slice with the most labeled sheet points
    valid_pts = pts_zyx[pts_valid]
    valid_sids = pts_sid[pts_valid]
    if len(valid_pts) > 0:
        z_slice = int(np.clip(np.median(valid_pts[:, 0]), 8, ct_3d.shape[0] - 9))
    else:
        z_slice = ct_3d.shape[0] // 2

    ct_sl = ct_3d[z_slice]
    band_sl = band[z_slice]
    norm_sl = normal[:, z_slice]  # (3, H, W) in (nx, ny, nz)
    phase_sl = phase[z_slice]
    emb_sl = emb[:, z_slice]  # (D, H, W)
    ndg_sl = n_dot_g[z_slice]
    sp_sl = spacing_vx[z_slice]
    on_sheet_hi = band_sl > 0.45

    # Pick an anchor point on sheet 0 closest to z_slice for click-query cosine similarity
    s0 = valid_pts[valid_sids == 0]
    if len(s0) > 0:
        anchor = s0[np.argmin(np.abs(s0[:, 0] - z_slice))]
        ay = int(np.clip(round(anchor[1]), 0, ct_3d.shape[1] - 1))
        ax = int(np.clip(round(anchor[2]), 0, ct_3d.shape[2] - 1))
    else:
        ay, ax = ct_3d.shape[1] // 2, ct_3d.shape[2] // 2
    anchor_vec = emb_sl[:, ay, ax]
    anchor_vec = anchor_vec / max(float(np.linalg.norm(anchor_vec)), 1e-6)
    cos_map = np.tensordot(anchor_vec, emb_sl, axes=(0, 0))  # (H, W)

    # 3-channel PCA of embedding on the slice
    d_dim, h, w = emb_sl.shape
    flat = emb_sl.reshape(d_dim, -1).T  # (H*W, D)
    flat_c = flat - flat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(flat_c[::4], full_matrices=False)
    rgb = (flat_c @ vt[:3].T).reshape(h, w, 3)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    rgb = np.clip((rgb - lo) / max(hi - lo, 1e-5), 0.0, 1.0)

    # Normalized CT background for overlays
    ct_hi = max(float(np.percentile(ct_sl, 99)), 1.0)
    ct_norm = np.clip(ct_sl.astype(np.float32) / ct_hi, 0.0, 1.0)

    # Neighbor overlay on CT: Red=same, Green=+1, Cyan=-1, Yellow=±2
    dphi_sl = phase_sl - phase_sl[ay, ax]
    adphi_sl = np.abs(dphi_sl)
    on_sheet = band_sl > 0.35
    nbr_overlay = np.stack([ct_norm, ct_norm, ct_norm], axis=-1)
    same_m = on_sheet & (cos_map > 0.5) & (adphi_sl < 0.45)
    nbr_p1 = on_sheet & (cos_map < 0.45) & (dphi_sl > 0.55) & (dphi_sl < 1.45)
    nbr_m1 = on_sheet & (cos_map < 0.45) & (dphi_sl < -0.55) & (dphi_sl > -1.45)
    nbr_2 = on_sheet & (cos_map < 0.45) & (adphi_sl >= 1.55) & (adphi_sl < 2.45)
    nbr_overlay[same_m] = 0.35 * nbr_overlay[same_m] + 0.65 * np.array([1.0, 0.15, 0.15])
    nbr_overlay[nbr_p1] = 0.35 * nbr_overlay[nbr_p1] + 0.65 * np.array([0.1, 0.95, 0.2])
    nbr_overlay[nbr_m1] = 0.35 * nbr_overlay[nbr_m1] + 0.65 * np.array([0.1, 0.8, 1.0])
    nbr_overlay[nbr_2] = 0.35 * nbr_overlay[nbr_2] + 0.65 * np.array([1.0, 0.85, 0.1])

    q_stride = max(6, min(h, w) // 20)
    fig, axes = plt.subplots(3, 4, figsize=(20, 14.5))

    # --- Row 0: CT, Band, Normals ---
    axes[0, 0].imshow(ct_sl, cmap="gray")
    near_z = np.abs(valid_pts[:, 0] - z_slice) <= 2.5
    if near_z.any():
        axes[0, 0].scatter(
            valid_pts[near_z, 2], valid_pts[near_z, 1],
            c=valid_sids[near_z], cmap="tab10", s=8, alpha=0.85,
        )
    axes[0, 0].plot(ax, ay, "r*", markersize=10)
    axes[0, 0].set_title(f"CT + merged sheets (z={z_slice})")

    axes[0, 1].imshow(band_sl, cmap="inferno", vmin=0, vmax=1)
    axes[0, 1].set_title("Predicted recto band")

    norm_rgb = np.clip(0.5 * (np.transpose(norm_sl, (1, 2, 0)) + 1.0), 0.0, 1.0)
    axes[0, 2].imshow(norm_rgb)
    ys, xs = np.mgrid[q_stride // 2 : h : q_stride, q_stride // 2 : w : q_stride]
    q_mask = on_sheet_hi[ys, xs]
    if q_mask.any():
        axes[0, 2].quiver(
            xs[q_mask], ys[q_mask],
            norm_sl[0, ys[q_mask], xs[q_mask]],
            norm_sl[1, ys[q_mask], xs[q_mask]],
            angles="xy", scale_units="xy", scale=1.0 / (q_stride * 0.75),
            color="black", width=0.004, headwidth=3.5, headlength=4.0, alpha=0.85,
        )
    axes[0, 2].set_title("Pred normal RGB (XYZ) + quiver")

    # GT vs Pred normal angular error (sign-invariant) overlaid on dim CT
    gt_plotted = False
    if target_normal is not None and target_normal.shape[1:] == ct_3d.shape:
        tgt_n_sl = target_normal[:, z_slice].astype(np.float32) / 127.0
        tgt_mag = np.linalg.norm(tgt_n_sl, axis=0)
        known_sl = tgt_mag > 0.5
        if int(known_sl.sum()) >= 10:
            tgt_unit = tgt_n_sl / np.maximum(tgt_mag[None], 1e-6)
            cos_gt = np.clip(np.abs((norm_sl * tgt_unit).sum(axis=0)), 0.0, 1.0)
            err_deg = np.degrees(np.arccos(cos_gt))
            err_masked = np.ma.masked_where(~known_sl, err_deg)
            axes[0, 3].imshow(ct_norm * 0.55, cmap="gray", vmin=0, vmax=1)
            im_ne = axes[0, 3].imshow(err_masked, cmap="plasma", vmin=0, vmax=45)
            fig.colorbar(im_ne, ax=axes[0, 3], fraction=0.046)
            m_deg = float(err_deg[known_sl].mean())
            p90_deg = float(np.percentile(err_deg[known_sl], 90))
            axes[0, 3].set_title(f"Normal err vs GT (mean={m_deg:.1f}°, p90={p90_deg:.1f}°)")
            gt_plotted = True
    if not gt_plotted:
        abs_rgb = np.clip(np.abs(np.transpose(norm_sl, (1, 2, 0))), 0.0, 1.0)
        axes[0, 3].imshow(abs_rgb)
        axes[0, 3].set_title("Unsigned |normal| RGB (|nx|,|ny|,|nz|)")

    # --- Row 1: Phase, Fringes, Normal-Phase Alignment, Wrap Spacing ---
    im_p = axes[1, 0].imshow(phase_sl, cmap="turbo")
    fig.colorbar(im_p, ax=axes[1, 0], fraction=0.046)
    axes[1, 0].set_title("Predicted winding phase phi")

    axes[1, 1].imshow(np.sin(2.0 * np.pi * phase_sl), cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1, 1].set_title("sin(2 pi phi) wrap fringes")

    im_ng = axes[1, 2].imshow(ndg_sl, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    fig.colorbar(im_ng, ax=axes[1, 2], fraction=0.046)
    align_abs = float(np.abs(ndg_sl[on_sheet_hi]).mean()) if on_sheet_hi.any() else float(np.abs(ndg_sl).mean())
    axes[1, 2].set_title(f"n_pred · grad(phi)_hat (|cos|={align_abs:.3f})")

    im_sp = axes[1, 3].imshow(np.clip(sp_sl, 0.0, 30.0), cmap="viridis", vmin=0.0, vmax=30.0)
    fig.colorbar(im_sp, ax=axes[1, 3], fraction=0.046)
    med_sp = float(np.median(sp_sl[on_sheet_hi])) if on_sheet_hi.any() else float(np.median(sp_sl))
    axes[1, 3].set_title(f"Wrap spacing 1/|grad(phi)| (med={med_sp:.1f} vx)")

    # --- Row 2: Embeddings, Neighbor Overlay, Orthogonal XZ Cross-Section ---
    im_c = axes[2, 0].imshow(cos_map, cmap="coolwarm", vmin=-0.5, vmax=1.0)
    axes[2, 0].plot(ax, ay, "k*", markersize=10)
    fig.colorbar(im_c, ax=axes[2, 0], fraction=0.046)
    axes[2, 0].set_title("Cosine sim to red star (sheet 0)")

    axes[2, 1].imshow(nbr_overlay)
    axes[2, 1].plot(ax, ay, "w*", markersize=10)
    axes[2, 1].set_title("Neighbors: R=same G=+1 C=-1 Y=±2")

    axes[2, 2].imshow(rgb)
    axes[2, 2].set_title("Embedding PCA (RGB)")

    # Orthogonal XZ slice at y = ay: sin(2pi*phi) + band contour + grad-aligned (nx, nz) quiver
    phase_xz = phase[:, ay, :]
    band_xz = band[:, ay, :]
    norm_xz = normal[:, :, ay, :]  # (3, Z, X)
    sign_xz = np.where(n_dot_g[:, ay, :] >= 0.0, 1.0, -1.0)
    axes[2, 3].imshow(np.sin(2.0 * np.pi * phase_xz), cmap="RdBu_r", vmin=-1, vmax=1)
    if (band_xz > 0.45).any() and (band_xz <= 0.45).any():
        axes[2, 3].contour(band_xz, levels=[0.45], colors=["yellow"], linewidths=0.7, alpha=0.8)
    axes[2, 3].axhline(z_slice, color="lime", linestyle="--", linewidth=0.9, alpha=0.85)
    dz, dx = phase_xz.shape
    zs_q, xs_q = np.mgrid[q_stride // 2 : dz : q_stride, q_stride // 2 : dx : q_stride]
    q_xz = band_xz[zs_q, xs_q] > 0.45
    if q_xz.any():
        axes[2, 3].quiver(
            xs_q[q_xz], zs_q[q_xz],
            (norm_xz[0, zs_q[q_xz], xs_q[q_xz]] * sign_xz[zs_q[q_xz], xs_q[q_xz]]),
            (norm_xz[2, zs_q[q_xz], xs_q[q_xz]] * sign_xz[zs_q[q_xz], xs_q[q_xz]]),
            angles="xy", scale_units="xy", scale=1.0 / (q_stride * 0.75),
            color="black", width=0.004, headwidth=3.5, headlength=4.0, alpha=0.85,
        )
    axes[2, 3].set_title(f"XZ slice (y={ay}): fringes + (nx,nz) quiver")

    for a in axes.ravel():
        a.axis("off")
    fig.suptitle(f"AtlasWindingModel validation step {step} ({ct_3d.shape[0]}³)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


@torch.no_grad()
def evaluate(
    model: AtlasWindingModel,
    teacher: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    args,
    step: int,
    fig_path: Path | None = None,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    dice_num, dice_den = 0.0, 0.0
    plotted = False
    rng_viz = np.random.default_rng(100000 + int(step))
    reservoir = []  # reservoir sample of 4 extra random multi-sheet crops for visualization
    extra_seen = 0

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= args.val_batches:
            break
        ct = batch["ct"].to(device, non_blocking=True)
        t_band = batch["target_band"].to(device, non_blocking=True)
        code = batch["code"].to(device, non_blocking=True)
        t_norm = batch["target_normal"].to(device, non_blocking=True)
        pts_zyx = batch["pts_zyx"].to(device, non_blocking=True)
        pts_sid = batch["pts_sid"].to(device, non_blocking=True)
        pts_valid = batch["pts_valid"].to(device, non_blocking=True)
        dom_axis = batch["dominant_axis"].to(device, non_blocking=True)

        teacher_phase = infer_teacher_phase(teacher, ct, dom_axis) if teacher is not None else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ct)

        # Band dice on supervised surface/separation voxels (code in {1, 2})
        sup = (code == 1) | (code == 2)
        pred_pos = (out["band"][:, 0].sigmoid() > 0.5) & sup
        gt_pos = (t_band >= 128) & sup
        dice_num += float((2.0 * (pred_pos & gt_pos).sum()).item())
        dice_den += float((pred_pos.sum() + gt_pos.sum()).item())

        _, m_bn = band_normal_loss(out["band"], out["normal"], t_band, code, t_norm)
        _, m_emb = contrastive_embedding_loss(out["embedding"], pts_zyx, pts_sid, pts_valid)
        _, m_iso = isophase_and_stability_loss(out["phase"], pts_zyx, pts_sid, pts_valid, t_norm)
        _, m_wc = winding_count_and_teacher_loss(
            out["phase"], teacher_phase, out["band"][:, 0].sigmoid().detach(),
            ct, pts_zyx, pts_sid, pts_valid,
        )

        for d in (m_bn, m_emb, m_iso, m_wc):
            for k, v in d.items():
                val = float(v.item())
                if math.isfinite(val):
                    sums[k] = sums.get(k, 0.0) + val
                    counts[k] = counts.get(k, 0) + 1

        if fig_path is not None:
            for si in range(ct.shape[0]):
                if int(batch["num_sheets"][si].item()) < 2:
                    continue
                if not plotted:
                    single_out = {k: v[si : si + 1].detach().cpu() for k, v in out.items()}
                    save_val_figure(
                        fig_path,
                        batch["ct"][si].numpy(),
                        single_out,
                        batch["pts_zyx"][si].numpy(),
                        batch["pts_sid"][si].numpy(),
                        batch["pts_valid"][si].numpy(),
                        step,
                        target_normal=batch["target_normal"][si].numpy(),
                    )
                    plotted = True
                else:
                    extra_seen += 1
                    item_tuple = (
                        batch["ct"][si].numpy().copy(),
                        {k: v[si : si + 1].detach().cpu() for k, v in out.items()},
                        batch["pts_zyx"][si].numpy().copy(),
                        batch["pts_sid"][si].numpy().copy(),
                        batch["pts_valid"][si].numpy().copy(),
                        batch["target_normal"][si].numpy().copy(),
                    )
                    if len(reservoir) < 4:
                        reservoir.append(item_tuple)
                    else:
                        j = int(rng_viz.integers(0, extra_seen))
                        if j < 4:
                            reservoir[j] = item_tuple

    if fig_path is not None and reservoir:
        for r_i, (r_ct, r_out, r_pts, r_sid, r_val, r_tn) in enumerate(reservoir, start=1):
            r_path = fig_path.with_name(f"{fig_path.stem}_r{r_i}{fig_path.suffix}")
            save_val_figure(r_path, r_ct, r_out, r_pts, r_sid, r_val, step, target_normal=r_tn)

    metrics = {k: sums[k] / max(counts[k], 1) for k in sums}
    metrics["band_dice"] = dice_num / max(dice_den, 1.0)
    # Composite quality score: high cosine separation + low isophase/drift/count error
    metrics["score"] = (
        metrics.get("sep_gap", 0.0)
        + 0.5 * metrics["band_dice"]
        - 0.5 * metrics.get("isophase_mae", 0.0)
        - 0.5 * metrics.get("wrap_dist_drift", 0.0)
        - 0.25 * metrics.get("pair_mae_cert", 0.0)
    )
    return metrics


def make_scheduler(optimizer, warmup: int, total_steps: int):
    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(max(warmup, 1))
        progress = min(1.0, float(s - warmup) / float(max(total_steps - warmup, 1)))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sheets-config", type=Path, default=Path("/scratch/sean/sheets_output/atlas15k_l0_prior/config.json"))
    ap.add_argument("--cache-dir", type=str, default="/scratch/sean/volume_cache")
    ap.add_argument("--index-path", type=Path, default=Path("/scratch/sean/winding_atlas/window_index.json"))
    ap.add_argument("--out", type=Path, default=Path("/scratch/sean/winding_atlas/runs/atlas_winding_v1"))
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--frozen-steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--val-workers", type=int, default=8)
    ap.add_argument("--val-batches", type=int, default=24)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--head-lr", type=float, default=8e-4)
    ap.add_argument("--decoder-lr", type=float, default=2e-4)
    ap.add_argument("--backbone-lr", type=float, default=5e-5)
    ap.add_argument("--multiview-fraction", type=float, default=0.25)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init", type=Path, default=None, help="Warm-start EMA weights from checkpoint with fresh step=0 & optimizer")
    ap.add_argument("--side", type=int, default=128)
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--mv-stop-grad", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-grad-checkpointing", action="store_true")
    ap.add_argument("--dense-teacher-weight", type=float, default=0.25)
    ap.add_argument("--teacher-decay-start", type=int, default=2500)
    ap.add_argument("--teacher-decay-end", type=int, default=4000)
    ap.add_argument("--teacher-handoff-step", type=int, default=4000)
    ap.add_argument("--unlabeled-manifest", type=Path, default=None)
    ap.add_argument("--unlabeled-fraction", type=float, default=0.0)
    ap.add_argument("--unlabeled-loss-weight", type=float, default=1.0)
    ap.add_argument("--val-on-resume", action="store_true")
    args = ap.parse_args()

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
    torch.manual_seed(rank)

    if is_main:
        args.out.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()
    device = torch.device(f"cuda:{local_rank}" if is_ddp else "cuda")

    t0 = time.time()
    sources = load_scroll_sources(args.sheets_config)
    index_data = build_or_load_window_index(sources, args.index_path, max_val_windows=300, side=args.side)
    n_train = len(index_data["train_windows"])
    n_train_multi = sum(1 for w in index_data["train_windows"] if w["n_patches"] >= 2)
    n_val = len(index_data["val_windows"])
    n_val_multi = sum(1 for w in index_data["val_windows"] if w["n_patches"] >= 2)
    print(
        f"Index ready in {time.time()-t0:.1f}s: {len(sources)} scrolls, "
        f"train={n_train} (multi={n_train_multi}), val={n_val} (multi={n_val_multi})",
        flush=True,
    )

    train_ds = AtlasWindingDataset(
        index_data, "train",
        cache_dir=args.cache_dir,
        multiview_fraction=args.multiview_fraction,
        epoch_length=max(args.steps * args.batch * args.accum * 2, 100_000),
        unlabeled_manifest=args.unlabeled_manifest,
        unlabeled_fraction=args.unlabeled_fraction,
        side=args.side,
    )
    if train_ds.unlabeled_paths:
        print(f"Unlabeled pool loaded: {len(train_ds.unlabeled_paths)} blocks ({args.unlabeled_fraction:.0%} of train crops)", flush=True)
    val_ds = AtlasWindingDataset(
        index_data, "val",
        cache_dir=args.cache_dir,
        multiview_fraction=0.0,
        side=args.side,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=2 if args.workers > 0 else None,
        drop_last=True,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch,
            shuffle=False,
            num_workers=args.val_workers,
            pin_memory=True,
            persistent_workers=args.val_workers > 0,
            prefetch_factor=1 if args.val_workers > 0 else None,
        )
        if is_main
        else None
    )

    print(
        f"Loading AtlasWindingModel (grad_ckpt={not args.no_grad_checkpointing}, compile={args.compile})...",
        flush=True,
    )
    raw_model = AtlasWindingModel(
        embed_dim=args.embed_dim,
        trainable_blocks=0,
        grad_checkpointing=not args.no_grad_checkpointing,
        pretrained=True,
    ).to(device)
    use_teacher_at_all = (not args.no_teacher) and (args.side == 128) and (args.teacher_handoff_step > 0)
    if use_teacher_at_all:
        print("Loading frozen WindingModel teacher (scrollprize/winding_model_9um EMA)...", flush=True)
        teacher = load_winding_teacher(device=device)
        teacher_on_gpu = True
    else:
        print(f"Skipping external 128^3 teacher (side={args.side}, no_teacher={args.no_teacher}); using k_band + u1 self-supervision", flush=True)
        teacher = None
        teacher_on_gpu = False
    model = raw_model

    # Track EMA over all parameters that will ever be trained (heads + decoder + last 4 ViT blocks)
    raw_model.set_trainable_blocks(4)
    ema_keys = [k for k, p in raw_model.named_parameters() if p.requires_grad]
    params_map = dict(raw_model.named_parameters())
    ema_state = {k: params_map[k].detach().clone() for k in ema_keys}

    start_step = 0
    best_score = -1e9
    if args.resume and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
        raw_model.load_state_dict(sd, strict=True)
        if "ema" in ckpt:
            for k, v in ckpt["ema"].items():
                kc = k.replace("_orig_mod.", "")
                if kc in ema_state:
                    ema_state[kc].copy_(v.to(device))
        start_step = int(ckpt.get("step", 0))
        best_score = float(ckpt.get("best_score", -1e9))
        print(f"Resumed from {args.resume} at step {start_step} (best_score={best_score:.4f})", flush=True)
    elif args.init and args.init.is_file():
        ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
        raw_model.load_state_dict(sd, strict=True)
        if "ema" in ckpt:
            with torch.no_grad():
                for k, v in ckpt["ema"].items():
                    kc = k.replace("_orig_mod.", "")
                    if kc in params_map:
                        params_map[kc].copy_(v.to(device))
                    if kc in ema_state:
                        ema_state[kc].copy_(v.to(device))
        print(f"Warm-started EMA weights from {args.init} (src step={ckpt.get('step', -1)}) at step=0", flush=True)

    if is_main:
        (args.out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2))
    log_path = args.out / "log.jsonl"

    ddp_model = None

    def build_phase_opt(unfrozen_blocks: int, total_phase_steps: int, head_lr: float, dec_lr: float, bb_lr: float):
        nonlocal model, ddp_model
        raw_model.set_trainable_blocks(unfrozen_blocks)
        if is_ddp:
            ddp_model = DDP(raw_model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)
            model = torch.compile(ddp_model) if args.compile else ddp_model
        else:
            ddp_model = None
            model = torch.compile(raw_model) if args.compile else raw_model
        groups = raw_model.trainable_parameter_groups(head_lr=head_lr, decoder_lr=dec_lr, backbone_lr=bb_lr)
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        sched = make_scheduler(opt, warmup=300, total_steps=total_phase_steps)
        trainable = [p for g in groups for p in g["params"]]
        n_train_p = sum(p.numel() for p in trainable)
        if is_main:
            print(
                f"=== Phase unfrozen_blocks={unfrozen_blocks} (world={world_size}): trainable={n_train_p/1e6:.2f}M, "
                f"steps={total_phase_steps}, lrs=({head_lr:.1e}, {dec_lr:.1e}, {bb_lr:.1e}) ===",
                flush=True,
            )
        return opt, sched, trainable

    # Optional immediate 5-image validation snapshot on resume (using EMA weights)
    if is_main and start_step > 0 and args.val_on_resume:
        saved = {k: params_map[k].detach().clone() for k in ema_keys}
        with torch.no_grad():
            for k in ema_keys:
                params_map[k].copy_(ema_state[k])
        val_m = evaluate(
            raw_model, teacher, val_loader, device, args, step=start_step,
            fig_path=args.out / f"val_{start_step:06d}.png",
        )
        print(
            f"[VAL {start_step:6d} resume] score={val_m['score']:.4f} dice={val_m['band_dice']:.3f} "
            f"same={val_m['same_cos']:.3f} adj={val_m['adj_cos']:.3f} gap={val_m['sep_gap']:.3f} "
            f"iso={val_m['isophase_mae']:.3f} drift={val_m['wrap_dist_drift']:.3f} "
            f"cert_mae={val_m['pair_mae_cert']:.3f}",
            flush=True,
        )
        with torch.no_grad():
            for k in ema_keys:
                params_map[k].copy_(saved[k])

    # Evaluate initial pretrained baseline at step 0 before training
    if is_main and start_step == 0:
        val_m = evaluate(model, teacher, val_loader, device, args, step=0, fig_path=args.out / "val_000000.png")
        rec = {"kind": "val", "step": 0, **val_m}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[VAL 000000] score={val_m['score']:.4f} dice={val_m['band_dice']:.3f} "
            f"same={val_m['same_cos']:.3f} adj={val_m['adj_cos']:.3f} gap={val_m['sep_gap']:.3f} "
            f"iso={val_m['isophase_mae']:.3f} drift={val_m['wrap_dist_drift']:.3f} "
            f"cert_mae={val_m['pair_mae_cert']:.3f} cert={val_m['certified_frac']:.2f}",
            flush=True,
        )

    if is_ddp:
        dist.barrier()
    stream = iter(train_loader)
    step = start_step
    phases = [
        (0, args.frozen_steps, args.head_lr, args.decoder_lr, 0.0),
        (4, args.steps - args.frozen_steps, args.head_lr * 0.5, args.decoder_lr * 0.75, args.backbone_lr),
    ]

    acc_metrics: dict[str, float] = {}
    acc_n = 0
    t_log = time.time()
    data_wait = 0.0

    for phase_idx, (unfrozen, phase_len, h_lr, d_lr, b_lr) in enumerate(phases):
        phase_end = args.frozen_steps if phase_idx == 0 else args.steps
        if step >= phase_end:
            continue
        rem = phase_end - step
        optimizer, scheduler, trainable = build_phase_opt(unfrozen, rem, h_lr, d_lr, b_lr)

        while step < phase_end:
            step += 1
            model.train()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_m: dict[str, float] = {}

            for micro_i in range(args.accum):
                sync_ctx = (
                    ddp_model.no_sync()
                    if (is_ddp and ddp_model is not None and micro_i < args.accum - 1)
                    else contextlib.nullcontext()
                )
                td0 = time.time()
                try:
                    batch = next(stream)
                except StopIteration:
                    stream = iter(train_loader)
                    batch = next(stream)
                data_wait += time.time() - td0

                ct = batch["ct"].to(device, non_blocking=True)
                t_band = batch["target_band"].to(device, non_blocking=True)
                code = batch["code"].to(device, non_blocking=True)
                t_norm = batch["target_normal"].to(device, non_blocking=True)
                pts_zyx = batch["pts_zyx"].to(device, non_blocking=True)
                pts_sid = batch["pts_sid"].to(device, non_blocking=True)
                pts_valid = batch["pts_valid"].to(device, non_blocking=True)
                dom_axis = batch["dominant_axis"].to(device, non_blocking=True)
                has_pair = batch["has_pair"].to(device, non_blocking=True)

                use_ext_teacher = (teacher is not None) and (step < args.teacher_handoff_step)
                if (not use_ext_teacher) and teacher_on_gpu and (teacher is not None):
                    teacher.cpu()
                    teacher_on_gpu = False
                    torch.cuda.empty_cache()
                    print(f"=== Step {step}: handed off from winding_model_9um to self + band-peak certification ===", flush=True)

                if step <= args.teacher_decay_start:
                    dw = args.dense_teacher_weight
                elif step >= args.teacher_decay_end:
                    dw = 0.0
                else:
                    frac = (step - args.teacher_decay_start) / max(args.teacher_decay_end - args.teacher_decay_start, 1)
                    dw = args.dense_teacher_weight * (1.0 - frac)

                teacher_phase = infer_teacher_phase(teacher, ct, dom_axis) if use_ext_teacher else None

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(ct)

                l_bn, m_bn = band_normal_loss(out["band"], out["normal"], t_band, code, t_norm)
                l_emb, m_emb = contrastive_embedding_loss(out["embedding"], pts_zyx, pts_sid, pts_valid)
                l_iso, m_iso = isophase_and_stability_loss(out["phase"], pts_zyx, pts_sid, pts_valid, t_norm)
                l_wc, m_wc = winding_count_and_teacher_loss(
                    out["phase"], teacher_phase, out["band"][:, 0].sigmoid().detach(),
                    ct, pts_zyx, pts_sid, pts_valid,
                    dense_weight=dw,
                )

                l_mv = ct.new_zeros((), dtype=torch.float32)
                m_mv = {"mv_phase_loss": l_mv, "mv_sim_loss": l_mv}
                if bool(has_pair.any()):
                    ct_pair = batch["ct_pair"].to(device, non_blocking=True)
                    shift_zyx = batch["shift_zyx"].to(device, non_blocking=True)
                    sel_idx = torch.nonzero(has_pair, as_tuple=False)[:1, 0]
                    with torch.set_grad_enabled(not args.mv_stop_grad), torch.autocast("cuda", dtype=torch.bfloat16):
                        out_b = model(ct_pair[sel_idx])
                    l_mv, m_mv = shifted_crop_consistency_loss(
                        out["phase"][sel_idx], out["embedding"][sel_idx],
                        out_b["phase"], out_b["embedding"],
                        shift_zyx[sel_idx], torch.ones(len(sel_idx), dtype=torch.bool, device=device),
                    )

                if args.unlabeled_loss_weight > 0.0:
                    l_unlab, m_unlab = unlabeled_self_supervision_loss(
                        out["phase"], out["embedding"], out["band"], out["normal"], code
                    )
                else:
                    l_unlab = ct.new_zeros((), dtype=torch.float32)
                    m_unlab = {}

                loss = (
                    0.5 * l_bn
                    + 1.0 * l_emb
                    + 1.5 * l_iso
                    + 1.0 * l_wc
                    + 0.3 * l_mv
                    + args.unlabeled_loss_weight * l_unlab
                    + 0.0 * (out["band"].sum() + out["normal"].sum() + out["embedding"].sum() + out["phase"].sum())
                )
                with sync_ctx:
                    (loss / args.accum).backward()
                step_loss += float(loss.item()) / args.accum
                for md in (m_bn, m_emb, m_iso, m_wc, m_mv, m_unlab):
                    for k, v in md.items():
                        step_m[k] = step_m.get(k, 0.0) + float(v.item()) / args.accum

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            optimizer.step()
            scheduler.step()

            decay = min(0.999, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for k in ema_keys:
                    ema_state[k].lerp_(params_map[k].detach(), 1.0 - decay)

            acc_metrics["loss"] = acc_metrics.get("loss", 0.0) + step_loss
            acc_metrics["grad"] = acc_metrics.get("grad", 0.0) + grad_norm
            for k, v in step_m.items():
                acc_metrics[k] = acc_metrics.get(k, 0.0) + v
            acc_n += 1

            if step % args.log_every == 0:
                dt = time.time() - t_log
                avg = {k: v / max(acc_n, 1) for k, v in acc_metrics.items()}
                crops_per_s = (acc_n * args.batch * args.accum * world_size) / max(dt, 1e-6)
                data_frac = data_wait / max(dt, 1e-6)
                rec = {
                    "kind": "train",
                    "step": step,
                    "phase": phase_idx,
                    "lr": optimizer.param_groups[0]["lr"],
                    "crops_per_s": crops_per_s,
                    "data_fraction": data_frac,
                    "vram_gb": torch.cuda.max_memory_allocated() / 1e9,
                    **avg,
                }
                if is_main:
                    with open(log_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(
                        f"[IT {step:6d}] loss={avg['loss']:.3f} same={avg['same_cos']:.3f} "
                        f"adj={avg['adj_cos']:.3f} gap={avg['sep_gap']:.3f} iso={avg['isophase_mae']:.3f} "
                        f"drift={avg['wrap_dist_drift']:.3f} cert_mae={avg['pair_mae_cert']:.3f} "
                        f"cert={avg['certified_frac']:.2f} u1={avg.get('unlab_step_med', 0.0):.2f}({int(round(avg.get('unlab_pairs', 0.0)))}) {crops_per_s:.2f} crops/s data={data_frac:.2f} "
                        f"vram={rec['vram_gb']:.1f}G",
                        flush=True,
                    )
                acc_metrics, acc_n, data_wait = {}, 0, 0.0
                t_log = time.time()

            if step % args.val_every == 0 or step == args.steps:
                if is_ddp:
                    dist.barrier()
                if is_main:
                    saved = {k: params_map[k].detach().clone() for k in ema_keys}
                    with torch.no_grad():
                        for k in ema_keys:
                            params_map[k].copy_(ema_state[k])
                    if not teacher_on_gpu:
                        teacher.to(device) if teacher is not None else None
                    val_m = evaluate(
                        raw_model, teacher, val_loader, device, args, step=step,
                        fig_path=args.out / f"val_{step:06d}.png",
                    )
                    if (not teacher_on_gpu) and (teacher is not None):
                        teacher.cpu()
                        torch.cuda.empty_cache()
                    rec = {"kind": "val", "step": step, **val_m}
                    with open(log_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(
                        f"[VAL {step:6d}] score={val_m['score']:.4f} dice={val_m['band_dice']:.3f} "
                        f"same={val_m['same_cos']:.3f} adj={val_m['adj_cos']:.3f} gap={val_m['sep_gap']:.3f} "
                        f"iso={val_m['isophase_mae']:.3f} drift={val_m['wrap_dist_drift']:.3f} "
                        f"cert_mae={val_m['pair_mae_cert']:.3f} cert={val_m['certified_frac']:.2f}",
                        flush=True,
                    )
                    with torch.no_grad():
                        for k in ema_keys:
                            params_map[k].copy_(saved[k])

                    payload = {
                        "step": step,
                        "best_score": max(best_score, val_m["score"]),
                        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                        "ema": {k: v.detach().cpu() for k, v in ema_state.items()},
                        "val": val_m,
                    }
                    atomic_save(payload, args.out / "last.pt")
                    if val_m["score"] > best_score:
                        best_score = val_m["score"]
                        atomic_save(payload, args.out / "best.pt")
                    if step % args.ckpt_every == 0 or step == args.steps:
                        atomic_save(payload, args.out / f"ckpt_{step:06d}.pt")

                if is_ddp:
                    dist.barrier()
    if is_main:
        print(f"Training complete at step {step}, best_score={best_score:.4f}", flush=True)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
