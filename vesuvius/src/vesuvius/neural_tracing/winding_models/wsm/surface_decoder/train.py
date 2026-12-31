"""Trainer, 3-sheet self-continuation scheduled sampling & TEXTURED val audits for PromptedMeshCoarse3Head."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vesuvius.neural_tracing.winding_models.wsm.augmentation.coarse_mesh import CoarseMeshGPUAugment
from vesuvius.neural_tracing.winding_models.wsm.checkpoint_io import load_torch_checkpoint
from vesuvius.neural_tracing.winding_models.wsm.losses.mesh import compute_coarse3_mesh_loss
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.dataset import (
    PromptedMeshCoarse3Dataset,
)
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.model import (
    PromptedMeshCoarse3Head,
)
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.common import (
    CUBE_SIDE_VX,
    _lr_scale,
    _update_ema,
    collate_coarse_mesh_batch,
)


def _render_textured_patch_from_ct192(
    ct_192: torch.Tensor,     # [192, 192, 192] float32 (2-vx spacing)
    pts_zyx: np.ndarray,      # [41, 41, 3] cube-local ZYX
    valid: np.ndarray,        # [41, 41] bool
    scale: int = 4,           # 41 -> 161 (exact 2 vx/px matching ct_192!)
) -> np.ndarray:
    """Bicubic upsample 41x41 quad mesh to 161x161 (2 vx/px) & sample +-1.5vx normal composite from ct_192."""
    H, W, _ = pts_zyx.shape
    H_hi, W_hi = (H - 1) * scale + 1, (W - 1) * scale + 1
    t = torch.from_numpy(pts_zyx.transpose(2, 0, 1)[None].astype(np.float32))
    hi = F.interpolate(t, size=(H_hi, W_hi), mode="bicubic", align_corners=True)[0].permute(1, 2, 0)  # [H_hi, W_hi, 3]
    vm = torch.from_numpy(valid.astype(np.float32)[None, None])
    v_hi = (F.interpolate(vm, size=(H_hi, W_hi), mode="bilinear", align_corners=True)[0, 0] > 0.70).numpy()

    # Smooth surface normals on upsampled grid
    hi_np = hi.numpy()
    dv = np.gradient(hi_np, axis=0)
    du = np.gradient(hi_np, axis=1)
    nrm = np.cross(dv, du)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    nrm_t = torch.from_numpy(nrm.astype(np.float32))

    vol = ct_192[None, None].float()  # [1, 1, 192, 192, 192]
    st = []
    for off in (-1.5, -0.75, 0.0, 0.75, 1.5):
        q = hi if off == 0.0 else (hi + off * nrm_t)
        g_xyz = (2.0 * q[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0  # [H_hi, W_hi, 3]
        s = F.grid_sample(
            vol, g_xyz[None, None], mode="bilinear", padding_mode="zeros", align_corners=False
        )[0, 0, 0].numpy()
        st.append(s)
    st_arr = np.stack(st, axis=0)
    comp = 0.5 * st_arr.mean(axis=0) + 0.5 * np.sort(st_arr, axis=0)[-2:].mean(axis=0)
    in_b = ((hi_np >= 2.0) & (hi_np <= CUBE_SIDE_VX - 2.0)).all(axis=-1)
    return np.where(v_hi & in_b, comp, np.nan).astype(np.float32)


@torch.inference_mode()
def save_val_coarse3_figure(
    model: PromptedMeshCoarse3Head,
    samples: list[dict],
    out_png: Path,
    device: torch.device,
    row_tags: list[str] | None = None,
) -> None:
    """Render 5-panel val audit per held-out sheet: XY 3-wraps | YZ 3-wraps | Pred Textured 2D | GT Textured 2D | Error Map."""
    n_show = len(samples)
    fig, axes = plt.subplots(n_show, 5, figsize=(20.5, 4.0 * n_show), facecolor="#111")
    if n_show == 1:
        axes = axes[None, :]

    for r in range(n_show):
        s = samples[r]
        ct_192 = s["ct_192"][None].to(device, dtype=torch.bfloat16)
        phi_24 = s["phi_24"][None].to(device, dtype=torch.bfloat16)
        grad_24 = s["grad_24"][None].to(device, dtype=torch.bfloat16)
        cfeat_24 = s["cfeat_24"][None].to(device, dtype=torch.bfloat16)
        q_48 = s["q_48"][None].to(device, dtype=torch.bfloat16) if "q_48" in s else None
        seed = s["seed_zyx"][None].to(device)
        frame = s["frame_uvn"][None].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(ct_192, phi_24, grad_24, cfeat_24, seed, frame, q_48=q_48)

        pred_3 = out["pts_list"][-1][0].float().cpu().numpy()        # [3, 41, 41, 3]
        ex_3 = out["exist_list"][-1][0].sigmoid().float().cpu().numpy()  # [3, 41, 41]
        gt_3 = s["gt_pts"].numpy()                                   # [3, 41, 41, 3]
        gt_nrm_3 = s["gt_nrm"].numpy()
        gt_val_3 = s["gt_valid"].numpy()
        gt_has = s["gt_has_sheet"].numpy()
        p0 = s["seed_zyx"].numpy()
        ct_192_cpu = s["ct_192"].float()
        ct_np = ct_192_cpu.numpy()

        # Center sheet metrics
        diff_c = pred_3[1] - gt_3[1]
        n_err_c = np.abs((diff_c * gt_nrm_3[1]).sum(axis=-1))
        vc = gt_val_3[1]
        nm_c = float(n_err_c[vc].mean()) if vc.any() else 0.0
        np50_c = float(np.median(n_err_c[vc])) if vc.any() else 0.0
        nw1_c = float((n_err_c[vc] <= 1.0).mean() * 100.0) if vc.any() else 0.0

        # Adjacent sheet metrics where labeled
        adj_str_parts = []
        for slot, lbl in ((0, "-1"), (2, "+1")):
            if gt_has[slot] and gt_val_3[slot].any():
                ne = np.abs(((pred_3[slot] - gt_3[slot]) * gt_nrm_3[slot]).sum(axis=-1))[gt_val_3[slot]]
                adj_str_parts.append(f"{lbl}:{float(np.median(ne)):.2f}vx")
        adj_str = " ".join(adj_str_parts) if adj_str_parts else "±1:unlab"
        meta = s.get("meta", {})

        iz = int(np.clip(round(p0[0] / 2.0), 0, 191))
        ix = int(np.clip(round(p0[2] / 2.0), 0, 191))

        def _plot_3wrap_slice(ax, img, axis: int, slice_vx: float, title: str):
            lo, hi = np.percentile(img, [2, 98])
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="upper")
            ci_x, ci_y = (2, 1) if axis == 0 else (1, 0)
            # GT center (green)
            near_gt = vc & (np.abs(gt_3[1, ..., axis] - slice_vx) <= 6.0)
            if near_gt.any():
                ax.scatter(gt_3[1][near_gt, ci_x] / 2.0, gt_3[1][near_gt, ci_y] / 2.0, s=7, c="#2ecc71", alpha=0.80)
            # Pred -1 (orange), +1 (magenta), 0 (cyan)
            for slot, col, sz in ((0, "#ff9f1c", 4), (2, "#ff4d94", 4), (1, "#00e5ff", 5)):
                near_p = (ex_3[slot] > 0.35) & (np.abs(pred_3[slot, ..., axis] - slice_vx) <= 6.0)
                if near_p.any():
                    ax.scatter(pred_3[slot][near_p, ci_x] / 2.0, pred_3[slot][near_p, ci_y] / 2.0, s=sz, c=col, alpha=0.90)
            ax.scatter([p0[ci_x] / 2.0], [p0[ci_y] / 2.0], s=65, marker="*", c="#ffd600", edgecolors="black", linewidths=0.5, zorder=6)
            ax.set_xlim(0, 191); ax.set_ylim(191, 0)
            ax.set_title(title, color="white", fontsize=8.8)
            ax.set_xticks([]); ax.set_yticks([])

        tag = f"[{row_tags[r]}] " if (row_tags is not None and r < len(row_tags)) else ""
        _plot_3wrap_slice(axes[r, 0], ct_np[iz], 0, iz * 2.0, f"{tag}{meta.get('scroll', '?')} XY (Z={iz*2}) | -1:org 0:cyn +1:mag")
        _plot_3wrap_slice(axes[r, 1], ct_np[:, :, ix], 2, ix * 2.0, f"YZ (X={ix*2}) | n_p50={np50_c:.2f}vx {adj_str}")

        # Panel 3 & 4: Textured 2D renders of Pred center mesh vs GT center mesh!
        tex_pred = _render_textured_patch_from_ct192(ct_192_cpu, pred_3[1], ex_3[1] > 0.40, scale=4)
        tex_gt = _render_textured_patch_from_ct192(ct_192_cpu, gt_3[1], vc, scale=4)
        ok_t = np.isfinite(tex_gt)
        if not ok_t.any():
            ok_t = np.isfinite(tex_pred)
        lo_t, hi_t = np.percentile(tex_gt[ok_t] if np.isfinite(tex_gt).any() else tex_pred[ok_t], [2.0, 98.0]) if ok_t.any() else (-1.0, 1.0)

        axes[r, 2].imshow(np.where(np.isfinite(tex_pred), tex_pred, lo_t), cmap="gray", vmin=lo_t, vmax=hi_t)
        axes[r, 2].set_title(f"Pred Mesh Textured (2-vx CT)\nn_err={nm_c:.2f}vx | <=1vx={nw1_c:.1f}%", color="#00e5ff", fontsize=8.8)
        axes[r, 2].set_xticks([]); axes[r, 2].set_yticks([])

        axes[r, 3].imshow(np.where(np.isfinite(tex_gt), tex_gt, lo_t), cmap="gray", vmin=lo_t, vmax=hi_t)
        axes[r, 3].set_title("GT Mesh Textured (same sheet)", color="#2ecc71", fontsize=8.8)
        axes[r, 3].set_xticks([]); axes[r, 3].set_yticks([])

        # Panel 5: 41x41 Normal Error Map
        err_img = np.where(vc, n_err_c, np.nan)
        im = axes[r, 4].imshow(err_img, cmap="turbo", vmin=0.0, vmax=4.0)
        axes[r, 4].scatter([20], [20], s=55, marker="*", c="white", edgecolors="black", linewidths=0.6)
        axes[r, 4].set_title("Center 41×41 Normal Err (0..4vx)", color="white", fontsize=8.8)
        axes[r, 4].set_xticks([]); axes[r, 4].set_yticks([])
        cbar = fig.colorbar(im, ax=axes[r, 4], fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors="white", labelsize=7)

    fig.suptitle(
        "PromptedMeshCoarse3Head (3-Wrap Coarse-Only) Val Audit — Textured Renders + 3-Sheet Cross-Sections",
        color="white", fontsize=11.5, y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    tmp.replace(out_png)


@torch.inference_mode()
def run_validation(model: PromptedMeshCoarse3Head, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Evaluate cold single-click (center + +-1 wraps + ordering) AND 2-pass self-continuation."""
    model.eval()
    acc: dict[str, list[float]] = {}
    cont_n_err, cont_n_p50, cont_nw1, cont_nskip = [], [], [], []
    hf_n_err, hf_n_p50, hf_nw1 = [], [], []
    seam_n_err, seam_n_p50, seam_nw1 = [], [], []

    for batch in loader:
        ct_192 = batch["ct_192"].to(device, dtype=torch.bfloat16, non_blocking=True)
        fg_48 = batch["fg_48"].to(device, non_blocking=True)
        phi_24 = batch["phi_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
        grad_24 = batch["grad_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
        cfeat_24 = batch["cfeat_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
        q_48 = batch["q_48"].to(device, dtype=torch.bfloat16, non_blocking=True) if "q_48" in batch else None
        seed = batch["seed_zyx"].to(device, non_blocking=True)
        frame = batch["frame_uvn"].to(device, non_blocking=True)
        gt_pts = batch["gt_pts"].to(device, non_blocking=True)
        gt_nrm = batch["gt_nrm"].to(device, non_blocking=True)
        gt_val = batch["gt_valid"].to(device, non_blocking=True)
        gt_has = batch["gt_has_sheet"].to(device, non_blocking=True)

        band_96 = F.interpolate(fg_48[:, None].float(), size=(96, 96, 96), mode="nearest")

        # Pass 1: Pure single-click prediction (all 3 wraps!)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out1 = model(ct_192, phi_24, grad_24, cfeat_24, seed, frame, q_48=q_48)
        _, metrics = compute_coarse3_mesh_loss(out1, phi_24, band_96, gt_pts, gt_nrm, gt_val, gt_has)
        for k, v in metrics.items():
            acc.setdefault(k, []).append(v)

        # Pass 2: True 3-sheet self-continuation (feed Pass 1's OWN first 16 rows on all 3 wraps!)
        self_pts1 = out1["pts_list"][-1].float()  # [B, 3, 41, 41, 3]
        pm_cont = torch.zeros_like(gt_val)
        pm_cont[:, :, :16, :] = gt_val[:, 1:2, :16, :].expand(-1, 3, -1, -1)
        pm_cont[:, 1, 20, 20] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out2 = model(ct_192, phi_24, grad_24, cfeat_24, seed, frame, prev_pts=self_pts1, prev_mask=pm_cont, q_48=q_48)
        pred2_c = out2["pts_list"][-1][:, 1].float()
        eval_new = gt_val[:, 1] & (~pm_cont[:, 1])
        if eval_new.any():
            nd = ((pred2_c - gt_pts[:, 1]) * gt_nrm[:, 1]).sum(dim=-1).abs()[eval_new]
            cont_n_err.append(float(nd.mean().item()))
            cont_n_p50.append(float(torch.quantile(nd, 0.50).item()))
            cont_nw1.append(float((nd <= 1.0).float().mean().item()))
            cont_nskip.append(float((nd > 6.0).float().mean().item()))

        # Pass 3: Real atlas30k H-fiber-only prompt (on held-out val sheets that have a real H-fiber!)
        vf_val = batch["val_fiber_valid"].to(device, non_blocking=True)
        has_hf = vf_val.any(dim=1)
        if has_hf.any():
            vf_pts = batch["val_fiber_pts"].to(device, non_blocking=True)[has_hf]
            vf_v = vf_val[has_hf]
            vh_pts = batch["val_fiber_hit_pts"].to(device, non_blocking=True)[has_hf]
            vh_m = batch["val_fiber_hit_mask"].to(device, non_blocking=True)[has_hf]
            nf_mid = (vf_v.sum(dim=1) // 2).clamp(0, vf_pts.shape[1] - 1)
            f_seed = vf_pts[torch.arange(vf_pts.shape[0], device=device), nf_mid]
            pm_hf = torch.zeros_like(gt_val[has_hf])
            pm_hf[:, 1] = vh_m
            pm_hf[:, 1, 20, 20] = True
            pp_hf = gt_pts[has_hf].clone()
            pp_hf[:, 1] = vh_pts
            pp_hf[:, 1, 20, 20] = f_seed
            q_hf = q_48[has_hf] if q_48 is not None else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out3 = model(
                    ct_192[has_hf], phi_24[has_hf], grad_24[has_hf], cfeat_24[has_hf],
                    f_seed, frame[has_hf], prev_pts=pp_hf, prev_mask=pm_hf, fiber_pts=vf_pts, fiber_valid=vf_v, q_48=q_hf,
                )
            pred3_c = out3["pts_list"][-1][:, 1].float()
            vc_hf = gt_val[has_hf, 1]
            if vc_hf.any():
                nd3 = ((pred3_c - gt_pts[has_hf, 1]) * gt_nrm[has_hf, 1]).sum(dim=-1).abs()[vc_hf]
                hf_n_err.append(float(nd3.mean().item()))
                hf_n_p50.append(float(torch.quantile(nd3, 0.50).item()))
                hf_nw1.append(float((nd3 <= 1.0).float().mean().item()))

        # Pass 4: Real cross-coarse-tile seam crossing (held-out val cubes with a real overlapping coarse neighbor!)
        if "val_has_seam" in batch:
            has_sm = batch["val_has_seam"].to(device, non_blocking=True)
            if has_sm.any():
                sp = batch["val_seam_phi_24"].to(device, dtype=torch.bfloat16, non_blocking=True)[has_sm]
                sg = batch["val_seam_grad_24"].to(device, dtype=torch.bfloat16, non_blocking=True)[has_sm]
                sc = batch["val_seam_cfeat_24"].to(device, dtype=torch.bfloat16, non_blocking=True)[has_sm]
                sq = batch["val_seam_q_48"].to(device, dtype=torch.bfloat16, non_blocking=True)[has_sm] if "val_seam_q_48" in batch else None
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out4 = model(ct_192[has_sm], sp, sg, sc, seed[has_sm], frame[has_sm], q_48=sq)
                pred4_c = out4["pts_list"][-1][:, 1].float()
                vc_sm = gt_val[has_sm, 1]
                if vc_sm.any():
                    nd4 = ((pred4_c - gt_pts[has_sm, 1]) * gt_nrm[has_sm, 1]).sum(dim=-1).abs()[vc_sm]
                    seam_n_err.append(float(nd4.mean().item()))
                    seam_n_p50.append(float(torch.quantile(nd4, 0.50).item()))
                    seam_nw1.append(float((nd4 <= 1.0).float().mean().item()))

    res = {k: float(np.mean(v)) for k, v in acc.items()}
    if cont_n_err:
        res["cont_norm_err_vx"] = float(np.mean(cont_n_err))
        res["cont_norm_p50_vx"] = float(np.mean(cont_n_p50))
        res["cont_norm_within_1vx"] = float(np.mean(cont_nw1))
        res["cont_norm_skip_gt6vx"] = float(np.mean(cont_nskip))
    if hf_n_err:
        res["hfiber_norm_err_vx"] = float(np.mean(hf_n_err))
        res["hfiber_norm_p50_vx"] = float(np.mean(hf_n_p50))
        res["hfiber_norm_within_1vx"] = float(np.mean(hf_nw1))
    if seam_n_err:
        res["seam_norm_err_vx"] = float(np.mean(seam_n_err))
        res["seam_norm_p50_vx"] = float(np.mean(seam_n_p50))
        res["seam_norm_within_1vx"] = float(np.mean(seam_nw1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/mnt/raid_nvme/atlas_surface_decoder_coarse_cache_s16k"))
    ap.add_argument("--out", type=Path, default=Path("local/checkpoints/prompted_mesh_coarse3_v1"))
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--hidden-dim", type=int, default=224)
    ap.add_argument("--num-heads", type=int, default=7)
    ap.add_argument("--num-iters", type=int, default=6)
    ap.add_argument("--self-pred-prob", type=float, default=0.35)
    ap.add_argument("--self-pred-start", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefetch", type=int, default=3)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--channels-last-3d", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--cross-sheet-axial", action="store_true", help="Enable joint 3-sheet axial cross-attention (L=3*41=123) in block2")
    ap.add_argument("--sheet-bias-init", type=float, default=0.0, help="Initial off-diagonal sheet-pair attention bias (0.0 for fresh, -4.0 for warm-extend)")
    ap.add_argument("--use-coarse-q", action="store_true", help="Fuse 48^3 coarse Q tensor natively into encoder, probes, and rollout")
    ap.add_argument("--reset-opt-lr", action="store_true", help="Reset optimizer & run fresh local cosine schedule from start_step..steps")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=202699)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng_ss = np.random.default_rng(args.seed + 13)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    train_ds = PromptedMeshCoarse3Dataset(args.cache_dir, split="train", augment=True, defer_gpu_aug=True)
    gpu_aug = CoarseMeshGPUAugment()
    val_ds = PromptedMeshCoarse3Dataset(args.cache_dir, split="val", augment=False, val_prompt_mode="single", samples_per_val_cube=2)
    print(f"[data] coarse3 train cubes={len(train_ds)}, val mesh prompts={len(val_ds)}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        prefetch_factor=args.prefetch if args.workers > 0 else None,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
        collate_fn=collate_coarse_mesh_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_coarse_mesh_batch,
    )

    model_cfg = {
        "cfeat_ch": 256,
        "f96_ch": 48,
        "f48_ch": 128,
        "f24_ch": 192,
        "hidden_dim": args.hidden_dim,
        "num_iters": args.num_iters,
        "num_heads": args.num_heads,
        "grid_size": 41,
        "step_vx": 8.0,
        "grad_checkpointing": bool(args.grad_ckpt),
        "cross_sheet_axial": bool(args.cross_sheet_axial),
        "sheet_bias_init": float(args.sheet_bias_init),
        "use_coarse_q": bool(args.use_coarse_q),
    }
    base_model = PromptedMeshCoarse3Head(**model_cfg).to(device)
    if args.channels_last_3d and device.type == "cuda":
        for m in base_model.modules():
            if isinstance(m, torch.nn.Conv3d):
                m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
    ema_model = copy.deepcopy(base_model).eval()
    n_params = sum(p.numel() for p in base_model.parameters()) / 1e6
    print(
        f"[model] PromptedMeshCoarse3Head params={n_params:.2f}M (iters={args.num_iters}, "
        f"compile={args.compile}, cl3d={args.channels_last_3d}, grad_ckpt={args.grad_ckpt})",
        flush=True,
    )

    opt = torch.optim.AdamW(
        base_model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=(device.type == "cuda"),
    )

    start_step = 0
    best_err = 1e9
    local_sched_start = 0
    if args.resume is not None and args.resume.is_file():
        ck = load_torch_checkpoint(args.resume, map_location="cpu")
        miss_m, unexp_m = base_model.load_state_dict(ck["model"], strict=False)
        miss_e, unexp_e = ema_model.load_state_dict(ck["ema_model"], strict=False)
        assert not unexp_m and not unexp_e, f"Unexpected keys on resume: {unexp_m}, {unexp_e}"
        bad_miss = [k for k in (miss_m + miss_e) if "sheet_bias_" not in k]
        assert not bad_miss, f"Missing non-sheet_bias keys on resume: {bad_miss}"
        start_step = int(ck["step"])
        best_err = float(ck.get("best_err", 1e9))
        if miss_m or args.reset_opt_lr:
            local_sched_start = start_step
            if not (args.out / "best.pt").is_file():
                best_err = 1e9
            print(
                f"[resume] Warm-extended from {args.resume} at step {start_step} (best_err={best_err:.3f}vx) "
                f"| fresh new params={len(miss_m)} | fresh opt+local cosine {start_step}->{args.steps} (lr={args.lr:.1e})",
                flush=True,
            )
        else:
            opt.load_state_dict(ck["opt"])
            print(f"[resume] Resumed from {args.resume} at step {start_step} (best_err={best_err:.3f}vx)", flush=True)

    run_model = torch.compile(base_model) if args.compile else base_model

    # Pick 1 deterministic anchor val sheet (high coverage, labeled +-1 wraps) + 3 random val sheets per val step
    fixed_viz_idx = 0
    fixed_viz_sample: dict | None = None
    scan_idx = np.linspace(0, len(val_ds) - 1, min(60, len(val_ds)), dtype=int).tolist()
    for pass_need_adj in (True, False):
        for idx in scan_idx:
            s = val_ds[int(idx)]
            cov = int(s["gt_valid"][1].sum().item())
            has_adj = bool(s["gt_has_sheet"][0].item() or s["gt_has_sheet"][2].item())
            if cov >= 650 and (has_adj or not pass_need_adj):
                fixed_viz_idx = int(idx)
                fixed_viz_sample = s
                break
        if fixed_viz_sample is not None:
            break
    if fixed_viz_sample is None:
        fixed_viz_sample = val_ds[0]

    def _pick_val_viz_batch(step_num: int) -> tuple[list[dict], list[str]]:
        rng_v = np.random.default_rng(args.seed + step_num * 997 + 17)
        pool = [i for i in range(len(val_ds)) if i != fixed_viz_idx]
        rng_v.shuffle(pool)
        chosen_s = [fixed_viz_sample]
        chosen_t = ["FIXED"]
        seen_scr = {str(fixed_viz_sample.get("meta", {}).get("scroll", "?"))}
        fallback: list[dict] = []
        for idx in pool[:64]:
            if len(chosen_s) >= 4:
                break
            s = val_ds[int(idx)]
            cov = int(s["gt_valid"][1].sum().item())
            if cov < 300:
                continue
            scr = str(s.get("meta", {}).get("scroll", "?"))
            if scr not in seen_scr:
                chosen_s.append(s)
                chosen_t.append("RAND")
                seen_scr.add(scr)
            elif len(fallback) < 4:
                fallback.append(s)
        for s in fallback:
            if len(chosen_s) >= 4:
                break
            chosen_s.append(s)
            chosen_t.append("RAND")
        return chosen_s, chosen_t

    train_log = args.out / "train.jsonl"
    val_log = args.out / "val.jsonl"

    it = iter(train_loader)
    t_win = time.monotonic()
    cubes_win = 0
    data_wait_win = 0.0
    log_acc: dict[str, list[float]] = {}

    base_model.train()
    for step in range(start_step + 1, args.steps + 1):
        if local_sched_start > 0:
            cur_lr = args.lr * _lr_scale(step - local_sched_start, args.steps - local_sched_start, args.warmup)
        else:
            cur_lr = args.lr * _lr_scale(step, args.steps, args.warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_m: dict[str, list[float]] = {}
        for _ in range(args.accum):
            t_d0 = time.monotonic()
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)
            data_wait_win += time.monotonic() - t_d0

            ct_192 = batch["ct_192"].to(device, dtype=torch.bfloat16, non_blocking=True)
            fg_48 = batch["fg_48"].to(device, non_blocking=True)
            phi_24 = batch["phi_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
            grad_24 = batch["grad_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
            cfeat_24 = batch["cfeat_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
            q_48 = batch["q_48"].to(device, dtype=torch.bfloat16, non_blocking=True) if "q_48" in batch else None
            if "aug_flip_axes" in batch:
                ct_192, fg_48, cfeat_24, q_48 = gpu_aug(
                    ct_192, fg_48, cfeat_24, q_48, batch["aug_flip_axes"], batch["aug_seed"]
                )
            seed = batch["seed_zyx"].to(device, non_blocking=True)
            frame = batch["frame_uvn"].to(device, non_blocking=True)
            gt_pts = batch["gt_pts"].to(device, non_blocking=True)
            gt_nrm = batch["gt_nrm"].to(device, non_blocking=True)
            gt_val = batch["gt_valid"].to(device, non_blocking=True)
            gt_has = batch["gt_has_sheet"].to(device, non_blocking=True)
            prev_pts = batch["prev_pts"].to(device, non_blocking=True)
            prev_mask = batch["prev_mask"].to(device, non_blocking=True)
            fiber_pts = batch["fiber_pts"].to(device, non_blocking=True)
            fiber_valid = batch["fiber_valid"].to(device, non_blocking=True)

            # Scheduled sampling: feed model's OWN 3-sheet EMA predictions back in as prev_pts!
            # (Skip samples prompted purely by a real H-fiber so we preserve real fiber prompts.)
            if step >= args.self_pred_start and rng_ss.random() < args.self_pred_prob:
                cont_b = (prev_mask[:, 1].sum(dim=(1, 2)) > 24.5) & (~fiber_valid.any(dim=1))
                if cont_b.any():
                    q_sub = q_48[cont_b] if q_48 is not None else None
                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        out_self = ema_model(
                            ct_192[cont_b], phi_24[cont_b], grad_24[cont_b], cfeat_24[cont_b], seed[cont_b], frame[cont_b], q_48=q_sub
                        )
                    self_pts = out_self["pts_list"][-1].float()  # [B_sub, 3, 41, 41, 3]
                    b_idxs = torch.nonzero(cont_b, as_tuple=False).view(-1)
                    prev_pts = prev_pts.clone()
                    for k_i, bi in enumerate(b_idxs.tolist()):
                        pm_c = prev_mask[bi, 1] & gt_val[bi, 1]
                        if pm_c.any():
                            nd = ((self_pts[k_i, 1] - gt_pts[bi, 1]) * gt_nrm[bi, 1]).sum(dim=-1).abs()[pm_c]
                            if float(torch.median(nd).item()) < 3.0:
                                prev_pts[bi] = self_pts[k_i]

            band_96 = F.interpolate(fg_48[:, None].float(), size=(96, 96, 96), mode="nearest")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = run_model(
                    ct_192, phi_24, grad_24, cfeat_24, seed, frame,
                    prev_pts=prev_pts, prev_mask=prev_mask, fiber_pts=fiber_pts, fiber_valid=fiber_valid, q_48=q_48,
                )
            loss, metrics = compute_coarse3_mesh_loss(out, phi_24, band_96, gt_pts, gt_nrm, gt_val, gt_has)
            (loss / float(args.accum)).backward()
            cubes_win += ct_192.shape[0]
            for k, v in metrics.items():
                step_m.setdefault(k, []).append(v)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip).item())
        opt.step()
        _update_ema(ema_model, base_model, args.ema, step)

        for k, vals in step_m.items():
            log_acc.setdefault(k, []).append(float(np.mean(vals)))

        if step % args.log_every == 0 or step == start_step + 1:
            dt = max(1e-3, time.monotonic() - t_win)
            cps = cubes_win / dt
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            row = {k: round(float(np.mean(v)), 4) for k, v in log_acc.items()}
            row.update({
                "step": step, "lr": cur_lr, "grad_norm": round(grad_norm, 3),
                "cubes_per_s": round(cps, 2), "vram_gb": round(vram_gb, 2),
                "data_pct": round(100.0 * data_wait_win / dt, 1),
            })
            with train_log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            adj_e = row.get("adj_norm_err_vx", 0.0)
            ov_p = row.get("order_viol", 0.0) * 100.0
            print(
                f"[IT {step:05d}/{args.steps}] loss={row['loss_total']:.3f} "
                f"n_err={row['norm_err_vx']:.2f}vx (p50={row['norm_p50_vx']:.2f} <=1vx={row['norm_within_1vx']*100:.1f}% nskip>6={row['norm_skip_gt6vx']*100:.1f}%) "
                f"adj={adj_e:.2f}vx ord_v={ov_p:.2f}% v2v={row['mean_err_vx']:.2f}vx | gn={grad_norm:.2f} lr={cur_lr:.2e} "
                f"| {cps:.2f} meshes/s data={row['data_pct']:.0f}% vram={vram_gb:.1f}G",
                flush=True,
            )
            log_acc.clear()
            t_win = time.monotonic()
            cubes_win = 0
            data_wait_win = 0.0

        if step % args.val_every == 0 or step == args.steps:
            t_v0 = time.monotonic()
            val_m = run_validation(ema_model, val_loader, device)
            dt_v = time.monotonic() - t_v0
            val_m["step"] = step
            with val_log.open("a") as f:
                f.write(json.dumps(val_m) + "\n")
            print(
                f"[VAL {step:05d}] loss={val_m['loss_total']:.3f} "
                f"n_err={val_m['norm_err_vx']:.2f}vx (p50={val_m['norm_p50_vx']:.2f} p90={val_m['norm_p90_vx']:.2f} <=1vx={val_m['norm_within_1vx']*100:.1f}% nskip>6={val_m['norm_skip_gt6vx']*100:.1f}%) "
                f"adj={val_m.get('adj_norm_err_vx', 0):.2f}vx ord_v={val_m.get('order_viol', 0)*100:.2f}% "
                f"| cont={val_m.get('cont_norm_err_vx', 0):.2f}vx (p50={val_m.get('cont_norm_p50_vx', 0):.2f}) "
                f"| hfib={val_m.get('hfiber_norm_err_vx', 0):.2f}vx (p50={val_m.get('hfiber_norm_p50_vx', 0):.2f}) "
                f"| seam={val_m.get('seam_norm_err_vx', 0):.2f}vx (p50={val_m.get('seam_norm_p50_vx', 0):.2f}) ({dt_v:.1f}s)",
                flush=True,
            )
            try:
                v_samples, v_tags = _pick_val_viz_batch(step)
                save_val_coarse3_figure(
                    ema_model, v_samples, args.out / f"val_viz_{step:06d}.png", device, row_tags=v_tags
                )
            except Exception as e:
                print(f"  [warn] val viz failed: {e}", flush=True)

            sel_metric = 0.5 * float(val_m["norm_err_vx"]) + 0.5 * float(val_m.get("cont_norm_err_vx", val_m["norm_err_vx"]))
            payload = {
                "step": step,
                "cfg": model_cfg,
                "model": base_model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "opt": opt.state_dict(),
                "val_metrics": val_m,
                "best_err": min(best_err, sel_metric),
            }
            tmp_last = args.out / "last.tmp.pt"
            torch.save(payload, tmp_last)
            tmp_last.replace(args.out / "last.pt")

            if sel_metric < best_err:
                best_err = sel_metric
                tmp_best = args.out / "best.tmp.pt"
                torch.save(payload, tmp_best)
                tmp_best.replace(args.out / "best.pt")
                print(f"  [BEST] New best val combined norm_err = {best_err:.3f} vx -> best.pt", flush=True)

            if step % args.ckpt_every == 0:
                torch.save(payload, args.out / f"ckpt_{step:06d}.pt")
            base_model.train()


if __name__ == "__main__":
    main()
