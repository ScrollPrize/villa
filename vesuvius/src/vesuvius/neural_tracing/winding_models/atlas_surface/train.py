"""Train AtlasSurfaceModel (winding-conditioned direct full-surface decoder on AtlasWindingModel)."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from vc_reader import tifxyz
from vesuvius.neural_tracing.winding_models.atlas_winding.dataset import (
    build_or_load_window_index,
    load_scroll_sources,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
    AtlasSurfaceDataset,
    collate_surface_batch,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
    compute_surface_valid_mask,
    surface_decoder_loss,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasSurfaceModel


def _render_flat_grid_from_cube(ct_np: np.ndarray, pts_33: np.ndarray, valid_33: np.ndarray, sub: int = 4) -> np.ndarray:
    """Bilinearly upsample (33, 33, 3) ZYX grid by `sub` and trilinearly sample CT -> flat 2D surface image."""
    pts_t = torch.from_numpy(pts_33.astype(np.float32)).permute(2, 0, 1)[None]  # (1, 3, 33, 33)
    val_t = torch.from_numpy(valid_33.astype(np.float32))[None, None]
    out_g = (pts_33.shape[0] - 1) * sub + 1
    pts_hi = F.interpolate(pts_t, size=(out_g, out_g), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    val_hi = F.interpolate(val_t, size=(out_g, out_g), mode="bilinear", align_corners=True)[0, 0] > 0.5

    d, h, w = ct_np.shape
    ct_t = torch.from_numpy(ct_np.astype(np.float32))[None, None]
    z = pts_hi[..., 0] / max(d - 1, 1) * 2.0 - 1.0
    y = pts_hi[..., 1] / max(h - 1, 1) * 2.0 - 1.0
    x = pts_hi[..., 2] / max(w - 1, 1) * 2.0 - 1.0
    grid = torch.stack((x, y, z), dim=-1)[None, :, :, None, :]  # (1, G, G, 1, 3)
    samp = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, :, :, 0]
    img = samp.numpy()
    img[~val_hi.numpy()] = 0.0
    return img


def _save_all_windings_figure(
    out_path: Path,
    ct_np: np.ndarray,
    infer_res: dict,
    gt_pts_list: list[np.ndarray],
    gt_val_list: list[np.ndarray],
    title: str,
) -> None:
    """Save 2x4 figure: 3 orthogonal CT slices with ALL discovered surfaces + phase slice + 4 flat surface renders."""
    enc = infer_res["enc"]
    windings = infer_res["windings"]
    pred = infer_res["pred"]

    fig, axes = plt.subplots(3, 4, figsize=(20.0, 14.2))
    mid = ct_np.shape[0] // 2
    vmin, vmax = float(np.percentile(ct_np, 1)), float(np.percentile(ct_np, 99.5))
    cmap = plt.get_cmap("tab20")

    # Gather upsampled surface points for crisp slice intersections
    surf_pts_all = []
    if pred is not None:
        p33 = pred["pts_33"].detach().float().cpu().numpy()
        if "valid_mask" in pred:
            v33 = pred["valid_mask"].detach().bool().cpu().numpy()
        elif "valid_33" in pred:
            v33 = (pred["valid_33"].detach().float().cpu().sigmoid().numpy() > 0.5)
        else:
            v33 = compute_surface_valid_mask(pred["pts_33"], enc).cpu().numpy()
        hi_sz = max(129, (p33.shape[1] - 1) * 4 + 1)
        for wi in range(p33.shape[0]):
            pt_t = torch.from_numpy(p33[wi]).permute(2, 0, 1)[None]
            vl_t = torch.from_numpy(v33[wi].astype(np.float32))[None, None]
            pt_hi = F.interpolate(pt_t, size=(hi_sz, hi_sz), mode="bilinear", align_corners=True)[0].permute(1, 2, 0).numpy()
            vl_hi = F.interpolate(vl_t, size=(hi_sz, hi_sz), mode="bilinear", align_corners=True)[0, 0].numpy() > 0.5
            surf_pts_all.append((pt_hi[vl_hi], p33[wi], v33[wi]))

    # Row 0: XY (Z=mid), XZ (Y=mid), YZ (X=mid) + Band coverage overlay (Z=mid)
    slice_specs = [
        (0, ct_np[mid], 2, 1, f"XY slice (Z={mid}) — {len(windings)} windings"),
        (1, ct_np[:, mid, :], 2, 0, f"XZ slice (Y={mid}) — all surfaces"),
        (2, ct_np[:, :, mid], 1, 0, f"YZ slice (X={mid}) — all surfaces"),
    ]
    for col_i, (sax, img, h_ax, v_ax, stitle) in enumerate(slice_specs):
        ax = axes[0, col_i]
        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        for wi, (pts_flat, _, _) in enumerate(surf_pts_all):
            if len(pts_flat) == 0:
                continue
            m = np.abs(pts_flat[:, sax] - mid) <= 1.25
            if m.any():
                ax.scatter(pts_flat[m, h_ax], pts_flat[m, v_ax], s=2.2, color=cmap(wi % 20), alpha=0.85, linewidths=0)
        # Overlay GT sheet slices as thin white circles for reference
        for g_pts, g_val in zip(gt_pts_list, gt_val_list):
            gv = g_pts[g_val]
            mg = np.abs(gv[:, sax] - mid) <= 1.5
            if mg.any():
                ax.scatter(gv[mg, h_ax], gv[mg, v_ax], s=6.0, facecolors="none", edgecolors="white", linewidths=0.6, alpha=0.8)
        ax.set_title(stitle, fontsize=9)
        ax.axis("off")

    band_sl = enc["band_p"][0, 0, mid].detach().float().cpu().numpy()
    axes[0, 3].imshow(band_sl, cmap="inferno", vmin=0.0, vmax=1.0)
    for wi, (pts_flat, _, _) in enumerate(surf_pts_all):
        if len(pts_flat) == 0:
            continue
        m = np.abs(pts_flat[:, 0] - mid) <= 1.25
        if m.any():
            axes[0, 3].scatter(pts_flat[m, 2], pts_flat[m, 1], s=1.8, color="cyan", alpha=0.65, linewidths=0)
    axes[0, 3].set_title(f"Recto band + decoded meshes (Z={mid})", fontsize=9)
    axes[0, 3].axis("off")

    # Row 1: Winding encoder diagnostics @ Z=mid (sin(2pi*phi), normals+quiver, phase, embedding PCA)
    phase_sl = enc["phase"][0, 0, mid].detach().float().cpu().numpy()
    axes[1, 0].imshow(np.sin(2.0 * np.pi * phase_sl), cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1, 0].set_title(f"Encoder sin(2 pi phi) @ Z={mid}", fontsize=9)
    axes[1, 0].axis("off")

    nrm_key = "normal" if "normal" in enc else "normal_zyx"
    norm_sl = enc[nrm_key][0, :, mid].detach().float().cpu().numpy()
    if nrm_key == "normal_zyx":
        norm_sl = norm_sl[::-1]  # convert (nz, ny, nx) -> (nx, ny, nz)
    norm_sl = norm_sl / np.maximum(np.linalg.norm(norm_sl, axis=0, keepdims=True), 1e-6)
    norm_rgb = np.clip(0.5 * (np.transpose(norm_sl, (1, 2, 0)) + 1.0), 0.0, 1.0)
    axes[1, 1].imshow(norm_rgb)
    h_sl, w_sl = band_sl.shape
    qs = max(6, min(h_sl, w_sl) // 20)
    ys, xs = np.mgrid[qs // 2 : h_sl : qs, qs // 2 : w_sl : qs]
    qm = band_sl[ys, xs] > 0.45
    if qm.any():
        axes[1, 1].quiver(
            xs[qm], ys[qm], norm_sl[0, ys[qm], xs[qm]], norm_sl[1, ys[qm], xs[qm]],
            angles="xy", scale_units="xy", scale=1.0 / (qs * 0.75),
            color="black", width=0.004, headwidth=3.5, headlength=4.0, alpha=0.85,
        )
    axes[1, 1].set_title(f"Pred normal RGB (XYZ) + quiver @ Z={mid}", fontsize=9)
    axes[1, 1].axis("off")

    im_ph = axes[1, 2].imshow(phase_sl, cmap="turbo")
    fig.colorbar(im_ph, ax=axes[1, 2], fraction=0.046)
    axes[1, 2].set_title(f"Encoder winding phase phi @ Z={mid}", fontsize=9)
    axes[1, 2].axis("off")

    emb_vol = enc["embedding"][0].detach().float()
    ed, eh, ew = emb_vol.shape[1:]
    mid_e = min(int(round(mid * ed / max(ct_np.shape[0], 1))), ed - 1)
    emb_sl = emb_vol[:, mid_e].cpu().numpy()
    flat_e = emb_sl.reshape(emb_sl.shape[0], -1).T
    flat_c = flat_e - flat_e.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(flat_c[:: max(1, flat_c.shape[0] // 2048)], full_matrices=False)
    pca_rgb = (flat_c @ vt[:3].T).reshape(eh, ew, 3)
    p_lo, p_hi = np.percentile(pca_rgb, 2), np.percentile(pca_rgb, 98)
    pca_rgb = np.clip((pca_rgb - p_lo) / max(p_hi - p_lo, 1e-5), 0.0, 1.0)
    axes[1, 3].imshow(pca_rgb)
    axes[1, 3].set_title(f"Encoder embedding PCA @ Z={mid}", fontsize=9)
    axes[1, 3].axis("off")

    # Row 2: 4 flattened 2D surface renders of the largest predicted windings
    order = sorted(range(len(surf_pts_all)), key=lambda i: int(surf_pts_all[i][2].sum()), reverse=True)
    for k in range(4):
        ax = axes[2, k]
        if k < len(order):
            wi = order[k]
            _, p_wi, v_wi = surf_pts_all[wi]
            flat_img = _render_flat_grid_from_cube(ct_np, p_wi, v_wi, sub=4)
            ax.imshow(flat_img, cmap="gray", vmin=vmin, vmax=vmax)
            phi_v = float(windings[wi]["phi_m"].item())
            ax.set_title(f"Flat render w#{wi} (phi={phi_v:.2f}, {int(v_wi.sum())}/{v_wi.size} valid)", fontsize=9)
        else:
            ax.set_visible(False)
        ax.axis("off")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=125)
    plt.close(fig)


def _save_implicit_cube_figure(
    out_path: Path,
    ct_np: np.ndarray,
    enc: dict[str, torch.Tensor],
    imp_out: dict[str, torch.Tensor],
    gt_pts_list: list[np.ndarray],
    gt_valid_list: list[np.ndarray],
    title: str,
    batch_idx: int = 0,
) -> None:
    """Visualize unclipped integer level sets φ_fine = k across 3 orthogonal slices (zero band_p clipping)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mid = ct_np.shape[0] // 2
    vmin, vmax = np.percentile(ct_np, [2, 98])
    phi_fine = imp_out["phase_fine"][batch_idx, 0].detach().float().cpu().numpy()
    phi_aligned = imp_out["phase_aligned"][batch_idx, 0].detach().float().cpu().numpy()
    delta_phi = imp_out["delta_phase"][batch_idx, 0].detach().float().cpu().numpy()
    band_vol = enc["band_p"][batch_idx, 0].detach().float().cpu().numpy()

    valid_fg = ct_np > 0
    if valid_fg.any():
        k_lo = int(math.ceil(float(np.percentile(phi_fine[valid_fg], 0.2))))
        k_hi = int(math.floor(float(np.percentile(phi_fine[valid_fg], 99.8))))
    else:
        k_lo, k_hi = 0, -1
    levels = list(range(k_lo, k_hi + 1)) if k_hi >= k_lo else []
    cmap_tab = plt.get_cmap("tab20")
    level_colors = [cmap_tab(i % 20) for i in range(len(levels))]

    fig, axes = plt.subplots(3, 4, figsize=(20, 14))

    slice_specs = [
        (0, ct_np[mid, :, :], phi_fine[mid, :, :], 0, 2, 1, f"XY slice (Z={mid}) — phi_fine=k (unclipped)"),
        (1, ct_np[:, mid, :], phi_fine[:, mid, :], 1, 2, 0, f"XZ slice (Y={mid}) — phi_fine=k (unclipped)"),
        (2, ct_np[:, :, mid], phi_fine[:, :, mid], 2, 1, 0, f"YZ slice (X={mid}) — phi_fine=k (unclipped)"),
    ]
    for col, ct_sl, phi_sl, ax_slice, ax_h, ax_v, stitle in slice_specs:
        ax = axes[0, col]
        ax.imshow(ct_sl, cmap="gray", vmin=vmin, vmax=vmax)
        phi_masked = np.ma.masked_where(ct_sl == 0, phi_sl)
        if levels:
            try:
                ax.contour(phi_masked, levels=levels, colors=level_colors, linewidths=1.35, alpha=0.92)
            except ValueError:
                pass
        for g_p, g_v in zip(gt_pts_list, gt_valid_list):
            g_flat = g_p[g_v]
            if g_flat.shape[0] == 0:
                continue
            m = np.abs(g_flat[:, ax_slice] - mid) <= 1.25
            if m.any():
                ax.scatter(
                    g_flat[m, ax_h], g_flat[m, ax_v], s=14,
                    facecolors="none", edgecolors="white", linewidths=0.9, zorder=5,
                )
        ax.set_title(stitle, fontsize=9)
        ax.axis("off")

    # [0, 3]: Recto band_p vs unclipped phi_fine = k contours
    band_sl = band_vol[mid]
    axes[0, 3].imshow(band_sl, cmap="magma", vmin=0.0, vmax=1.0)
    phi_xy_m = np.ma.masked_where(ct_np[mid] == 0, phi_fine[mid])
    if levels:
        try:
            axes[0, 3].contour(phi_xy_m, levels=levels, colors="cyan", linewidths=1.15, alpha=0.85)
        except ValueError:
            pass
    axes[0, 3].set_title(f"Recto band + unclipped phi_fine=k (Z={mid})", fontsize=9)
    axes[0, 3].axis("off")

    # Row 1: Implicit phase + encoder diagnostics @ Z=mid
    axes[1, 0].imshow(np.sin(2.0 * np.pi * phi_fine[mid]), cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1, 0].set_title(f"sin(2 pi phi_fine) @ Z={mid}", fontsize=9)
    axes[1, 0].axis("off")

    nrm_key = "normal" if "normal" in enc else "normal_zyx"
    norm_sl = enc[nrm_key][batch_idx, :, mid].detach().float().cpu().numpy()
    if nrm_key == "normal_zyx":
        norm_sl = norm_sl[::-1]
    norm_sl = norm_sl / np.maximum(np.linalg.norm(norm_sl, axis=0, keepdims=True), 1e-6)
    norm_rgb = np.clip(0.5 * (np.transpose(norm_sl, (1, 2, 0)) + 1.0), 0.0, 1.0)
    axes[1, 1].imshow(norm_rgb)
    h_sl, w_sl = band_sl.shape
    qs = max(6, min(h_sl, w_sl) // 20)
    ys, xs = np.mgrid[qs // 2 : h_sl : qs, qs // 2 : w_sl : qs]
    qm = band_sl[ys, xs] > 0.45
    if qm.any():
        axes[1, 1].quiver(
            xs[qm], ys[qm], norm_sl[0, ys[qm], xs[qm]], norm_sl[1, ys[qm], xs[qm]],
            angles="xy", scale_units="xy", scale=1.0 / (qs * 0.75),
            color="black", width=0.004, headwidth=3.5, headlength=4.0, alpha=0.85,
        )
    axes[1, 1].set_title(f"Pred normal RGB (XYZ) + quiver @ Z={mid}", fontsize=9)
    axes[1, 1].axis("off")

    im_ph = axes[1, 2].imshow(phi_fine[mid], cmap="turbo")
    fig.colorbar(im_ph, ax=axes[1, 2], fraction=0.046)
    axes[1, 2].set_title(f"Aligned+refined phi_fine @ Z={mid}", fontsize=9)
    axes[1, 2].axis("off")

    im_dp = axes[1, 3].imshow(delta_phi[mid], cmap="RdBu_r", vmin=-0.45, vmax=0.45)
    fig.colorbar(im_dp, ax=axes[1, 3], fraction=0.046)
    axes[1, 3].set_title(f"Sub-voxel residual delta_phi @ Z={mid}", fontsize=9)
    axes[1, 3].axis("off")

    # Row 2: XZ curvature view + delta_phi XZ + embedding PCA + monotonicity ratio
    axes[2, 0].imshow(np.sin(2.0 * np.pi * phi_fine[:, mid, :]), cmap="RdBu_r", vmin=-1, vmax=1)
    axes[2, 0].set_title(f"sin(2 pi phi_fine) @ Y={mid} (XZ)", fontsize=9)
    axes[2, 0].axis("off")

    im_dpxz = axes[2, 1].imshow(delta_phi[:, mid, :], cmap="RdBu_r", vmin=-0.45, vmax=0.45)
    fig.colorbar(im_dpxz, ax=axes[2, 1], fraction=0.046)
    axes[2, 1].set_title(f"delta_phi @ Y={mid} (XZ)", fontsize=9)
    axes[2, 1].axis("off")

    emb_vol = enc["embedding"][batch_idx].detach().float()
    ed, eh, ew = emb_vol.shape[1:]
    mid_e = min(int(round(mid * ed / max(ct_np.shape[0], 1))), ed - 1)
    emb_sl = emb_vol[:, mid_e].cpu().numpy()
    flat_e = emb_sl.reshape(emb_sl.shape[0], -1).T
    flat_c = flat_e - flat_e.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(flat_c[:: max(1, flat_c.shape[0] // 2048)], full_matrices=False)
    pca_rgb = (flat_c @ vt[:3].T).reshape(eh, ew, 3)
    p_lo, p_hi = np.percentile(pca_rgb, 2), np.percentile(pca_rgb, 98)
    pca_rgb = np.clip((pca_rgb - p_lo) / max(p_hi - p_lo, 1e-5), 0.0, 1.0)
    axes[2, 2].imshow(pca_rgb)
    axes[2, 2].set_title(f"Encoder embedding PCA @ Z={mid}", fontsize=9)
    axes[2, 2].axis("off")

    # Monotonicity ratio: (grad phi_fine . grad phi_aligned) / |grad phi_aligned|^2 @ Z=mid
    ga_z, ga_y, ga_x = np.gradient(phi_aligned)
    gf_z, gf_y, gf_x = np.gradient(phi_fine)
    ga_n2 = ga_z[mid] ** 2 + ga_y[mid] ** 2 + ga_x[mid] ** 2
    dot_sl = ga_z[mid] * gf_z[mid] + ga_y[mid] * gf_y[mid] + ga_x[mid] * gf_x[mid]
    mono_ratio = np.where(ga_n2 > 1e-6, dot_sl / np.maximum(ga_n2, 1e-6), 1.0)
    im_mr = axes[2, 3].imshow(mono_ratio, cmap="RdYlGn", vmin=0.0, vmax=1.5)
    fig.colorbar(im_mr, ax=axes[2, 3], fraction=0.046)
    axes[2, 3].set_title(f"Monotonicity ratio @ Z={mid}", fontsize=9)
    axes[2, 3].axis("off")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=125)
    plt.close(fig)


@torch.no_grad()
def run_validation(
    model: AtlasSurfaceModel,
    val_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    step: int,
    max_batches: int = 8,
    n_vis_cubes: int = 4,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    vis_done = 0
    total_discovered = 0

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        ct = batch["ct"].to(device, non_blocking=True)
        cube_idx = batch["cube_idx"].to(device, non_blocking=True)
        anchor_zyx = batch["anchor_zyx"].to(device, non_blocking=True)
        frame_zyx = batch["frame_zyx"].to(device, non_blocking=True)
        gt_pts_33 = batch["gt_pts_33"].to(device, non_blocking=True)
        gt_valid_33 = batch["gt_valid_33"].to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc = model.encode_cube(ct)
            pred = model.decode_windings(enc, cube_idx, anchor_zyx, frame_zyx)
        loss, metrics = surface_decoder_loss(pred, enc, cube_idx, frame_zyx, gt_pts_33, gt_valid_33)
        metrics["loss"] = loss.detach()

        for k, v in metrics.items():
            val = float(v.item())
            if math.isfinite(val):
                sums[k] = sums.get(k, 0.0) + val
                counts[k] = counts.get(k, 0) + 1

        # Unprompted all-windings-in-a-cube inference & visualization on first n_vis_cubes cubes
        for ci in range(ct.shape[0]):
            if vis_done >= n_vis_cubes:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16):
                inf = model.infer_cube_all_windings(ct[ci])
            total_discovered += len(inf["windings"])
            sel = (batch["cube_idx"] == ci).numpy()
            gt_p = [batch["gt_pts_33"][k].numpy() for k in np.where(sel)[0]]
            gt_v = [batch["gt_valid_33"][k].numpy() for k in np.where(sel)[0]]
            scroll_name = batch["scroll"][ci]
            lx, ly, lz = batch["low_xyz"][ci].tolist()
            _save_all_windings_figure(
                out_dir / f"val_{step:06d}_cube{vis_done}.png",
                batch["ct"][ci].numpy(),
                inf,
                gt_p,
                gt_v,
                f"Step {step} | {scroll_name} ({lx},{ly},{lz}) | {len(inf['windings'])} windings decoded (unprompted)",
            )
            # Export tifxyz patches for cube 0 so they can be inspected in VC3D
            if vis_done == 0 and inf["pred"] is not None:
                tdir = out_dir / "val_tifxyz" / f"step_{step:06d}"
                tdir.mkdir(parents=True, exist_ok=True)
                p33 = inf["pred"]["pts_33"].detach().float().cpu().numpy()
                if "valid_mask" in inf["pred"]:
                    v33 = inf["pred"]["valid_mask"].detach().bool().cpu().numpy()
                elif "valid_33" in inf["pred"]:
                    v33 = inf["pred"]["valid_33"].detach().float().cpu().sigmoid().numpy() > 0.5
                else:
                    v33 = compute_surface_valid_mask(inf["pred"]["pts_33"], inf["enc"]).cpu().numpy()
                lo_xyz = np.array([lx, ly, lz], dtype=np.float32)
                for wi in range(p33.shape[0]):
                    if int(v33[wi].sum()) < 25:
                        continue
                    xyz_glob = p33[wi][..., ::-1] + lo_xyz[None, None, :]
                    xyz_glob[~v33[wi]] = -1.0
                    surf_obj = tifxyz.Surface(
                        xyz_glob.astype(np.float32),
                        uuid=f"step{step:06d}_w{wi:02d}",
                        scale=(0.25, 0.25),
                    )
                    tifxyz.write(tdir / f"w{wi:02d}", surf_obj, overwrite=True)
            vis_done += 1

    model.train()
    out = {k: sums[k] / max(counts[k], 1) for k in sums}
    out["avg_windings_cube"] = total_discovered / max(vis_done, 1)
    return out


class _EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999, num_updates: int = 0):
        self.decay = float(decay)
        self.num_updates = max(0, int(num_updates))
        self.shadow = {
            k: v.detach().clone().float()
            for k, v in model.named_parameters()
            if v.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        sh_fp32: list[torch.Tensor] = []
        pr_fp32: list[torch.Tensor] = []
        for k, v in model.named_parameters():
            sh = self.shadow.get(k)
            if sh is None:
                continue
            vd = v.detach()
            if vd.dtype == sh.dtype:
                sh_fp32.append(sh)
                pr_fp32.append(vd)
            else:
                sh.mul_(d).add_(vd.float(), alpha=1.0 - d)
        if sh_fp32:
            torch._foreach_lerp_(sh_fp32, pr_fp32, 1.0 - d)

    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {}
        for k, v in model.named_parameters():
            if k in self.shadow:
                backup[k] = v.detach().clone()
                v.data.copy_(self.shadow[k].to(v.dtype))
        return backup

    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        for k, v in model.named_parameters():
            if k in backup:
                v.data.copy_(backup[k])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--winding-ckpt", default="/scratch/sean/winding_atlas/runs/atlas_winding_v1/last.pt")
    ap.add_argument("--out", default="/scratch/sean/winding_atlas/runs/atlas_surface_v1")
    ap.add_argument("--sheets-config", default="/scratch/sean/sheets_output/atlas15k_l0_prior/config.json")
    ap.add_argument("--cache-dir", default="/scratch/sean/volume_cache")
    ap.add_argument("--index-path", default="/scratch/sean/winding_atlas/window_index.json")
    ap.add_argument("--resume", default="")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--val-workers", type=int, default=8)
    ap.add_argument("--val-batches", type=int, default=8)
    ap.add_argument("--max-sheets", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--val-on-start", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    sources = load_scroll_sources(args.sheets_config)
    index_data = build_or_load_window_index(sources, args.index_path)
    print(
        f"Index loaded: {len(index_data['scrolls'])} scrolls, "
        f"train={len(index_data['train_windows'])}, val={len(index_data['val_windows'])}",
        flush=True,
    )

    train_ds = AtlasSurfaceDataset(
        index_data, "train", cache_dir=args.cache_dir, max_sheets=args.max_sheets
    )
    val_ds = AtlasSurfaceDataset(
        index_data, "val", cache_dir=args.cache_dir, max_sheets=args.max_sheets, augment=False
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_surface_batch,
        persistent_workers=args.workers > 0,
        prefetch_factor=2 if args.workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.val_workers,
        pin_memory=True,
        collate_fn=collate_surface_batch,
        persistent_workers=args.val_workers > 0,
    )

    model = AtlasSurfaceModel(
        winding_ckpt=args.winding_ckpt,
        freeze_encoder=True,
        grad_checkpointing=False,
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"AtlasSurfaceModel ready: trainable={n_train/1e6:.2f}M / total={n_total/1e6:.2f}M "
        f"(frozen AtlasWindingModel from {args.winding_ckpt})",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    ema = _EMA(model, decay=args.ema)
    start_step = 0
    best_err_n = 999.0

    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        if "ema" in ckpt:
            ema.shadow = {k: v.to(device).float() for k, v in ckpt["ema"].items()}
        start_step = int(ckpt.get("step", 0))
        best_err_n = float(ckpt.get("best_err_n", 999.0))
        print(f"Resumed from {args.resume} at step {start_step} (best_err_n={best_err_n:.3f})", flush=True)

    def lr_for_step(st: int) -> float:
        if st < args.warmup:
            return args.lr * float(st + 1) / max(args.warmup, 1)
        prog = (st - args.warmup) / max(args.steps - args.warmup, 1)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    if args.val_on_start:
        backup = ema.apply_to(model)
        vm = run_validation(model, val_loader, device, out_dir, start_step, max_batches=args.val_batches)
        ema.restore(model, backup)
        print(
            f"[VAL {start_step:6d} start] loss={vm.get('loss',0):.3f} err_n={vm.get('err_n',0):.2f} "
            f"p50={vm.get('err_n_p50',0):.2f} err_3d={vm.get('err_3d',0):.2f} f1={vm.get('valid_f1',0):.3f} "
            f"band={vm.get('band_on_pred',0):.3f} cos={vm.get('cos_on_pred',0):.3f} "
            f"windings/cube={vm.get('avg_windings_cube',0):.1f}",
            flush=True,
        )

    model.train()
    it = iter(train_loader)
    t_log = time.time()
    data_t = 0.0
    acc_m: dict[str, float] = {}
    acc_loss = 0.0
    acc_sheets = 0
    acc_n = 0

    for step in range(start_step + 1, args.steps + 1):
        cur_lr = lr_for_step(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(args.accum):
            t0 = time.time()
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)
            data_t += time.time() - t0

            ct = batch["ct"].to(device, non_blocking=True)
            cube_idx = batch["cube_idx"].to(device, non_blocking=True)
            anchor_zyx = batch["anchor_zyx"].to(device, non_blocking=True)
            frame_zyx = batch["frame_zyx"].to(device, non_blocking=True)
            gt_pts_33 = batch["gt_pts_33"].to(device, non_blocking=True)
            gt_valid_33 = batch["gt_valid_33"].to(device, non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc = model.encode_cube(ct)
                pred = model.decode_windings(enc, cube_idx, anchor_zyx, frame_zyx)
            loss, m = surface_decoder_loss(pred, enc, cube_idx, frame_zyx, gt_pts_33, gt_valid_33)
            (loss / args.accum).backward()
            step_loss += float(loss.item()) / args.accum
            acc_sheets += int(cube_idx.shape[0])
            for k, v in m.items():
                acc_m[k] = acc_m.get(k, 0.0) + float(v.item()) / args.accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        ema.update(model)
        acc_loss += step_loss
        acc_n += 1

        if step % args.log_every == 0:
            dt = max(time.time() - t_log, 1e-3)
            cubes_s = (acc_n * args.batch * args.accum) / dt
            sheets_s = acc_sheets / dt
            vram_g = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            avg = {k: v / max(acc_n, 1) for k, v in acc_m.items()}
            print(
                f"[IT {step:6d}] loss={acc_loss/acc_n:.3f} err_n={avg.get('err_n',0):.2f} "
                f"p50={avg.get('err_n_p50',0):.2f} err_3d={avg.get('err_3d',0):.2f} "
                f"e17={avg.get('err_17',0):.2f} f1={avg.get('valid_f1',0):.3f} "
                f"band={avg.get('band_on_pred',0):.2f} cos={avg.get('cos_on_pred',0):.2f} "
                f"dphi={avg.get('dphi_on_pred',0):.2f} | {cubes_s:.1f} cubes/s ({sheets_s:.1f} surf/s) "
                f"data={data_t/dt:.2f} vram={vram_g:.1f}G",
                flush=True,
            )
            t_log = time.time()
            data_t = 0.0
            acc_m.clear()
            acc_loss = 0.0
            acc_sheets = 0
            acc_n = 0

        if step % args.val_every == 0:
            backup = ema.apply_to(model)
            vm = run_validation(model, val_loader, device, out_dir, step, max_batches=args.val_batches)
            ema.restore(model, backup)
            print(
                f"[VAL {step:6d}] loss={vm.get('loss',0):.3f} err_n={vm.get('err_n',0):.2f} "
                f"p50={vm.get('err_n_p50',0):.2f} err_3d={vm.get('err_3d',0):.2f} "
                f"f1={vm.get('valid_f1',0):.3f} band={vm.get('band_on_pred',0):.3f} "
                f"cos={vm.get('cos_on_pred',0):.3f} dphi={vm.get('dphi_on_pred',0):.3f} "
                f"windings/cube={vm.get('avg_windings_cube',0):.1f}",
                flush=True,
            )
            payload = {
                "step": step,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "ema": {k: v.cpu() for k, v in ema.shadow.items()},
                "best_err_n": min(best_err_n, vm.get("err_n", 999.0)),
                "val": vm,
                "args": vars(args),
            }
            tmp = out_dir / "last.tmp.pt"
            torch.save(payload, tmp)
            tmp.rename(out_dir / "last.pt")
            if vm.get("err_n", 999.0) < best_err_n:
                best_err_n = vm["err_n"]
                torch.save(payload, out_dir / "best.pt")
            if step % args.ckpt_every == 0:
                torch.save(payload, out_dir / f"ckpt_{step:06d}.pt")


if __name__ == "__main__":
    main()
