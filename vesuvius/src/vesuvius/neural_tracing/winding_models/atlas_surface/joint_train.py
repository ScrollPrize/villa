"""Joint 192^3 fine-tuning of AtlasWindingModel (4 dense heads) + AtlasSurfaceModel (49x49 surface head).

Supports:
  - JSON config (--config) with all hyperparameters and paths cleanly recorded.
  - Dual warm-start: winding_ckpt (e.g. atlas_winding_192/last.pt) + optional surface_head_ckpt
    (e.g. atlas_surface_v1/last.pt, auto-interpolating uv_query 17x17 -> 25x25).
  - Optional Stage-A frozen-encoder warmup (--freeze-encoder-steps) followed by Stage-B joint
    fine-tuning of all 5 heads + U-Net decoder + last 4 DINOvol ViT blocks with 20% unlabeled mixing.
  - Partial-GT validity masking (mask_partial_gt_valid=True) + coarse-to-fine multi-radius refiner.
"""
from __future__ import annotations

import argparse
import contextlib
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

from vc_reader import tifxyz
from vesuvius.neural_tracing.winding_models.atlas_winding.dataset import (
    build_or_load_window_index,
    load_scroll_sources,
)
from vesuvius.neural_tracing.winding_models.atlas_winding.losses import (
    band_normal_loss,
    contrastive_embedding_loss,
    isophase_and_stability_loss,
    phase_ramp_regularization_loss,
    shifted_crop_consistency_loss,
    unlabeled_self_supervision_loss,
    winding_count_and_teacher_loss,
)
from vesuvius.neural_tracing.winding_models.atlas_winding.train import save_val_figure as save_winding_val_figure
from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
    JointAtlasDataset,
    collate_joint_batch,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import canonical_frame_torch, discover_windings_in_cube
from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
    discovered_surface_consistency_loss,
    evaluate_cube_extraction,
    inter_sheet_repulsion_loss,
    surface_decoder_loss,
    winding_completeness_loss,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasSurfaceModel, _sample_grouped_3d
from vesuvius.neural_tracing.winding_models.atlas_surface.train import _EMA, _save_all_windings_figure


@torch.no_grad()
def _sample_discovered_windings(
    enc: dict[str, torch.Tensor],
    gt_cube_idx: torch.Tensor | None,
    gt_phi_m: torch.Tensor | None,
    gt_emb_m: torch.Tensor | None,
    *,
    max_per_cube: int = 3,
    band_thresh: float = 0.52,
    min_members: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fast GPU-only training-time sampler for up to `max_per_cube` non-GT wraps per cube.

    Operates on stride-2 half-res (48^3) maps (~72x fewer voxels than 192^3) with zero histogram
    loops, cutting training discovery overhead from ~145 ms to ~4 ms while sampling diverse wraps.
    """
    band_h = enc["band_64"]  # (B, 1, 96, 96, 96)
    norm_h = enc["normal_64"]  # (B, 3, 96, 96, 96)
    emb_h = enc["emb_64"]  # (B, D, 96, 96, 96)
    phase_h = enc["phase_64"]  # (B, 1, 96, 96, 96)
    b = band_h.shape[0]
    device = band_h.device
    c_list, a_list, f_list, p_list, e_list = [], [], [], [], []
    gt_emb_u = (
        torch.nn.functional.normalize(gt_emb_m.detach().float(), dim=-1, eps=1e-6)
        if (gt_emb_m is not None and gt_emb_m.numel() > 0)
        else None
    )

    for ci in range(b):
        # Stride-2 subgrid of 96^3 -> 44^3 interior (~85k voxels vs 7.07M!)
        sub_b = band_h[ci, 0, 4:-4:2, 4:-4:2, 4:-4:2]
        cand = torch.nonzero(sub_b > band_thresh, as_tuple=False)
        if cand.shape[0] < min_members:
            continue
        if cand.shape[0] > 4096:
            step = max(1, cand.shape[0] // 4096)
            cand = cand[::step]

        hz = cand[:, 0] * 2 + 4
        hy = cand[:, 1] * 2 + 4
        hx = cand[:, 2] * 2 + 4
        c_phi = phase_h[ci, 0, hz, hy, hx].float()
        c_emb = torch.nn.functional.normalize(emb_h[ci, :, hz, hy, hx].float().t(), dim=-1, eps=1e-6)
        c_norm = torch.nn.functional.normalize(norm_h[ci, :, hz, hy, hx].float().t(), dim=-1, eps=1e-6)
        c_pts = torch.stack((hz, hy, hx), dim=-1).float() * 2.0 + 0.5  # full-res 192^3 coords

        alive = torch.ones(c_pts.shape[0], dtype=torch.bool, device=device)
        if gt_cube_idx is not None and gt_phi_m is not None and gt_emb_u is not None and gt_cube_idx.numel() > 0:
            gt_sel = torch.nonzero(gt_cube_idx == ci, as_tuple=False)[:, 0]
            if gt_sel.numel() > 0:
                sim_mat = c_emb @ gt_emb_u[gt_sel].t()
                dp_mat = (c_phi[:, None] - gt_phi_m[gt_sel].float()[None, :]).abs()
                matched_gt = (((sim_mat > 0.55) & (dp_mat < 0.72)) | ((dp_mat < 0.58) & (sim_mat > 0.30))).any(dim=1)
                alive = ~matched_gt

        found = 0
        for _ in range(max_per_cube * 2):
            if found >= max_per_cube:
                break
            rem = torch.nonzero(alive, as_tuple=False)[:, 0]
            if rem.numel() < min_members:
                break
            seed = rem[int(torch.randint(0, rem.numel(), (1,), device=device).item())]
            e0 = c_emb[seed]
            p0 = c_phi[seed]
            sim = c_emb[rem] @ e0
            dphi = (c_phi[rem] - p0).abs()
            mem = rem[(sim > 0.52) & (dphi < 0.42)]
            absorb = rem[((sim > 0.55) & (dphi < 0.72)) | ((sim > 0.30) & (dphi < 0.58))]
            alive[absorb] = False
            alive[mem] = False
            alive[seed] = False
            if mem.numel() < min_members:
                continue

            pts_m = c_pts[mem]
            dist_c = (pts_m - pts_m.mean(dim=0, keepdim=True)).norm(dim=-1)
            a_local = int(dist_c.argmin().item())
            a_idx = mem[a_local]
            anchor_zyx = c_pts[a_idx]
            near = dist_c <= 20.0
            n_near = c_norm[mem[near]] if near.any() else c_norm[a_idx : a_idx + 1]
            n0 = c_norm[a_idx]
            n_signs = torch.where((n_near @ n0) >= 0.0, 1.0, -1.0)[:, None]
            n_avg = torch.nn.functional.normalize((n_near * n_signs).mean(dim=0), dim=0, eps=1e-6)

            c_list.append(ci)
            a_list.append(anchor_zyx)
            f_list.append(canonical_frame_torch(n_avg))
            p_list.append(c_phi[mem].median())
            e_list.append(torch.nn.functional.normalize(c_emb[mem].mean(dim=0), dim=0, eps=1e-6))
            found += 1

    if not c_list:
        return None
    return (
        torch.tensor(c_list, dtype=torch.long, device=device),
        torch.stack(a_list, dim=0).to(device),
        torch.stack(f_list, dim=0).to(device),
        torch.stack(p_list, dim=0).to(device),
        torch.stack(e_list, dim=0).to(device),
    )


@torch.no_grad()
def _sample_sheet_winding_identity(
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor,
    gt_pts: torch.Tensor,
    gt_valid: torch.Tensor,
    anchor_zyx: torch.Tensor,
    *,
    stride: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sheet-wide median phase + normalized mean embedding over valid GT vertices (matching inference)."""
    m = cube_idx.shape[0]
    c_shape = tuple(int(v) for v in enc["phase"].shape[2:])
    p_sub = gt_pts[:, ::stride, ::stride].reshape(m, -1, 3)
    v_sub = gt_valid[:, ::stride, ::stride].reshape(m, -1).bool()
    ph_all = _sample_grouped_3d(enc["phase"].detach(), cube_idx, p_sub)[..., 0]
    em_all = torch.nn.functional.normalize(
        _sample_grouped_3d(enc["embedding"].detach(), cube_idx, p_sub, coord_shape=c_shape), dim=-1, eps=1e-6
    )

    fb_phi = _sample_grouped_3d(enc["phase"].detach(), cube_idx, anchor_zyx[:, None, :])[:, 0, 0]
    fb_emb = torch.nn.functional.normalize(
        _sample_grouped_3d(enc["embedding"].detach(), cube_idx, anchor_zyx[:, None, :], coord_shape=c_shape)[:, 0, :],
        dim=-1,
        eps=1e-6,
    )
    out_phi = fb_phi.clone()
    out_emb = fb_emb.clone()
    for mi in range(m):
        vm = v_sub[mi]
        if bool(vm.any()):
            out_phi[mi] = ph_all[mi, vm].median()
            out_emb[mi] = torch.nn.functional.normalize(em_all[mi, vm].mean(dim=0), dim=0, eps=1e-6)
    return out_phi, out_emb


def _slice_pred(pred: dict[str, object], sl: slice) -> dict[str, object]:
    return {
        k: ([t[sl] for t in v] if isinstance(v, list) else v[sl])
        for k, v in pred.items()
    }


@torch.no_grad()
def run_joint_validation(
    model: AtlasSurfaceModel,
    val_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    step: int,
    *,
    max_batches: int = 16,
    n_vis_cubes: int = 4,
    spacing: float = 4.0,
    mask_partial_gt_valid: bool = True,
    residual_val_pass: bool = False,
    use_closest_point_fine: bool = False,
    tangent_weight: float = 0.5,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    dice_num, dice_den = 0.0, 0.0
    vis_done = 0
    total_discovered = 0

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        ct = batch["ct"].to(device, non_blocking=True)
        t_band = batch["target_band"].to(device, non_blocking=True)
        code = batch["code"].to(device, non_blocking=True)
        t_norm = batch["target_normal"].to(device, non_blocking=True)
        pts_zyx = batch["pts_zyx"].to(device, non_blocking=True)
        pts_sid = batch["pts_sid"].to(device, non_blocking=True)
        pts_valid = batch["pts_valid"].to(device, non_blocking=True)

        cube_idx = batch["cube_idx"].to(device, non_blocking=True)
        anchor_zyx = batch["anchor_zyx"].to(device, non_blocking=True)
        frame_zyx = batch["frame_zyx"].to(device, non_blocking=True)
        gt_pts = batch["gt_pts_33"].to(device, non_blocking=True)
        gt_valid = batch["gt_valid_33"].to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc = model.encode_cube(ct)

        sup = (code == 1) | (code == 2)
        pred_pos = (enc["band_p"][:, 0] > 0.5) & sup
        gt_pos = (t_band >= 128) & sup
        dice_num += float((2.0 * (pred_pos & gt_pos).sum()).item())
        dice_den += float((pred_pos.sum() + gt_pos.sum()).item())

        c_shape = tuple(int(v) for v in enc["band"].shape[2:])
        _, m_bn = band_normal_loss(enc["band"], enc["normal"], t_band, code, t_norm)
        _, m_emb = contrastive_embedding_loss(enc["embedding"], pts_zyx, pts_sid, pts_valid, coord_shape=c_shape)
        _, m_iso = isophase_and_stability_loss(enc["phase"], pts_zyx, pts_sid, pts_valid, t_norm)
        _, m_wc = winding_count_and_teacher_loss(
            enc["phase"], None, enc["band_p"][:, 0].detach(), ct, pts_zyx, pts_sid, pts_valid, dense_weight=0.0
        )

        metric_dicts = [m_bn, m_emb, m_iso, m_wc]
        if cube_idx.numel() > 0:
            val_phi_m, val_emb_m = _sample_sheet_winding_identity(enc, cube_idx, gt_pts, gt_valid, anchor_zyx)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model.decode_windings(enc, cube_idx, anchor_zyx, frame_zyx, val_phi_m, val_emb_m)
            l_s, m_s = surface_decoder_loss(
                pred, enc, cube_idx, frame_zyx, gt_pts, gt_valid,
                spacing=spacing, mask_partial_gt_valid=mask_partial_gt_valid,
                use_closest_point_fine=use_closest_point_fine,
                tangent_weight=tangent_weight,
            )
            m_s["surf_loss"] = l_s.detach()
            metric_dicts.append(m_s)

        for md in metric_dicts:
            for k, v in md.items():
                val = float(v.item())
                if math.isfinite(val):
                    sums[k] = sums.get(k, 0.0) + val
                    counts[k] = counts.get(k, 0) + 1

        for ci in range(ct.shape[0]):
            if vis_done >= n_vis_cubes:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16):
                inf = model.infer_cube_all_windings(ct[ci], residual_pass=residual_val_pass)
            total_discovered += len(inf["windings"])
            sel = (batch["cube_idx"] == ci).numpy()
            sel_idx = np.where(sel)[0]
            gt_p = [batch["gt_pts_33"][k].numpy() for k in sel_idx]
            gt_v = [batch["gt_valid_33"][k].numpy() for k in sel_idx]
            ext_m = evaluate_cube_extraction(
                inf,
                [batch["gt_pts_33"][k] for k in sel_idx],
                [batch["gt_valid_33"][k] for k in sel_idx],
            )
            for ek, ev in ext_m.items():
                if math.isfinite(ev):
                    sums[ek] = sums.get(ek, 0.0) + ev
                    counts[ek] = counts.get(ek, 0) + 1
            lx, ly, lz = batch["low_xyz"][ci].tolist()
            _save_all_windings_figure(
                out_dir / f"val_{step:06d}_cube{vis_done}.png",
                batch["ct"][ci].numpy(),
                inf,
                gt_p,
                gt_v,
                f"Joint 192^3 Step {step} | {batch['scroll'][ci]} ({lx},{ly},{lz}) | "
                f"{len(inf['windings'])}w cov={ext_m['band_coverage']:.2f} ov={ext_m['cube_overlap']:.3f}",
            )
            if vis_done == 0:
                if int(batch["pts_valid"][ci].sum().item()) >= 4:
                    emb_vis = enc["embedding"][ci : ci + 1].detach().float()
                    if emb_vis.shape[2:] != enc["band"].shape[2:]:
                        emb_vis = torch.nn.functional.normalize(
                            torch.nn.functional.interpolate(
                                emb_vis, size=enc["band"].shape[2:], mode="trilinear", align_corners=False
                            ),
                            dim=1,
                            eps=1e-6,
                        )
                    save_winding_val_figure(
                        out_dir / f"val_{step:06d}_winding.png",
                        batch["ct"][ci].numpy(),
                        {
                            "band": enc["band"][ci : ci + 1].detach().cpu(),
                            "normal": enc["normal"][ci : ci + 1].detach().cpu(),
                            "phase": enc["phase"][ci : ci + 1].detach().cpu(),
                            "embedding": emb_vis.cpu(),
                        },
                        batch["pts_zyx"][ci].numpy(),
                        batch["pts_sid"][ci].numpy(),
                        batch["pts_valid"][ci].numpy(),
                        step,
                        target_normal=batch["target_normal"][ci].numpy(),
                    )
                if inf["pred"] is not None:
                    tdir = out_dir / "val_tifxyz" / f"step_{step:06d}"
                    tdir.mkdir(parents=True, exist_ok=True)
                    p_f = inf["pred"]["pts_33"].detach().float().cpu().numpy()
                    v_f = inf["pred"]["valid_33"].detach().float().cpu().sigmoid().numpy() > 0.5
                    lo_xyz = np.array([lx, ly, lz], dtype=np.float32)
                    for wi in range(p_f.shape[0]):
                        if int(v_f[wi].sum()) < 36:
                            continue
                        xyz_glob = p_f[wi][..., ::-1] + lo_xyz[None, None, :]
                        xyz_glob[~v_f[wi]] = -1.0
                        surf_obj = tifxyz.Surface(
                            xyz_glob.astype(np.float32),
                            uuid=f"joint192_s{step:06d}_w{wi:02d}",
                            scale=(1.0 / spacing, 1.0 / spacing),
                        )
                        tifxyz.write(tdir / f"w{wi:02d}", surf_obj, overwrite=True)
            vis_done += 1

    model.train()
    out = {k: sums[k] / max(counts[k], 1) for k in sums}
    out["band_dice"] = dice_num / max(dice_den, 1.0)
    out["avg_windings_cube"] = total_discovered / max(vis_done, 1)
    return out


def _load_config(cfg_path: Path | None) -> dict:
    defaults = {
        "out": "/scratch/sean/winding_atlas/runs/atlas_joint_192",
        "winding_ckpt": "/scratch/sean/winding_atlas/runs/atlas_winding_192/last.pt",
        "surface_head_ckpt": "/scratch/sean/winding_atlas/runs/atlas_surface_v1/last.pt",
        "resume": "",
        "sheets_config": "/scratch/sean/sheets_output/atlas15k_l0_prior/config.json",
        "cache_dir": "/scratch/sean/volume_cache",
        "index_path": "/scratch/sean/winding_atlas/window_index_192.json",
        "unlabeled_manifest": "/scratch/sean/winding_atlas/unlabeled_crops_224/manifest.json",
        "side": 192,
        "coarse_grid": 25,
        "fine_grid": 49,
        "spacing": 4.0,
        "surface_dim": 256,
        "surface_heads": 8,
        "surface_layers": 4,
        "refine_channels": 128,
        "refine_dilations": [1, 1, 1],
        "refine_radii": [[-12.0, -6.0, 0.0, 6.0, 12.0], [-4.0, -2.0, 0.0, 2.0, 4.0]],
        "refine_caps": [20.0, 8.0],
        "use_local_normal_input": False,
        "mask_partial_gt_valid": True,
        "curvature_weight_alpha": 0.0,
        "tail_weight": 0.0,
        "tail_frac": 0.15,
        "residual_val_pass": False,
        "anchor_jitter_vx": 1.2,
        "normal_jitter_deg": 4.0,
        "anchor_center_frac": 0.5,
        "steps": 12000,
        "freeze_encoder_steps": 500,
        "trainable_blocks": 4,
        "grad_checkpointing": False,
        "compile_encoder": True,
        "batch": 1,
        "accum": 4,
        "workers": 20,
        "val_workers": 8,
        "val_batches": 16,
        "max_surface_sheets": 5,
        "max_discovered_sheets": 3,
        "multiview_fraction": 0.15,
        "mv_stop_grad": True,
        "unlabeled_fraction": 0.20,
        "unlabeled_loss_weight": 1.0,
        "phase_ramp_weight": 0.0,
        "phase_ramp_min_wrap_vx": 2.5,
        "winding_loss_weight": 1.0,
        "surface_loss_weight": 0.5,
        "discovered_loss_weight": 0.15,
        "completeness_loss_weight": 0.0,
        "repulsion_loss_weight": 0.25,
        "repulsion_min_sep": 2.0,
        "surface_lr": 1.5e-4,
        "winding_head_lr": 3.0e-5,
        "decoder_lr": 3.0e-5,
        "backbone_lr": 1.0e-5,
        "weight_decay": 1e-4,
        "warmup": 200,
        "ema": 0.999,
        "log_every": 10,
        "val_every": 250,
        "ckpt_every": 1000,
        "val_on_start": True,
    }
    if cfg_path and cfg_path.is_file():
        defaults.update(json.loads(cfg_path.read_text()))
    return defaults


class _JointDDPModule(nn.Module):
    """Unified single-forward DDP wrapper for joint winding + surface + discovered-wrap training."""

    def __init__(self, model: AtlasSurfaceModel):
        super().__init__()
        self.model = model

    def forward(
        self,
        batch: dict,
        device: torch.device,
        cfg: dict,
        phase_mode: str | bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if isinstance(phase_mode, bool):
            phase_mode = "freeze_encoder" if phase_mode else "joint"
        frozen_enc = phase_mode == "freeze_encoder"
        winding_warmup = phase_mode == "warmup_winding_heads"

        ct = batch["ct"].to(device, non_blocking=True)
        t_band = batch["target_band"].to(device, non_blocking=True)
        code = batch["code"].to(device, non_blocking=True)
        t_norm = batch["target_normal"].to(device, non_blocking=True)
        pts_zyx = batch["pts_zyx"].to(device, non_blocking=True)
        pts_sid = batch["pts_sid"].to(device, non_blocking=True)
        pts_valid = batch["pts_valid"].to(device, non_blocking=True)
        has_pair = batch["has_pair"].to(device, non_blocking=True)

        cube_idx = batch["cube_idx"].to(device, non_blocking=True)
        anchor_zyx = batch["anchor_zyx"].to(device, non_blocking=True)
        frame_zyx = batch["frame_zyx"].to(device, non_blocking=True)
        gt_pts = batch["gt_pts_33"].to(device, non_blocking=True)
        gt_valid = batch["gt_valid_33"].to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc = self.model.encode_cube(ct)

        m_all: dict[str, torch.Tensor] = {}
        loss = ct.new_zeros((), dtype=torch.float32)
        c_shape = tuple(int(v) for v in enc["band"].shape[2:])

        if not frozen_enc and float(cfg["winding_loss_weight"]) > 0.0:
            l_bn, m_bn = band_normal_loss(
                enc["band"], enc["normal"], t_band, code, t_norm,
                band_pos_weight=float(cfg.get("band_pos_weight", 1.0)),
            )
            l_emb, m_emb = contrastive_embedding_loss(
                enc["embedding"], pts_zyx, pts_sid, pts_valid, coord_shape=c_shape
            )
            l_iso, m_iso = isophase_and_stability_loss(
                enc["phase"],
                pts_zyx,
                pts_sid,
                pts_valid,
                t_norm,
                cross_crop_weight=float(cfg.get("cross_crop_weight", 0.5)),
                tail_weight=float(cfg.get("isophase_tail_weight", 0.0)),
                tail_frac=float(cfg.get("isophase_tail_frac", 0.15)),
            )
            l_wc, m_wc = winding_count_and_teacher_loss(
                enc["phase"],
                None,
                enc["band_p"][:, 0].detach(),
                ct,
                pts_zyx,
                pts_sid,
                pts_valid,
                dense_weight=0.0,
                snap_weight=float(cfg.get("winding_snap_weight", 0.25)),
            )
            l_mv = ct.new_zeros((), dtype=torch.float32)
            if bool(has_pair.any()):
                ct_pair = batch["ct_pair"].to(device, non_blocking=True)
                shift_zyx = batch["shift_zyx"].to(device, non_blocking=True)
                sel = torch.nonzero(has_pair, as_tuple=False)[:1, 0]
                with torch.set_grad_enabled(not bool(cfg["mv_stop_grad"])), torch.autocast("cuda", dtype=torch.bfloat16):
                    enc_b = self.model.encode_cube(ct_pair[sel])
                l_mv, _ = shifted_crop_consistency_loss(
                    enc["phase"][sel], enc["embedding"][sel],
                    enc_b["phase"], enc_b["embedding"],
                    shift_zyx[sel], torch.ones(len(sel), dtype=torch.bool, device=device),
                )
            l_unlab = ct.new_zeros((), dtype=torch.float32)
            m_unlab: dict[str, torch.Tensor] = {}
            if float(cfg.get("unlabeled_loss_weight", 1.0)) > 0.0:
                l_unlab, m_unlab = unlabeled_self_supervision_loss(
                    enc["phase"],
                    enc["embedding"],
                    enc["band"],
                    enc["normal"],
                    code,
                    band_p_detached=enc["band_p"][:, 0],
                    normal_normalized=True,
                )
            l_ramp = ct.new_zeros((), dtype=torch.float32)
            m_ramp: dict[str, torch.Tensor] = {}
            if float(cfg.get("phase_ramp_weight", 0.0)) > 0.0:
                l_ramp, m_ramp = phase_ramp_regularization_loss(
                    enc["phase"],
                    enc["normal"],
                    enc["band_p"][:, 0].detach(),
                    ct,
                    min_wrap_vx=float(cfg.get("phase_ramp_min_wrap_vx", 2.5)),
                )
            l_wind = (
                (0.0 if winding_warmup else 0.5) * l_bn
                + 1.0 * l_emb
                + 1.5 * l_iso
                + 1.0 * l_wc
                + 0.3 * l_mv
                + float(cfg.get("unlabeled_loss_weight", 1.0)) * l_unlab
                + float(cfg.get("phase_ramp_weight", 0.0)) * l_ramp
            )
            loss = loss + float(cfg["winding_loss_weight"]) * l_wind
            for md in (m_bn, m_emb, m_iso, m_wc, m_unlab, m_ramp):
                m_all.update(md)

        if winding_warmup:
            loss = loss + 0.0 * (enc["embedding"].sum() + enc["phase"].sum())
            return loss, m_all

        # Batch GT + discovered prompts into ONE decode_windings pass
        want_gt = cube_idx.numel() > 0 and float(cfg["surface_loss_weight"]) > 0.0
        gt_phi_m = None
        gt_emb_m = None
        if want_gt:
            gt_phi_m, gt_emb_m = _sample_sheet_winding_identity(enc, cube_idx, gt_pts, gt_valid, anchor_zyx)

        disc_pack = None
        if int(cfg["max_discovered_sheets"]) > 0 and float(cfg["discovered_loss_weight"]) > 0.0:
            disc_pack = _sample_discovered_windings(
                enc,
                cube_idx if want_gt else None,
                gt_phi_m,
                gt_emb_m,
                max_per_cube=int(cfg["max_discovered_sheets"]),
            )

        m_gt = int(cube_idx.shape[0]) if want_gt else 0
        m_disc = int(disc_pack[0].shape[0]) if disc_pack is not None else 0
        pred_all = None
        all_cidx = None

        if m_gt > 0 and m_disc > 0 and disc_pack is not None:
            d_cidx, d_anc, d_frm, d_phi, d_emb = disc_pack
            all_cidx = torch.cat((cube_idx, d_cidx), dim=0)
            all_anc = torch.cat((anchor_zyx, d_anc), dim=0)
            all_frm = torch.cat((frame_zyx, d_frm), dim=0)
            all_phi = torch.cat((gt_phi_m, d_phi), dim=0)
            all_emb = torch.cat((gt_emb_m, d_emb), dim=0)
        elif m_gt > 0:
            all_cidx, all_anc, all_frm, all_phi, all_emb = cube_idx, anchor_zyx, frame_zyx, gt_phi_m, gt_emb_m
        elif m_disc > 0 and disc_pack is not None:
            all_cidx, all_anc, all_frm, all_phi, all_emb = disc_pack
        else:
            all_anc = all_frm = all_phi = all_emb = None

        spacing_dz = float(cfg.get("spacing_deadzone_frac", 0.0))
        gt_valid_allow_box: list[torch.Tensor] = []

        if all_cidx is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_all = self.model.decode_windings(enc, all_cidx, all_anc, all_frm, all_phi, all_emb)

            if m_gt > 0:
                pred_gt = _slice_pred(pred_all, slice(0, m_gt))
                l_surf, m_surf = surface_decoder_loss(
                    pred_gt, enc, cube_idx, frame_zyx, gt_pts, gt_valid,
                    spacing=float(cfg["spacing"]),
                    reg_weight=float(cfg.get("reg_weight", 0.12)),
                    mask_partial_gt_valid=bool(cfg["mask_partial_gt_valid"]),
                    curvature_weight_alpha=float(cfg.get("curvature_weight_alpha", 0.0)),
                    tail_weight=float(cfg.get("tail_weight", 0.0)),
                    tail_frac=float(cfg.get("tail_frac", 0.15)),
                    spacing_deadzone_frac=spacing_dz,
                    out_gt_valid_allow=gt_valid_allow_box,
                    use_closest_point_fine=bool(cfg.get("use_closest_point_fine", False)),
                    tangent_weight=float(cfg.get("tangent_weight", 0.5)),
                    auto_valid_in_cube_target=bool(cfg.get("auto_valid_in_cube_target", False)),
                    coarse_pos_weight=(
                        float(cfg["coarse_pos_weight"]) if cfg.get("coarse_pos_weight") is not None else None
                    ),
                )
                loss = loss + float(cfg["surface_loss_weight"]) * l_surf
                m_all.update(m_surf)

            if m_disc > 0 and disc_pack is not None:
                pred_disc = _slice_pred(pred_all, slice(m_gt, None))
                l_disc, m_disc_m = discovered_surface_consistency_loss(
                    pred_disc, enc, disc_pack[0],
                    spacing=float(cfg["spacing"]),
                    spacing_deadzone_frac=spacing_dz,
                )
                loss = loss + float(cfg["discovered_loss_weight"]) * l_disc
                m_all.update(m_disc_m)

            if float(cfg.get("completeness_loss_weight", 0.0)) > 0.0 and pred_all["pts_33"].shape[0] >= 1:
                comp_valid_allow = None
                if bool(cfg.get("completeness_mask_gt_negatives", False)) and gt_valid_allow_box:
                    g_allow = gt_valid_allow_box[0]
                    if m_disc > 0:
                        d_allow = torch.ones(
                            (m_disc, g_allow.shape[1], g_allow.shape[2]),
                            dtype=torch.bool,
                            device=g_allow.device,
                        )
                        comp_valid_allow = torch.cat((g_allow, d_allow), dim=0)
                    else:
                        comp_valid_allow = g_allow
                l_comp, m_comp = winding_completeness_loss(
                    pred_all, enc, all_cidx,
                    spacing=float(cfg["spacing"]),
                    valid_allow_mask=comp_valid_allow,
                )
                loss = loss + float(cfg["completeness_loss_weight"]) * l_comp
                m_all.update(m_comp)

            if float(cfg["repulsion_loss_weight"]) > 0.0 and pred_all["pts_33"].shape[0] >= 2:
                l_rep, m_rep = inter_sheet_repulsion_loss(
                    pred_all["pts_33"],
                    pred_all["valid_33"].detach().sigmoid() > 0.35,
                    all_cidx,
                    pred_all["phi_m"],
                    pred_all["emb_m"],
                    min_sep=float(cfg["repulsion_min_sep"]),
                )
                loss = loss + float(cfg["repulsion_loss_weight"]) * l_rep
                m_all.update(m_rep)

        # Lightweight zero-cost DDP guard touching output heads (avoids 300+ per-param reductions)
        if not frozen_enc:
            loss = loss + 0.0 * (
                enc["band"].sum()
                + enc["normal"].sum()
                + enc["embedding"].sum()
                + enc["phase"].sum()
                + enc["tok_proj"].sum()
            )
        if pred_all is not None:
            head_guard = pred_all["pts_17"].sum() + pred_all["valid_17"].sum()
            for t_a in pred_all.get("pts_17_aux", ()):
                head_guard = head_guard + t_a.sum()
            for t_p in pred_all.get("pts_refine_steps", [pred_all["pts_33_mid"], pred_all["pts_33"]]):
                head_guard = head_guard + t_p.sum()
            for t_v in pred_all.get("valid_refine_steps", [pred_all["valid_33_mid"], pred_all["valid_33"]]):
                head_guard = head_guard + t_v.sum()
            loss = loss + 0.0 * head_guard
        else:
            zero_guard = ct.new_zeros((), dtype=torch.float32)
            for p in self.model.surface_head_parameters():
                zero_guard = zero_guard + 0.0 * p.sum()
            loss = loss + zero_guard
        return loss, m_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    cfg = _load_config(args.config)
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

    out_dir = Path(cfg["out"])
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    if is_ddp:
        dist.barrier()
    device = torch.device(f"cuda:{local_rank}" if is_ddp else "cuda")

    sources = load_scroll_sources(cfg["sheets_config"])
    if is_main:
        index_data = build_or_load_window_index(sources, cfg["index_path"], max_val_windows=300, side=int(cfg["side"]))
    if is_ddp:
        dist.barrier()
    if not is_main:
        index_data = build_or_load_window_index(sources, cfg["index_path"], max_val_windows=300, side=int(cfg["side"]))
    if is_main:
        print(
            f"Joint index ready (world={world_size}, side={cfg['side']}, grid={cfg['coarse_grid']}->{cfg['fine_grid']} @ {cfg['spacing']}vx): "
            f"train={len(index_data['train_windows'])}, val={len(index_data['val_windows'])}",
            flush=True,
        )

    train_ds = JointAtlasDataset(
        index_data,
        "train",
        cache_dir=cfg["cache_dir"],
        side=int(cfg["side"]),
        grid_size=int(cfg["fine_grid"]),
        spacing=float(cfg["spacing"]),
        max_surface_sheets=int(cfg["max_surface_sheets"]),
        multiview_fraction=float(cfg["multiview_fraction"]),
        unlabeled_manifest=cfg["unlabeled_manifest"],
        unlabeled_fraction=float(cfg["unlabeled_fraction"]),
        pseudo_manifest=cfg.get("pseudo_manifest"),
        pseudo_fraction=float(cfg.get("pseudo_fraction", 0.0)),
        epoch_length=max(int(cfg["steps"]) * int(cfg["batch"]) * int(cfg["accum"]) * 2, 100_000),
        anchor_jitter_vx=float(cfg.get("anchor_jitter_vx", 1.2)),
        normal_jitter_deg=float(cfg.get("normal_jitter_deg", 4.0)),
        anchor_center_frac=float(cfg.get("anchor_center_frac", 0.5)),
        scroll_balance_alpha=float(cfg.get("scroll_balance_alpha", 0.0)),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["batch"]),
        shuffle=False,
        num_workers=int(cfg["workers"]),
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_joint_batch,
        persistent_workers=int(cfg["workers"]) > 0,
        prefetch_factor=2 if int(cfg["workers"]) > 0 else None,
    )
    val_loader = None
    if is_main:
        val_ds = JointAtlasDataset(
            index_data,
            "val",
            cache_dir=cfg["cache_dir"],
            side=int(cfg["side"]),
            grid_size=int(cfg["fine_grid"]),
            spacing=float(cfg["spacing"]),
            max_surface_sheets=int(cfg["max_surface_sheets"]),
            multiview_fraction=0.0,
            unlabeled_fraction=0.0,
        )
        # Deterministically stride across ALL validation windows (all scrolls) instead of only the first N
        n_val_target = min(len(val_ds), int(cfg["val_batches"]) * int(cfg["batch"]))
        if 0 < n_val_target < len(val_ds):
            val_indices = np.linspace(0, len(val_ds) - 1, n_val_target, dtype=int).tolist()
            val_ds_eval = Subset(val_ds, val_indices)
        else:
            val_ds_eval = val_ds
        val_loader = DataLoader(
            val_ds_eval,
            batch_size=int(cfg["batch"]),
            shuffle=False,
            num_workers=int(cfg["val_workers"]),
            pin_memory=True,
            collate_fn=collate_joint_batch,
            persistent_workers=int(cfg["val_workers"]) > 0,
        )

    freeze_init = int(cfg["freeze_encoder_steps"]) > 0
    model = AtlasSurfaceModel(
        winding_ckpt=cfg["winding_ckpt"],
        dim=int(cfg["surface_dim"]),
        heads=int(cfg["surface_heads"]),
        num_layers=int(cfg["surface_layers"]),
        coarse_grid=int(cfg["coarse_grid"]),
        fine_grid=int(cfg["fine_grid"]),
        spacing=float(cfg["spacing"]),
        refine_radii=tuple(tuple(r) for r in cfg["refine_radii"]),
        refine_caps=tuple(float(c) for c in cfg["refine_caps"]),
        refine_channels=int(cfg["refine_channels"]),
        refine_dilations=tuple(int(d) for d in cfg["refine_dilations"]),
        use_local_normal_input=bool(cfg.get("use_local_normal_input", False)),
        use_local_refine_frame=bool(cfg.get("use_local_refine_frame", False)),
        detach_physical_heads_for_surface=bool(cfg.get("detach_physical_heads_for_surface", False)),
        use_pooled_kv_deformable=bool(cfg.get("use_pooled_kv_deformable", False)),
        use_cross_sheet_attn=bool(cfg.get("use_cross_sheet_attn", False)),
        cross_sheet_pool_grid=int(cfg.get("cross_sheet_pool_grid", 5)),
        coarse_span_scale=float(cfg.get("coarse_span_scale", 1.0)),
        embed_dim=int(cfg.get("embed_dim", 32)),
        half_res_winding_heads=bool(cfg.get("half_res_winding_heads", False)),
        token_refine_dilations=tuple(int(d) for d in cfg.get("token_refine_dilations", ())),
        freeze_encoder=freeze_init,
        trainable_blocks=int(cfg["trainable_blocks"]),
        grad_checkpointing=bool(cfg["grad_checkpointing"]),
        refine_final_dphi_scale=float(cfg.get("refine_final_dphi_scale", 1.0)),
        refine_final_dphi_dropout=float(cfg.get("refine_final_dphi_dropout", 0.0)),
        coarse_phi_jitter_std=float(cfg.get("coarse_phi_jitter_std", 0.0)),
    ).to(device)

    if cfg.get("surface_head_ckpt") and Path(cfg["surface_head_ckpt"]).is_file() and not cfg.get("resume"):
        n_loaded = model.load_surface_head_checkpoint(cfg["surface_head_ckpt"])
        if is_main:
            print(
                f"Warm-started {n_loaded} surface-head tensors from {cfg['surface_head_ckpt']} "
                f"(uv_query auto-resized -> {cfg['coarse_grid']}x{cfg['coarse_grid']})",
                flush=True,
            )

    start_step = 0
    best_err_n = 999.0
    resumed_opt_state: dict | None = None
    resumed_ema_state: dict | None = None
    if cfg.get("resume") and Path(cfg["resume"]).is_file():
        ck = torch.load(cfg["resume"], map_location="cpu", weights_only=False)
        missing_ext = model.load_joint_resume_state_dict(ck["model"])
        start_step = int(ck.get("step", 0))
        best_err_n = float(ck.get("best_err_n", 999.0))
        resumed_opt_state = ck.get("opt")
        resumed_ema_state = ck.get("ema")
        if is_main:
            ext_note = f" (+{len(missing_ext)} zero-init extension tensors)" if missing_ext else ""
            opt_note = " + opt state" if resumed_opt_state is not None else " (no opt state in ckpt)"
            print(f"Resumed joint model from {cfg['resume']} at step {start_step}{ext_note}{opt_note}", flush=True)

    # Track EMA over all params that will ever be trained (surface head + winding heads + decoder + last 4 ViT)
    model.freeze_encoder = False
    model.winding.requires_grad_(True)
    model.winding.set_trainable_blocks(int(cfg["trainable_blocks"]))
    if device.type == "cuda" and bool(cfg.get("channels_last_3d", True)):
        model.enable_channels_last_3d()
    ema = _EMA(model, decay=float(cfg["ema"]))
    if resumed_ema_state is not None:
        for k, v in resumed_ema_state.items():
            if k in ema.shadow and ema.shadow[k].shape == v.shape:
                ema.shadow[k].copy_(v.to(device=device, dtype=torch.float32))
        resumed_ema_state = None

    if bool(cfg.get("compile_encoder", False)):
        model.enable_encoder_compile()
    if bool(cfg.get("compile_decoder", False)):
        model.enable_decoder_compile()

    def configure_phase(phase_mode: str, phase_steps: int):
        if phase_mode == "warmup_winding_heads":
            model.freeze_encoder = False
            model.requires_grad_(False)
            for mod in (model.winding.token_ctx, model.winding.embed_head, model.winding.phase_head):
                mod.requires_grad_(True)
            model.train()
            groups = [{
                "params": [
                    p
                    for mod in (model.winding.token_ctx, model.winding.embed_head, model.winding.phase_head)
                    for p in mod.parameters()
                    if p.requires_grad
                ],
                "lr": float(cfg.get("warmup_winding_heads_lr", 3.0e-4)),
                "name": "warmup_winding_heads",
            }]
        elif phase_mode == "freeze_encoder":
            model.freeze_encoder = True
            model.requires_grad_(True)
            model.winding.requires_grad_(False)
            model.winding.eval()
            groups = model.joint_parameter_groups(
                surface_lr=float(cfg["surface_lr"]),
                winding_head_lr=float(cfg["winding_head_lr"]),
                decoder_lr=float(cfg["decoder_lr"]),
                backbone_lr=float(cfg["backbone_lr"]),
                token_refine_lr=float(cfg["token_refine_lr"]) if cfg.get("token_refine_lr") is not None else None,
            )
        else:
            model.freeze_encoder = False
            model.requires_grad_(True)
            model.winding.requires_grad_(True)
            model.winding.set_trainable_blocks(int(cfg["trainable_blocks"]))
            model.train()
            groups = model.joint_parameter_groups(
                surface_lr=float(cfg["surface_lr"]),
                winding_head_lr=float(cfg["winding_head_lr"]),
                decoder_lr=float(cfg["decoder_lr"]),
                backbone_lr=float(cfg["backbone_lr"]),
                token_refine_lr=float(cfg["token_refine_lr"]) if cfg.get("token_refine_lr") is not None else None,
            )
        wrapper = _JointDDPModule(model)
        ddp_runner = (
            DDP(wrapper, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)
            if is_ddp
            else wrapper
        )
        opt = torch.optim.AdamW(groups, weight_decay=float(cfg["weight_decay"]), fused=torch.cuda.is_available())
        trainable = [p for g in groups for p in g["params"]]
        if is_main:
            print(
                f"=== Joint phase mode={phase_mode} (world={world_size}): "
                f"trainable={sum(p.numel() for p in trainable)/1e6:.2f}M, steps={phase_steps} ===",
                flush=True,
            )
        return ddp_runner, opt, trainable, [g["lr"] for g in groups]

    if is_main and cfg.get("val_on_start"):
        backup = ema.apply_to(model)
        vm = run_joint_validation(
            model, val_loader, device, out_dir, start_step,
            max_batches=int(cfg["val_batches"]),
            spacing=float(cfg["spacing"]),
            mask_partial_gt_valid=bool(cfg["mask_partial_gt_valid"]),
            residual_val_pass=bool(cfg.get("residual_val_pass", False)),
            use_closest_point_fine=bool(cfg.get("use_closest_point_fine", False)),
            tangent_weight=float(cfg.get("tangent_weight", 0.5)),
        )
        ema.restore(model, backup)
        print(
            f"[VAL {start_step:06d} start] dice={vm.get('band_dice',0):.3f} gap={vm.get('sep_gap',0):.3f} "
            f"iso={vm.get('isophase_mae',0):.3f} cert_mae={vm.get('pair_mae_cert',0):.3f} | "
            f"err_n={vm.get('err_n',0):.2f} p50={vm.get('err_n_p50',0):.2f} p90={vm.get('err_n_p90',0):.2f} "
            f"f1={vm.get('valid_f1',0):.3f} ign={vm.get('ignored_cont_frac',0):.2f} | "
            f"w/cube={vm.get('avg_windings_cube',0):.1f} cov15={vm.get('band_coverage',0):.3f} "
            f"pwc={vm.get('per_winding_cov',0):.3f} dups={vm.get('same_wrap_dups',0):.1f} "
            f"gt_rec={vm.get('gt_recall',0):.3f} ov={vm.get('cube_overlap',0):.3f} pgap={vm.get('phase_gap_med',0):.2f}",
            flush=True,
        )
        with open(out_dir / "log.jsonl", "a") as lf:
            lf.write(json.dumps({"kind": "val", "step": start_step, **vm}) + "\n")
    if is_ddp:
        dist.barrier()

    warmup_heads_until = int(cfg.get("warmup_winding_heads_steps", 0))
    freeze_until = max(warmup_heads_until, int(cfg["freeze_encoder_steps"]))
    total_steps = int(cfg["steps"])
    phases: list[tuple[str, int, int]] = []
    if start_step < warmup_heads_until:
        phases.append(("warmup_winding_heads", start_step, warmup_heads_until))
    if max(start_step, warmup_heads_until) < freeze_until:
        phases.append(("freeze_encoder", max(start_step, warmup_heads_until), freeze_until))
    if total_steps > max(start_step, freeze_until):
        phases.append(("joint", max(start_step, freeze_until), total_steps))

    stream = iter(train_loader)
    t_log = time.time()
    data_t = 0.0
    acc_m_t: dict[str, torch.Tensor] = {}
    acc_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_n = 0

    for phase_mode, p_start, p_end in phases:
        phase_len = p_end - p_start
        ddp_runner, opt, trainable, base_lrs = configure_phase(phase_mode, phase_len)

        restored_opt = False
        if resumed_opt_state is not None:
            saved_pgs = resumed_opt_state.get("param_groups", [])
            if len(saved_pgs) == len(opt.param_groups) and all(
                len(sg["params"]) == len(pg["params"]) for sg, pg in zip(saved_pgs, opt.param_groups)
            ):
                opt.load_state_dict(resumed_opt_state)
                for pg, blr in zip(opt.param_groups, base_lrs):
                    pg["lr"] = blr
                restored_opt = True
                if is_main:
                    print(f"Restored AdamW optimizer state cleanly for phase={phase_mode}", flush=True)
            resumed_opt_state = None

        # Anchor cosine schedule to global phase span [sched_start, p_end] so resumes never reset decay!
        if phase_mode == "warmup_winding_heads":
            sched_start = 0
        elif phase_mode == "freeze_encoder":
            sched_start = warmup_heads_until
        else:
            sched_start = freeze_until
        sched_len = max(p_end - sched_start, 1)
        warmup = min(int(cfg["warmup"]), max(sched_len // 4, 1))
        # If resuming mid-phase from a legacy checkpoint without saved opt state, use a brief 100-step cold-Adam ramp
        cold_ramp = 100 if (p_start > sched_start and not restored_opt) else 0

        for step in range(p_start + 1, p_end + 1):
            global_s = step - sched_start - 1
            if global_s < warmup:
                scale = float(global_s + 1) / max(warmup, 1)
            else:
                prog = (global_s - warmup) / max(sched_len - warmup, 1)
                scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            if cold_ramp > 0 and (step - p_start) <= cold_ramp:
                scale *= float(step - p_start) / float(cold_ramp)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * scale

            opt.zero_grad(set_to_none=True)
            accum = int(cfg["accum"])
            inv_accum = 1.0 / float(accum)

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
                    loss, m_all = ddp_runner(batch, device, cfg, phase_mode)
                    (loss * inv_accum).backward()
                acc_loss_t.add_(loss.detach().float(), alpha=inv_accum)
                for k, v in m_all.items():
                    vf = v.detach().float()
                    if k in acc_m_t:
                        acc_m_t[k].add_(vf, alpha=inv_accum)
                    else:
                        acc_m_t[k] = vf * inv_accum

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            ema.update(model)
            acc_n += 1

            if step % int(cfg["log_every"]) == 0:
                if is_main:
                    dt = max(time.time() - t_log, 1e-3)
                    crops_s = (acc_n * int(cfg["batch"]) * accum * world_size) / dt
                    vram_g = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    avg_loss = float(acc_loss_t.item()) / max(acc_n, 1)
                    avg = {k: float(v.item()) / max(acc_n, 1) for k, v in acc_m_t.items()}
                    print(
                        f"[IT {step:6d}] loss={avg_loss:.3f} gap={avg.get('sep_gap',0):.3f} "
                        f"iso={avg.get('isophase_mae',0):.3f} u1={avg.get('unlab_step_med',0):.2f} | "
                        f"err_n={avg.get('err_n',0):.2f} p50={avg.get('err_n_p50',0):.2f} "
                        f"f1={avg.get('valid_f1',0):.3f} db={avg.get('disc_band',0):.2f} ov={avg.get('sheet_overlap_rate',0):.3f} | "
                        f"{crops_s:.2f} crops/s data={data_t/dt:.2f} vram={vram_g:.1f}G",
                        flush=True,
                    )
                t_log = time.time()
                data_t = 0.0
                acc_m_t.clear()
                acc_loss_t.zero_()
                acc_n = 0

            if step % int(cfg["val_every"]) == 0:
                if is_main:
                    # Persist checkpoint + optimizer state BEFORE validation/plotting so no work is ever lost
                    opt_sd = opt.state_dict()
                    pre_payload = {
                        "step": step,
                        "model": model.state_dict(),
                        "ema": {k: v.cpu() for k, v in ema.shadow.items()},
                        "opt": opt_sd,
                        "best_err_n": best_err_n,
                        "cfg": cfg,
                    }
                    tmp = out_dir / "last.tmp.pt"
                    torch.save(pre_payload, tmp)
                    tmp.rename(out_dir / "last.pt")

                    backup = ema.apply_to(model)
                    vm = run_joint_validation(
                        model, val_loader, device, out_dir, step,
                        max_batches=int(cfg["val_batches"]),
                        spacing=float(cfg["spacing"]),
                        mask_partial_gt_valid=bool(cfg["mask_partial_gt_valid"]),
                        residual_val_pass=bool(cfg.get("residual_val_pass", False)),
                        use_closest_point_fine=bool(cfg.get("use_closest_point_fine", False)),
                        tangent_weight=float(cfg.get("tangent_weight", 0.5)),
                    )
                    ema.restore(model, backup)
                    print(
                        f"[VAL {step:6d}] dice={vm.get('band_dice',0):.3f} gap={vm.get('sep_gap',0):.3f} "
                        f"iso={vm.get('isophase_mae',0):.3f} cert_mae={vm.get('pair_mae_cert',0):.3f} | "
                        f"err_n={vm.get('err_n',0):.2f} p50={vm.get('err_n_p50',0):.2f} p90={vm.get('err_n_p90',0):.2f} "
                        f"f1={vm.get('valid_f1',0):.3f} ign={vm.get('ignored_cont_frac',0):.2f} | "
                        f"w/cube={vm.get('avg_windings_cube',0):.1f} cov15={vm.get('band_coverage',0):.3f} "
                        f"pwc={vm.get('per_winding_cov',0):.3f} dups={vm.get('same_wrap_dups',0):.1f} "
                        f"gt_rec={vm.get('gt_recall',0):.3f} ov={vm.get('cube_overlap',0):.3f} pgap={vm.get('phase_gap_med',0):.2f}",
                        flush=True,
                    )
                    with open(out_dir / "log.jsonl", "a") as lf:
                        lf.write(json.dumps({"kind": "val", "step": step, **vm}) + "\n")
                    payload = {
                        "step": step,
                        "model": model.state_dict(),
                        "ema": {k: v.cpu() for k, v in ema.shadow.items()},
                        "opt": opt_sd,
                        "best_err_n": min(best_err_n, vm.get("err_n", 999.0)),
                        "val": vm,
                        "cfg": cfg,
                    }
                    tmp = out_dir / "last.tmp.pt"
                    torch.save(payload, tmp)
                    tmp.rename(out_dir / "last.pt")
                    if vm.get("err_n", 999.0) < best_err_n:
                        best_err_n = vm["err_n"]
                        torch.save(payload, out_dir / "best.pt")
                    if step % int(cfg["ckpt_every"]) == 0:
                        torch.save(payload, out_dir / f"ckpt_{step:06d}.pt")
                if is_ddp:
                    dist.barrier()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
