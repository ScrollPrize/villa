"""Joint 192^3 training of AtlasWindingModel (4 dense heads) + AtlasSurfaceModel (49x49 surface decoder).

Minimal 7-term orthogonal loss architecture:
  Encoder (5): band BCE, sign-invariant normal cosine, contrastive embedding (same-wrap pull +
               adjacent-wrap margin), intra-wrap isophase Huber, band-peak certified winding count.
  Surface (2): coarse + fine local closest-point normal/tangent position + developable shell
               regularization (Symmetric Dirichlet isometry + hinged anti-foldback).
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
    band_centerline_integer_loss,
    band_normal_loss,
    contrastive_embedding_loss,
    integer_phase_loss,
    isophase_and_stability_loss,
    phase_smoothness_loss,
    winding_count_and_teacher_loss,
)
from vesuvius.neural_tracing.winding_models.atlas_winding.train import save_val_figure as save_winding_val_figure
from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
    JointAtlasDataset,
    collate_joint_batch,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import (
    canonical_frame_torch,
    grid_normals_torch,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
    compute_surface_valid_mask,
    evaluate_cube_extraction,
    evaluate_implicit_cube,
    implicit_surface_loss,
    parameterization_invariant_err_n,
    surface_decoder_loss,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasSurfaceModel, _sample_grouped_3d
from vesuvius.neural_tracing.winding_models.atlas_surface.train import (
    _EMA,
    _save_all_windings_figure,
    _save_implicit_cube_figure,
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
    spacing: float = 5.0,
    residual_val_pass: bool = False,
    use_closest_point_fine: bool = True,
    tangent_weight: float = 0.25,
    reg_weight: float = 0.20,
    fold_cos_thresh: float = 0.5,
    implicit_mono_weight: float = 12.0,
    implicit_delta_tv_weight: float = 0.15,
    implicit_delta_mag_weight: float = 0.05,
    implicit_band_int_weight: float = 0.30,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    dice_num, dice_den = 0.0, 0.0
    vis_done = 0
    total_discovered = 0
    eval_cubes_done = 0
    seen_val_cubes: set[tuple[str, tuple[int, int, int]]] = set()

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        # Deduplicate silent val-window fallback duplicates (broken val_windows falling through to idx+1)
        if batch["ct"].shape[0] == 1:
            ckey = (str(batch["scroll"][0]), tuple(int(v) for v in batch["low_xyz"][0].tolist()))
            if ckey in seen_val_cubes:
                continue
            seen_val_cubes.add(ckey)
        ct = batch["ct"].to(device, non_blocking=True)
        t_band = batch["target_band"].to(device, non_blocking=True)
        code = batch["code"].to(device, non_blocking=True)
        t_norm = batch["target_normal"].to(device, non_blocking=True)
        pts_zyx = batch["pts_zyx"].to(device, non_blocking=True)
        pts_sid = batch["pts_sid"].to(device, non_blocking=True)
        pts_wrap_id = batch["pts_wrap_id"].to(device, non_blocking=True) if "pts_wrap_id" in batch else None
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
        is_implicit = model.surface_decoder_mode == "implicit_phase"
        imp_val = None
        if is_implicit:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                imp_val = model.refine_implicit_phase(enc)
        _, m_bn = band_normal_loss(enc["band"], enc["normal"], t_band, code, t_norm)
        _, m_emb = contrastive_embedding_loss(
            enc["embedding"], pts_zyx, pts_sid, pts_valid,
            coord_shape=c_shape, normal_zyx_det=enc["normal_zyx"].detach(),
        )
        _, m_iso = isophase_and_stability_loss(enc["phase"], pts_zyx, pts_sid, pts_valid)
        ph_for_int = imp_val["phase_aligned"] if imp_val is not None else enc["phase"]
        _, m_int = integer_phase_loss(ph_for_int, pts_zyx, pts_sid, pts_valid)
        _, m_wc = winding_count_and_teacher_loss(
            enc["phase"], None, None, ct, pts_zyx, pts_sid, pts_valid,
            pts_wrap_id=pts_wrap_id, normal_zyx_det=enc["normal_zyx"].detach(), dense_weight=0.0,
        )

        metric_dicts = [m_bn, m_emb, m_iso, m_int, m_wc]
        if is_implicit and imp_val is not None:
            l_s, m_s = implicit_surface_loss(
                imp_val, enc, cube_idx, gt_pts, gt_valid, frame_zyx, ct,
                spacing=spacing,
                curvature_weight_alpha=0.0,
                mono_weight=implicit_mono_weight,
                delta_tv_weight=implicit_delta_tv_weight,
                delta_mag_weight=implicit_delta_mag_weight,
                band_int_weight=implicit_band_int_weight,
            )
            m_s["surf_loss"] = l_s.detach()
            metric_dicts.append(m_s)
        elif cube_idx.numel() > 0:
            val_phi_m, val_emb_m = _sample_sheet_winding_identity(enc, cube_idx, gt_pts, gt_valid, anchor_zyx)
            use_stack_ctx = model.surface_decoder_mode == "tps_stack3d"
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model.decode_windings(
                    enc, cube_idx, anchor_zyx, frame_zyx, val_phi_m, val_emb_m,
                    augment_stack_context=use_stack_ctx,
                )
                if use_stack_ctx:
                    pred_pf = pred
                else:
                    # Also measure real-inference predicted-anchor-normal frame accuracy
                    n_anc_pred = _sample_grouped_3d(enc["normal_zyx"].detach(), cube_idx, anchor_zyx[:, None, :])[:, 0, :]
                    frame_pred = canonical_frame_torch(n_anc_pred)
                    pred_pf = model.decode_windings(enc, cube_idx, anchor_zyx, frame_pred, val_phi_m, val_emb_m)
            l_s, m_s = surface_decoder_loss(
                pred, enc, cube_idx, frame_zyx, gt_pts, gt_valid,
                spacing=spacing,
                reg_weight=reg_weight,
                fold_cos_thresh=fold_cos_thresh,
                use_closest_point_fine=use_closest_point_fine,
                tangent_weight=tangent_weight,
            )
            gt_n_f = grid_normals_torch(gt_pts, frame_zyx[:, 2, :], valid=gt_valid)
            m_s["err_n_pf"] = parameterization_invariant_err_n(pred_pf["pts_33"], gt_pts, gt_valid, gt_n_f)
            m_s["surf_loss"] = l_s.detach()
            metric_dicts.append(m_s)

        for md in metric_dicts:
            for k, v in md.items():
                val = float(v.item())
                if math.isfinite(val):
                    sums[k] = sums.get(k, 0.0) + val
                    counts[k] = counts.get(k, 0) + 1

        for ci in range(ct.shape[0]):
            ckey_ci = (str(batch["scroll"][ci]), tuple(int(v) for v in batch["low_xyz"][ci].tolist()))
            if ct.shape[0] > 1:
                if ckey_ci in seen_val_cubes:
                    continue
                seen_val_cubes.add(ckey_ci)
            sel = (batch["cube_idx"] == ci).numpy()
            sel_idx = np.where(sel)[0]
            lx, ly, lz = batch["low_xyz"][ci].tolist()
            if is_implicit and imp_val is not None:
                # Run fast exact extraction audit on EVERY validation cube (not just n_vis_cubes!)
                ext_m = evaluate_implicit_cube(
                    imp_val,
                    enc,
                    [batch["gt_pts_33"][k] for k in sel_idx],
                    [batch["gt_valid_33"][k] for k in sel_idx],
                    batch_idx=ci,
                )
                total_discovered += int(round(ext_m["cube_windings"]))
                eval_cubes_done += 1
                for ek, ev in ext_m.items():
                    if math.isfinite(ev):
                        sums[ek] = sums.get(ek, 0.0) + ev
                        counts[ek] = counts.get(ek, 0) + 1
                if vis_done >= n_vis_cubes:
                    continue
                gt_p = [batch["gt_pts_33"][k].numpy() for k in sel_idx]
                gt_v = [batch["gt_valid_33"][k].numpy() for k in sel_idx]
                _save_implicit_cube_figure(
                    out_dir / f"val_{step:06d}_cube{vis_done}.png",
                    batch["ct"][ci].numpy(),
                    enc,
                    imp_val,
                    gt_p,
                    gt_v,
                    f"Implicit v8 Step {step} | {batch['scroll'][ci]} ({lx},{ly},{lz}) | "
                    f"{int(round(ext_m['cube_windings']))}w cov={ext_m['band_coverage']:.2f} "
                    f"gt_rec={ext_m['gt_recall']:.2f} true={ext_m['err_true']:.2f}vx circR={float(imp_val['circ_R'][ci].item()):.2f}",
                    batch_idx=ci,
                )
                inf = None
            else:
                if vis_done >= n_vis_cubes:
                    break
                gt_p = [batch["gt_pts_33"][k].numpy() for k in sel_idx]
                gt_v = [batch["gt_valid_33"][k].numpy() for k in sel_idx]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    inf = model.infer_cube_all_windings(ct[ci], residual_pass=residual_val_pass)
                total_discovered += len(inf["windings"])
                eval_cubes_done += 1
                ext_m = evaluate_cube_extraction(
                    inf,
                    [batch["gt_pts_33"][k] for k in sel_idx],
                    [batch["gt_valid_33"][k] for k in sel_idx],
                    spacing=spacing,
                )
                for ek, ev in ext_m.items():
                    if math.isfinite(ev):
                        sums[ek] = sums.get(ek, 0.0) + ev
                        counts[ek] = counts.get(ek, 0) + 1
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
                    ph_vis = (
                        imp_val["phase_fine"][ci : ci + 1].detach().cpu()
                        if (is_implicit and imp_val is not None)
                        else enc["phase"][ci : ci + 1].detach().cpu()
                    )
                    save_winding_val_figure(
                        out_dir / f"val_{step:06d}_winding.png",
                        batch["ct"][ci].numpy(),
                        {
                            "band": enc["band"][ci : ci + 1].detach().cpu(),
                            "normal": enc["normal"][ci : ci + 1].detach().cpu(),
                            "phase": ph_vis,
                            "embedding": emb_vis.cpu(),
                        },
                        batch["pts_zyx"][ci].numpy(),
                        batch["pts_sid"][ci].numpy(),
                        batch["pts_valid"][ci].numpy(),
                        step,
                        target_normal=batch["target_normal"][ci].numpy(),
                    )
                if inf is not None and inf["pred"] is not None:
                    tdir = out_dir / "val_tifxyz" / f"step_{step:06d}"
                    tdir.mkdir(parents=True, exist_ok=True)
                    p_f = inf["pred"]["pts_33"].detach().float().cpu().numpy()
                    v_t = inf["pred"].get("valid_mask")
                    if v_t is None:
                        v_t = compute_surface_valid_mask(inf["pred"]["pts_33"], inf["enc"], spacing=spacing)
                    v_f = v_t.detach().bool().cpu().numpy()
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
    out["avg_windings_cube"] = total_discovered / max(eval_cubes_done, 1)
    return out


def _load_config(cfg_path: Path | None) -> dict:
    defaults = {
        "out": "/scratch/sean/winding_atlas/runs/atlas_joint_192_v6",
        "winding_ckpt": "/scratch/sean/winding_atlas/runs/atlas_joint_192_v5/ckpt_020000.pt",
        "surface_head_ckpt": "/scratch/sean/winding_atlas/runs/atlas_joint_192_v5/ckpt_020000.pt",
        "resume": "",
        "sheets_config": "/scratch/sean/winding_atlas/sheets_config_fixed.json",
        "cache_dir": "/scratch/sean/volume_cache",
        "index_path": "/scratch/sean/winding_atlas/window_index_192_fixed.json",
        "pseudo_manifest": "",
        "pseudo_fraction": 0.30,
        "scroll_balance_alpha": 0.5,
        "side": 192,
        "coarse_grid": 25,
        "fine_grid": 49,
        "spacing": 5.0,
        "surface_dim": 384,
        "surface_heads": 12,
        "surface_layers": 10,
        "embed_dim": 32,
        "half_res_winding_heads": False,
        "winding_head_mode": None,
        "discovery_mode": "cluster",
        "surface_decoder_mode": "transformer",
        "stack3d_channels": [48, 80, 112],
        "max_stack_sheets": 24,
        "noncross_weight": 0.25,
        "tps_n_ctrl": 256,
        "tps_reg": 0.05,
        "tps_clip_res_vx": 4.0,
        "implicit_phase_cap": 0.45,
        "implicit_mono_weight": 12.0,
        "implicit_delta_tv_weight": 0.15,
        "implicit_delta_mag_weight": 0.05,
        "implicit_band_int_weight": 0.30,
        "band_int_phase_weight": 0.25,
        "pseudo_taubin_weight": 0.25,
        "detach_physical_heads_for_surface": True,
        "use_local_refine_frame": True,
        "use_pooled_kv_deformable": True,
        "use_cross_sheet_attn": False,
        "cross_sheet_pool_grid": 5,
        "coarse_span_scale": 2.0,
        "token_refine_dilations": [1, 2],
        "refine_channels": 160,
        "refine_dilations": [1, 2, 4, 1],
        "refine_radii": [
            [-16.0, -10.0, -5.0, 0.0, 5.0, 10.0, 16.0],
            [-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0],
            [-3.0, -1.5, -0.75, 0.0, 0.75, 1.5, 3.0],
        ],
        "refine_caps": [24.0, 8.0, 3.0],
        "refine_final_dphi_scale": 0.25,
        "refine_final_dphi_dropout": 0.25,
        "refine_dphi_dropout": 0.15,
        "coarse_phi_jitter_std": 0.15,
        "coarse_dphi_sigma": 0.50,
        "detach_refine_input": True,
        "coarse_pos_weight": 1.00,
        "use_local_normal_input": True,
        "curvature_weight_alpha": 1.5,
        "pseudo_curvature_weight_alpha": 0.0,
        "spacing_deadzone_frac": 0.05,
        "reg_weight": 0.30,
        "fold_cos_thresh": 0.5,
        "use_closest_point_fine": True,
        "tangent_weight": 0.25,
        "pseudo_tangent_weight": 0.0,
        "band_pos_weight": 1.20,
        "residual_val_pass": False,
        "anchor_jitter_vx": 1.5,
        "normal_jitter_deg": 22.0,
        "anchor_center_frac": 0.75,
        "warmup_winding_heads_steps": 0,
        "warmup_winding_heads_lr": 3.0e-4,
        "freeze_encoder_steps": 0,
        "steps": 20000,
        "trainable_blocks": 10,
        "grad_checkpointing": False,
        "compile_encoder": True,
        "compile_decoder": False,
        "channels_last_3d": True,
        "batch": 1,
        "accum": 2,
        "workers": 12,
        "val_workers": 8,
        "val_batches": 64,
        "max_surface_sheets": 7,
        "winding_loss_weight": 1.0,
        "band_loss_weight": 1.5,
        "normal_loss_weight": 2.0,
        "emb_loss_weight": 3.0,
        "iso_loss_weight": 4.0,
        "int_phase_weight": 0.0,
        "phase_smooth_weight": 0.0,
        "wc_loss_weight": 0.5,
        "surface_loss_weight": 0.5,
        "surface_lr": 8.0e-5,
        "token_refine_lr": 1.5e-5,
        "winding_head_lr": 5.0e-5,
        "decoder_lr": 2.0e-5,
        "backbone_lr": 3.0e-6,
        "weight_decay": 1e-4,
        "warmup": 300,
        "ema": 0.999,
        "log_every": 10,
        "val_every": 500,
        "ckpt_every": 1000,
        "val_on_start": True,
    }
    if cfg_path and cfg_path.is_file():
        defaults.update(json.loads(cfg_path.read_text()))
    return defaults


class _JointDDPModule(nn.Module):
    """Unified single-forward DDP wrapper for joint winding + surface training (7 orthogonal losses)."""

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
        pts_wrap_id = batch["pts_wrap_id"].to(device, non_blocking=True) if "pts_wrap_id" in batch else None
        pts_valid = batch["pts_valid"].to(device, non_blocking=True)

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

        is_implicit = self.model.surface_decoder_mode == "implicit_phase"
        imp_out = None
        if is_implicit and not winding_warmup:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                imp_out = self.model.refine_implicit_phase(enc)

        if not frozen_enc and float(cfg["winding_loss_weight"]) > 0.0:
            l_bn, m_bn = band_normal_loss(
                enc["band"], enc["normal"], t_band, code, t_norm,
                normal_weight=float(cfg.get("normal_loss_weight", 2.0)),
                band_pos_weight=float(cfg.get("band_pos_weight", 1.20)),
            )
            l_emb, m_emb = contrastive_embedding_loss(
                enc["embedding"], pts_zyx, pts_sid, pts_valid,
                coord_shape=c_shape, normal_zyx_det=enc["normal_zyx"].detach(),
            )
            l_iso, m_iso = isophase_and_stability_loss(enc["phase"], pts_zyx, pts_sid, pts_valid)
            ph_for_int = imp_out["phase_aligned"] if imp_out is not None else enc["phase"]
            int_cw = (
                (imp_out["circ_R"].detach() > 0.25).float()
                if imp_out is not None
                else None
            )
            l_int, m_int = integer_phase_loss(ph_for_int, pts_zyx, pts_sid, pts_valid, cube_weights=int_cw)
            bint_enc_w = 0.0 if winding_warmup else float(cfg.get("band_int_phase_weight", 0.0))
            if bint_enc_w > 0.0:
                l_bint_e, m_bint_e = band_centerline_integer_loss(
                    ph_for_int, enc["band_p"].detach(), enc["normal_zyx"].detach(), ct
                )
            else:
                l_bint_e = ph_for_int.float().sum() * 0.0
                m_bint_e = {}
            l_sm, m_sm = phase_smoothness_loss(
                enc["phase_64"], enc["normal_64"].detach(), enc["band_64"].detach(), ct
            )
            l_wc, m_wc = winding_count_and_teacher_loss(
                enc["phase"],
                None,
                None,
                ct,
                pts_zyx,
                pts_sid,
                pts_valid,
                pts_wrap_id=pts_wrap_id,
                normal_zyx_det=enc["normal_zyx"].detach(),
                dense_weight=0.0,
            )
            bn_w = 0.0 if winding_warmup else float(cfg.get("band_loss_weight", 1.5))
            emb_w = float(cfg.get("emb_loss_weight", 3.0))
            iso_w = float(cfg.get("iso_loss_weight", 4.0))
            int_w = 0.0 if winding_warmup else float(cfg.get("int_phase_weight", 0.0))
            sm_w = float(cfg.get("phase_smooth_weight", 0.0))
            wc_w = float(cfg.get("wc_loss_weight", 0.5))
            l_wind = (
                bn_w * l_bn + emb_w * l_emb + iso_w * l_iso
                + int_w * l_int + bint_enc_w * l_bint_e + sm_w * l_sm + wc_w * l_wc
            )
            for md in (m_bn, m_emb, m_iso, m_int, m_bint_e, m_sm, m_wc):
                m_all.update(md)
            loss = loss + float(cfg["winding_loss_weight"]) * l_wind

        if winding_warmup:
            loss = loss + 0.0 * (enc["embedding"].sum() + enc["phase"].sum())
            return loss, m_all

        pred_gt = None
        if is_implicit and imp_out is not None and float(cfg["surface_loss_weight"]) > 0.0:
            scrolls_b = batch.get("scroll", ())
            sheet_is_pseudo = (
                torch.tensor(
                    [str(scrolls_b[int(ci)]).startswith("pseudo:") for ci in cube_idx.tolist()],
                    device=device,
                    dtype=torch.bool,
                )
                if (scrolls_b and cube_idx.numel() > 0)
                else None
            )
            l_surf, m_surf = implicit_surface_loss(
                imp_out, enc, cube_idx, gt_pts, gt_valid, frame_zyx, ct,
                spacing=float(cfg["spacing"]),
                curvature_weight_alpha=float(cfg.get("curvature_weight_alpha", 1.5)),
                sheet_is_pseudo=sheet_is_pseudo,
                pseudo_taubin_weight=float(cfg.get("pseudo_taubin_weight", 0.25)),
                mono_weight=float(cfg.get("implicit_mono_weight", 12.0)),
                delta_tv_weight=float(cfg.get("implicit_delta_tv_weight", 0.15)),
                delta_mag_weight=float(cfg.get("implicit_delta_mag_weight", 0.05)),
                band_int_weight=float(cfg.get("implicit_band_int_weight", 0.30)),
            )
            loss = loss + float(cfg["surface_loss_weight"]) * l_surf
            m_all.update(m_surf)
        elif cube_idx.numel() > 0 and float(cfg["surface_loss_weight"]) > 0.0:
            gt_phi_m, gt_emb_m = _sample_sheet_winding_identity(enc, cube_idx, gt_pts, gt_valid, anchor_zyx)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_gt = self.model.decode_windings(
                    enc, cube_idx, anchor_zyx, frame_zyx, gt_phi_m, gt_emb_m,
                    augment_stack_context=(self.model.surface_decoder_mode == "tps_stack3d"),
                )
            scrolls_b = batch.get("scroll", ())
            is_pseudo_b = bool(scrolls_b) and all(str(s).startswith("pseudo:") for s in scrolls_b)
            tan_w = float(cfg.get("pseudo_tangent_weight", 0.0)) if is_pseudo_b else float(cfg.get("tangent_weight", 0.25))
            curv_a = (
                float(cfg.get("pseudo_curvature_weight_alpha", 0.0))
                if is_pseudo_b
                else float(cfg.get("curvature_weight_alpha", 1.5))
            )
            l_surf, m_surf = surface_decoder_loss(
                pred_gt, enc, cube_idx, frame_zyx, gt_pts, gt_valid,
                spacing=float(cfg["spacing"]),
                reg_weight=float(cfg.get("reg_weight", 0.30)),
                curvature_weight_alpha=curv_a,
                spacing_deadzone_frac=float(cfg.get("spacing_deadzone_frac", 0.05)),
                fold_cos_thresh=float(cfg.get("fold_cos_thresh", 0.5)),
                use_closest_point_fine=bool(cfg.get("use_closest_point_fine", True)),
                tangent_weight=tan_w,
                coarse_pos_weight=(
                    float(cfg["coarse_pos_weight"]) if cfg.get("coarse_pos_weight") is not None else None
                ),
                noncross_weight=float(cfg.get("noncross_weight", 0.25)),
            )
            loss = loss + float(cfg["surface_loss_weight"]) * l_surf
            m_all.update(m_surf)

        # Lightweight zero-cost DDP guard touching output heads
        if not frozen_enc:
            enc_guard = (
                enc["band"].sum()
                + enc["normal"].sum()
                + enc["embedding"].sum()
                + enc["phase"].sum()
            )
            if enc.get("tok_proj") is not None:
                enc_guard = enc_guard + enc["tok_proj"].sum()
            loss = loss + 0.0 * enc_guard
        if imp_out is not None:
            loss = loss + 0.0 * imp_out["phase_fine"].sum()
        elif pred_gt is not None:
            head_guard = pred_gt["pts_17"].sum()
            for t_a in pred_gt.get("pts_17_aux", ()):
                head_guard = head_guard + t_a.sum()
            for t_p in pred_gt.get("pts_refine_steps", [pred_gt["pts_33_mid"], pred_gt["pts_33"]]):
                head_guard = head_guard + t_p.sum()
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
        multiview_fraction=0.0,
        unlabeled_manifest=None,
        unlabeled_fraction=0.0,
        pseudo_manifest=cfg.get("pseudo_manifest") or None,
        pseudo_fraction=float(cfg.get("pseudo_fraction", 0.0)),
        epoch_length=max(int(cfg["steps"]) * int(cfg["batch"]) * int(cfg["accum"]) * 2, 100_000),
        anchor_jitter_vx=float(cfg.get("anchor_jitter_vx", 1.5)),
        normal_jitter_deg=float(cfg.get("normal_jitter_deg", 8.0)),
        anchor_center_frac=float(cfg.get("anchor_center_frac", 0.75)),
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

    has_resume = bool(cfg.get("resume") and Path(cfg["resume"]).is_file())
    freeze_init = int(cfg["freeze_encoder_steps"]) > 0
    model = AtlasSurfaceModel(
        winding_ckpt=(None if has_resume else cfg["winding_ckpt"]),
        pretrained_atlas=(not has_resume),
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
        winding_head_mode=cfg.get("winding_head_mode"),
        token_refine_dilations=tuple(int(d) for d in cfg.get("token_refine_dilations", ())),
        freeze_encoder=freeze_init,
        trainable_blocks=int(cfg["trainable_blocks"]),
        grad_checkpointing=bool(cfg["grad_checkpointing"]),
        refine_final_dphi_scale=float(cfg.get("refine_final_dphi_scale", 1.0)),
        refine_final_dphi_dropout=float(cfg.get("refine_final_dphi_dropout", 0.0)),
        refine_dphi_dropout=float(cfg.get("refine_dphi_dropout", 0.0)),
        coarse_phi_jitter_std=float(cfg.get("coarse_phi_jitter_std", 0.0)),
        coarse_dphi_sigma=float(cfg.get("coarse_dphi_sigma", 0.50)),
        detach_refine_input=bool(cfg.get("detach_refine_input", True)),
        discovery_mode=str(cfg.get("discovery_mode", "cluster")),
        surface_decoder_mode=str(cfg.get("surface_decoder_mode", "transformer")),
        stack3d_channels=tuple(int(v) for v in cfg.get("stack3d_channels", (48, 80, 112))),
        max_stack_sheets=int(cfg.get("max_stack_sheets", 24)),
        tps_n_ctrl=int(cfg.get("tps_n_ctrl", 256)),
        tps_reg=float(cfg.get("tps_reg", 0.05)),
        tps_clip_res_vx=float(cfg.get("tps_clip_res_vx", 4.0)),
        implicit_phase_cap=float(cfg.get("implicit_phase_cap", 0.45)),
    ).to(device)

    if cfg.get("surface_head_ckpt") and Path(cfg["surface_head_ckpt"]).is_file() and not has_resume:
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
    if has_resume:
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

    model.freeze_encoder = False
    model.winding.requires_grad_(True)
    model.winding.set_trainable_blocks(int(cfg["trainable_blocks"]))
    if device.type == "cuda" and bool(cfg.get("channels_last_3d", True)):
        model.enable_channels_last_3d()
    ema = _EMA(model, decay=float(cfg["ema"]), num_updates=start_step)
    if resumed_ema_state is not None:
        for k, v in resumed_ema_state.items():
            if k in ema.shadow and ema.shadow[k].shape == v.shape:
                ema.shadow[k].copy_(v.to(device=device, dtype=torch.float32))
        resumed_ema_state = None

    if bool(cfg.get("compile_decoder", False)):
        model.enable_decoder_compile()

    def configure_phase(phase_mode: str, phase_steps: int):
        if phase_mode == "warmup_winding_heads":
            model.freeze_encoder = False
            model.requires_grad_(False)
            head_mods = model.winding.winding_head_modules()
            for mod in head_mods:
                mod.requires_grad_(True)
            model.train()
            groups = [{
                "params": [
                    p
                    for mod in head_mods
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
        if bool(cfg.get("compile_encoder", False)):
            if hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
            model.enable_encoder_compile()
        wrapper = _JointDDPModule(model)
        ddp_runner = (
            DDP(wrapper, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)
            if is_ddp
            else wrapper
        )
        opt = torch.optim.AdamW(groups, weight_decay=float(cfg["weight_decay"]), fused=torch.cuda.is_available())
        coarse_surf_params, refine_surf_params = model.split_surface_head_parameters()
        enc_params = [p for g in groups if g.get("name") != "surface_head" for p in g["params"]]
        if is_main:
            n_enc = sum(p.numel() for p in enc_params)
            n_c = sum(p.numel() for p in coarse_surf_params)
            n_r = sum(p.numel() for p in refine_surf_params)
            print(
                f"=== Joint phase mode={phase_mode} (world={world_size}): "
                f"trainable={(n_enc+n_c+n_r)/1e6:.2f}M (enc={n_enc/1e6:.2f}M, "
                f"coarse={n_c/1e6:.2f}M, refine={n_r/1e6:.2f}M), steps={phase_steps} ===",
                flush=True,
            )
        return ddp_runner, opt, enc_params, coarse_surf_params, refine_surf_params, [g["lr"] for g in groups]

    if is_main and cfg.get("val_on_start"):
        backup = ema.apply_to(model)
        vm = run_joint_validation(
            model, val_loader, device, out_dir, start_step,
            max_batches=int(cfg["val_batches"]),
            spacing=float(cfg["spacing"]),
            residual_val_pass=bool(cfg.get("residual_val_pass", False)),
            use_closest_point_fine=bool(cfg.get("use_closest_point_fine", True)),
            tangent_weight=float(cfg.get("tangent_weight", 0.25)),
            reg_weight=float(cfg.get("reg_weight", 0.20)),
            fold_cos_thresh=float(cfg.get("fold_cos_thresh", 0.5)),
            implicit_mono_weight=float(cfg.get("implicit_mono_weight", 12.0)),
            implicit_delta_tv_weight=float(cfg.get("implicit_delta_tv_weight", 0.15)),
            implicit_delta_mag_weight=float(cfg.get("implicit_delta_mag_weight", 0.05)),
            implicit_band_int_weight=float(cfg.get("implicit_band_int_weight", 0.30)),
        )
        ema.restore(model, backup)
        ext_tag = (
            f"true={vm.get('err_true',0):.2f} kcol={vm.get('k_coll_rate',0):.3f} circR={vm.get('imp_circ_R',0):.2f} "
            if model.surface_decoder_mode == "implicit_phase"
            else ""
        )
        print(
            f"[VAL {start_step:06d} start] dice={vm.get('band_dice',0):.3f} gap={vm.get('sep_gap',0):.3f} "
            f"iso={vm.get('isophase_mae',0):.3f} int={vm.get('int_phase_mae',0):.3f} cert_mae={vm.get('pair_mae_cert',0):.3f} | "
            f"err_n={vm.get('err_n',0):.2f} {ext_tag}p50={vm.get('err_n_p50',0):.2f} "
            f"p90={vm.get('err_n_p90',0):.2f} reg={vm.get('reg_loss',0):.3f} | "
            f"w/cube={vm.get('avg_windings_cube',0):.1f} cov15={vm.get('band_coverage',0):.3f} "
            f"gt_rec={vm.get('gt_recall',0):.3f} ov={vm.get('cube_overlap',0):.3f}",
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
    acc_c_t: dict[str, torch.Tensor] = {}
    acc_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_n = 0

    for phase_mode, p_start, p_end in phases:
        phase_len = p_end - p_start
        ddp_runner, opt, enc_params, coarse_surf_params, refine_surf_params, base_lrs = configure_phase(
            phase_mode, phase_len
        )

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

        if phase_mode == "warmup_winding_heads":
            sched_start = 0
        elif phase_mode == "freeze_encoder":
            sched_start = warmup_heads_until
        else:
            sched_start = freeze_until
        sched_len = max(p_end - sched_start, 1)
        warmup = min(int(cfg["warmup"]), max(sched_len // 4, 1))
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
                    fin = torch.isfinite(vf)
                    v_safe = torch.where(fin, vf, torch.zeros_like(vf))
                    w_safe = torch.where(fin, vf.new_full((), inv_accum), torch.zeros_like(vf))
                    if k in acc_m_t:
                        acc_m_t[k].add_(v_safe, alpha=inv_accum)
                        acc_c_t[k].add_(w_safe)
                    else:
                        acc_m_t[k] = v_safe * inv_accum
                        acc_c_t[k] = w_safe

            if enc_params:
                torch.nn.utils.clip_grad_norm_(enc_params, 1.0)
            if coarse_surf_params:
                torch.nn.utils.clip_grad_norm_(coarse_surf_params, 1.0)
            if refine_surf_params:
                torch.nn.utils.clip_grad_norm_(refine_surf_params, 1.0)
            opt.step()
            ema.update(model)
            acc_n += 1

            if step % int(cfg["log_every"]) == 0:
                if is_main:
                    dt = max(time.time() - t_log, 1e-3)
                    crops_s = (acc_n * int(cfg["batch"]) * accum * world_size) / dt
                    vram_g = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    avg_loss = float(acc_loss_t.item()) / max(acc_n, 1)
                    avg = {
                        k: (float(v.item()) / max(float(acc_c_t[k].item()), 1e-6))
                        if float(acc_c_t[k].item()) > 0.0
                        else 0.0
                        for k, v in acc_m_t.items()
                    }
                    print(
                        f"[IT {step:6d}] loss={avg_loss:.3f} gap={avg.get('sep_gap',0):.3f} "
                        f"iso={avg.get('isophase_mae',0):.3f} int={avg.get('int_phase_mae',0):.3f} cert={avg.get('pair_mae_cert',0):.3f} | "
                        f"err_n={avg.get('err_n',0):.2f} p50={avg.get('err_n_p50',0):.2f} "
                        f"reg={avg.get('reg_loss',0):.3f} | "
                        f"{crops_s:.2f} crops/s data={data_t/dt:.2f} vram={vram_g:.1f}G",
                        flush=True,
                    )
                t_log = time.time()
                data_t = 0.0
                acc_m_t.clear()
                acc_c_t.clear()
                acc_loss_t.zero_()
                acc_n = 0

            if step % int(cfg["val_every"]) == 0:
                if is_main:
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
                        residual_val_pass=bool(cfg.get("residual_val_pass", False)),
                        use_closest_point_fine=bool(cfg.get("use_closest_point_fine", True)),
                        tangent_weight=float(cfg.get("tangent_weight", 0.25)),
                        reg_weight=float(cfg.get("reg_weight", 0.20)),
                        fold_cos_thresh=float(cfg.get("fold_cos_thresh", 0.5)),
                        implicit_mono_weight=float(cfg.get("implicit_mono_weight", 12.0)),
                        implicit_delta_tv_weight=float(cfg.get("implicit_delta_tv_weight", 0.15)),
                        implicit_delta_mag_weight=float(cfg.get("implicit_delta_mag_weight", 0.05)),
                        implicit_band_int_weight=float(cfg.get("implicit_band_int_weight", 0.30)),
                    )
                    ema.restore(model, backup)
                    ext_tag = (
                        f"true={vm.get('err_true',0):.2f} kcol={vm.get('k_coll_rate',0):.3f} circR={vm.get('imp_circ_R',0):.2f} "
                        if model.surface_decoder_mode == "implicit_phase"
                        else ""
                    )
                    print(
                        f"[VAL {step:6d}] dice={vm.get('band_dice',0):.3f} gap={vm.get('sep_gap',0):.3f} "
                        f"iso={vm.get('isophase_mae',0):.3f} int={vm.get('int_phase_mae',0):.3f} cert_mae={vm.get('pair_mae_cert',0):.3f} | "
                        f"err_n={vm.get('err_n',0):.2f} {ext_tag}p50={vm.get('err_n_p50',0):.2f} "
                        f"p90={vm.get('err_n_p90',0):.2f} reg={vm.get('reg_loss',0):.3f} | "
                        f"w/cube={vm.get('avg_windings_cube',0):.1f} cov15={vm.get('band_coverage',0):.3f} "
                        f"gt_rec={vm.get('gt_recall',0):.3f} ov={vm.get('cube_overlap',0):.3f}",
                        flush=True,
                    )
                    with open(out_dir / "log.jsonl", "a") as lf:
                        lf.write(json.dumps({"kind": "val", "step": step, **vm}) + "\n")
                    sel_metric = (
                        vm.get("err_true", vm.get("err_n", 999.0))
                        if model.surface_decoder_mode == "implicit_phase"
                        else vm.get("err_n", 999.0)
                    )
                    if not math.isfinite(sel_metric):
                        sel_metric = 999.0
                    payload = {
                        "step": step,
                        "model": model.state_dict(),
                        "ema": {k: v.cpu() for k, v in ema.shadow.items()},
                        "opt": opt_sd,
                        "best_err_n": min(best_err_n, sel_metric),
                        "val": vm,
                        "cfg": cfg,
                    }
                    tmp = out_dir / "last.tmp.pt"
                    torch.save(payload, tmp)
                    tmp.rename(out_dir / "last.pt")
                    if sel_metric < best_err_n:
                        best_err_n = sel_metric
                        torch.save(payload, out_dir / "best.pt")
                    if step % int(cfg["ckpt_every"]) == 0:
                        torch.save(payload, out_dir / f"ckpt_{step:06d}.pt")
                if is_ddp:
                    dist.barrier()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
