"""Full-volume tiled Atlas v14 inference with overlapping blending and per-cube tifxyz export.

Produces, in the exact voxel coordinate space of the requested input pyramid level
(e.g. ``--volume-scale 2`` on a 2.4 um scan = 9.6 um):
  - ``fields.zarr/band``  : (D, H, W) uint8 probabilities [0..255], 0 outside genuine CT mask (ct == 0)
  - ``fields.zarr/Q``     : (5, D, H, W) float16 (or int8/float32) traceless symmetric orientation tensor
                            (Q_zz, Q_yy, Q_zy, Q_zx, Q_yx), full unmasked field inside ct > 0
  - ``fields.zarr/phase`` : (D, H, W) float32 (or float16) globally Z_2 sign-synced & offset-synced
                            continuous phase field, full unmasked field inside ct > 0
  - ``tifxyz/...``        : per-cube structured tifxyz surfaces for every integer wrap phi == k,
                            extracted via fold-safe multi-branch slice-contour tracking with a
                            ``band.tif`` confidence channel and ``meta.json`` metadata.

Architecture (bounded-RAM, multi-GPU, crash-resumable):
  Stage 1 (Multi-GPU, 1 process per GPU):
    - Discovers nonzero tiles via coarse pyramid level; orders tiles in 3D macro-blocks for locality.
    - Runs Atlas v14 (EMA weights, bf16, channels_last_3d, optional torch.compile) once per tile.
    - Streams raised-cosine tapered ``band`` & ``Q`` directly into output Zarr chunks via a
      bounded-RAM chunk accumulator (spilling only incomplete/shared boundary chunks compressed
      with vc_reader zstd and merging them at the end of Stage 1).
    - Saves compact per-tile ``phi_96_refined`` + ``band_96`` + ``fg_96`` (~1 MB zstd/tile;
      exact trilinear upsample reproduces ``phi_192`` identically with 8x less scratch).
    - Extracts per-cube ``tifxyz`` surfaces concurrently in a bounded CPU thread pool.
  Stage 2 (Out-of-core O(N) CPU graph sync):
    - Computes pairwise neighbor overlap edges via spatial grid lookup (never O(N^2)) with an LRU
      tile cache, runs Z_2 sign sync + robust Huber offset sync (with optional radial umbilicus
      branch cut for 360-deg scrolls), and computes one global circular phase alignment offset.
  Stage 3 (Out-of-core streaming phase blending):
    - Upsamples ``phi_96_refined`` -> ``phi_192``, applies global sign & offset (respecting branch
      cut side if enabled), blends with raised-cosine taper into ``fields.zarr/phase``, and masks
      strictly to input ``ct > 0``.

Example (PHerc Paris 4 2.4 um scan at /4 scale = 9.6 um):
    python -m vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume \\
        --volume s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr \\
        --volume-scale 2 \\
        --ckpt /path/to/best.pt \\
        --out /path/to/out_paris4_9p6um \\
        --gpus 0,1,2 --batch-size 2 --compile
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import shutil
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from vc_reader import tifxyz as vc_tifxyz
from vc_reader.reader import (
    MemoryCache,
    ZarrWriter,
    compress_bytes,
    create_group,
    decompress_bytes,
    open_zarr,
)
from vesuvius.neural_tracing.winding_models._robust_graph_solver import (
    solve_robust_graph_offsets,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    CT_NORM_MODES,
    AtlasV9Model,
    align_phase_circular_3d,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import (
    _raised_cosine_taper_3d,
    _segment_crosses_radial_branch_cut,
    _solve_z2_from_edges,
    _tile_overlap_slices,
    _weighted_huber_offset,
    extract_cube_sheet_surfaces,
)
from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d


_SPILL_CODEC = {"id": "blosc", "cname": "zstd", "clevel": 1, "shuffle": 1}
_PHASE_TILE_MAGIC = b"AP97"
_SPILL_FLD_MAGIC = b"AFL1"
_SPILL_PH2_MAGIC = b"AFL2"
_PHASE_CONSENSUS_TOL = 0.35
_Q_CHANNEL_NAMES = ("Q_zz", "Q_yy", "Q_zy", "Q_zx", "Q_yx")
TTA_MODES = ("none", "z_plus_side_2", "axis_up_3", "axis_up_3_median")
DEFAULT_TTA_MODE = "axis_up_3_median"
_PERM_Y_UP = (1, 2, 0)
_PERM_X_UP = (2, 0, 1)


@dataclass(frozen=True)
class TileSpec:
    idx: int
    grid_zyx: tuple[int, int, int]
    origin_zyx: tuple[int, int, int]
    valid_shape_zyx: tuple[int, int, int]


# ---------------------------------------------------------------------------
# 1) Model Loading & Tile Inference Helper
# ---------------------------------------------------------------------------


def load_atlas_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
    compile_model: bool = False,
    vit_attention_mode_override: str | None = None,
    ct_norm_override: str | None = None,
) -> tuple[AtlasV9Model, dict[str, Any]]:
    """Load any Atlas v9–v14 checkpoint (full or plane_axial_g2/g3) onto `device`."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(ck.get("cfg", {}))
    attn_mode = (
        str(vit_attention_mode_override)
        if vit_attention_mode_override is not None
        else str(cfg.get("vit_attention_mode", "full"))
    )
    # Legacy checkpoints saved before `ct_norm` existed were trained with all-voxel z-score.
    ct_norm = (
        str(ct_norm_override)
        if ct_norm_override is not None
        else str(cfg.get("ct_norm", "zscore"))
    )
    model = AtlasV9Model(
        init_backbone="none",
        pooled_phasor_grid=int(cfg.get("pooled_phasor_grid", 0)),
        pooled_phasor_max_turns=float(cfg.get("pooled_phasor_max_turns", 0.55)),
        vit_attention_mode=attn_mode,
        decoder_96_only=bool(cfg.get("decoder_96_only", False)),
        ct_norm=ct_norm,
        phase_snap_width=int(cfg.get("phase_snap_width", 0)),
        phase_snap_max_turns=float(cfg.get("phase_snap_max_turns", 0.3)),
        phase_snap_extra_dilations=tuple(cfg.get("phase_snap_extra_dilations", ())),
    ).to(device)

    raw_sd = ck.get("ema_model") if (use_ema and ck.get("ema_model")) else ck.get("model", ck)
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in raw_sd.items()}
    model.load_state_dict(sd, strict=True)
    if device.type == "cuda" and bool(cfg.get("channels_last_3d", True)):
        model.enable_channels_last_3d()
    model.eval()
    if compile_model and device.type == "cuda":
        model = torch.compile(model)
    meta = {
        "step": int(ck.get("step", -1)),
        "vit_attention_mode": attn_mode,
        "pooled_phasor_grid": int(cfg.get("pooled_phasor_grid", 0)),
        "side": int(cfg.get("side", 192)),
        "ct_norm": ct_norm,
    }
    return model, meta


def _q5_to_mat(q5: torch.Tensor) -> torch.Tensor:
    """Unpack `(5, D, H, W)` traceless symmetric `[Q_zz, Q_yy, Q_zy, Q_zx, Q_yx]` to `(3, 3, D, H, W)`."""
    qzz, qyy, qzy, qzx, qyx = q5[0], q5[1], q5[2], q5[3], q5[4]
    qxx = -(qzz + qyy)
    r0 = torch.stack((qzz, qzy, qzx), dim=0)
    r1 = torch.stack((qzy, qyy, qyx), dim=0)
    r2 = torch.stack((qzx, qyx, qxx), dim=0)
    return torch.stack((r0, r1, r2), dim=0)


def _mat_to_q5(m: torch.Tensor) -> torch.Tensor:
    """Pack `(3, 3, D, H, W)` symmetric traceless tensor to `(5, D, H, W)`."""
    return torch.stack((m[0, 0], m[1, 1], m[0, 1], m[0, 2], m[1, 2]), dim=0)


def _apply_perm_3d(x: torch.Tensor, perm: tuple[int, int, int]) -> torch.Tensor:
    """Permute the trailing 3 spatial axes `(D, H, W)` by `perm`."""
    lead = x.ndim - 3
    return x.permute(*range(lead), *(lead + a for a in perm)).contiguous()


def _inv_perm_3d(y: torch.Tensor, perm: tuple[int, int, int]) -> torch.Tensor:
    """Spatial inverse of `_apply_perm_3d`."""
    inv_p = [0, 0, 0]
    for new_ax, old_ax in enumerate(perm):
        inv_p[old_ax] = new_ax
    lead = y.ndim - 3
    return y.permute(*range(lead), *(lead + a for a in inv_p)).contiguous()


def _inv_q5_perm(q5_g: torch.Tensor, perm: tuple[int, int, int]) -> torch.Tensor:
    """Invert spatial permutation and tensor conjugation on `(5, D, H, W)` orientation tensor `Q`."""
    q5_sp = _inv_perm_3d(q5_g.float(), perm)
    m = _q5_to_mat(q5_sp)
    r = torch.zeros((3, 3), dtype=torch.float32, device=q5_g.device)
    for new_ax, old_ax in enumerate(perm):
        r[new_ax, old_ax] = 1.0
    m_old = torch.einsum("ai,abzyx,bj->ijzyx", r, m, r)
    return _mat_to_q5(m_old)


def _dominant_normal_from_q(q5: torch.Tensor, bp: torch.Tensor) -> tuple[float, float, float]:
    """Principal sheet normal `(nz, ny, nx)` from a single tile's `Q` (`5, S, S, S`) and `bp` (`S, S, S`)."""
    mask = bp > 0.40
    if int(mask.sum()) < 200:
        mask = bp > 0.20
    if int(mask.sum()) < 16:
        mask = torch.ones_like(bp, dtype=torch.bool)
    m_mean = _q5_to_mat(q5.float())[:, :, mask].mean(dim=2)
    _, evecs = torch.linalg.eigh(m_mean)
    n = evecs[:, -1]
    return float(n[0].item()), float(n[1].item()), float(n[2].item())


def _select_side_perm(q5: torch.Tensor, bp: torch.Tensor) -> tuple[int, int, int]:
    """Choose the clearest side/edge-on axis (`Y`-up or `X`-up) with smallest `|n|` component."""
    _, ny, nx = _dominant_normal_from_q(q5, bp)
    return _PERM_Y_UP if abs(ny) < abs(nx) else _PERM_X_UP


def _view_circ_r(phi: torch.Tensor, bp: torch.Tensor) -> float:
    """Band-weighted circular resultant length `R` of a single tile's `(S, S, S)` phase field."""
    w = bp.clamp_min(0.0)
    ws = w.sum().clamp_min(1e-6)
    ang = 2.0 * math.pi * phi
    return float(torch.hypot((w * torch.cos(ang)).sum() / ws, (w * torch.sin(ang)).sum() / ws).item())


def _align_phase_view_to_ref(
    phi_v: torch.Tensor,
    phi_ref: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, float, float]:
    """Align sign `s in {+1, -1}` and integer shift `c` of `(S, S, S)` `phi_v` to `phi_ref` on `mask`."""
    p0 = phi_ref[mask]
    pv = phi_v[mask]
    best = (1e9, 1.0, 0.0)
    for sgn in (1.0, -1.0):
        df = p0 - sgn * pv
        c = float(round(float(torch.median(df).item())))
        err = float(torch.median((df - c).abs()).item())
        if err < best[0]:
            best = (err, sgn, c)
    _, sgn, c = best
    return sgn * phi_v + c, sgn, c


def _fuse_tta_views_single(
    phis: list[torch.Tensor],
    bps: list[torch.Tensor],
    qs: list[torch.Tensor],
    *,
    median_phase: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Average band and Q, then fuse phase after sign and whole-turn alignment.

    Take the middle of three aligned values for median fusion. The older modes
    average the largest group within 0.35 turns of one of the views.
    """
    n = len(phis)
    if median_phase and n != 3:
        raise ValueError("Median phase fusion requires three views")
    if n == 1:
        return bps[0], qs[0], phis[0]

    bp_avg = torch.stack(bps, dim=0).mean(dim=0)
    q_avg = torch.stack(qs, dim=0).mean(dim=0)

    # Pick medoid view on a subsampled high-band mask + circ_R quality score
    step = max(1, min(4, int(bp_avg.shape[0]) // 8))
    m_sub = bp_avg[::step, ::step, ::step] > 0.35
    if int(m_sub.sum()) < 64:
        m_sub = torch.ones_like(m_sub, dtype=torch.bool)
    p_subs = [p[::step, ::step, ::step][m_sub] for p in phis]
    circ_rs = [_view_circ_r(p, b) for p, b in zip(phis, bps)]
    scores = []
    for i in range(n):
        tot_d = 0.0
        for j in range(n):
            if i == j:
                continue
            best_d = 1e9
            for sgn in (1.0, -1.0):
                df = p_subs[i] - sgn * p_subs[j]
                c = float(round(float(torch.median(df).item())))
                d = float((df - c).abs().clamp_max(1.0).mean().item())
                if d < best_d:
                    best_d = d
            tot_d += best_d
        scores.append(tot_d / max(n - 1, 1) - 0.15 * circ_rs[i])
    med_idx = int(min(range(n), key=lambda i: scores[i]))

    order = [med_idx] + sorted([i for i in range(n) if i != med_idx], key=lambda i: scores[i])
    ref_p = phis[med_idx]
    ref_b = bps[med_idx]
    al_p: list[torch.Tensor] = []
    for idx_v in order:
        if idx_v == med_idx:
            al_p.append(ref_p)
        else:
            m = (ref_b > 0.35) & (bps[idx_v] > 0.35)
            if int(m.sum()) < 200:
                m = torch.ones_like(ref_b, dtype=torch.bool)
            p_al, _, _ = _align_phase_view_to_ref(phis[idx_v], ref_p, m)
            al_p.append(p_al)

    P = torch.stack(al_p, dim=0)  # (N, S, S, S)
    if median_phase:
        # A majority can change sides of k on a grid edge only if an input
        # crosses k on that edge in the same direction.
        return bp_avg, q_avg, P.median(dim=0).values

    best_cnt = torch.full(P.shape[1:], -1, dtype=torch.int32, device=P.device)
    best_idx = torch.zeros(P.shape[1:], dtype=torch.long, device=P.device)
    for i in range(n):
        cnt = ((P - P[i : i + 1]).abs() < 0.35).sum(dim=0, dtype=torch.int32)
        better = cnt > best_cnt
        best_cnt = torch.where(better, cnt, best_cnt)
        best_idx = torch.where(better, torch.full_like(best_idx, i), best_idx)

    anchor = torch.gather(P, 0, best_idx[None])[0]
    in_f = ((P - anchor[None]).abs() < 0.35).float()
    phi_fused = (P * in_f).sum(dim=0) / in_f.sum(dim=0).clamp_min(1.0)
    return bp_avg, q_avg, phi_fused


def _extract_view_fields(
    out: dict[str, torch.Tensor],
    side: int,
    *,
    need_phi_192: bool,
    align_phi_192: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Decode `(band_p, Q, phi_192, phi_96_ref)` from a single model forward dict."""
    band_p = out["band"].float().sigmoid()[:, 0]  # (B, S, S, S)
    Q = out["Q"].float()  # (B, 5, S, S, S)
    if "base_96" in out and "phasor_delta_96" in out:
        phi_96_ref = (out["base_96"].float() + out["phasor_delta_96"].float())[:, 0]
        if "snap_192" in out:  # the sheet snap head corrects phi_192 only: carry its correction into the 96^3 phase
            phi_96_ref = phi_96_ref + torch.nn.functional.avg_pool3d(out["snap_192"].float(), 2, 2)[:, 0]
        phi_192 = out["phi_192"].float()[:, 0] if need_phi_192 else None
    elif "phi_192" in out:
        phi_192 = out["phi_192"].float()[:, 0]
        phi_96_ref = torch.nn.functional.avg_pool3d(phi_192[:, None], 2, 2)[:, 0]
    else:
        phi_96_raw = out["phi_96"].float()
        phi_up = trilinear_upsample_3d(phi_96_raw, (side, side, side))
        phi_al, c_cube, _ = align_phase_circular_3d(phi_up, band_p[:, None])
        phi_192 = phi_al[:, 0] if need_phi_192 else None
        phi_96_ref = (phi_96_raw - c_cube.view(-1, 1, 1, 1, 1))[:, 0]

    if align_phi_192 and phi_192 is not None:
        phi_al, _, _ = align_phase_circular_3d(phi_192[:, None], band_p[:, None])
        phi_192 = phi_al[:, 0]
    return band_p, Q, phi_192, phi_96_ref


@torch.no_grad()
def predict_tile_batch(
    model: torch.nn.Module,
    ct_batch: np.ndarray,
    device: torch.device,
    *,
    use_bf16: bool = True,
    q_half_res: bool = False,
    emit_tifxyz: bool = True,
    tta: str = "none",
) -> dict[str, np.ndarray | None]:
    """Run Atlas model on `(B, S, S, S)` raw CT batch (`uint8`/`uint16`/`float32`) with GPU-side downsampling.

    Normalization is performed identically to training inside `AtlasV9Model.forward` via
    `vc_reader.transforms.Normalize` (no `/255` prescaling or `>> 8` bit truncation).

    `tta` selects test-time augmentation:
      - ``"none"``: single native view (default for low-level single-pass callers).
      - ``"z_plus_side_2"``: native `+Z`-up view + whichever of `Y`-up / `X`-up has the smallest
        predicted sheet-normal component (clearest side/edge-on view), fused with medoid-inlier
        consensus.
      - ``"axis_up_3"``: all 3 cyclic axis-up views (`Z`, `Y`, `X`), fused with medoid-inlier consensus.
      - ``"axis_up_3_median"``: same three aligned views with voxelwise median phase (full-volume default).
    """
    if str(tta) not in TTA_MODES:
        raise ValueError(f"Unsupported tta={tta!r}; expected one of {TTA_MODES}")

    side = int(ct_batch.shape[-1])
    x_raw = torch.from_numpy(np.ascontiguousarray(ct_batch)).to(device=device, non_blocking=True)
    if x_raw.dtype not in (torch.uint8, torch.float32):
        x_raw = x_raw.float()
    fg = (x_raw > 0).float()  # (B, S, S, S)
    x = x_raw.unsqueeze(1)

    amp_enabled = bool(use_bf16 and device.type == "cuda")
    if tta == "none":
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = model(x)
        band_p, Q, phi_192, phi_96_ref = _extract_view_fields(
            out, side, need_phi_192=emit_tifxyz, align_phi_192=False
        )
    else:
        bsz = int(x.shape[0])
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out0 = model(x)
        bp0, q0, p192_0, _ = _extract_view_fields(out0, side, need_phi_192=True, align_phi_192=True)
        assert p192_0 is not None

        if tta == "z_plus_side_2":
            perms = [_select_side_perm(q0[bi], bp0[bi]) for bi in range(bsz)]
            x_side = torch.stack([_apply_perm_3d(x[bi], perms[bi]) for bi in range(bsz)], dim=0)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out1 = model(x_side)
            bp1, q1, p192_1, _ = _extract_view_fields(out1, side, need_phi_192=True, align_phi_192=True)
            assert p192_1 is not None

            bp_fused_list, q_fused_list, p192_fused_list = [], [], []
            for bi in range(bsz):
                pm = perms[bi]
                bp_f, q_f, p_f = _fuse_tta_views_single(
                    [p192_0[bi], _inv_perm_3d(p192_1[bi], pm)],
                    [bp0[bi], _inv_perm_3d(bp1[bi], pm)],
                    [q0[bi], _inv_q5_perm(q1[bi], pm)],
                )
                bp_fused_list.append(bp_f)
                q_fused_list.append(q_f)
                p192_fused_list.append(p_f)
        else:  # Both three-view modes share the same predictions and alignment.
            x_y = _apply_perm_3d(x, _PERM_Y_UP)
            x_x = _apply_perm_3d(x, _PERM_X_UP)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out_y = model(x_y)
                out_x = model(x_x)
            bp_y, q_y, p192_y, _ = _extract_view_fields(out_y, side, need_phi_192=True, align_phi_192=True)
            bp_x, q_x, p192_x, _ = _extract_view_fields(out_x, side, need_phi_192=True, align_phi_192=True)
            assert p192_y is not None and p192_x is not None

            bp_fused_list, q_fused_list, p192_fused_list = [], [], []
            for bi in range(bsz):
                bp_f, q_f, p_f = _fuse_tta_views_single(
                    [p192_0[bi], _inv_perm_3d(p192_y[bi], _PERM_Y_UP), _inv_perm_3d(p192_x[bi], _PERM_X_UP)],
                    [bp0[bi], _inv_perm_3d(bp_y[bi], _PERM_Y_UP), _inv_perm_3d(bp_x[bi], _PERM_X_UP)],
                    [q0[bi], _inv_q5_perm(q_y[bi], _PERM_Y_UP), _inv_q5_perm(q_x[bi], _PERM_X_UP)],
                    median_phase=tta == "axis_up_3_median",
                )
                bp_fused_list.append(bp_f)
                q_fused_list.append(q_f)
                p192_fused_list.append(p_f)

        band_p = torch.stack(bp_fused_list, dim=0)
        Q = torch.stack(q_fused_list, dim=0)
        phi_192_full = torch.stack(p192_fused_list, dim=0)
        phi_96_ref = torch.nn.functional.avg_pool3d(phi_192_full[:, None], 2, 2)[:, 0]
        phi_192 = phi_192_full if emit_tifxyz else None

    # GPU-side compact projections
    bp_u8 = (band_p * 255.0).round().clamp(0.0, 255.0).to(torch.uint8)
    bp_96_u8 = (
        (torch.nn.functional.avg_pool3d(band_p[:, None], 2, 2)[:, 0] * 255.0)
        .round()
        .clamp(0.0, 255.0)
        .to(torch.uint8)
    )
    fg_cnt_96 = torch.nn.functional.avg_pool3d(fg[:, None], 2, 2)  # (B, 1, S/2, S/2, S/2) in [0..1]
    fg_96 = fg_cnt_96[:, 0] > 0.0
    if q_half_res:
        q_out_t = (
            torch.nn.functional.avg_pool3d(Q * fg[:, None], 2, 2) / fg_cnt_96.clamp_min(1e-6)
        )
    else:
        q_out_t = Q

    return {
        "band_u8": bp_u8.cpu().numpy(),
        "band_96_u8": bp_96_u8.cpu().numpy(),
        "fg_96": fg_96.cpu().numpy(),
        "Q": q_out_t.cpu().numpy().astype(np.float32, copy=False),
        "phi_96": phi_96_ref.cpu().numpy().astype(np.float32, copy=False),
        "phi_192_f16": phi_192.to(torch.float16).cpu().numpy() if (emit_tifxyz and phi_192 is not None) else None,
    }


# ---------------------------------------------------------------------------
# 2) Tile Grid Construction & Fast Coarse Foreground Discovery
# ---------------------------------------------------------------------------


def _axis_origins(lo: int, hi: int, side: int, stride: int) -> list[int]:
    if hi <= lo:
        return []
    if hi - lo <= side:
        return [lo]
    pts = list(range(lo, hi - side + 1, stride))
    last = hi - side
    if pts[-1] < last:
        # Keep identical parity to `lo` when stride is even so half-res 96^3 overlap slices align exactly
        if stride % 2 == 0 and ((last - lo) % 2 == 1):
            last = last + 1
        if last < hi and last > pts[-1]:
            pts.append(last)
    return pts


def _probe_coarse_foreground_mask(
    volume_location: str,
    volume_scale: int,
    vol_shape: tuple[int, int, int],
    bbox_zyx: tuple[int, int, int, int, int, int],
    *,
    cache_dir: str | None = None,
    cache_writes: bool = False,
) -> tuple[np.ndarray, int] | None:
    """Try opening a coarser Zarr pyramid level to skip 100%-masked empty tiles instantaneously."""
    z0, y0, x0, z1, y1, x1 = bbox_zyx
    for extra in (4, 3, 2, 1):
        coarse_lvl = volume_scale + extra
        try:
            cr = open_zarr(
                volume_location,
                level=coarse_lvl,
                cache_dir=cache_dir,
                cache_writes=cache_writes,
                threads=4,
                connections=8,
            )
            scale_factor = 1 << extra
            cd, ch, cw = (int(v) for v in cr.shape[:3])
            cz0 = max(0, z0 // scale_factor)
            cy0 = max(0, y0 // scale_factor)
            cx0 = max(0, x0 // scale_factor)
            cz1 = min(cd, int(math.ceil(z1 / scale_factor)))
            cy1 = min(ch, int(math.ceil(y1 / scale_factor)))
            cx1 = min(cw, int(math.ceil(x1 / scale_factor)))
            if cz1 <= cz0 or cy1 <= cy0 or cx1 <= cx0:
                continue
            # Guard against excessive RAM (> 3 GB uint8)
            if (cz1 - cz0) * (cy1 - cy0) * (cx1 - cx0) > 3_000_000_000:
                continue
            arr = np.asarray(cr[cz0:cz1, cy0:cy1, cx0:cx1])
            return (arr > 0), scale_factor
        except Exception:
            continue
    return None


def build_tile_specs(
    vol_shape: tuple[int, int, int],
    bbox_zyx: tuple[int, int, int, int, int, int],
    *,
    side: int = 192,
    stride: int = 154,
    chunk_size: int = 128,
    coarse_fg: tuple[np.ndarray, int] | None = None,
) -> list[TileSpec]:
    """Enumerate all foreground tiles in 3D macro-block locality order."""
    z0, y0, x0, z1, y1, x1 = bbox_zyx
    zs = _axis_origins(z0, z1, side, stride)
    ys = _axis_origins(y0, y1, side, stride)
    xs = _axis_origins(x0, x1, side, stride)

    candidates: list[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = []
    macro = max(chunk_size * 2, side)

    for iz, oz in enumerate(zs):
        vd = min(side, vol_shape[0] - oz)
        for iy, oy in enumerate(ys):
            vh = min(side, vol_shape[1] - oy)
            for ix, ox in enumerate(xs):
                vw = min(side, vol_shape[2] - ox)
                if coarse_fg is not None:
                    fg_arr, sf = coarse_fg
                    cz_lo = max(0, (oz - z0) // sf)
                    cy_lo = max(0, (oy - y0) // sf)
                    cx_lo = max(0, (ox - x0) // sf)
                    cz_hi = min(fg_arr.shape[0], int(math.ceil((oz + vd - z0) / sf)))
                    cy_hi = min(fg_arr.shape[1], int(math.ceil((oy + vh - y0) / sf)))
                    cx_hi = min(fg_arr.shape[2], int(math.ceil((ox + vw - x0) / sf)))
                    if cz_hi > cz_lo and cy_hi > cy_lo and cx_hi > cx_lo:
                        if not fg_arr[cz_lo:cz_hi, cy_lo:cy_hi, cx_lo:cx_hi].any():
                            continue
                candidates.append(((iz, iy, ix), (oz, oy, ox), (vd, vh, vw)))

    # Sort by 3D macro-block (2*chunk_size)^3 for high cache/chunk locality and minimal spill
    candidates.sort(
        key=lambda item: (
            item[1][0] // macro,
            item[1][1] // macro,
            item[1][2] // macro,
            item[0][0],
            item[0][1],
            item[0][2],
        )
    )
    return [
        TileSpec(idx=i, grid_zyx=g, origin_zyx=o, valid_shape_zyx=vs)
        for i, (g, o, vs) in enumerate(candidates)
    ]


# ---------------------------------------------------------------------------
# 3) Compact Scratch Serialization (Phase Tiles & Chunk Spill Partials)
# ---------------------------------------------------------------------------


def _save_phase_tile(
    path: Path,
    phi_96: np.ndarray,
    band_96: np.ndarray,
    fg_96: np.ndarray,
) -> None:
    """Write compact zstd-compressed 96^3 phase/band/fg tile atomically (15-bit per-tile range -> <5e-4 wrap err)."""
    p32 = np.ascontiguousarray(phi_96, dtype=np.float32)
    p_mean = float(p32.mean())
    p_span = max(float(np.abs(p32 - p_mean).max()), 1e-3)
    inv_scale = p_span / 32760.0
    q16 = np.clip(np.rint((p32 - p_mean) / inv_scale), -32760, 32760).astype(np.int16)
    bu8 = np.ascontiguousarray(band_96, dtype=np.uint8)
    fu8 = np.ascontiguousarray(fg_96, dtype=np.uint8)
    d, h, w = (int(v) for v in p32.shape)
    c_p = compress_bytes(q16, _SPILL_CODEC, itemsize=2)
    c_b = compress_bytes(bu8, _SPILL_CODEC, itemsize=1)
    c_f = compress_bytes(fu8, _SPILL_CODEC, itemsize=1)
    hdr = struct.pack("<4sIIIffQQQ", _PHASE_TILE_MAGIC, d, h, w, p_mean, inv_scale, len(c_p), len(c_b), len(c_f))
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(c_p)
        f.write(c_b)
        f.write(c_f)
    os.replace(tmp, path)


def _load_phase_tile(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read compact 96^3 `(phi_96 float32, band_96 float32 [0,1], fg_96 bool)`."""
    with open(path, "rb") as f:
        hdr = f.read(48)
        magic, d, h, w, p_mean, inv_scale, lp, lb, lf = struct.unpack("<4sIIIffQQQ", hdr)
        if magic != _PHASE_TILE_MAGIC:
            raise RuntimeError(f"Corrupt phase tile header in {path}")
        cp = f.read(lp)
        cb = f.read(lb)
        cf = f.read(lf)
    n = d * h * w
    q16 = np.frombuffer(decompress_bytes(cp, _SPILL_CODEC, n * 2), dtype=np.int16).reshape(d, h, w)
    p32 = (q16.astype(np.float32) * float(inv_scale) + float(p_mean))
    bu8 = np.frombuffer(decompress_bytes(cb, _SPILL_CODEC, n), dtype=np.uint8).reshape(d, h, w)
    fu8 = np.frombuffer(decompress_bytes(cf, _SPILL_CODEC, n), dtype=np.uint8).reshape(d, h, w)
    return p32, (bu8.astype(np.float32) / 255.0), (fu8 > 0)


def _accumulate_phase_consensus_2slot(
    num1: np.ndarray,
    w1: np.ndarray,
    num2: np.ndarray,
    w2: np.ndarray,
    val: np.ndarray,
    wt: np.ndarray,
    *,
    tol: float = _PHASE_CONSENSUS_TOL,
) -> None:
    """Streaming 2-cluster weighted inlier-consensus phase accumulator (in-place).

    Where overlapping tiles agree within `tol` wraps, all weight lands in slot 1 (identical
    to raised-cosine linear blending). Where tiles split across a crack (`k` vs `k+1`),
    they accumulate in separate slots so finalization selects the higher-weight cluster
    instead of smearing into a half-wrap `k+0.5` artifact.
    """
    pos = wt > 0.0
    if not pos.any():
        return
    has1 = w1 > 0.0
    has2 = w2 > 0.0
    m1 = np.divide(num1, w1, out=np.zeros_like(num1), where=has1)
    to1 = pos & ((~has1) | (np.abs(val - m1) < tol))
    rem = pos & (~to1)
    if to1.any():
        num1[to1] += val[to1] * wt[to1]
        w1[to1] += wt[to1]
    if not rem.any():
        return
    m2 = np.divide(num2, w2, out=np.zeros_like(num2), where=has2)
    to2 = rem & ((~has2) | (np.abs(val - m2) < tol))
    if to2.any():
        num2[to2] += val[to2] * wt[to2]
        w2[to2] += wt[to2]
    rem3 = rem & (~to2)
    if rem3.any():
        rep1 = rem3 & (w1 <= w2) & (wt > w1)
        rep2 = rem3 & (w2 < w1) & (wt > w2)
        if rep1.any():
            num1[rep1] = val[rep1] * wt[rep1]
            w1[rep1] = wt[rep1]
        if rep2.any():
            num2[rep2] = val[rep2] * wt[rep2]
            w2[rep2] = wt[rep2]


def _resolve_phase_consensus_2slot(
    num1: np.ndarray,
    w1: np.ndarray,
    num2: np.ndarray,
    w2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the higher-weight consensus cluster at every voxel."""
    use2 = w2 > w1
    if not use2.any():
        return num1, w1
    return np.where(use2, num2, num1), np.where(use2, w2, w1)


def _save_field_spill(
    path: Path,
    num: np.ndarray,
    w_den: np.ndarray,
    fg_mask: np.ndarray,
    num2: np.ndarray | None = None,
    w_den2: np.ndarray | None = None,
) -> None:
    """Write a zstd-compressed partial chunk `(num, w_den, fg[, num2, w_den2])`."""
    n32 = np.ascontiguousarray(num, dtype=np.float32)
    w32 = np.ascontiguousarray(w_den, dtype=np.float32)
    f8 = np.ascontiguousarray(fg_mask, dtype=np.uint8)
    if n32.ndim == 4:
        c, d, h, w = (int(v) for v in n32.shape)
    else:
        c = 0
        d, h, w = (int(v) for v in n32.shape)
    cn = compress_bytes(n32, _SPILL_CODEC, itemsize=4)
    cw = compress_bytes(w32, _SPILL_CODEC, itemsize=4)
    cf = compress_bytes(f8, _SPILL_CODEC, itemsize=1)
    tmp = path.with_suffix(".tmp")
    if num2 is not None and w_den2 is not None:
        n2_32 = np.ascontiguousarray(num2, dtype=np.float32)
        w2_32 = np.ascontiguousarray(w_den2, dtype=np.float32)
        cn2 = compress_bytes(n2_32, _SPILL_CODEC, itemsize=4)
        cw2 = compress_bytes(w2_32, _SPILL_CODEC, itemsize=4)
        hdr = struct.pack(
            "<4sIIIIQQQQQ", _SPILL_PH2_MAGIC, c, d, h, w, len(cn), len(cw), len(cf), len(cn2), len(cw2)
        )
        with open(tmp, "wb") as f:
            f.write(hdr)
            f.write(cn)
            f.write(cw)
            f.write(cf)
            f.write(cn2)
            f.write(cw2)
    else:
        hdr = struct.pack("<4sIIIIQQQ", _SPILL_FLD_MAGIC, c, d, h, w, len(cn), len(cw), len(cf))
        with open(tmp, "wb") as f:
            f.write(hdr)
            f.write(cn)
            f.write(cw)
            f.write(cf)
    os.replace(tmp, path)


def _load_field_spill(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic == _SPILL_FLD_MAGIC:
            c, d, h, w, ln, lw, lf = struct.unpack("<IIIIQQQ", f.read(40))
            cn = f.read(ln)
            cw = f.read(lw)
            cf = f.read(lf)
            cn2 = cw2 = None
        elif magic == _SPILL_PH2_MAGIC:
            c, d, h, w, ln, lw, lf, ln2, lw2 = struct.unpack("<IIIIQQQQQ", f.read(56))
            cn = f.read(ln)
            cw = f.read(lw)
            cf = f.read(lf)
            cn2 = f.read(ln2)
            cw2 = f.read(lw2)
        else:
            raise RuntimeError(f"Corrupt field spill header in {path}")
    n = d * h * w
    n_elems = (c * n) if c > 0 else n
    n_shape = (c, d, h, w) if c > 0 else (d, h, w)
    n32 = np.frombuffer(decompress_bytes(cn, _SPILL_CODEC, n_elems * 4), dtype=np.float32).reshape(n_shape).copy()
    w32 = np.frombuffer(decompress_bytes(cw, _SPILL_CODEC, n * 4), dtype=np.float32).reshape(d, h, w).copy()
    f8 = np.frombuffer(decompress_bytes(cf, _SPILL_CODEC, n), dtype=np.uint8).reshape(d, h, w) > 0
    if cn2 is not None and cw2 is not None:
        n2_32 = np.frombuffer(decompress_bytes(cn2, _SPILL_CODEC, n * 4), dtype=np.float32).reshape(d, h, w).copy()
        w2_32 = np.frombuffer(decompress_bytes(cw2, _SPILL_CODEC, n * 4), dtype=np.float32).reshape(d, h, w).copy()
        return n32, w32, f8, n2_32, w2_32
    return n32, w32, f8, None, None


# ---------------------------------------------------------------------------
# 4) Bounded-RAM Chunk Accumulators (Band+Q and Phase)
# ---------------------------------------------------------------------------


def _chunks_touched_by_tile(
    origin_zyx: tuple[int, int, int],
    valid_shape_zyx: tuple[int, int, int],
    chunk_size: int,
) -> list[tuple[int, int, int]]:
    ranges = [
        range(origin_zyx[a] // chunk_size, (origin_zyx[a] + valid_shape_zyx[a] - 1) // chunk_size + 1)
        for a in range(3)
    ]
    return [(cz, cy, cx) for cz in ranges[0] for cy in ranges[1] for cx in ranges[2]]


def _chunk_bounds(
    ckey: tuple[int, int, int],
    vol_shape: tuple[int, int, int],
    chunk_size: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    lo = tuple(ckey[a] * chunk_size for a in range(3))
    hi = tuple(min(vol_shape[a], lo[a] + chunk_size) for a in range(3))
    return lo, hi


def _encode_q_chunk(q_f32: np.ndarray, q_dtype: str) -> np.ndarray:
    if q_dtype == "float16":
        return q_f32.astype(np.float16)
    if q_dtype == "int8":
        return np.clip(np.rint(np.clip(q_f32, -1.0, 1.0) * 127.0), -127, 127).astype(np.int8)
    return q_f32.astype(np.float32)


def _finalize_and_write_band_chunk(
    ckey: tuple[int, int, int],
    out_shape: tuple[int, int, int],
    chunk_size: int,
    band_num: np.ndarray,
    w_den: np.ndarray,
    fg_mask: np.ndarray,
    z_band: ZarrWriter,
) -> None:
    valid = fg_mask & (w_den > 0.0)
    if not valid.any():
        return
    lo, hi = _chunk_bounds(ckey, out_shape, chunk_size)
    sl3 = tuple(slice(lo[a], hi[a]) for a in range(3))
    band_u8 = np.zeros(band_num.shape, dtype=np.uint8)
    band_u8[valid] = np.clip(np.rint(band_num[valid] / w_den[valid]), 0.0, 255.0).astype(np.uint8)
    z_band[sl3] = band_u8


def _finalize_and_write_q_chunk(
    ckey: tuple[int, int, int],
    out_shape: tuple[int, int, int],
    chunk_size: int,
    q_num: np.ndarray,
    w_den: np.ndarray,
    fg_mask: np.ndarray,
    z_q: ZarrWriter,
    q_dtype: str,
) -> None:
    valid = fg_mask & (w_den > 0.0)
    if not valid.any():
        return
    lo, hi = _chunk_bounds(ckey, out_shape, chunk_size)
    sl3 = tuple(slice(lo[a], hi[a]) for a in range(3))
    q_f32 = np.zeros_like(q_num, dtype=np.float32)
    q_f32[:, valid] = q_num[:, valid] / w_den[None, valid]
    z_q[(slice(None), *sl3)] = _encode_q_chunk(q_f32, q_dtype)


class BoundedFieldAccumulator:
    """Bounded-RAM chunk accumulator for scalar `(D,H,W)` or vector `(C,D,H,W)` fields with zstd spilling."""

    def __init__(
        self,
        *,
        out_shape: tuple[int, int, int],
        chunk_size: int,
        channels: int,
        remaining_local: dict[tuple[int, int, int], int],
        shared_chunks: set[tuple[int, int, int]],
        finalize_fn: Callable[[tuple[int, int, int], np.ndarray, np.ndarray, np.ndarray], None],
        spill_dir: Path,
        spill_ext: str,
        worker_id: int,
        max_ram_chunks: int = 48,
        consensus_phase_tol: float | None = None,
    ):
        self.out_shape = out_shape
        self.chunk_size = int(chunk_size)
        self.channels = int(channels)  # 0 for scalar (D,H,W), >0 for (C,D,H,W)
        self.remaining_local = dict(remaining_local)
        self.shared_chunks = set(shared_chunks)
        self.finalize_fn = finalize_fn
        self.spill_dir = spill_dir
        self.spill_ext = str(spill_ext)
        self.worker_id = int(worker_id)
        self.max_ram_chunks = max(1, int(max_ram_chunks))
        self.consensus_phase_tol = float(consensus_phase_tol) if consensus_phase_tol is not None else None
        if self.consensus_phase_tol is not None and self.channels != 0:
            raise ValueError("consensus_phase_tol is only supported for scalar phase fields (channels=0)")
        self._active: OrderedDict[tuple[int, int, int], list[np.ndarray]] = OrderedDict()
        self._spilled_once: set[tuple[int, int, int]] = set()
        self._spill_seq = 0
        self.n_direct_writes = 0
        self.n_spills = 0

    def _spill_chunk(self, ckey: tuple[int, int, int], bufs: list[np.ndarray]) -> None:
        self._spill_seq += 1
        cz, cy, cx = ckey
        out_p = self.spill_dir / f"c_{cz:04d}_{cy:04d}_{cx:04d}.w{self.worker_id}_{self._spill_seq:06d}.{self.spill_ext}"
        if self.consensus_phase_tol is not None:
            _save_field_spill(out_p, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4])
        else:
            _save_field_spill(out_p, bufs[0], bufs[1], bufs[2])
        self._spilled_once.add(ckey)
        self.n_spills += 1

    def _finish_if_ready(self, ckey: tuple[int, int, int]) -> None:
        rem = self.remaining_local.get(ckey, 1) - 1
        self.remaining_local[ckey] = rem
        if rem <= 0 and ckey in self._active:
            bufs_done = self._active.pop(ckey)
            if (ckey not in self.shared_chunks) and (ckey not in self._spilled_once):
                if self.consensus_phase_tol is not None:
                    p_num, w_den = _resolve_phase_consensus_2slot(bufs_done[0], bufs_done[1], bufs_done[3], bufs_done[4])
                    self.finalize_fn(ckey, p_num, w_den, bufs_done[2])
                else:
                    self.finalize_fn(ckey, bufs_done[0], bufs_done[1], bufs_done[2])
                self.n_direct_writes += 1
            else:
                self._spill_chunk(ckey, bufs_done)

    def skip_tile(self, origin_zyx: tuple[int, int, int], valid_shape_zyx: tuple[int, int, int]) -> None:
        for ckey in _chunks_touched_by_tile(origin_zyx, valid_shape_zyx, self.chunk_size):
            self._finish_if_ready(ckey)

    def add_tile(
        self,
        origin_zyx: tuple[int, int, int],
        valid_shape_zyx: tuple[int, int, int],
        values: np.ndarray,
        fg_mask: np.ndarray,
        taper: np.ndarray,
    ) -> None:
        vd, vh, vw = valid_shape_zyx
        fg_v = fg_mask[:vd, :vh, :vw]
        w_v = taper[:vd, :vh, :vw] * fg_v.astype(np.float32)
        val_v = values[:, :vd, :vh, :vw] if self.channels > 0 else values[:vd, :vh, :vw]

        for ckey in _chunks_touched_by_tile(origin_zyx, valid_shape_zyx, self.chunk_size):
            lo, hi = _chunk_bounds(ckey, self.out_shape, self.chunk_size)
            cshape = tuple(hi[a] - lo[a] for a in range(3))
            ov_lo = [max(origin_zyx[a], lo[a]) for a in range(3)]
            ov_hi = [min(origin_zyx[a] + valid_shape_zyx[a], hi[a]) for a in range(3)]
            if any(ov_hi[a] <= ov_lo[a] for a in range(3)):
                self._finish_if_ready(ckey)
                continue

            if ckey not in self._active:
                while len(self._active) >= self.max_ram_chunks:
                    ev_key, ev_bufs = self._active.popitem(last=False)
                    self._spill_chunk(ev_key, ev_bufs)
                nshape = (self.channels, *cshape) if self.channels > 0 else cshape
                if self.consensus_phase_tol is not None:
                    self._active[ckey] = [
                        np.zeros(cshape, dtype=np.float32),
                        np.zeros(cshape, dtype=np.float32),
                        np.zeros(cshape, dtype=bool),
                        np.zeros(cshape, dtype=np.float32),
                        np.zeros(cshape, dtype=np.float32),
                    ]
                else:
                    self._active[ckey] = [
                        np.zeros(nshape, dtype=np.float32),
                        np.zeros(cshape, dtype=np.float32),
                        np.zeros(cshape, dtype=bool),
                    ]
            else:
                self._active.move_to_end(ckey)

            bufs = self._active[ckey]
            t_sl = tuple(slice(ov_lo[a] - origin_zyx[a], ov_hi[a] - origin_zyx[a]) for a in range(3))
            c_sl = tuple(slice(ov_lo[a] - lo[a], ov_hi[a] - lo[a]) for a in range(3))

            wt = w_v[t_sl]
            if self.consensus_phase_tol is not None:
                _accumulate_phase_consensus_2slot(
                    bufs[0][c_sl],
                    bufs[1][c_sl],
                    bufs[3][c_sl],
                    bufs[4][c_sl],
                    val_v[t_sl],
                    wt,
                    tol=self.consensus_phase_tol,
                )
            elif self.channels > 0:
                bufs[0][(slice(None), *c_sl)] += wt[None] * val_v[(slice(None), *t_sl)]
                bufs[1][c_sl] += wt
            else:
                bufs[0][c_sl] += wt * val_v[t_sl]
                bufs[1][c_sl] += wt
            bufs[2][c_sl] |= fg_v[t_sl]
            self._finish_if_ready(ckey)

    def flush_remaining(self) -> None:
        while self._active:
            ev_key, ev_bufs = self._active.popitem(last=False)
            self._spill_chunk(ev_key, ev_bufs)


def _merge_spilled_field_chunks(
    spill_dir: Path,
    spill_ext: str,
    finalize_chunk_fn: Callable[[tuple[int, int, int], np.ndarray, np.ndarray, np.ndarray], None],
    merge_workers: int,
) -> int:
    groups: dict[tuple[int, int, int], list[Path]] = {}
    for p in sorted(spill_dir.glob(f"c_*.{spill_ext}")):
        stem = p.name.split(".")[0]
        parts = stem.split("_")
        ckey = (int(parts[1]), int(parts[2]), int(parts[3]))
        groups.setdefault(ckey, []).append(p)
    if not groups:
        return 0

    def _run_one(item: tuple[tuple[int, int, int], list[Path]]) -> int:
        ckey, plist = item
        n_acc, w_acc, f_acc, n2_acc, w2_acc = _load_field_spill(plist[0])
        is_ph2 = (n2_acc is not None) and (w2_acc is not None)
        for pp in plist[1:]:
            ni, wi, fi, n2i, w2i = _load_field_spill(pp)
            if is_ph2:
                assert n2_acc is not None and w2_acc is not None
                m1 = np.divide(ni, wi, out=np.zeros_like(ni), where=(wi > 0.0))
                _accumulate_phase_consensus_2slot(n_acc, w_acc, n2_acc, w2_acc, m1, wi)
                if n2i is not None and w2i is not None:
                    m2 = np.divide(n2i, w2i, out=np.zeros_like(n2i), where=(w2i > 0.0))
                    _accumulate_phase_consensus_2slot(n_acc, w_acc, n2_acc, w2_acc, m2, w2i)
            else:
                n_acc += ni
                w_acc += wi
            f_acc |= fi
        if is_ph2:
            assert n2_acc is not None and w2_acc is not None
            n_acc, w_acc = _resolve_phase_consensus_2slot(n_acc, w_acc, n2_acc, w2_acc)
        finalize_chunk_fn(ckey, n_acc, w_acc, f_acc)
        for pp in plist:
            try:
                pp.unlink()
            except OSError:
                pass
        return 1

    items = sorted(groups.items())
    if merge_workers <= 1 or len(items) <= 2:
        return sum(_run_one(it) for it in items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=merge_workers) as ex:
        return sum(ex.map(_run_one, items))


# ---------------------------------------------------------------------------
# 5) Stage 1 Worker (Multi-GPU Inference + Band/Q Accum + Phase Cache + tifxyz)
# ---------------------------------------------------------------------------


def _write_cube_tifxyz(
    phi_192: np.ndarray,
    band_p: np.ndarray,
    fg_mask: np.ndarray,
    origin_zyx: tuple[int, int, int],
    valid_shape_zyx: tuple[int, int, int],
    tifxyz_root: str | Path,
    *,
    grid_step: int,
    min_band_mean: float,
    pixel_um: float | None,
    tile_idx: int,
) -> int:
    vd, vh, vw = valid_shape_zyx
    phi_f32 = np.asarray(phi_192[:vd, :vh, :vw], dtype=np.float32)
    bp_raw = band_p[:vd, :vh, :vw]
    bp_f32 = (bp_raw.astype(np.float32) / 255.0) if bp_raw.dtype == np.uint8 else np.asarray(bp_raw, dtype=np.float32)
    surfs = extract_cube_sheet_surfaces(
        phi_f32,
        band_p_np=bp_f32,
        fg_mask_np=fg_mask[:vd, :vh, :vw],
        origin_zyx=origin_zyx,
        grid_step=grid_step,
        min_band_mean=min_band_mean,
    )
    if not surfs:
        return 0
    z0, y0, x0 = origin_zyx
    cube_dir = Path(tifxyz_root) / f"z{z0:06d}" / f"y{y0:06d}_x{x0:06d}"
    cube_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for s in surfs:
        k = int(s["k"])
        br = int(s["branch"])
        sname = f"k{k:+04d}_b{br:02d}"
        sdir = cube_dir / sname
        surf = vc_tifxyz.Surface(
            s["xyz"],
            mask=s["mask"],
            scale=list(s["scale"]),
            extra={
                "tile_idx": int(tile_idx),
                "origin_zyx": [int(z0), int(y0), int(x0)],
                "local_k": k,
                "branch": br,
                "slice_axis": int(s["slice_axis"]),
                "band_mean": round(float(s["band_mean"]), 4),
                "n_valid": int(s["n_valid"]),
            },
        )
        channels = {"band": s["band_u8"]} if s["band_u8"] is not None else None
        vc_tifxyz.write(
            str(sdir),
            surf,
            overwrite=True,
            pixel_um=pixel_um,
            channels=channels,
        )
        written += 1
    return written


def _half_tile_geom(spec: TileSpec) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    o = tuple(spec.origin_zyx[a] // 2 for a in range(3))
    vs = tuple((spec.valid_shape_zyx[a] + 1) // 2 for a in range(3))
    return o, vs


def _downsample_q_2x_fg(q_f32: np.ndarray, fg_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Foreground-weighted 2x2x2 downsample of `(5, S, S, S)` Q so outer mask zeros never dilute silhouette Q."""
    s = int(fg_mask.shape[0])
    s2 = s // 2
    fg_f = fg_mask.astype(np.float32)
    fg_cnt = fg_f.reshape(s2, 2, s2, 2, s2, 2).sum(axis=(1, 3, 5))
    fg_half = fg_cnt > 0.0
    q_sum = (q_f32 * fg_f[None]).reshape(5, s2, 2, s2, 2, s2, 2).sum(axis=(2, 4, 6))
    q_half = q_sum / np.maximum(fg_cnt[None], 1.0)
    return q_half.astype(np.float32, copy=False), fg_half


def _stage1_worker(
    worker_id: int,
    gpu_id: int | None,
    shard_specs: list[TileSpec],
    shared_band_chunks: set[tuple[int, int, int]],
    shared_q_chunks: set[tuple[int, int, int]],
    cfg: dict[str, Any],
    model_override: torch.nn.Module | None = None,
) -> dict[str, Any]:
    """Run Stage 1 inference on one GPU (or CPU if `gpu_id is None`)."""
    t0 = time.time()
    if gpu_id is not None:
        device = torch.device(f"cuda:{int(gpu_id)}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    side = int(cfg["side"])
    s2 = side // 2
    overlap = int(cfg["overlap"])
    chunk_size = int(cfg["chunk_size"])
    vol_shape = tuple(int(v) for v in cfg["vol_shape"])
    q_half_res = bool(cfg["q_phase_half_res"])
    q_shape = tuple(int(v) for v in cfg["q_shape"])
    batch_size = max(1, int(cfg["batch_size"]))

    mem_cache = MemoryCache(int(cfg["reader_cache_mb"]) << 20)
    reader = open_zarr(
        cfg["volume"],
        level=int(cfg["volume_scale"]),
        cache_dir=cfg["cache_dir"],
        cache_writes=bool(cfg["cache_writes"]),
        memory_cache=mem_cache,
        threads=int(cfg["reader_threads"]),
        connections=int(cfg["reader_connections"]),
    )
    voxel_um = cfg.get("voxel_size_um")

    if model_override is not None:
        model = model_override.to(device).eval()
    else:
        model, _ = load_atlas_checkpoint(
            cfg["ckpt"],
            device,
            use_ema=not bool(cfg["use_raw_model"]),
            compile_model=bool(cfg["compile_model"]),
            vit_attention_mode_override=cfg.get("vit_attention_mode"),
            ct_norm_override=cfg.get("ct_norm"),
        )

    z_band = ZarrWriter.open(cfg["band_zarr"], skip_empty=True)
    z_q = ZarrWriter.open(cfg["q_zarr"], skip_empty=True)
    phase_tile_dir = Path(cfg["phase_tile_dir"])
    spill_dir = Path(cfg["bq_spill_dir"])
    tifxyz_root = Path(cfg["tifxyz_dir"])
    emit_tifxyz = bool(cfg["emit_tifxyz"])
    q_dtype = str(cfg["q_dtype"])

    rem_band: dict[tuple[int, int, int], int] = {}
    rem_q: dict[tuple[int, int, int], int] = {}
    for sp in shard_specs:
        for ck in _chunks_touched_by_tile(sp.origin_zyx, sp.valid_shape_zyx, chunk_size):
            rem_band[ck] = rem_band.get(ck, 0) + 1
        qo, qvs = _half_tile_geom(sp) if q_half_res else (sp.origin_zyx, sp.valid_shape_zyx)
        for ck in _chunks_touched_by_tile(qo, qvs, chunk_size):
            rem_q[ck] = rem_q.get(ck, 0) + 1

    io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    io_futures: list[concurrent.futures.Future] = []
    max_pending_io = 32

    def _drain_io(limit: int = 0) -> None:
        while len(io_futures) > limit:
            io_futures.pop(0).result()

    def _submit_io(fn, *args) -> None:
        _drain_io(max_pending_io - 1)
        io_futures.append(io_pool.submit(fn, *args))

    band_acc = BoundedFieldAccumulator(
        out_shape=vol_shape,
        chunk_size=chunk_size,
        channels=0,
        remaining_local=rem_band,
        shared_chunks=shared_band_chunks,
        finalize_fn=lambda ck, n, w, f: _submit_io(
            _finalize_and_write_band_chunk, ck, vol_shape, chunk_size, n, w, f, z_band
        ),
        spill_dir=spill_dir,
        spill_ext="bnd",
        worker_id=worker_id,
        max_ram_chunks=int(cfg["max_ram_chunks"]),
    )
    q_acc = BoundedFieldAccumulator(
        out_shape=q_shape,
        chunk_size=chunk_size,
        channels=5,
        remaining_local=rem_q,
        shared_chunks=shared_q_chunks,
        finalize_fn=lambda ck, n, w, f: _submit_io(
            _finalize_and_write_q_chunk, ck, q_shape, chunk_size, n, w, f, z_q, q_dtype
        ),
        spill_dir=spill_dir,
        spill_ext="q5",
        worker_id=worker_id,
        max_ram_chunks=int(cfg["max_ram_chunks"]),
    )

    taper_192 = _raised_cosine_taper_3d((side, side, side), margin=max(1, overlap)) + 1e-4
    taper_96 = _raised_cosine_taper_3d((s2, s2, s2), margin=max(1, overlap // 2)) + 1e-4

    if emit_tifxyz:
        n_tw = max(1, int(cfg["tifxyz_workers"]))
        if gpu_id is not None and n_tw >= 1:
            tif_pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=n_tw, mp_context=mp.get_context("spawn")
            )
        else:
            tif_pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_tw)
    else:
        tif_pool = None
    tif_futures: list[concurrent.futures.Future] = []
    max_pending_tif = max(6, int(cfg["tifxyz_workers"]) * 3)

    n_inferred = 0
    n_empty_skipped = 0
    n_surfaces = 0
    t_steady: float | None = None
    steady_base_tiles = 0

    def _drain_tif(limit: int = 0) -> None:
        nonlocal n_surfaces
        while len(tif_futures) > limit:
            n_surfaces += int(tif_futures.pop(0).result())

    # Async C++ Zarr/S3 tile reader overlapping I/O with GPU inference
    def _read_one_tile(sp: TileSpec) -> tuple[TileSpec, np.ndarray | None]:
        oz, oy, ox = sp.origin_zyx
        vd, vh, vw = sp.valid_shape_zyx
        raw_in = np.asarray(reader[oz : oz + vd, oy : oy + vh, ox : ox + vw])
        if raw_in.dtype in (np.uint8, np.uint16, np.float32):
            raw = np.ascontiguousarray(raw_in)
        else:
            raw = np.ascontiguousarray(raw_in, dtype=np.float32)
        if not (raw > 0).any():
            return sp, None
        if (vd, vh, vw) != (side, side, side):
            ct_pad = np.zeros((side, side, side), dtype=raw.dtype)
            ct_pad[:vd, :vh, :vw] = raw
            return sp, ct_pad
        return sp, raw

    read_pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(2, batch_size))
    prefetch_q: list[concurrent.futures.Future] = []
    prefetch_ahead = max(batch_size * 3, 12)
    next_submit = 0
    total = len(shard_specs)

    def _refill_prefetch() -> None:
        nonlocal next_submit
        while next_submit < total and len(prefetch_q) < prefetch_ahead:
            prefetch_q.append(read_pool.submit(_read_one_tile, shard_specs[next_submit]))
            next_submit += 1

    _refill_prefetch()
    while prefetch_q:
        batch_specs: list[TileSpec] = []
        batch_ct: list[np.ndarray] = []
        batch_fg: list[np.ndarray] = []

        while prefetch_q and len(batch_specs) < batch_size:
            sp, ct_pad = prefetch_q.pop(0).result()
            _refill_prefetch()
            if ct_pad is None:
                band_acc.skip_tile(sp.origin_zyx, sp.valid_shape_zyx)
                qo, qvs = _half_tile_geom(sp) if q_half_res else (sp.origin_zyx, sp.valid_shape_zyx)
                q_acc.skip_tile(qo, qvs)
                n_empty_skipped += 1
                continue
            batch_specs.append(sp)
            batch_ct.append(ct_pad)
            batch_fg.append(ct_pad > 0)

        if not batch_specs:
            continue

        ct_stack = np.stack(batch_ct, axis=0)
        preds = predict_tile_batch(
            model,
            ct_stack,
            device,
            use_bf16=not bool(cfg["fp32"]),
            q_half_res=q_half_res,
            emit_tifxyz=emit_tifxyz,
            tta=str(cfg.get("tta", DEFAULT_TTA_MODE)),
        )
        band_u8_b = preds["band_u8"]
        band_96_u8_b = preds["band_96_u8"]
        fg_96_b = preds["fg_96"]
        q_b = preds["Q"]
        phi96_b = preds["phi_96"]
        phi192_f16_b = preds["phi_192_f16"]
        if t_steady is None:
            # Start steady-state throughput timer right after the first (compile-warmup) batch
            t_steady = time.time()
            steady_base_tiles = len(batch_specs)

        for bi, sp in enumerate(batch_specs):
            bp_u8_i = band_u8_b[bi]
            bp_96_u8_i = band_96_u8_b[bi]
            fg_96_i = fg_96_b[bi]
            q_i = q_b[bi]
            p96_i = phi96_b[bi]
            fg_i = batch_fg[bi]

            # 1) Accumulate tapered band (uint8 in [0..255], full res) & Q (half or full res, unmasked inside ct > 0)
            band_acc.add_tile(sp.origin_zyx, sp.valid_shape_zyx, bp_u8_i, fg_i, taper_192)
            if q_half_res:
                qo, qvs = _half_tile_geom(sp)
                q_acc.add_tile(qo, qvs, q_i, fg_96_i, taper_96)
            else:
                q_acc.add_tile(sp.origin_zyx, sp.valid_shape_zyx, q_i, fg_i, taper_192)

            # 2) Save compact 96^3 phase tile asynchronously in C++ zstd I/O pool
            _submit_io(
                _save_phase_tile,
                phase_tile_dir / f"t{sp.idx:07d}.bin",
                p96_i,
                bp_96_u8_i,
                fg_96_i,
            )

            # 3) Extract per-cube tifxyz asynchronously in GIL-free worker processes (compact fp16+u8 IPC)
            if tif_pool is not None and phi192_f16_b is not None:
                _drain_tif(max_pending_tif - 1)
                tif_futures.append(
                    tif_pool.submit(
                        _write_cube_tifxyz,
                        phi192_f16_b[bi],
                        bp_u8_i,
                        fg_i,
                        sp.origin_zyx,
                        sp.valid_shape_zyx,
                        str(tifxyz_root),
                        grid_step=int(cfg["tifxyz_step"]),
                        min_band_mean=float(cfg["tifxyz_min_band"]),
                        pixel_um=voxel_um,
                        tile_idx=sp.idx,
                    )
                )

            n_inferred += 1
            if n_inferred % max(1, int(cfg["log_every"])) == 0:
                dt_st = max(time.time() - (t_steady or t0), 1e-6)
                rate = max(n_inferred - steady_base_tiles, 1) / dt_st
                print(
                    f"[Stage1 w{worker_id}] {n_inferred}/{total - n_empty_skipped} tiles "
                    f"({rate:.2f} tiles/s steady | band_direct={band_acc.n_direct_writes} "
                    f"q_direct={q_acc.n_direct_writes} spills={band_acc.n_spills + q_acc.n_spills})",
                    flush=True,
                )

    read_pool.shutdown(wait=True)
    band_acc.flush_remaining()
    q_acc.flush_remaining()
    _drain_io(0)
    io_pool.shutdown(wait=True)
    if tif_pool is not None:
        _drain_tif(0)
        tif_pool.shutdown(wait=True)

    return {
        "worker_id": worker_id,
        "inferred": n_inferred,
        "empty_skipped": n_empty_skipped,
        "surfaces": n_surfaces,
        "band_direct_chunks": band_acc.n_direct_writes,
        "q_direct_chunks": q_acc.n_direct_writes,
        "spills": band_acc.n_spills + q_acc.n_spills,
        "elapsed_s": time.time() - t0,
    }


# ---------------------------------------------------------------------------
# 6) Stage 2: Out-of-Core O(N) Global Phase Sync (Z_2 Signs + Offset Sync)
# ---------------------------------------------------------------------------


def _neighbor_tile_pairs(specs: list[TileSpec], active_ids: set[int]) -> list[tuple[int, int]]:
    """Return all unique overlapping neighbor pairs `(i, j)` (`i < j`) in O(N) via 3D grid hash."""
    by_grid: dict[tuple[int, int, int], int] = {
        sp.grid_zyx: sp.idx for sp in specs if sp.idx in active_ids
    }
    pairs: list[tuple[int, int]] = []
    for sp in specs:
        if sp.idx not in active_ids:
            continue
        gz, gy, gx = sp.grid_zyx
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dz == 0 and dy == 0 and dx == 0:
                        continue
                    nb = by_grid.get((gz + dz, gy + dy, gx + dx))
                    if nb is not None and nb > sp.idx:
                        pairs.append((sp.idx, nb))
    return pairs


def _q_slice_normals_2d(q5_2d: np.ndarray, q_scale: float = 127.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 2D in-plane signless normal `(ny, nx)` and anisotropy `rad` from 5-ch traceless Q."""
    inv = 1.0 / float(q_scale) if q_scale != 1.0 else 1.0
    qzz = q5_2d[0].astype(np.float32) * inv
    qyy = q5_2d[1].astype(np.float32) * inv
    qxx = -(qzz + qyy)
    qyx = q5_2d[4].astype(np.float32) * inv
    diff = 0.5 * (qyy - qxx)
    rad = np.hypot(diff, qyx)
    theta = 0.5 * np.arctan2(qyx, diff)
    return np.cos(theta), np.sin(theta), rad


def _solve_umbilicus_slice_q(q5_2d: np.ndarray, b2d: np.ndarray, q_scale: float = 127.0) -> tuple[np.ndarray | None, float]:
    """Coarse-to-fine proximity-weighted Huber normal-ray intersection for one 2D slice."""
    ny, nx, rad = _q_slice_normals_2d(q5_2d, q_scale=q_scale)
    m = (b2d > 25) & (rad > 0.12)
    if int(m.sum()) < 150:
        return None, 0.0
    ys, xs = np.where(m)
    ys = ys.astype(np.float64)
    xs = xs.astype(np.float64)
    ty = -nx[m].astype(np.float64)
    tx = ny[m].astype(np.float64)
    rhs = ys * ty + xs * tx
    base_w = (b2d[m].astype(np.float64) / 255.0) * rad[m].astype(np.float64)

    # Scale radii to the slice image size (calibrated for ~512px coarse slices)
    s_ref = max(64.0, float(max(b2d.shape))) / 512.0
    u = np.array([ys.mean(), xs.mean()], dtype=np.float64)
    for radius, huber in ((500.0, 20.0), (160.0, 12.0), (90.0, 6.0), (50.0, 3.0), (28.0, 2.0)):
        r_eff = radius * s_ref
        h_eff = huber * s_ref
        for _ in range(5):
            dist = np.hypot(ys - u[0], xs - u[1])
            spatial_w = np.exp(-0.5 * (dist / r_eff) ** 2) / (dist + 5.0 * s_ref)
            res = u[0] * ty + u[1] * tx - rhs
            rw = base_w * spatial_w * np.minimum(1.0, h_eff / np.maximum(np.abs(res), 1e-6))
            a00 = float(np.sum(rw * ty * ty))
            a01 = float(np.sum(rw * ty * tx))
            a11 = float(np.sum(rw * tx * tx))
            b0 = float(np.sum(rw * ty * rhs))
            b1 = float(np.sum(rw * tx * rhs))
            det = a00 * a11 - a01 * a01
            if abs(det) < 1e-12:
                break
            u_new = np.array([(a11 * b0 - a01 * b1) / det, (-a01 * b0 + a00 * b1) / det], dtype=np.float64)
            step = float(np.hypot(u_new[0] - u[0], u_new[1] - u[1]))
            u = u + (u_new - u) * min(1.0, r_eff / max(step, 1e-6))

    # Confidence: 360-deg octant coverage near center AND tight radial ray alignment
    dist = np.hypot(ys - u[0], xs - u[1])
    near = dist < (45.0 * s_ref)
    if int(near.sum()) < 50:
        return u, 0.0
    ang = np.arctan2(ys[near] - u[0], xs[near] - u[1])
    bins = np.floor((ang + math.pi) / (2.0 * math.pi) * 8.0).astype(int) % 8
    oct_cov = len(np.unique(bins)) / 8.0
    r_near = np.abs(u[0] * ty[near] + u[1] * tx[near] - rhs[near])
    sin_err = float(np.median(r_near / np.maximum(dist[near], 5.0 * s_ref)))
    conf = (oct_cov ** 3) * max(0.0, 1.0 - 2.0 * sin_err) * (1.0 if oct_cov >= 0.875 else 0.1)
    return u, float(conf)


def estimate_umbilicus_curve_from_q_zarr(
    q_zarr_path: str | Path,
    band_zarr_path: str | Path,
    *,
    q_half_res: bool = True,
    n_samples: int = 128,
    threads: int = 8,
) -> list[list[float]] | None:
    """Automatically estimate a smooth 3D scroll umbilicus curve `[[z, y, x], ...]` in full volume-scale coords.

    Uses coarse-to-fine signless Q-normal ray intersection per sampled Z slice followed by an IRLS
    penalized second-difference spline. Returns `None` on non-circular/flat-slab volumes.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    q_arr = open_zarr(str(q_zarr_path), threads=threads)
    b_arr = open_zarr(str(band_zarr_path), threads=threads)
    q_shape = tuple(int(v) for v in q_arr.shape)  # (5, Zq, Yq, Xq)
    b_shape = tuple(int(v) for v in b_arr.shape)  # (Zb, Yb, Xb)
    if len(q_shape) != 4 or q_shape[0] != 5 or q_shape[1] < 4 or min(q_shape[2], q_shape[3]) < 64:
        return None
    q_scale = 127.0 if np.dtype(q_arr.dtype) == np.int8 else 1.0
    q_ds = 2 if q_half_res else 1

    # Stride YX down to ~512 px for fast coarse-to-fine solving
    yx_stride = max(1, int(round(max(q_shape[2], q_shape[3]) / 512.0)))
    b_stride = yx_stride * q_ds
    z_indices = np.unique(np.linspace(0, q_shape[1] - 1, min(n_samples, q_shape[1]), dtype=int))
    if len(z_indices) < 4:
        return None

    def _sample_one(zq: int) -> tuple[np.ndarray | None, float]:
        zb = min(b_shape[0] - 1, int(zq) * q_ds)
        q_sl = np.asarray(q_arr[:, int(zq), :, :])[:, ::yx_stride, ::yx_stride]
        b_sl = np.asarray(b_arr[zb, :, :])[::b_stride, ::b_stride]
        h_m = min(q_sl.shape[1], b_sl.shape[0])
        w_m = min(q_sl.shape[2], b_sl.shape[1])
        return _solve_umbilicus_slice_q(q_sl[:, :h_m, :w_m], b_sl[:h_m, :w_m], q_scale=q_scale)

    raw_u = np.zeros((len(z_indices), 2), dtype=np.float64)
    confs = np.zeros(len(z_indices), dtype=np.float64)
    if int(threads) > 1 and len(z_indices) > 4:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(int(threads), len(z_indices))) as ex:
            results = list(ex.map(_sample_one, [int(z) for z in z_indices]))
    else:
        results = [_sample_one(int(z)) for z in z_indices]
    for i, (u, c) in enumerate(results):
        if u is not None:
            raw_u[i] = u
            confs[i] = c

    # Require genuine circular scroll convergence on at least 15% of slices (never triggers on flat slabs)
    if float((confs >= 0.15).mean()) < 0.15 or int((confs >= 0.15).sum()) < 3:
        return None

    n = len(z_indices)
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    l2 = 80.0 * (d2.T @ d2)
    smooth_u = raw_u.copy()
    w = confs.copy()
    for _ in range(8):
        a_mat = sparse.diags(w + 1e-6) + l2
        smooth_u[:, 0] = spsolve(a_mat, (w + 1e-6) * raw_u[:, 0])
        smooth_u[:, 1] = spsolve(a_mat, (w + 1e-6) * raw_u[:, 1])
        err = np.hypot(smooth_u[:, 0] - raw_u[:, 0], smooth_u[:, 1] - raw_u[:, 1])
        w = confs * np.minimum(1.0, 6.0 / np.maximum(err, 1e-6))

    # Convert back to full volume-scale (z, y, x) coordinates
    curve = [
        [
            float(int(zq) * q_ds),
            float(smooth_u[i, 0] * yx_stride * q_ds),
            float(smooth_u[i, 1] * yx_stride * q_ds),
        ]
        for i, zq in enumerate(z_indices)
    ]
    return curve


def _eval_umbilicus_at_z(
    umbilicus: tuple[float, float] | list[list[float]] | np.ndarray | None,
    z_coord: float,
    *,
    coord_scale: float = 1.0,
) -> tuple[float, float] | None:
    """Evaluate a static `(y, x)` or 3D curve `[[z, y, x], ...]` at `z_coord` (after multiplying curve by `coord_scale`)."""
    if umbilicus is None:
        return None
    if isinstance(umbilicus, tuple) and len(umbilicus) == 2:
        return (float(umbilicus[0]) * coord_scale, float(umbilicus[1]) * coord_scale)
    arr = np.asarray(umbilicus, dtype=np.float64)
    if arr.ndim == 1 and arr.size == 2:
        return (float(arr[0]) * coord_scale, float(arr[1]) * coord_scale)
    zs = arr[:, 0] * coord_scale
    ys = arr[:, 1] * coord_scale
    xs = arr[:, 2] * coord_scale
    return (float(np.interp(z_coord, zs, ys)), float(np.interp(z_coord, zs, xs)))


def _estimate_umbilicus_helmholtz_from_slab_grads(
    z_slabs_map: dict[int, list[TileSpec]],
    sorted_z_keys: list[int],
    id_to_local: dict[int, int],
    signs_arr: np.ndarray,
    tile_grad_2d: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    side: int,
    g_step: int,
) -> list[list[float]] | None:
    """Estimate a smooth 3D scroll umbilicus curve `[[z, y, x], ...]` via 2D FFT Helmholtz potential.

    Solves `div(grad V) = div(u)` per Z-slab on the branch-cut-free sign-synced unit phase gradient
    field `u = s_i * grad_yx(phi) / |grad_yx(phi)|`. The interior extremum of `V` lands directly in
    the innermost winding eye on circular, oval, crushed-slit, and partially damaged scrolls, while
    returning `None` on flat-slab volumes (whose potential is a boundary ramp with no interior peak).
    """
    from scipy import ndimage as ndi
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    if len(sorted_z_keys) < 2:
        return None
    bin_full = float(2 * g_step)  # full-res voxels per coarse 2D bin
    n_bin = (side // 2) // g_step

    all_specs = [sp for specs_z in z_slabs_map.values() for sp in specs_z]
    y_min_f = min(sp.origin_zyx[1] for sp in all_specs)
    x_min_f = min(sp.origin_zyx[2] for sp in all_specs)
    y_max_f = max(sp.origin_zyx[1] + side for sp in all_specs)
    x_max_f = max(sp.origin_zyx[2] + side for sp in all_specs)

    pad = 16
    H = int(math.ceil((y_max_f - y_min_f) / bin_full)) + 2 * pad
    W = int(math.ceil((x_max_f - x_min_f) / bin_full)) + 2 * pad
    if min(H - 2 * pad, W - 2 * pad) < 24:
        return None

    ky = 2.0 * math.pi * np.fft.fftfreq(H)[:, None]
    kx = 2.0 * math.pi * np.fft.rfftfreq(W)[None, :]
    denom = -(ky * ky + kx * kx)
    denom[0, 0] = 1.0

    # Determine one consistent global sign (+1 inward vs -1 outward) across all slabs
    raw_z: list[float] = []
    potentials: list[tuple[np.ndarray, np.ndarray]] = []
    sign_votes: list[float] = []

    for gz_k in sorted_z_keys:
        specs_z = z_slabs_map[gz_k]
        z_center = float(np.mean([sp.origin_zyx[0] + 0.5 * side for sp in specs_z]))
        uy_sum = np.zeros((H, W), dtype=np.float64)
        ux_sum = np.zeros((H, W), dtype=np.float64)
        w_sum = np.zeros((H, W), dtype=np.float64)
        for sp in specs_z:
            loc = id_to_local[sp.idx]
            s_i = float(signs_arr[loc])
            ty, tx, tw = tile_grad_2d[loc]
            by0 = int(round((sp.origin_zyx[1] - y_min_f) / bin_full)) + pad
            bx0 = int(round((sp.origin_zyx[2] - x_min_f) / bin_full)) + pad
            uy_sum[by0 : by0 + n_bin, bx0 : bx0 + n_bin] += s_i * ty
            ux_sum[by0 : by0 + n_bin, bx0 : bx0 + n_bin] += s_i * tx
            w_sum[by0 : by0 + n_bin, bx0 : bx0 + n_bin] += tw

        fg = w_sum > 1e-3
        if int(fg.sum()) < 200:
            continue
        # Unit-weighted band-scaled radial field (identical to Helmholtz test on clean slices)
        w_scale = float(np.percentile(w_sum[fg], 90)) + 1e-8
        u_mag = np.hypot(uy_sum, ux_sum)
        valid = fg & (u_mag > 1e-6)
        bw = np.clip(w_sum / w_scale, 0.0, 1.0)
        uy_f = np.zeros((H, W), dtype=np.float64)
        ux_f = np.zeros((H, W), dtype=np.float64)
        uy_f[valid] = (uy_sum[valid] / u_mag[valid]) * bw[valid]
        ux_f[valid] = (ux_sum[valid] / u_mag[valid]) * bw[valid]

        # Reject flat-slab volumes where all gradients point in one direction (resultant > 0.65)
        mean_vec = math.hypot(float(uy_f[valid].mean()), float(ux_f[valid].mean())) / max(float(bw[valid].mean()), 1e-6)
        if mean_vec > 0.65:
            continue

        div_hat = 1j * ky * np.fft.rfft2(uy_f) + 1j * kx * np.fft.rfft2(ux_f)
        V = np.fft.irfft2(div_hat / denom, s=(H, W))
        Vs = ndi.gaussian_filter(V, sigma=2.5)
        fg_filled = ndi.binary_fill_holes(fg)
        eroded = ndi.binary_erosion(fg_filled, iterations=max(4, min(12, int(math.sqrt(fg_filled.sum()) // 8))))
        if eroded.any() and (fg_filled & ~eroded).any():
            sign_votes.append(float(Vs[eroded].mean() - Vs[fg_filled & ~eroded].mean()))
        raw_z.append(z_center)
        potentials.append((Vs, fg_filled))

    if len(potentials) < max(2, int(0.15 * len(sorted_z_keys))) or not sign_votes:
        return None

    g_sign = 1.0 if float(np.median(sign_votes)) >= 0.0 else -1.0
    raw_u = np.zeros((len(potentials), 2), dtype=np.float64)
    confs = np.zeros(len(potentials), dtype=np.float64)
    for i, (Vs, fg_filled) in enumerate(potentials):
        sc = g_sign * Vs
        border = fg_filled & ~ndi.binary_erosion(fg_filled, iterations=3)
        sc_in = np.where(fg_filled, sc, -1e18)
        iy, ix = np.unravel_index(int(np.argmax(sc_in)), (H, W))
        raw_u[i] = (float(iy), float(ix))
        # Peak prominence over scroll border (0 on a flat ramp, high on a true radial scroll!)
        b_max = float(sc[border].max()) if border.any() else float(sc[fg_filled].min())
        v_span = max(float(sc[fg_filled].max() - sc[fg_filled].min()), 1e-6)
        prom = max(0.0, float(sc[iy, ix] - b_max)) / v_span
        confs[i] = prom

    if float((confs > 0.05).mean()) < 0.25:
        return None

    n = len(potentials)
    smooth_u = raw_u.copy()
    if n >= 4:
        d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
        l2 = 12.0 * (d2.T @ d2)
        w = np.maximum(confs, 0.05)
        for _ in range(6):
            a_mat = sparse.diags(w) + l2
            smooth_u[:, 0] = spsolve(a_mat, w * raw_u[:, 0])
            smooth_u[:, 1] = spsolve(a_mat, w * raw_u[:, 1])
            err = np.hypot(smooth_u[:, 0] - raw_u[:, 0], smooth_u[:, 1] - raw_u[:, 1])
            w = np.maximum(confs, 0.02) * np.minimum(1.0, 4.0 / np.maximum(err, 1e-6))

    curve = [
        [
            float(raw_z[i]),
            float((smooth_u[i, 0] - pad + 0.5) * bin_full + y_min_f),
            float((smooth_u[i, 1] - pad + 0.5) * bin_full + x_min_f),
        ]
        for i in range(n)
    ]
    return curve


def _stage2_zband_worker(
    band_z_keys: list[int],
    prev_z_key: int | None,
    slab_tids: dict[int, list[int]],
    slab_pairs_map: dict[int, list[tuple[int, int]]],
    orig96_band: dict[int, tuple[int, int, int]],
    id_to_local_band: dict[int, int],
    phase_tile_dir_str: str,
    s2: int,
    overlap: int,
    band_thresh_z2: float,
    align_band_thresh: float,
    min_cosine_conf: float,
    need_auto_umb: bool,
    g_step: int,
    n_bin: int,
) -> tuple[
    list[tuple[int, float, float, float, tuple[np.ndarray, np.ndarray, np.ndarray] | None]],
    list[tuple[int, int, int, float]],
    list[tuple[int, int, int, int, int, float, float]],
]:
    """Process one disjoint Z-slab band in an isolated process (zero GIL contention)."""
    phase_tile_dir = Path(phase_tile_dir_str)
    taper_96 = _raised_cosine_taper_3d((s2, s2, s2), margin=max(2, overlap // 2))
    lim = n_bin * g_step

    def _load_tile(tid: int, collect_stats: bool):
        phi96, bp96, fg96 = _load_phase_tile(phase_tile_dir / f"t{tid:07d}.bin")
        gz_g, gy_g, gx_g = np.gradient(phi96)
        grad = np.stack((gz_g, gy_g, gx_g), axis=0).astype(np.float16, copy=False)
        if not collect_stats:
            return phi96, bp96, fg96, grad, None
        sel = fg96 & (bp96 > align_band_thresh)
        if sel.any():
            wt = (bp96[sel] * taper_96[sel]).astype(np.float64)
            ang = (2.0 * math.pi) * phi96[sel].astype(np.float64)
            re_i = float((wt * np.cos(ang)).sum())
            im_i = float((wt * np.sin(ang)).sum())
            sw_i = float(wt.sum())
        else:
            re_i = im_i = sw_i = 0.0
        g2d = None
        if need_auto_umb:
            gm = np.hypot(gy_g, gx_g)
            m_g = fg96 & (bp96 > band_thresh_z2) & (gm > 0.02)
            w_g = np.where(m_g, bp96 * taper_96, 0.0).astype(np.float32)
            inv_gm = np.where(m_g, w_g / np.maximum(gm, 1e-6), 0.0).astype(np.float32)
            uy_b = (gy_g[:, :lim, :lim] * inv_gm[:, :lim, :lim]).reshape(s2, n_bin, g_step, n_bin, g_step).sum(axis=(0, 2, 4))
            ux_b = (gx_g[:, :lim, :lim] * inv_gm[:, :lim, :lim]).reshape(s2, n_bin, g_step, n_bin, g_step).sum(axis=(0, 2, 4))
            w_b = w_g[:, :lim, :lim].reshape(s2, n_bin, g_step, n_bin, g_step).sum(axis=(0, 2, 4))
            g2d = (uy_b.astype(np.float32), ux_b.astype(np.float32), w_b.astype(np.float32))
        return phi96, bp96, fg96, grad, (id_to_local_band[tid], re_i, im_i, sw_i, g2d)

    tile_stats: list[tuple[int, float, float, float, tuple[np.ndarray, np.ndarray, np.ndarray] | None]] = []
    loc_z2: list[tuple[int, int, int, float]] = []
    loc_raw: list[tuple[int, int, int, int, int, float, float]] = []

    prev_slab: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if prev_z_key is not None:
        for tid in slab_tids.get(prev_z_key, ()):
            phi96, bp96, fg96, grad, _ = _load_tile(tid, collect_stats=False)
            prev_slab[tid] = (phi96, bp96.astype(np.float16, copy=False), fg96, grad)

    for gz_k in band_z_keys:
        curr_slab: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for tid in slab_tids.get(gz_k, ()):
            phi96, bp96, fg96, grad, st = _load_tile(tid, collect_stats=True)
            curr_slab[tid] = (phi96, bp96.astype(np.float16, copy=False), fg96, grad)
            if st is not None:
                tile_stats.append(st)

        window_cache = {**prev_slab, **curr_slab}
        for ti, tj in slab_pairs_map.get(gz_k, ()):
            ov = _tile_overlap_slices(orig96_band[ti], (s2, s2, s2), orig96_band[tj], (s2, s2, s2))
            if ov is None:
                continue
            sl_i, sl_j = ov
            pi96, bi, fgi, gi = window_cache[ti]
            pj96, bj, fgj, gj = window_cache[tj]
            tap_w = taper_96[sl_i] * taper_96[sl_j]
            w_fg = (fgi[sl_i] & fgj[sl_j]).astype(np.float32) * tap_w
            w_fg_sum = float(w_fg.sum())
            if w_fg_sum < 4.0:
                continue
            w_z2 = ((bi[sl_i] > band_thresh_z2) & (bj[sl_j] > band_thresh_z2) & fgi[sl_i] & fgj[sl_j]).astype(np.float32) * tap_w
            if float(w_z2.sum()) < 4.0:
                w_z2 = w_fg
            gi_o = gi[(slice(None), *sl_i)].astype(np.float32, copy=False)
            gj_o = gj[(slice(None), *sl_j)].astype(np.float32, copy=False)
            dot = (gi_o * gj_o).sum(axis=0)
            norm_prod = np.sqrt((gi_o * gi_o).sum(axis=0) * (gj_o * gj_o).sum(axis=0)) + 1e-8
            signed_sum = float((w_z2 * dot).sum())
            denom = float((w_z2 * norm_prod).sum())
            conf = abs(signed_sum) / max(denom, 1e-8)
            s_ij = 1 if signed_sum >= 0.0 else -1
            li, lj = id_to_local_band[ti], id_to_local_band[tj]
            if conf >= min_cosine_conf:
                loc_z2.append((li, lj, s_ij, abs(signed_sum)))
            # Stride large overlaps (>= 16k voxels) by 2x per axis (~22k voxels kept) for 8x faster Huber median
            pi_o = pi96[sl_i]
            pj_o = pj96[sl_j]
            if pi_o.size >= 16384:
                diff_sub = pi_o[::2, ::2, ::2].astype(np.float64) - float(s_ij) * pj_o[::2, ::2, ::2].astype(np.float64)
                w_sub = w_fg[::2, ::2, ::2]
            else:
                diff_sub = pi_o.astype(np.float64) - float(s_ij) * pj_o.astype(np.float64)
                w_sub = w_fg
            raw_diff = _weighted_huber_offset(diff_sub, w_sub)
            loc_raw.append((ti, tj, li, lj, s_ij, raw_diff, w_fg_sum))

        prev_slab = curr_slab

    return tile_stats, loc_z2, loc_raw


def run_stage2_phase_sync(
    specs: list[TileSpec],
    phase_tile_dir: Path,
    *,
    side: int = 192,
    overlap: int = 38,
    band_thresh_z2: float = 0.35,
    align_band_thresh: float = 0.45,
    min_cosine_conf: float = 0.25,
    min_tile_ridge_r: float = 0.30,
    umbilicus_yx: tuple[float, float] | list[list[float]] | None = None,
    branch_cut_angle_rad: float = 0.0,
    iterations: int = 8,
    huber: float = 0.25,
    sync_workers: int = 16,
    lru_cap: int = 128,
) -> dict[str, Any]:
    """Single-pass O(N) sliding-Z-slab global Z_2 sign-sync + Helmholtz umbilicus + band-locked offset sync."""
    del lru_cap  # superseded by process-parallel Z-slab bands
    t0 = time.time()
    s2 = side // 2
    g_step = max(1, s2 // 12)
    n_bin = s2 // g_step

    # Identify active (non-empty) tiles present on disk
    active_specs = [sp for sp in specs if (phase_tile_dir / f"t{sp.idx:07d}.bin").is_file()]
    n_act = len(active_specs)
    if n_act == 0:
        return {
            "active_tile_ids": [],
            "signs": {},
            "offsets": {},
            "c_global": 0.0,
            "circ_R": 0.0,
            "umbilicus_curve": umbilicus_yx if isinstance(umbilicus_yx, list) else None,
            "z2_stats": {"edges": 0, "frustrated": 0, "frustrated_frac": 0.0},
            "offset_stats": {"edges": 0},
        }

    id_to_local = {sp.idx: loc for loc, sp in enumerate(active_specs)}
    active_ids = set(id_to_local.keys())
    pairs_global = _neighbor_tile_pairs(specs, active_ids)

    min_orig = tuple(min(sp.origin_zyx[a] for sp in active_specs) for a in range(3))
    orig96 = {sp.idx: tuple((sp.origin_zyx[a] - min_orig[a]) // 2 for a in range(3)) for sp in active_specs}
    spec_by_id = {sp.idx: sp for sp in active_specs}

    z_slabs_map: dict[int, list[TileSpec]] = {}
    for sp in active_specs:
        z_slabs_map.setdefault(sp.grid_zyx[0], []).append(sp)
    sorted_z_keys = sorted(z_slabs_map.keys())
    slab_tids_all = {gz_k: [sp.idx for sp in sps] for gz_k, sps in z_slabs_map.items()}

    pairs_by_max_gz: dict[int, list[tuple[int, int]]] = {}
    for ti, tj in pairs_global:
        mgz = max(spec_by_id[ti].grid_zyx[0], spec_by_id[tj].grid_zyx[0])
        pairs_by_max_gz.setdefault(mgz, []).append((ti, tj))

    need_auto_umb = umbilicus_yx is None
    tile_re = np.zeros(n_act, dtype=np.float64)
    tile_im = np.zeros(n_act, dtype=np.float64)
    tile_sw = np.zeros(n_act, dtype=np.float64)
    tile_grad_2d: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [None] * n_act  # type: ignore[list-item]
    z2_edges: list[tuple[int, int, int, float]] = []
    raw_pair_edges: list[tuple[int, int, int, int, int, float, float]] = []

    n_z = len(sorted_z_keys)
    n_procs = max(1, min(int(sync_workers), n_z))
    if n_procs > 1 and n_z >= 4 and n_act >= 64:
        bands = []
        for bi in range(n_procs):
            lo = (bi * n_z) // n_procs
            hi = ((bi + 1) * n_z) // n_procs
            if lo < hi:
                b_keys = sorted_z_keys[lo:hi]
                p_key = sorted_z_keys[lo - 1] if lo > 0 else None
                need_keys = ([p_key] if p_key is not None else []) + b_keys
                b_tids = {k: slab_tids_all[k] for k in need_keys}
                b_pairs = {k: pairs_by_max_gz.get(k, []) for k in b_keys}
                tid_set = {t for ts in b_tids.values() for t in ts}
                b_orig = {t: orig96[t] for t in tid_set}
                b_loc = {t: id_to_local[t] for t in tid_set}
                bands.append((b_keys, p_key, b_tids, b_pairs, b_orig, b_loc))

        with concurrent.futures.ProcessPoolExecutor(max_workers=len(bands)) as ex:
            futs = [
                ex.submit(
                    _stage2_zband_worker,
                    b_keys,
                    p_key,
                    b_tids,
                    b_pairs,
                    b_orig,
                    b_loc,
                    str(phase_tile_dir),
                    s2,
                    overlap,
                    band_thresh_z2,
                    align_band_thresh,
                    min_cosine_conf,
                    need_auto_umb,
                    g_step,
                    n_bin,
                )
                for (b_keys, p_key, b_tids, b_pairs, b_orig, b_loc) in bands
            ]
            for done_i, f in enumerate(concurrent.futures.as_completed(futs), 1):
                t_stats, lz, lr = f.result()
                for loc, re_i, im_i, sw_i, g2d in t_stats:
                    tile_re[loc] = re_i
                    tile_im[loc] = im_i
                    tile_sw[loc] = sw_i
                    if g2d is not None:
                        tile_grad_2d[loc] = g2d
                z2_edges.extend(lz)
                raw_pair_edges.extend(lr)
                print(
                    f"[Stage2 read] band {done_i}/{len(bands)} "
                    f"z2_edges={len(z2_edges):,} raw_edges={len(raw_pair_edges):,} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    else:
        t_stats, lz, lr = _stage2_zband_worker(
            sorted_z_keys,
            None,
            slab_tids_all,
            pairs_by_max_gz,
            orig96,
            id_to_local,
            str(phase_tile_dir),
            s2,
            overlap,
            band_thresh_z2,
            align_band_thresh,
            min_cosine_conf,
            need_auto_umb,
            g_step,
            n_bin,
        )
        for loc, re_i, im_i, sw_i, g2d in t_stats:
            tile_re[loc] = re_i
            tile_im[loc] = im_i
            tile_sw[loc] = sw_i
            if g2d is not None:
                tile_grad_2d[loc] = g2d
        z2_edges.extend(lz)
        raw_pair_edges.extend(lr)

    # Pass 2A: Solve global Z_2 signs
    signs_arr, z2_stats = _solve_z2_from_edges(n_act, z2_edges)

    # Automatic 2D FFT Helmholtz umbilicus estimation from branch-cut-free sign-synced tile gradients
    if need_auto_umb:
        umbilicus_yx = _estimate_umbilicus_helmholtz_from_slab_grads(
            z_slabs_map, sorted_z_keys, id_to_local, signs_arr, tile_grad_2d, side=side, g_step=g_step
        )
        if umbilicus_yx is not None:
            print(f"[Stage2 umbilicus] Helmholtz 3D curve estimated across {len(umbilicus_yx)} Z-slabs", flush=True)
    del tile_grad_2d

    # Per-tile band-ridge fractional phase alignment c_i in [-0.5, 0.5) so sheets sit on exact integers!
    tile_r = np.hypot(tile_re, tile_im) / np.maximum(tile_sw, 1e-8)
    tile_locked = (tile_sw > 4.0) & (tile_r >= float(min_tile_ridge_r))
    # For sign-aligned s_i * phi_i: sin(2pi s_i phi) = s_i sin(2pi phi), cos(2pi s_i phi) = cos(2pi phi)
    frac_align = np.where(
        tile_locked,
        -np.arctan2(signs_arr.astype(np.float64) * tile_im, tile_re) / (2.0 * math.pi),
        0.0,
    )

    # Pass 2B: Integer-aware Huber offset edges on sign-aligned + band-locked tiles
    centers_zyx = {
        sp.idx: (
            float(sp.origin_zyx[0]) + 0.5 * float(side),
            float(sp.origin_zyx[1]) + 0.5 * float(side),
            float(sp.origin_zyx[2]) + 0.5 * float(side),
        )
        for sp in active_specs
    }

    edge_u, edge_v, edge_delta, edge_w = [], [], [], []
    n_cut_omitted = 0
    n_frust_omitted = 0
    n_int_snapped = 0
    for ti, tj, li, lj, s_ij, raw_diff, w_sum in raw_pair_edges:
        si = int(signs_arr[li])
        sj = int(signs_arr[lj])
        # Drop sign-frustrated edges so noisy inversions never corrupt offset sync!
        if si * sj != s_ij:
            n_frust_omitted += 1
            continue
        if umbilicus_yx is not None:
            ci_zyx = centers_zyx[ti]
            cj_zyx = centers_zyx[tj]
            umb_local = _eval_umbilicus_at_z(umbilicus_yx, 0.5 * (ci_zyx[0] + cj_zyx[0]), coord_scale=1.0)
            if umb_local is not None and _segment_crosses_radial_branch_cut(
                (ci_zyx[1], ci_zyx[2]), (cj_zyx[1], cj_zyx[2]), umb_local, branch_cut_angle_rad
            ):
                n_cut_omitted += 1
                continue
        c_ij = float(si) * raw_diff + (float(frac_align[li]) - float(frac_align[lj]))
        if tile_locked[li] and tile_locked[lj]:
            k_near = round(c_ij)
            frac_err = abs(c_ij - k_near)
            if frac_err < 0.22:
                # Exact integer wrap jump between two clean ridge-locked tiles
                c_use = float(k_near)
                w_use = w_sum * max(0.25, 1.0 - 2.0 * frac_err)
                n_int_snapped += 1
            else:
                c_use = c_ij
                w_use = 0.20 * w_sum
        else:
            c_use = c_ij
            w_use = w_sum
        edge_u.append(li)
        edge_v.append(lj)
        edge_delta.append(c_use)
        edge_w.append(w_use)

    if edge_u:
        prior = np.zeros((n_act,), dtype=np.float64)
        k_off, _corr, residual, degree = solve_robust_graph_offsets(
            prior,
            np.asarray(edge_u, dtype=np.int64),
            np.asarray(edge_v, dtype=np.int64),
            np.asarray(edge_delta, dtype=np.float64),
            np.asarray(edge_w, dtype=np.float64),
            iterations=iterations,
            huber=huber,
            prior_weight=1e-7,
            prior_huber=10.0,
            max_correction=1e4,
            maxiter=2000,
            rtol=1e-6,
            init_from_mst=True,
            error_context="atlas full-volume phase sync",
        )
        # Align solved offsets to integers using circular mean over ridge-locked tiles
        if tile_locked.any():
            ang_k = (2.0 * math.pi) * k_off[tile_locked]
            wt_k = tile_sw[tile_locked]
            c_int = -math.atan2(float((wt_k * np.sin(ang_k)).sum()), float((wt_k * np.cos(ang_k)).sum())) / (2.0 * math.pi)
            k_off = k_off + c_int
            # Snap ridge-locked tiles whose solved offset is cleanly near an integer
            snap_mask = tile_locked & (np.abs(k_off - np.round(k_off)) < 0.25)
            k_off = np.where(snap_mask, np.round(k_off), k_off)
        else:
            k_off = k_off - k_off[0]

        # Recompute exact residuals after integer alignment/snap
        eu_a = np.asarray(edge_u, dtype=np.int64)
        ev_a = np.asarray(edge_v, dtype=np.int64)
        ed_a = np.asarray(edge_delta, dtype=np.float64)
        final_res = k_off[ev_a] - k_off[eu_a] - ed_a
        abs_r = np.abs(final_res)
        off_stats = {
            "edges": int(len(final_res)),
            "supported_tiles": int(np.count_nonzero(degree)),
            "branch_cut_omitted": int(n_cut_omitted),
            "frustrated_omitted": int(n_frust_omitted),
            "int_snapped_edges": int(n_int_snapped),
            "ridge_locked_tiles": int(tile_locked.sum()),
            "edge_residual_median_abs": float(np.median(abs_r)) if len(abs_r) else 0.0,
            "edge_residual_p95_abs": float(np.quantile(abs_r, 0.95)) if len(abs_r) else 0.0,
        }
    else:
        k_off = np.zeros((n_act,), dtype=np.float64)
        off_stats = {
            "edges": 0,
            "supported_tiles": 0,
            "branch_cut_omitted": int(n_cut_omitted),
            "frustrated_omitted": int(n_frust_omitted),
        }

    # Combine integer wrap offset + per-tile band-ridge fractional lock into total offset per tile
    offsets_arr = k_off + frac_align

    # Exact global circular alignment & resultant R computed analytically from cached per-tile stats!
    ang_off = (2.0 * math.pi) * offsets_arr
    cos_o = np.cos(ang_off)
    sin_o = np.sin(ang_off)
    s_f = signs_arr.astype(np.float64)
    sum_cos = float(np.sum(tile_re * cos_o - (s_f * tile_im) * sin_o))
    sum_sin = float(np.sum((s_f * tile_im) * cos_o + tile_re * sin_o))
    sum_w = float(np.sum(tile_sw))

    if sum_w > 1e-8:
        c_global = -math.atan2(sum_sin, sum_cos) / (2.0 * math.pi)
        circ_r = math.hypot(sum_cos, sum_sin) / sum_w
    else:
        c_global = 0.0
        circ_r = 0.0

    print(
        f"[Stage2 sync] tiles={n_act} pairs={len(pairs_global)} "
        f"z2_edges={z2_stats['edges']} frust={z2_stats['frustrated']} | "
        f"off_edges={off_stats['edges']} int_snap={off_stats.get('int_snapped_edges', 0)} "
        f"locked={off_stats.get('ridge_locked_tiles', 0)} "
        f"med_res={off_stats.get('edge_residual_median_abs', 0.0):.4f} "
        f"p95={off_stats.get('edge_residual_p95_abs', 0.0):.4f} | "
        f"c_global={c_global:+.4f} circ_R={circ_r:.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    return {
        "active_tile_ids": [sp.idx for sp in active_specs],
        "signs": {str(sp.idx): int(signs_arr[loc]) for loc, sp in enumerate(active_specs)},
        "offsets": {str(sp.idx): float(offsets_arr[loc]) for loc, sp in enumerate(active_specs)},
        "c_global": float(c_global),
        "circ_R": float(circ_r),
        "umbilicus_curve": umbilicus_yx if isinstance(umbilicus_yx, list) else None,
        "z2_stats": z2_stats,
        "offset_stats": off_stats,
    }


# ---------------------------------------------------------------------------
# 7) Stage 3: Out-of-Core Streaming Phase Blending -> phase Zarr
# ---------------------------------------------------------------------------


def _finalize_and_write_phase_chunk(
    ckey: tuple[int, int, int],
    out_shape: tuple[int, int, int],
    chunk_size: int,
    phase_num: np.ndarray,
    w_den: np.ndarray,
    fg_mask: np.ndarray | None,
    reader,
    z_phase: ZarrWriter,
    phase_dtype: str,
) -> None:
    lo, hi = _chunk_bounds(ckey, out_shape, chunk_size)
    sl3 = tuple(slice(lo[a], hi[a]) for a in range(3))
    if fg_mask is not None:
        valid = fg_mask & (w_den > 0.0)
    else:
        ct_chunk = np.asarray(reader[sl3[0], sl3[1], sl3[2]])
        valid = (ct_chunk > 0) & (w_den > 0.0)
    if not valid.any():
        return
    out = np.zeros(phase_num.shape, dtype=np.float32)
    out[valid] = phase_num[valid] / w_den[valid]
    z_phase[sl3] = out.astype(np.float16) if phase_dtype == "float16" else out


def _branch_cut_side_mask(
    origin_zyx: tuple[int, int, int],
    valid_shape_zyx: tuple[int, int, int],
    umbilicus: tuple[float, float] | list[list[float]] | np.ndarray,
    branch_cut_angle_rad: float,
    *,
    coord_scale: float = 1.0,
) -> np.ndarray | None:
    """Return a `(1, H, W)` bool mask keeping voxels on the SAME side of the per-Z radial branch cut as the tile center."""
    oz, oy, ox = origin_zyx
    vd, vh, vw = valid_shape_zyx
    umb_local = _eval_umbilicus_at_z(umbilicus, float(oz) + 0.5 * float(vd), coord_scale=coord_scale)
    if umb_local is None:
        return None
    uy, ux = umb_local
    cy = oy + 0.5 * vh
    cx = ox + 0.5 * vw
    # Check if tile bounding box even straddles the branch cut ray
    corners = [(oy, ox), (oy, ox + vw), (oy + vh, ox), (oy + vh, ox + vw)]
    if not any(_segment_crosses_radial_branch_cut((cy, cx), c, (uy, ux), branch_cut_angle_rad) for c in corners):
        return None
    ang_c = (math.atan2(cy - uy, cx - ux) - branch_cut_angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    yy = np.arange(oy, oy + vh, dtype=np.float32)[:, None] - uy
    xx = np.arange(ox, ox + vw, dtype=np.float32)[None, :] - ux
    ang_v = (np.arctan2(yy, xx) - branch_cut_angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    # Same side of cut ray (angle 0) if sign agrees or angle diff < pi/2 away from cut
    crosses = ((ang_c > 0.0) & (ang_v < 0.0) | (ang_c < 0.0) & (ang_v > 0.0)) & (np.abs(ang_c - ang_v) < math.pi)
    return (~crosses)[None, :, :]


def _stage3_blend_zband_worker(
    cz_lo: int,
    cz_hi: int,
    tile_records: list[tuple[int, tuple[int, int, int], tuple[int, int, int], float, float]],
    phase_tile_dir_str: str,
    phase_zarr_path: str,
    out_shape: tuple[int, int, int],
    s2: int,
    overlap: int,
    chunk_size: int,
    phase_dtype: str,
    umbilicus: tuple[float, float] | list[list[float]] | None,
    branch_cut_angle_rad: float,
) -> int:
    """Blend all half-res tiles touching Z-chunk band `[cz_lo, cz_hi)` directly into `ZarrWriter`."""
    phase_tile_dir = Path(phase_tile_dir_str)
    z_phase = ZarrWriter.open(phase_zarr_path, skip_empty=True)
    taper = _raised_cosine_taper_3d((s2, s2, s2), margin=max(1, overlap // 2)) + 1e-4

    # Count exact remaining tile touches per chunk inside [cz_lo, cz_hi)
    rem: dict[tuple[int, int, int], int] = {}
    for _tid, po, pvs, _sig, _off in tile_records:
        for ck in _chunks_touched_by_tile(po, pvs, chunk_size):
            if cz_lo <= ck[0] < cz_hi:
                rem[ck] = rem.get(ck, 0) + 1

    bufs: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    n_written = 0
    for tid, po, pvs, sigma, off in tile_records:
        phi96, _, fg96 = _load_phase_tile(phase_tile_dir / f"t{tid:07d}.bin")
        p_arr = (sigma * phi96 + off).astype(np.float32, copy=False)
        vd, vh, vw = pvs
        w_tile = taper[:vd, :vh, :vw]
        if umbilicus is not None:
            bmask = _branch_cut_side_mask(po, pvs, umbilicus, branch_cut_angle_rad, coord_scale=0.5)
            if bmask is not None:
                w_tile = w_tile * bmask.astype(np.float32)

        for ck in _chunks_touched_by_tile(po, pvs, chunk_size):
            if not (cz_lo <= ck[0] < cz_hi):
                continue
            lo, hi = _chunk_bounds(ck, out_shape, chunk_size)
            cshape = tuple(hi[a] - lo[a] for a in range(3))
            entry = bufs.get(ck)
            if entry is None:
                entry = (
                    np.zeros(cshape, dtype=np.float32),
                    np.zeros(cshape, dtype=np.float32),
                    np.zeros(cshape, dtype=bool),
                    np.zeros(cshape, dtype=np.float32),
                    np.zeros(cshape, dtype=np.float32),
                )
                bufs[ck] = entry
            p_num, w_den, fg_m, p_num2, w_den2 = entry
            ov_lo = tuple(max(po[a], lo[a]) for a in range(3))
            ov_hi = tuple(min(po[a] + pvs[a], hi[a]) for a in range(3))
            t_sl = tuple(slice(ov_lo[a] - po[a], ov_hi[a] - po[a]) for a in range(3))
            c_sl = tuple(slice(ov_lo[a] - lo[a], ov_hi[a] - lo[a]) for a in range(3))
            wt_ov = w_tile[t_sl]
            _accumulate_phase_consensus_2slot(
                p_num[c_sl], w_den[c_sl], p_num2[c_sl], w_den2[c_sl], p_arr[t_sl], wt_ov
            )
            fg_m[c_sl] |= fg96[t_sl]

            rem[ck] -= 1
            if rem[ck] == 0:
                p_num_f, w_den_f, fg_f, p_num2_f, w_den2_f = bufs.pop(ck)
                p_res, w_res = _resolve_phase_consensus_2slot(p_num_f, w_den_f, p_num2_f, w_den2_f)
                _finalize_and_write_phase_chunk(
                    ck, out_shape, chunk_size, p_res, w_res, fg_f, None, z_phase, phase_dtype
                )
                n_written += 1
    return n_written


def run_stage3_blend_phase(
    specs: list[TileSpec],
    sync: dict[str, Any],
    phase_tile_dir: Path,
    spill_dir: Path,
    volume_location: str,
    volume_scale: int,
    phase_zarr_path: str,
    *,
    vol_shape: tuple[int, int, int],
    half_res: bool = True,
    side: int = 192,
    overlap: int = 38,
    chunk_size: int = 128,
    phase_dtype: str = "float32",
    max_ram_chunks: int = 64,
    umbilicus_yx: tuple[float, float] | list[list[float]] | None = None,
    branch_cut_angle_rad: float = 0.0,
    cache_dir: str | None = None,
    cache_writes: bool = False,
    reader_cache_mb: int = 512,
    merge_workers: int = 4,
) -> dict[str, Any]:
    """Stream synced `phi_96_refined` tiles -> blended `phase` Zarr (native 96^3 half-res or 192^3 full-res)."""
    t0 = time.time()
    signs = sync["signs"]
    offsets = sync["offsets"]
    c_global = float(sync["c_global"])
    umb_use = umbilicus_yx if umbilicus_yx is not None else sync.get("umbilicus_curve")
    active_specs = [sp for sp in specs if str(sp.idx) in signs]
    if not active_specs:
        return {"direct_chunks": 0, "merged_chunks": 0, "elapsed_s": 0.0}

    s2 = side // 2
    out_shape = tuple((v + 1) // 2 for v in vol_shape) if half_res else vol_shape
    coord_scale = 0.5 if half_res else 1.0

    # Fast parallel Z-chunk band path for half-res large volumes (zero spills, 10-20x faster!)
    n_cz = math.ceil(out_shape[0] / chunk_size)
    n_par = max(1, min(int(merge_workers), n_cz))
    if half_res and n_par > 1 and len(active_specs) >= 256:
        bands = []
        for bi in range(n_par):
            cz_lo = (bi * n_cz) // n_par
            cz_hi = ((bi + 1) * n_cz) // n_par
            if cz_lo < cz_hi:
                bands.append((cz_lo, cz_hi))
        band_tiles: list[list[tuple[int, tuple[int, int, int], tuple[int, int, int], float, float]]] = [
            [] for _ in bands
        ]
        for sp in active_specs:
            po, pvs = _half_tile_geom(sp)
            cz0 = po[0] // chunk_size
            cz1 = (po[0] + pvs[0] - 1) // chunk_size
            rec = (
                sp.idx,
                po,
                pvs,
                float(signs[str(sp.idx)]),
                float(offsets[str(sp.idx)]) + c_global,
            )
            for bi, (blo, bhi) in enumerate(bands):
                if cz1 >= blo and cz0 < bhi:
                    band_tiles[bi].append(rec)

        total_written = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(bands)) as ex:
            futs = [
                ex.submit(
                    _stage3_blend_zband_worker,
                    blo,
                    bhi,
                    band_tiles[bi],
                    str(phase_tile_dir),
                    phase_zarr_path,
                    out_shape,
                    s2,
                    overlap,
                    chunk_size,
                    phase_dtype,
                    umb_use,
                    branch_cut_angle_rad,
                )
                for bi, (blo, bhi) in enumerate(bands)
            ]
            for bi, f in enumerate(concurrent.futures.as_completed(futs), 1):
                total_written += int(f.result())
                print(
                    f"[Stage3 phase half-res parallel] {bi}/{len(bands)} z-bands done "
                    f"(chunks={total_written:,} | {time.time() - t0:.1f}s)",
                    flush=True,
                )
        return {"direct_chunks": total_written, "merged_chunks": 0, "elapsed_s": time.time() - t0}

    reader = None
    if not half_res:
        mem_cache = MemoryCache(int(reader_cache_mb) << 20)
        reader = open_zarr(
            volume_location,
            level=volume_scale,
            cache_dir=cache_dir,
            cache_writes=cache_writes,
            memory_cache=mem_cache,
            threads=2,
            connections=4,
        )
    z_phase = ZarrWriter.open(phase_zarr_path, skip_empty=True)
    taper = (
        _raised_cosine_taper_3d((s2, s2, s2), margin=max(1, overlap // 2)) + 1e-4
        if half_res
        else _raised_cosine_taper_3d((side, side, side), margin=max(1, overlap)) + 1e-4
    )

    rem: dict[tuple[int, int, int], int] = {}
    for sp in active_specs:
        po, pvs = _half_tile_geom(sp) if half_res else (sp.origin_zyx, sp.valid_shape_zyx)
        for ck in _chunks_touched_by_tile(po, pvs, chunk_size):
            rem[ck] = rem.get(ck, 0) + 1

    phase_acc = BoundedFieldAccumulator(
        out_shape=out_shape,
        chunk_size=chunk_size,
        channels=0,
        remaining_local=rem,
        shared_chunks=set(),
        finalize_fn=lambda ck, n, w, f: _finalize_and_write_phase_chunk(
            ck, out_shape, chunk_size, n, w, (f if half_res else None), reader, z_phase, phase_dtype
        ),
        spill_dir=spill_dir,
        spill_ext="ph",
        worker_id=0,
        max_ram_chunks=max_ram_chunks,
        consensus_phase_tol=_PHASE_CONSENSUS_TOL,
    )

    for step_i, sp in enumerate(active_specs, 1):
        phi96, _, fg96 = _load_phase_tile(phase_tile_dir / f"t{sp.idx:07d}.bin")
        sigma = float(signs[str(sp.idx)])
        off = float(offsets[str(sp.idx)]) + c_global
        phi96_sync = (sigma * phi96 + off).astype(np.float32, copy=False)

        if half_res:
            po, pvs = _half_tile_geom(sp)
            p_arr = phi96_sync
            fg_arr = fg96
        else:
            po, pvs = sp.origin_zyx, sp.valid_shape_zyx
            p_arr = trilinear_upsample_3d(
                torch.from_numpy(phi96_sync)[None, None], (side, side, side)
            )[0, 0].numpy()
            fg_arr = np.ones((side, side, side), dtype=bool)

        w_tile = taper
        if umb_use is not None:
            bmask = _branch_cut_side_mask(po, pvs, umb_use, branch_cut_angle_rad, coord_scale=coord_scale)
            if bmask is not None:
                w_tile = taper.copy()
                vd, vh, vw = pvs
                w_tile[:vd, :vh, :vw] *= bmask.astype(np.float32)

        phase_acc.add_tile(po, pvs, p_arr, fg_arr, w_tile)

        if step_i % 500 == 0 or step_i == len(active_specs):
            print(
                f"[Stage3 phase {'half-res' if half_res else 'full-res'}] {step_i}/{len(active_specs)} tiles "
                f"(direct_chunks={phase_acc.n_direct_writes} spills={phase_acc.n_spills} | {time.time() - t0:.1f}s)",
                flush=True,
            )

    phase_acc.flush_remaining()
    n_merged = _merge_spilled_field_chunks(
        spill_dir,
        "ph",
        lambda ck, n, w, f: _finalize_and_write_phase_chunk(
            ck, out_shape, chunk_size, n, w, (f if half_res else None), reader, z_phase, phase_dtype
        ),
        merge_workers=1 if not half_res else merge_workers,
    )
    return {"direct_chunks": phase_acc.n_direct_writes, "merged_chunks": n_merged, "elapsed_s": time.time() - t0}


# ---------------------------------------------------------------------------
# 8) Top-Level Orchestrator & CLI
# ---------------------------------------------------------------------------


def _load_umbilicus_yx(
    umbilicus_yx: tuple[float, float] | None,
    umbilicus_json: str | None,
    volume_scale: int,
) -> tuple[float, float] | list[list[float]] | None:
    if umbilicus_yx is not None:
        return (float(umbilicus_yx[0]), float(umbilicus_yx[1]))
    if not umbilicus_json:
        return None
    raw = json.loads(Path(umbilicus_json).read_text())
    pts = raw if isinstance(raw, list) else raw.get("control_points", raw.get("points", raw.get("umbilicus", [])))
    if not pts:
        return None
    scale = float(1 << int(volume_scale))
    if isinstance(pts[0], dict):
        # {"x": ..., "y": ..., "z": ...} in scale-0 coordinates
        arr = np.asarray([[float(p["z"]), float(p["y"]), float(p["x"])] for p in pts], dtype=np.float64) / scale
    else:
        # [x, y, z] in scale-0 coordinates -> [z, y, x]
        a0 = np.asarray(pts, dtype=np.float64) / scale
        arr = np.stack([a0[:, 2], a0[:, 1], a0[:, 0]], axis=-1)
    order = np.argsort(arr[:, 0])
    return arr[order].tolist()


def run_volume_inference(
    *,
    volume: str,
    out_dir: str | Path,
    ckpt: str | Path | None = None,
    model_override: torch.nn.Module | None = None,
    volume_scale: int = 2,
    cache_dir: str | None = None,
    cache_writes: bool = False,
    z_range: tuple[int, int] | None = None,
    bbox_zyx: tuple[int, int, int, int, int, int] | None = None,
    side: int = 192,
    overlap: int = 38,
    chunk_size: int = 128,
    q_phase_half_res: bool = True,
    q_dtype: str = "int8",
    phase_dtype: str = "float32",
    gpus: list[int] | None = None,
    batch_size: int = 2,
    compile_model: bool = False,
    fp32: bool = False,
    use_raw_model: bool = False,
    vit_attention_mode: str | None = None,
    ct_norm: str | None = None,
    tta: str = DEFAULT_TTA_MODE,
    emit_tifxyz: bool = True,
    tifxyz_step: int = 2,
    tifxyz_min_band: float = 0.25,
    tifxyz_workers: int = 4,
    umbilicus_yx: tuple[float, float] | None = None,
    umbilicus_json: str | None = None,
    branch_cut_angle_deg: float = 0.0,
    max_ram_chunks: int = 48,
    merge_workers: int = 8,
    reader_cache_mb: int = 1024,
    reader_threads: int = 4,
    reader_connections: int = 16,
    keep_scratch: bool = False,
    overwrite: bool = False,
    resume_from_stage2: bool = False,
    reuse_stage2_sync: bool = False,
    sheet_graph_phase: bool = False,
    afv_path: str | Path | None = None,
    log_every: int = 50,
) -> dict[str, Any]:
    """Run full-volume overlapping Atlas v14 inference end-to-end."""
    if ckpt is None and model_override is None and not resume_from_stage2:
        raise ValueError("Provide either `ckpt` or `model_override`")
    if overlap < 4 or overlap >= side // 2:
        raise ValueError(f"overlap must be in [4, {side // 2 - 1}], got {overlap}")
    if (side - overlap) % 2 != 0:
        raise ValueError(f"stride (side - overlap = {side - overlap}) must be even for exact 96^3 phase sync")
    if q_dtype not in ("float16", "int8", "float32"):
        raise ValueError(f"Unsupported q_dtype={q_dtype!r}")
    if phase_dtype not in ("float32", "float16"):
        raise ValueError(f"Unsupported phase_dtype={phase_dtype!r}")
    if ct_norm is not None and str(ct_norm) not in CT_NORM_MODES:
        raise ValueError(f"Unsupported ct_norm={ct_norm!r}; expected one of {CT_NORM_MODES}")
    if str(tta) not in TTA_MODES:
        raise ValueError(f"Unsupported tta={tta!r}; expected one of {TTA_MODES}")

    t_all = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    fields_zarr = out_p / "fields.zarr"
    tifxyz_dir = out_p / "tifxyz"
    scratch_dir = out_p / "scratch"
    phase_tile_dir = scratch_dir / "phase_tiles"
    bq_spill_dir = scratch_dir / "bq_spill"
    ph_spill_dir = scratch_dir / "ph_spill"
    for d in (phase_tile_dir, bq_spill_dir, ph_spill_dir):
        d.mkdir(parents=True, exist_ok=True)
    if emit_tifxyz:
        tifxyz_dir.mkdir(parents=True, exist_ok=True)

    # Probe volume shape & voxel size at requested level
    probe = open_zarr(
        volume,
        level=int(volume_scale),
        cache_dir=cache_dir,
        cache_writes=cache_writes,
        threads=2,
        connections=4,
    )
    vol_shape = tuple(int(v) for v in probe.shape[:3])
    voxel_um = None
    try:
        vs = getattr(probe, "voxel_size", None)
        if vs is not None and float(vs) > 0:
            voxel_um = float(vs)
    except Exception:
        voxel_um = None

    if bbox_zyx is not None:
        z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox_zyx)
    else:
        z0, y0, x0, z1, y1, x1 = (0, 0, 0, vol_shape[0], vol_shape[1], vol_shape[2])
    if z_range is not None:
        z0 = max(z0, int(z_range[0]))
        z1 = min(z1, int(z_range[1]))
    z0, y0, x0 = max(0, z0), max(0, y0), max(0, x0)
    if q_phase_half_res:
        # Snap bbox start down to even so every tile origin aligns cleanly with the half-res (96^3) grid
        z0, y0, x0 = z0 & ~1, y0 & ~1, x0 & ~1
    z1, y1, x1 = min(vol_shape[0], z1), min(vol_shape[1], y1), min(vol_shape[2], x1)
    bbox = (z0, y0, x0, z1, y1, x1)

    stride = side - overlap
    coarse_fg = _probe_coarse_foreground_mask(
        volume, int(volume_scale), vol_shape, bbox, cache_dir=cache_dir, cache_writes=cache_writes
    )
    specs = build_tile_specs(
        vol_shape, bbox, side=side, stride=stride, chunk_size=chunk_size, coarse_fg=coarse_fg
    )
    half_shape = tuple((v + 1) // 2 for v in vol_shape)
    qp_shape = half_shape if q_phase_half_res else vol_shape
    qp_ds = 2 if q_phase_half_res else 1
    qp_voxel_um = (voxel_um * qp_ds) if voxel_um is not None else None

    print(
        f"[Atlas Infer] volume={volume} scale={volume_scale} shape={vol_shape} "
        f"voxel_um={voxel_um} bbox={bbox} | side={side} overlap={overlap} stride={stride} "
        f"({100.0 * overlap / side:.1f}%) | q_phase_res={qp_shape} (ds={qp_ds}x, q={q_dtype}, phase={phase_dtype}) | "
        f"candidate_tiles={len(specs)}",
        flush=True,
    )

    # Create output Zarr group & arrays (band uint8 @ full res; Q & phase @ half or full res)
    group_attrs = {
        "source_volume": str(volume),
        "volume_scale": int(volume_scale),
        "voxel_size_um": voxel_um,
        "q_phase_half_res": bool(q_phase_half_res),
        "q_phase_downsample": int(qp_ds),
        "q_phase_voxel_size_um": qp_voxel_um,
        "checkpoint": str(ckpt) if ckpt is not None else "in_memory",
        "tile_side": int(side),
        "tile_overlap": int(overlap),
        "tile_stride": int(stride),
        "q_channels": list(_Q_CHANNEL_NAMES),
        "q_dtype": str(q_dtype),
        "q_scale": 127.0 if q_dtype == "int8" else 1.0,
        "phase_dtype": str(phase_dtype),
        "band_encoding": "uint8_prob_0_255",
        "bbox_zyx": list(bbox),
    }
    c3_full = (min(chunk_size, vol_shape[0]), min(chunk_size, vol_shape[1]), min(chunk_size, vol_shape[2]))
    c3_qp = (min(chunk_size, qp_shape[0]), min(chunk_size, qp_shape[1]), min(chunk_size, qp_shape[2]))
    band_path = str(fields_zarr / "band")
    q_path = str(fields_zarr / "Q")
    phase_path = str(fields_zarr / "phase")
    if not resume_from_stage2:
        create_group(fields_zarr, attrs=group_attrs, version=2, overwrite=overwrite)
        zb = ZarrWriter.create(
            band_path, shape=vol_shape, chunks=c3_full, dtype="uint8",
            compressor="blosc", cname="zstd", shuffle=1, fill_value=0,
            version=2, overwrite=True, skip_empty=True,
        )
        zb.attrs.put({"voxel_size_um": voxel_um, "downsample_factor": 1, "encoding": "uint8_prob_0_255"})
        zq = ZarrWriter.create(
            q_path, shape=(5, *qp_shape), chunks=(5, *c3_qp), dtype=q_dtype,
            compressor="blosc", cname="zstd", shuffle=1, fill_value=0,
            version=2, overwrite=True, skip_empty=True,
        )
        zq.attrs.put({
            "voxel_size_um": qp_voxel_um,
            "downsample_factor": int(qp_ds),
            "channels": list(_Q_CHANNEL_NAMES),
            "scale": 127.0 if q_dtype == "int8" else 1.0,
        })
    zp = ZarrWriter.create(
        phase_path, shape=qp_shape, chunks=c3_qp, dtype=phase_dtype,
        compressor="blosc", cname="zstd", shuffle=1, fill_value=0.0,
        version=2, overwrite=True, skip_empty=True,
    )
    zp.attrs.put({"voxel_size_um": qp_voxel_um, "downsample_factor": int(qp_ds)})

    # Shard contiguous slices of locality-sorted tiles across workers to minimize cross-worker shared chunks
    gpu_list: list[int | None] = list(gpus) if gpus else ([0] if torch.cuda.is_available() and model_override is None else [None])
    if model_override is not None:
        gpu_list = [None]
    n_workers = max(1, min(len(gpu_list), max(1, len(specs))))
    shards: list[list[TileSpec]] = []
    for wi in range(n_workers):
        s_lo = (wi * len(specs)) // n_workers
        s_hi = ((wi + 1) * len(specs)) // n_workers
        shards.append(specs[s_lo:s_hi])

    def _find_shared(half_geom: bool) -> set[tuple[int, int, int]]:
        owners: dict[tuple[int, int, int], int] = {}
        shared: set[tuple[int, int, int]] = set()
        for wi, sh in enumerate(shards):
            seen_w: set[tuple[int, int, int]] = set()
            for sp in sh:
                o, vs = _half_tile_geom(sp) if half_geom else (sp.origin_zyx, sp.valid_shape_zyx)
                for ck in _chunks_touched_by_tile(o, vs, chunk_size):
                    seen_w.add(ck)
            for ck in seen_w:
                if ck in owners:
                    shared.add(ck)
                else:
                    owners[ck] = wi
        return shared

    shared_band_chunks = _find_shared(False)
    shared_q_chunks = _find_shared(q_phase_half_res)

    worker_cfg = {
        "volume": volume,
        "volume_scale": int(volume_scale),
        "vol_shape": vol_shape,
        "q_phase_half_res": bool(q_phase_half_res),
        "q_shape": qp_shape,
        "voxel_size_um": voxel_um,
        "cache_dir": cache_dir,
        "cache_writes": bool(cache_writes),
        "ckpt": str(ckpt) if ckpt is not None else "",
        "use_raw_model": bool(use_raw_model),
        "compile_model": bool(compile_model),
        "vit_attention_mode": vit_attention_mode,
        "ct_norm": ct_norm,
        "tta": str(tta),
        "fp32": bool(fp32),
        "side": int(side),
        "overlap": int(overlap),
        "chunk_size": int(chunk_size),
        "batch_size": int(batch_size),
        "band_zarr": band_path,
        "q_zarr": q_path,
        "q_dtype": str(q_dtype),
        "phase_tile_dir": str(phase_tile_dir),
        "bq_spill_dir": str(bq_spill_dir),
        "tifxyz_dir": str(tifxyz_dir),
        "emit_tifxyz": bool(emit_tifxyz),
        "tifxyz_step": int(tifxyz_step),
        "tifxyz_min_band": float(tifxyz_min_band),
        "tifxyz_workers": int(tifxyz_workers),
        "max_ram_chunks": int(max_ram_chunks),
        "reader_cache_mb": int(reader_cache_mb),
        "reader_threads": int(reader_threads),
        "reader_connections": int(reader_connections),
        "log_every": int(log_every),
    }

    # --- Stage 1 ---
    if resume_from_stage2:
        s1_results = []
        n_band_merged = 0
        n_q_merged = 0
    else:
        if n_workers == 1:
            s1_results = [
                _stage1_worker(
                    0, gpu_list[0], shards[0], shared_band_chunks, shared_q_chunks, worker_cfg, model_override=model_override
                )
            ]
        else:
            ctx = mp.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                futs = [
                    ex.submit(_stage1_worker, wi, gpu_list[wi], shards[wi], shared_band_chunks, shared_q_chunks, worker_cfg)
                    for wi in range(n_workers)
                ]
                s1_results = [f.result() for f in futs]

        n_band_merged = _merge_spilled_field_chunks(
            bq_spill_dir,
            "bnd",
            lambda ck, n, w, f: _finalize_and_write_band_chunk(
                ck, vol_shape, chunk_size, n, w, f, ZarrWriter.open(band_path, skip_empty=True)
            ),
            merge_workers=merge_workers,
        )
        n_q_merged = _merge_spilled_field_chunks(
            bq_spill_dir,
            "q5",
            lambda ck, n, w, f: _finalize_and_write_q_chunk(
                ck, qp_shape, chunk_size, n, w, f, ZarrWriter.open(q_path, skip_empty=True), q_dtype
            ),
            merge_workers=merge_workers,
        )
        print(
            f"[Stage1 done] inferred={sum(r['inferred'] for r in s1_results)} "
            f"empty_skipped={sum(r['empty_skipped'] for r in s1_results)} "
            f"surfaces={sum(r['surfaces'] for r in s1_results)} "
            f"band_merged={n_band_merged} q_merged={n_q_merged}",
            flush=True,
        )

    # --- Stage 2: Global Phase Sync ---
    umb = _load_umbilicus_yx(umbilicus_yx, umbilicus_json, int(volume_scale))
    branch_rad = math.radians(float(branch_cut_angle_deg))
    sync_path = out_p / "phase_sync.json"
    if reuse_stage2_sync and sync_path.is_file():
        sync = json.loads(sync_path.read_text())
        print(
            f"[Stage2 reuse] Loaded existing {sync_path} "
            f"(tiles={len(sync.get('active_tile_ids', []))}, "
            f"umbilicus_slabs={len(sync['umbilicus_curve']) if isinstance(sync.get('umbilicus_curve'), list) else 0})",
            flush=True,
        )
    else:
        sync = run_stage2_phase_sync(
            specs,
            phase_tile_dir,
            side=side,
            overlap=overlap,
            umbilicus_yx=umb,
            branch_cut_angle_rad=branch_rad,
            sync_workers=max(1, int(merge_workers)),
        )
        sync_path.write_text(json.dumps(sync, indent=2))

    # --- Stage 3: Phase Zarr reconstruction (3-side convex sheet-branch graph OR tile-offset blend) ---
    if sheet_graph_phase and q_phase_half_res:
        from .sheet_graph_sync import reconstruct_sheet_graph_phase_zarr

        s3_stats = reconstruct_sheet_graph_phase_zarr(
            specs,
            sync,
            phase_tile_dir,
            q_path if q_path.exists() else None,
            phase_path,
            vol_shape=vol_shape,
            side=side,
            overlap=overlap,
            chunk_size=chunk_size,
            phase_dtype=phase_dtype,
            umbilicus_yx=umb,
            afv_path=afv_path,
            workers=max(1, int(merge_workers)),
        )
    else:
        s3_stats = run_stage3_blend_phase(
            specs,
            sync,
            phase_tile_dir,
            ph_spill_dir,
            volume,
            int(volume_scale),
            phase_path,
            vol_shape=vol_shape,
            half_res=q_phase_half_res,
            side=side,
            overlap=overlap,
            chunk_size=chunk_size,
            phase_dtype=phase_dtype,
            max_ram_chunks=max_ram_chunks,
            umbilicus_yx=umb,
            branch_cut_angle_rad=branch_rad,
            cache_dir=cache_dir,
            cache_writes=cache_writes,
            reader_cache_mb=reader_cache_mb,
            merge_workers=merge_workers,
        )

    if not keep_scratch:
        shutil.rmtree(scratch_dir, ignore_errors=True)

    summary = {
        "volume": str(volume),
        "volume_scale": int(volume_scale),
        "voxel_size_um": voxel_um,
        "vol_shape": list(vol_shape),
        "q_phase_half_res": bool(q_phase_half_res),
        "q_phase_shape": list(qp_shape),
        "q_phase_voxel_size_um": qp_voxel_um,
        "bbox_zyx": list(bbox),
        "tile_side": int(side),
        "tile_overlap": int(overlap),
        "tile_stride": int(stride),
        "tta": str(tta),
        "stage1": s1_results,
        "band_merged_chunks": int(n_band_merged),
        "q_merged_chunks": int(n_q_merged),
        "stage2_sync": {
            "n_active_tiles": len(sync["active_tile_ids"]),
            "c_global": sync["c_global"],
            "circ_R": sync["circ_R"],
            "z2_stats": sync["z2_stats"],
            "offset_stats": sync["offset_stats"],
        },
        "stage3_phase": s3_stats,
        "elapsed_total_s": time.time() - t_all,
    }
    (out_p / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[Atlas Infer DONE] total={summary['elapsed_total_s']:.1f}s -> {out_p}", flush=True)
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Full-volume tiled Atlas v14 inference -> blended Zarr (band, Q, phase) + per-cube tifxyz",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--volume", required=True, help="Input OME-Zarr path or S3/HTTP URL")
    p.add_argument("--volume-scale", type=int, default=2, help="Pyramid level to infer (e.g. 2 = /4 -> 9.6 um on 2.4 um scan)")
    p.add_argument("--ckpt", required=True, help="Atlas v14 checkpoint path (.pt)")
    p.add_argument("--out", required=True, help="Output directory (creates fields.zarr and tifxyz/)")
    p.add_argument("--cache-dir", default=None, help="Optional vc_reader Zarr disk cache directory")
    p.add_argument("--cache-writes", action="store_true", help="Populate disk cache with fetched remote chunks")
    p.add_argument("--z-range", type=int, nargs=2, default=None, metavar=("Z0", "Z1"), help="Z slice range in volume-scale coords")
    p.add_argument("--bbox", type=int, nargs=6, default=None, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"), help="Optional 3D bounding box in volume-scale coords")
    p.add_argument("--side", type=int, default=192, help="Tile cube size")
    p.add_argument("--overlap", type=int, default=38, help="Voxel overlap between adjacent tiles (~20%% of 192)")
    p.add_argument("--chunk-size", type=int, default=128, help="Output Zarr spatial chunk size")
    p.add_argument("--q-phase-half-res", action=argparse.BooleanOptionalAction, default=True, help="Write Q and phase at half resolution (96^3 per 192^3 tile -> 8x smaller; phase is mathematically lossless); pass --no-q-phase-half-res for full resolution")
    p.add_argument("--q-dtype", choices=("int8", "float16", "float32"), default="int8", help="Dtype for 5-ch symmetric tensor Q (int8 scales [-1,1]->[-127,127], ~0.17 deg error)")
    p.add_argument("--phase-dtype", choices=("float32", "float16"), default="float32", help="Dtype for continuous phase field")
    p.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (or 'cpu' for CPU)")
    p.add_argument("--batch-size", type=int, default=2, help="Inference batch size per GPU")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on model")
    p.add_argument("--fp32", action="store_true", help="Disable bf16 autocast")
    p.add_argument("--use-raw-model", action="store_true", help="Use raw model weights instead of EMA")
    p.add_argument("--vit-attention-mode", default=None, help="Override vit_attention_mode from checkpoint cfg")
    p.add_argument("--ct-norm", default=None, choices=CT_NORM_MODES, help="Override vc_reader CT normalization mode from checkpoint cfg")
    p.add_argument("--tta", default=DEFAULT_TTA_MODE, choices=TTA_MODES, help="Test-time augmentation (default: %(default)s, median of aligned Z/Y/X-up phases)")
    p.add_argument("--no-tifxyz", action="store_true", help="Skip per-cube tifxyz extraction")
    p.add_argument("--tifxyz-step", type=int, default=2, help="Voxel spacing for tifxyz contour grids (scale=1/step)")
    p.add_argument("--tifxyz-min-band", type=float, default=0.25, help="Minimum mean band prob to emit a tifxyz surface")
    p.add_argument("--tifxyz-workers", type=int, default=4, help="CPU threads per GPU for async tifxyz extraction")
    p.add_argument("--umbilicus-yx", type=float, nargs=2, default=None, metavar=("Y", "X"), help="Optional umbilicus (Y, X) in volume-scale coords for radial branch cut")
    p.add_argument("--umbilicus-json", default=None, help="Optional scale-0 umbilicus.json path for radial branch cut")
    p.add_argument("--branch-cut-angle-deg", type=float, default=0.0, help="Radial branch cut angle in degrees")
    p.add_argument("--max-ram-chunks", type=int, default=48, help="Max active output chunks held in RAM per worker before spilling")
    p.add_argument("--merge-workers", type=int, default=8, help="CPU threads for merging spilled chunks")
    p.add_argument("--reader-cache-mb", type=int, default=512, help="Per-worker Zarr memory cache (MB)")
    p.add_argument("--keep-scratch", action="store_true", help="Keep scratch phase_tiles after completion")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing fields.zarr group")
    p.add_argument("--resume-from-stage2", action="store_true", help="Skip Stage 1 and re-run phase sync + blending from existing scratch/phase_tiles")
    p.add_argument("--reuse-stage2-sync", action="store_true", help="Reuse existing phase_sync.json signs and umbilicus curve instead of recomputing Stage 2")
    p.add_argument("--sheet-graph-phase", action="store_true", help="Use pure-unblended 3-side convex sheet-branch graph sync for Stage 3 phase Zarr")
    p.add_argument("--afv-path", default=None, help="Optional fibers.afv SQLite centerline database for sheet-graph phase synchronization")
    p.add_argument("--log-every", type=int, default=50, help="Log progress every N tiles per worker")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if str(args.gpus).strip().lower() == "cpu":
        gpu_list = None
    else:
        gpu_list = [int(g.strip()) for g in str(args.gpus).split(",") if g.strip()]
    run_volume_inference(
        volume=args.volume,
        out_dir=args.out,
        ckpt=args.ckpt,
        volume_scale=args.volume_scale,
        cache_dir=args.cache_dir,
        cache_writes=args.cache_writes,
        z_range=tuple(args.z_range) if args.z_range else None,
        bbox_zyx=tuple(args.bbox) if args.bbox else None,
        side=args.side,
        overlap=args.overlap,
        chunk_size=args.chunk_size,
        q_phase_half_res=args.q_phase_half_res,
        q_dtype=args.q_dtype,
        phase_dtype=args.phase_dtype,
        gpus=gpu_list,
        batch_size=args.batch_size,
        compile_model=args.compile,
        fp32=args.fp32,
        use_raw_model=args.use_raw_model,
        vit_attention_mode=args.vit_attention_mode,
        ct_norm=args.ct_norm,
        tta=args.tta,
        emit_tifxyz=not args.no_tifxyz,
        tifxyz_step=args.tifxyz_step,
        tifxyz_min_band=args.tifxyz_min_band,
        tifxyz_workers=args.tifxyz_workers,
        umbilicus_yx=tuple(args.umbilicus_yx) if args.umbilicus_yx else None,
        umbilicus_json=args.umbilicus_json,
        branch_cut_angle_deg=args.branch_cut_angle_deg,
        max_ram_chunks=args.max_ram_chunks,
        merge_workers=args.merge_workers,
        reader_cache_mb=args.reader_cache_mb,
        keep_scratch=args.keep_scratch,
        overwrite=args.overwrite,
        resume_from_stage2=args.resume_from_stage2,
        reuse_stage2_sync=args.reuse_stage2_sync,
        sheet_graph_phase=args.sheet_graph_phase,
        afv_path=args.afv_path,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
