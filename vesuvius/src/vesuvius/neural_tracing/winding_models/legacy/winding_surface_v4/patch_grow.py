"""Grow larger tifxyz surfaces by blending overlapping AtlasSurfaceModel patches.

Starts from a seed point/frame (or unprompted discovered winding) on a ~9.6 um CT volume,
expands outward on a regular grid lattice with overlapping 128^3 cubes, locks winding
identity via overlap (phase, embedding) consensus, guards against wrap-jump ramps,
near-grid two-wrap stacking, crack-bridging, branch-conflict loop closures, and non-local
3D self-overlaps, trims partial edge conflicts instead of leaving rectangular cutouts,
and blends adjacent 33x33 (or 49x49) predictions into a single seamless tifxyz surface.
"""
from __future__ import annotations

import heapq
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from torch.nn import functional as F

from vc_reader import tifxyz
from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.geometry import canonical_frame_np
from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.surface_model import AtlasSurfaceModel, _sample_grouped_3d


@dataclass
class GrowConfig:
    """Hyperparameters for multi-patch surface growing, blending, topology guards, and I/O."""

    cube_side: int | None = None    # None -> use model.cube_side (128 or 192)
    stride_cells: int = 12          # 12 * 4 = 48 vx step -> 21/33 = 64% overlap
    radius_tiles: int = 4           # lattice range [-radius_tiles, +radius_tiles]
    radius_tiles_r: int | None = None
    radius_tiles_c: int | None = None
    max_tiles: int = 81
    blend_mode: str = "uv_aligned"  # "direct" or "uv_aligned"
    window_power: float = 2.0       # raised-cosine exponent (2.0 = Hann^2)
    valid_thresh: float = 0.50
    cube_border_vx: float = 6.0     # drop predicted vertices too close to cube boundary
    min_overlap_cells: int = 24
    max_overlap_normal_err: float = 2.5
    max_overlap_normal_p95: float = 4.2
    loop_conflict_thresh_vx: float = 3.5
    max_overlap_bad_frac: float = 0.08
    max_trim_bad_frac: float = 0.40  # trim partial corner conflicts instead of dropping whole tile
    conflict_trim_margin: int = 2
    min_overlap_normal_cos: float = 0.55
    max_overlap_3d_err: float = 5.5
    # Per-vertex & per-quad winding / geometry guards
    use_overlap_winding: bool = True
    snap_anchor_to_winding: bool = True
    use_encoder_normal_align: bool = True    # minimally tilt tile frame toward enc["normal_zyx"] at anchor
    encoder_normal_blend: float = 0.65
    encoder_normal_max_deg: float = 45.0
    use_confidence_blending: bool = True     # weight blend by band_p, (cos, dphi), and refiner convergence
    use_encoder_wrap_verify: bool = True     # verify overlap & two-wrap collisions with enc phase + embedding
    untangle_pinwheels: bool = True          # surface-constrained tangential relaxation to remove UV pinwheels
    pinwheel_tile_iters: int = 10            # per-tile tangential untangling iterations before quad filtering
    pinwheel_final_iters: int = 15           # final post-blend tangential untangling iterations on canvas
    pinwheel_shear_downweight: bool = True   # down-weight high-shear quads in blend so clean overlapping tiles win
    filter_winding_cos: float = 0.52
    filter_winding_dphi: float = 0.36
    min_vertex_band_p: float = 0.12
    keep_anchor_component: bool = True
    filter_local_geometry: bool = True
    max_local_edge_vx: float | None = None  # None -> 1.875 * model.spacing (7.5 @ 4vx, 9.375 @ 5vx)
    min_local_edge_vx: float | None = None  # None -> 0.30 * model.spacing (1.2 @ 4vx, 1.5 @ 5vx)
    cube_taper_vx: float = 12.0             # smooth cosine weight taper to 0 at cube walls (critical for spacing=5)
    min_quad_enc_normal_cos: float = 0.62  # cuts 50-80 deg wrap-jump ramps
    max_edge_normal_slope: float = 0.50    # |dp . n_enc| / ||dp|| <= 0.50
    min_quad_band_p: float = 0.15          # cuts dark inter-wrap air-gap bridges
    max_frame_center_dist: int = 3         # do not linearly extrapolate off curved edges
    # Non-local 3D self-overlap & near-grid two-wrap stacking checks
    check_self_overlap: bool = True
    self_overlap_dist_vx: float = 6.5
    self_overlap_min_grid_dist: float = 10.0
    check_two_wrap_stacking: bool = True
    two_wrap_max_dist_vx: float = 18.0
    two_wrap_min_normal_vx: float = 4.5
    two_wrap_min_grid_dist: float = 2.5
    two_wrap_max_grid_dist: float = 35.0
    max_self_overlap_verts: int = 24
    max_self_overlap_frac: float = 0.25
    self_overlap_trim_margin: int = 1
    # Hole-filling retry pass & threaded Zarr prefetch
    hole_fill_rounds: int = 2
    prefetch_workers: int = 4
    prefetch_ahead: int = 4
    # UV overlap alignment
    uv_align_iters: int = 5
    uv_align_ridge: float = 15.0
    uv_align_max_disp: float = 2.5
    snap_seed_to_band: bool = False
    min_valid_weight: float = 0.05
    min_ct_std: float = 8.0
    progress_every: int = 0         # print progress every N attempted tiles (0 = silent)


@dataclass
class LoopClosureEvent:
    """Recorded loop-closure, branch-conflict, or two-wrap stacking event."""

    kr: int
    kc: int
    center_rc: tuple[int, int]
    center_zyx: tuple[float, float, float]
    kind: str  # "self_overlap_rejected", "self_overlap_trimmed", "two_wrap_rejected", "branch_conflict_rejected", "branch_conflict_trimmed"
    n_hits: int
    min_3d_dist: float
    min_grid_dist: float
    normal_cos: float


@dataclass
class TileRecord:
    """Diagnostics for one attempted expansion tile."""

    kr: int
    kc: int
    center_rc: tuple[int, int]
    center_zyx: tuple[float, float, float]
    accepted: bool
    reason: str
    n_valid_pred: int = 0
    n_overlap: int = 0
    overlap_n_p50: float = float("nan")
    overlap_n_p95: float = float("nan")
    overlap_bad_frac: float = 0.0
    overlap_normal_cos: float = float("nan")
    overlap_3d_p50: float = float("nan")
    self_overlap_hits: int = 0
    two_wrap_hits: int = 0
    uv_shift_cells: float = 0.0
    band_mean: float = float("nan")
    cos_mean: float = float("nan")
    dphi_mean: float = float("nan")
    elapsed_s: float = 0.0


@dataclass
class GrowResult:
    """Output of grow_surface_from_seed."""

    pts_zyx: np.ndarray        # (R, C, 3) float32 world ZYX at volume level
    valid: np.ndarray          # (R, C) bool
    weights: np.ndarray        # (R, C) float32 accumulated blend weight
    cover_count: np.ndarray    # (R, C) int32 number of contributing patches
    seed_rc: tuple[int, int]
    spacing: float
    tiles: list[TileRecord] = field(default_factory=list)
    loop_closures: list[LoopClosureEvent] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_tifxyz(self, uuid: str = "grown_surface", scale_mult: float = 1.0) -> tifxyz.Surface:
        """Convert grown surface to a vc_reader tifxyz.Surface (cropped to valid bbox)."""
        rs, cs = np.where(self.valid)
        if len(rs) == 0:
            raise ValueError("Cannot convert empty grown surface to tifxyz")
        r0, r1 = int(rs.min()), int(rs.max()) + 1
        c0, c1 = int(cs.min()), int(cs.max()) + 1
        zyx = self.pts_zyx[r0:r1, c0:c1]
        val = self.valid[r0:r1, c0:c1]
        xyz = np.ascontiguousarray(zyx[..., ::-1], dtype=np.float32) * float(scale_mult)
        xyz[~val] = -1.0
        sc = 1.0 / (float(self.spacing) * float(scale_mult))
        return tifxyz.Surface(xyz, uuid=uuid, scale=(sc, sc))


def load_surface_model(
    ckpt_path: str | Path,
    device: str | torch.device = "cuda",
    use_ema: bool = True,
    compile_encoder: bool = False,
) -> AtlasSurfaceModel:
    """Load AtlasSurfaceModel from a checkpoint without downloading external weights.

    When `compile_encoder=True` on CUDA, compiles `model.encode_cube` with `torch.compile`
    (mode='default'), giving ~3.3x faster B=1 cube encoding with identical bf16 numerics.
    """
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}

    meta: dict[str, Any] = {}
    if isinstance(ckpt.get("args"), dict):
        meta.update(ckpt["args"])
    if isinstance(ckpt.get("cfg"), dict):
        meta.update(ckpt["cfg"])

    surface_decoder_mode = meta.get("surface_decoder_mode")
    if surface_decoder_mode is None:
        if any(k.startswith("implicit_phase_refiner.") for k in raw_sd):
            surface_decoder_mode = "implicit_phase"
        elif any(k.startswith("stack3d_unet_refiner.") for k in raw_sd):
            surface_decoder_mode = "tps_stack3d"
    surface_decoder_mode = str(surface_decoder_mode or "transformer")

    uv_q = raw_sd.get("uv_query")
    n_uv = int(uv_q.shape[1]) if uv_q is not None else 625
    coarse_grid = int(meta.get("coarse_grid", round(math.sqrt(n_uv))))
    fine_grid = int(meta.get("fine_grid", (coarse_grid - 1) * 2 + 1))
    spacing = float(meta.get("spacing", 4.0))
    dim = int(meta.get("surface_dim", meta.get("dim", int(uv_q.shape[-1]) if uv_q is not None else 384)))
    heads = int(meta.get("surface_heads", meta.get("heads", 8 if dim == 256 else max(1, dim // 32))))
    block_idxs = {int(k.split(".")[1]) for k in raw_sd if k.startswith("blocks.")}
    num_layers = int(meta.get("surface_layers", meta.get("num_layers", len(block_idxs) or 4)))
    rd0 = raw_sd.get("refine_delta.0.weight")
    refine_channels = int(meta.get("refine_channels", int(rd0.shape[1]) if rd0 is not None else 160))
    res_idxs = {
        int(k.split(".")[2])
        for k in raw_sd
        if k.startswith("refiners.0.") and ".net." in k
    }
    raw_dils = meta.get("refine_dilations")
    refine_dilations = (
        tuple(int(d) for d in raw_dils)
        if raw_dils is not None
        else (1,) * (len(res_idxs) or 3)
    )
    refine_radii = meta.get("refine_radii")
    refine_caps = meta.get("refine_caps")
    raw_tok_dils = meta.get("token_refine_dilations")
    token_refine_dilations = tuple(int(d) for d in raw_tok_dils) if raw_tok_dils else ()
    winding_head_mode = meta.get("winding_head_mode")
    if winding_head_mode is None and any(k.startswith("winding.winding_stem.") for k in raw_sd):
        winding_head_mode = "half_res_fuse"
    raw_s3d_ch = meta.get("stack3d_channels")
    if raw_s3d_ch is not None:
        stack3d_channels = tuple(int(v) for v in raw_s3d_ch)
    elif "stack3d_unet_refiner.enc0.0.weight" in raw_sd:
        stack3d_channels = (
            int(raw_sd["stack3d_unet_refiner.enc0.0.weight"].shape[0]),
            int(raw_sd["stack3d_unet_refiner.enc1.0.weight"].shape[0]),
            int(raw_sd["stack3d_unet_refiner.bot.0.weight"].shape[0]),
        )
    else:
        stack3d_channels = (48, 80, 112)

    kwargs: dict[str, Any] = {
        "winding_ckpt": None,
        "dim": dim,
        "heads": heads,
        "num_layers": num_layers,
        "coarse_grid": coarse_grid,
        "fine_grid": fine_grid,
        "spacing": spacing,
        "refine_channels": refine_channels,
        "refine_dilations": refine_dilations,
        "use_local_normal_input": bool(meta.get("use_local_normal_input", False)),
        "use_local_refine_frame": bool(meta.get("use_local_refine_frame", False)),
        "detach_physical_heads_for_surface": bool(meta.get("detach_physical_heads_for_surface", False)),
        "use_pooled_kv_deformable": bool(meta.get("use_pooled_kv_deformable", False)),
        "use_cross_sheet_attn": bool(meta.get("use_cross_sheet_attn", False)),
        "cross_sheet_pool_grid": int(meta.get("cross_sheet_pool_grid", 5)),
        "coarse_span_scale": float(meta.get("coarse_span_scale", 1.0)),
        "refine_final_dphi_scale": float(meta.get("refine_final_dphi_scale", 1.0)),
        "coarse_dphi_sigma": float(meta.get("coarse_dphi_sigma", 0.35)),
        "embed_dim": int(meta.get("embed_dim", 32)),
        "half_res_winding_heads": bool(meta.get("half_res_winding_heads", False)),
        "winding_head_mode": winding_head_mode,
        "discovery_mode": str(meta.get("discovery_mode", "cluster")),
        "surface_decoder_mode": surface_decoder_mode,
        "stack3d_channels": stack3d_channels,
        "max_stack_sheets": int(meta.get("max_stack_sheets", 24)),
        "tps_n_ctrl": int(meta.get("tps_n_ctrl", 256)),
        "tps_reg": float(meta.get("tps_reg", 0.05)),
        "tps_clip_res_vx": float(meta.get("tps_clip_res_vx", 4.0)),
        "implicit_phase_cap": float(meta.get("implicit_phase_cap", 0.45)),
        "token_refine_dilations": token_refine_dilations,
        "freeze_encoder": True,
        "pretrained_atlas": False,
    }
    if refine_radii is not None:
        kwargs["refine_radii"] = tuple(tuple(float(v) for v in r) for r in refine_radii)
    if refine_caps is not None:
        kwargs["refine_caps"] = tuple(float(v) for v in refine_caps)

    model = AtlasSurfaceModel(**kwargs)
    # v4 checkpoints include retired learned validity heads replaced by compute_surface_valid_mask
    filtered_sd = {
        k: v
        for k, v in raw_sd.items()
        if not k.startswith(("coarse_valid.", "refine_valid."))
    }
    model.load_state_dict(filtered_sd, strict=True)
    if use_ema and "ema" in ckpt and isinstance(ckpt["ema"], dict):
        pmap = dict(model.named_parameters())
        for k, v in ckpt["ema"].items():
            kc = k.replace("_orig_mod.", "")
            if kc in pmap and pmap[kc].shape == v.shape:
                pmap[kc].data.copy_(v)
    model.cube_side = int(meta.get("side", 128 if fine_grid <= 33 else 192))
    model = model.to(dev).eval()
    if compile_encoder and dev.type == "cuda" and hasattr(torch, "compile"):
        model._compiled_encode_cube = torch.compile(model.encode_cube, mode="default")
    return model


def make_blend_window(grid_size: int, power: float = 2.0, border_cells: int = 1) -> np.ndarray:
    """Smooth 2D raised-cosine spatial blending window peaking at center and 0 at edges."""
    coords = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    if border_cells > 0:
        inner = max(1.0 - 2.0 * border_cells / max(grid_size - 1, 1), 0.2)
        c_scaled = np.clip(coords / inner, -1.0, 1.0)
    else:
        c_scaled = coords
    w1d = np.cos(0.5 * np.pi * c_scaled) ** power
    w1d = np.maximum(w1d, 0.0).astype(np.float32)
    return np.outer(w1d, w1d)


def _grid_normals_np(pts_zyx: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-vertex unit normals (H, W, 3) and validity mask via central/one-sided diffs."""
    H, W, _ = pts_zyx.shape
    du = np.zeros_like(pts_zyx, dtype=np.float32)
    vu = np.zeros((H, W), dtype=bool)
    m_c = valid[2:, :] & valid[:-2, :]
    du[1:-1, :][m_c] = 0.5 * (pts_zyx[2:, :][m_c] - pts_zyx[:-2, :][m_c])
    vu[1:-1, :] |= m_c
    m_f = valid[1:, :] & valid[:-1, :] & (~vu[:-1, :])
    du[:-1, :][m_f] = pts_zyx[1:, :][m_f] - pts_zyx[:-1, :][m_f]
    vu[:-1, :] |= m_f
    m_b = valid[1:, :] & valid[:-1, :] & (~vu[1:, :])
    du[1:, :][m_b] = pts_zyx[1:, :][m_b] - pts_zyx[:-1, :][m_b]
    vu[1:, :] |= m_b

    dv = np.zeros_like(pts_zyx, dtype=np.float32)
    vv = np.zeros((H, W), dtype=bool)
    m_c = valid[:, 2:] & valid[:, :-2]
    dv[:, 1:-1][m_c] = 0.5 * (pts_zyx[:, 2:][m_c] - pts_zyx[:, :-2][m_c])
    vv[:, 1:-1] |= m_c
    m_f = valid[:, 1:] & valid[:, :-1] & (~vv[:, :-1])
    dv[:, :-1][m_f] = pts_zyx[:, 1:][m_f] - pts_zyx[:, :-1][m_f]
    vv[:, :-1] |= m_f
    m_b = valid[:, 1:] & valid[:, :-1] & (~vv[:, 1:])
    dv[:, 1:][m_b] = pts_zyx[:, 1:][m_b] - pts_zyx[:, :-1][m_b]
    vv[:, 1:] |= m_b

    n = np.cross(du, dv)
    n_len = np.linalg.norm(n, axis=-1)
    ok = valid & vu & vv & (n_len > 1e-3)
    out = np.zeros_like(pts_zyx, dtype=np.float32)
    out[ok] = n[ok] / n_len[ok, None]
    return out, ok


def filter_patch_local_geometry(
    pts_zyx: np.ndarray,
    valid: np.ndarray,
    frame_n: np.ndarray,
    *,
    max_edge: float = 7.5,
    min_edge: float = 1.2,
    enc_normals_zyx: np.ndarray | None = None,
    min_enc_normal_cos: float = 0.62,
    max_edge_normal_slope: float = 0.50,
    quad_band_p: np.ndarray | None = None,
    min_quad_band_p: float = 0.15,
) -> np.ndarray:
    """Drop vertices whose incident quads are inverted, stretched, or bridging across wraps/air.

    When `enc_normals_zyx` (G, G, 3) is provided, also cuts any quad whose mesh normal tilts
    sharply away from the encoder's surface normal (a hallmark of a 1-wrap jump ramp) or whose
    edges step steeply along the normal. When `quad_band_p` (G-1, G-1) is provided, cuts quads
    whose centers sit in dark air gaps between separated wraps.
    """
    G = pts_zyx.shape[0]
    v_quad = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    if not v_quad.any():
        return valid

    e_r0 = pts_zyx[1:, :-1] - pts_zyx[:-1, :-1]
    e_r1 = pts_zyx[1:, 1:] - pts_zyx[:-1, 1:]
    e_c0 = pts_zyx[:-1, 1:] - pts_zyx[:-1, :-1]
    e_c1 = pts_zyx[1:, 1:] - pts_zyx[1:, :-1]

    lr0 = np.linalg.norm(e_r0, axis=-1)
    lr1 = np.linalg.norm(e_r1, axis=-1)
    lc0 = np.linalg.norm(e_c0, axis=-1)
    lc1 = np.linalg.norm(e_c1, axis=-1)
    len_ok = (
        (lr0 >= min_edge) & (lr0 <= max_edge)
        & (lr1 >= min_edge) & (lr1 <= max_edge)
        & (lc0 >= min_edge) & (lc0 <= max_edge)
        & (lc1 >= min_edge) & (lc1 <= max_edge)
    )

    n_q = np.cross(e_r0, e_c0)
    n_len = np.linalg.norm(n_q, axis=-1)
    orient_ok = (n_q @ frame_n.astype(np.float32)) > (0.25 * n_len)
    good_q = v_quad & len_ok & orient_ok

    if enc_normals_zyx is not None and min_enc_normal_cos > 0.0:
        # Sign-align the 4 corner encoder normals to the first corner before averaging
        n00 = enc_normals_zyx[:-1, :-1]
        n10 = enc_normals_zyx[1:, :-1]
        n01 = enc_normals_zyx[:-1, 1:]
        n11 = enc_normals_zyx[1:, 1:]
        s10 = np.where((n10 * n00).sum(axis=-1, keepdims=True) >= 0.0, 1.0, -1.0)
        s01 = np.where((n01 * n00).sum(axis=-1, keepdims=True) >= 0.0, 1.0, -1.0)
        s11 = np.where((n11 * n00).sum(axis=-1, keepdims=True) >= 0.0, 1.0, -1.0)
        n_enc = n00 + s10 * n10 + s01 * n01 + s11 * n11
        n_enc_len = np.linalg.norm(n_enc, axis=-1, keepdims=True)
        n_enc_u = n_enc / np.maximum(n_enc_len, 1e-6)
        n_q_u = n_q / np.maximum(n_len[..., None], 1e-6)
        enc_cos = np.abs((n_q_u * n_enc_u).sum(axis=-1))
        good_q &= enc_cos >= min_enc_normal_cos

        if max_edge_normal_slope > 0.0:
            sr0 = np.abs((e_r0 * n_enc_u).sum(axis=-1)) / np.maximum(lr0, 1e-6)
            sr1 = np.abs((e_r1 * n_enc_u).sum(axis=-1)) / np.maximum(lr1, 1e-6)
            sc0 = np.abs((e_c0 * n_enc_u).sum(axis=-1)) / np.maximum(lc0, 1e-6)
            sc1 = np.abs((e_c1 * n_enc_u).sum(axis=-1)) / np.maximum(lc1, 1e-6)
            good_q &= (
                (sr0 <= max_edge_normal_slope)
                & (sr1 <= max_edge_normal_slope)
                & (sc0 <= max_edge_normal_slope)
                & (sc1 <= max_edge_normal_slope)
            )

    if quad_band_p is not None and min_quad_band_p > 0.0:
        good_q &= quad_band_p >= min_quad_band_p

    keep = np.zeros((G, G), dtype=bool)
    keep[:-1, :-1] |= good_q
    keep[1:, :-1] |= good_q
    keep[:-1, 1:] |= good_q
    keep[1:, 1:] |= good_q
    return valid & keep


def keep_connected_component(
    valid: np.ndarray,
    ov_val: np.ndarray | None,
    center_ij: tuple[int, int],
) -> np.ndarray:
    """Keep only the 4-connected valid component anchored to overlap (or patch center for seed)."""
    if not valid.any():
        return valid
    labels, n_comp = nd.label(valid)
    if n_comp <= 1:
        return valid
    if ov_val is not None and (valid & ov_val).any():
        ov_labels = labels[valid & ov_val]
        uniq, counts = np.unique(ov_labels, return_counts=True)
        best_lbl = int(uniq[int(np.argmax(counts))])
        return labels == best_lbl
    ci, cj = center_ij
    if labels[ci, cj] > 0:
        return labels == int(labels[ci, cj])
    ys, xs = np.where(valid)
    d2 = (ys - ci) ** 2 + (xs - cj) ** 2
    best_idx = int(np.argmin(d2))
    return labels == int(labels[ys[best_idx], xs[best_idx]])


class _SelfOverlapIndex:
    """Incremental 3D KDTree index detecting both non-local self-overlaps and near-grid two-wrap stacking.

    Two collision regimes are checked in a single query pass:
      1. Non-local 3D self-overlap / loop closure: d_3d <= dist_thresh_vx and g_dist >= min_grid_dist.
      2. Near-grid two-wrap stacking: two_wrap_min_grid_dist <= g_dist <= two_wrap_max_grid_dist,
         d_3d <= two_wrap_max_dist_vx, normal separation d_n >= two_wrap_min_normal_vx, and
         tangential separation d_tan <= min(0.50 * spacing * g_dist, 0.85 * d_n) (stacked directly
         above/below each other along the surface normal as near grid neighbors).
    """

    def __init__(self, merge_every: int = 16):
        self.merge_every = max(1, int(merge_every))
        self._main_pts: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._main_rc: np.ndarray = np.empty((0, 2), dtype=np.int32)
        self._main_n: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._main_tree: cKDTree | None = None

        self._buf_pts: list[np.ndarray] = []
        self._buf_rc: list[np.ndarray] = []
        self._buf_n: list[np.ndarray] = []
        self._buf_tree: cKDTree | None = None
        self._buf_pts_cat: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._buf_rc_cat: np.ndarray = np.empty((0, 2), dtype=np.int32)
        self._buf_n_cat: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._adds_since_merge = 0

    def add_vertices(self, pts_zyx: np.ndarray, rc: np.ndarray, normals_zyx: np.ndarray) -> None:
        if len(pts_zyx) == 0:
            return
        self._buf_pts.append(np.ascontiguousarray(pts_zyx, dtype=np.float32))
        self._buf_rc.append(np.ascontiguousarray(rc, dtype=np.int32))
        self._buf_n.append(np.ascontiguousarray(normals_zyx, dtype=np.float32))
        self._adds_since_merge += 1
        eff_merge = max(self.merge_every, min(128, len(self._main_pts) // 4000))
        if self._adds_since_merge >= eff_merge:
            self._merge_buffer()
        else:
            self._buf_pts_cat = np.concatenate(self._buf_pts, axis=0)
            self._buf_rc_cat = np.concatenate(self._buf_rc, axis=0)
            self._buf_n_cat = np.concatenate(self._buf_n, axis=0)
            self._buf_tree = cKDTree(self._buf_pts_cat)

    def _merge_buffer(self) -> None:
        if not self._buf_pts:
            return
        all_p = ([self._main_pts] if len(self._main_pts) else []) + self._buf_pts
        all_rc = ([self._main_rc] if len(self._main_rc) else []) + self._buf_rc
        all_n = ([self._main_n] if len(self._main_n) else []) + self._buf_n
        self._main_pts = np.concatenate(all_p, axis=0)
        self._main_rc = np.concatenate(all_rc, axis=0)
        self._main_n = np.concatenate(all_n, axis=0)
        self._main_tree = cKDTree(self._main_pts)
        self._buf_pts.clear()
        self._buf_rc.clear()
        self._buf_n.clear()
        self._buf_tree = None
        self._buf_pts_cat = np.empty((0, 3), dtype=np.float32)
        self._buf_rc_cat = np.empty((0, 2), dtype=np.int32)
        self._buf_n_cat = np.empty((0, 3), dtype=np.float32)
        self._adds_since_merge = 0

    def query_nonlocal_collisions(
        self,
        query_pts: np.ndarray,
        query_rc: np.ndarray,
        query_n: np.ndarray,
        *,
        dist_thresh_vx: float,
        min_grid_dist: float,
        check_two_wrap: bool = True,
        two_wrap_max_dist_vx: float = 18.0,
        two_wrap_min_normal_vx: float = 4.5,
        two_wrap_min_grid_dist: float = 2.5,
        two_wrap_max_grid_dist: float = 35.0,
        spacing: float = 4.0,
        k: int = 12,
        return_wrap_ref_pts: bool = False,
    ) -> tuple[Any, ...]:
        """Return (self_ov_mask, two_wrap_mask, min_3d_dist, min_grid_dist_hit, mean_abs_ncos[, wrap_ref_pts])."""
        m = len(query_pts)
        hit_self = np.zeros(m, dtype=bool)
        hit_wrap = np.zeros(m, dtype=bool)
        wrap_ref_pts = np.full((m, 3), np.nan, dtype=np.float32) if return_wrap_ref_pts else None
        wrap_best_d = np.full(m, np.inf, dtype=np.float32) if return_wrap_ref_pts else None
        if m == 0 or (self._main_tree is None and self._buf_tree is None):
            base = (hit_self, hit_wrap, float("nan"), float("nan"), float("nan"))
            return (*base, wrap_ref_pts) if return_wrap_ref_pts else base

        r_search = max(dist_thresh_vx, two_wrap_max_dist_vx) if check_two_wrap else dist_thresh_vx
        min_d3 = float("inf")
        min_gd = float("inf")
        ncos_list: list[np.ndarray] = []

        for tree, pts_ref, rc_ref, n_ref in (
            (self._main_tree, self._main_pts, self._main_rc, self._main_n),
            (self._buf_tree, self._buf_pts_cat, self._buf_rc_cat, self._buf_n_cat),
        ):
            if tree is None or len(rc_ref) == 0:
                continue
            kk = min(k, len(rc_ref))
            dists, idxs = tree.query(query_pts, k=kk, distance_upper_bound=r_search)
            if kk == 1:
                dists = dists[:, None]
                idxs = idxs[:, None]
            valid_nbr = np.isfinite(dists) & (idxs < len(rc_ref))
            if not valid_nbr.any():
                continue
            qi, ki = np.where(valid_nbr)
            ref_i = idxs[qi, ki]
            d_pair = dists[qi, ki]
            dr = query_rc[qi, 0].astype(np.float32) - rc_ref[ref_i, 0].astype(np.float32)
            dc = query_rc[qi, 1].astype(np.float32) - rc_ref[ref_i, 1].astype(np.float32)
            gdist = np.hypot(dr, dc)

            # Regime A: non-local 3D self-overlap / loop closure
            m_self = (d_pair <= dist_thresh_vx) & (gdist >= min_grid_dist)
            if m_self.any():
                hq = qi[m_self]
                hr = ref_i[m_self]
                hit_self[hq] = True
                min_d3 = min(min_d3, float(d_pair[m_self].min()))
                min_gd = min(min_gd, float(gdist[m_self].min()))
                ncos_list.append(np.abs((query_n[hq] * n_ref[hr]).sum(axis=-1)))

            # Regime B: near-grid two-wrap normal stacking
            if check_two_wrap:
                m_near = (gdist >= two_wrap_min_grid_dist) & (gdist <= two_wrap_max_grid_dist) & (d_pair >= two_wrap_min_normal_vx)
                if m_near.any():
                    nq = qi[m_near]
                    nr = ref_i[m_near]
                    dp = query_pts[nq] - pts_ref[nr]
                    dn = np.abs((dp * n_ref[nr]).sum(axis=-1))
                    dtan = np.sqrt(np.maximum(0.0, (dp * dp).sum(axis=-1) - dn * dn))
                    gd_n = gdist[m_near]
                    # Stacked above/below along normal: normal gap >= 4.5 vx and lateral offset much smaller than arc length & normal gap
                    max_tan = np.minimum(0.50 * spacing * gd_n, 0.85 * dn)
                    m_stack = (dn >= two_wrap_min_normal_vx) & (dn <= two_wrap_max_dist_vx) & (dtan <= max_tan)
                    if m_stack.any():
                        wq = nq[m_stack]
                        wr = nr[m_stack]
                        d_w = d_pair[m_near][m_stack]
                        hit_wrap[wq] = True
                        if return_wrap_ref_pts and wrap_ref_pts is not None and wrap_best_d is not None:
                            for q_idx, r_idx, d_val in zip(wq, wr, d_w):
                                if float(d_val) < float(wrap_best_d[q_idx]):
                                    wrap_best_d[q_idx] = float(d_val)
                                    wrap_ref_pts[q_idx] = pts_ref[r_idx]
                        min_d3 = min(min_d3, float(d_w.min()))
                        min_gd = min(min_gd, float(gd_n[m_stack].min()))
                        ncos_list.append(np.abs((query_n[wq] * n_ref[wr]).sum(axis=-1)))

        if not (hit_self.any() or hit_wrap.any()):
            base = (hit_self, hit_wrap, float("nan"), float("nan"), float("nan"))
            return (*base, wrap_ref_pts) if return_wrap_ref_pts else base
        mean_ncos = float(np.concatenate(ncos_list).mean()) if ncos_list else float("nan")
        base = (hit_self, hit_wrap, min_d3, min_gd, mean_ncos)
        return (*base, wrap_ref_pts) if return_wrap_ref_pts else base


def fit_local_frame_from_grid(
    pts_zyx: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray,
    rc: tuple[int, int],
    radius: int = 5,
    max_center_dist: int | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a smooth orthonormal right-handed frame [tu, tv, n] and center from local grid points."""
    H, W = valid.shape
    r0, c0 = int(rc[0]), int(rc[1])
    ra, rb = max(0, r0 - radius), min(H, r0 + radius + 1)
    ca, cb = max(0, c0 - radius), min(W, c0 + radius + 1)
    sub_v = valid[ra:rb, ca:cb]
    if int(sub_v.sum()) < 6:
        return None

    rr, cc = np.meshgrid(
        np.arange(ra, rb, dtype=np.float64) - r0,
        np.arange(ca, cb, dtype=np.float64) - c0,
        indexing="ij",
    )
    dr = rr[sub_v]
    dc = cc[sub_v]
    if max_center_dist is not None and float(np.hypot(dr, dc).min()) > float(max_center_dist):
        return None
    if float(np.std(dr)) < 0.35 or float(np.std(dc)) < 0.35:
        return None

    p = pts_zyx[ra:rb, ca:cb][sub_v].astype(np.float64)
    w_spatial = np.exp(-0.5 * (dr * dr + dc * dc) / (0.5 * radius) ** 2)
    w = w_spatial * np.maximum(weights[ra:rb, ca:cb][sub_v].astype(np.float64), 1e-4)
    sw = np.sqrt(w)

    X = np.stack([np.ones_like(dr), dr, dc], axis=1)
    Xw = X * sw[:, None]
    Yw = p * sw[:, None]
    try:
        coef, _, rank, _ = np.linalg.lstsq(Xw, Yw, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3:
        return None

    p_fit = coef[0]
    u_vec = coef[1]
    v_vec = coef[2]
    nu = float(np.linalg.norm(u_vec))
    nv = float(np.linalg.norm(v_vec))
    if nu < 0.5 or nv < 0.5:
        return None

    n_raw = np.cross(u_vec, v_vec)
    nn = float(np.linalg.norm(n_raw))
    if nn < 0.15 * nu * nv:
        return None
    n = n_raw / nn

    u_tan = u_vec - np.dot(u_vec, n) * n
    v_tan = v_vec - np.dot(v_vec, n) * n
    u_tan /= max(float(np.linalg.norm(u_tan)), 1e-8)
    v_tan /= max(float(np.linalg.norm(v_tan)), 1e-8)

    e1 = u_tan
    e2 = np.cross(n, e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-8)
    M = np.array(
        [
            [np.dot(u_tan, e1), np.dot(v_tan, e1)],
            [np.dot(u_tan, e2), np.dot(v_tan, e2)],
        ],
        dtype=np.float64,
    )
    U, _, Vt = np.linalg.svd(M)
    Q = U @ Vt
    if np.linalg.det(Q) < 0:
        U[:, -1] *= -1.0
        Q = U @ Vt
    tu = Q[0, 0] * e1 + Q[1, 0] * e2
    tu /= max(float(np.linalg.norm(tu)), 1e-8)
    tv = np.cross(n, tu)
    tv /= max(float(np.linalg.norm(tv)), 1e-8)

    anchor = pts_zyx[r0, c0].astype(np.float32) if valid[r0, c0] else p_fit.astype(np.float32)
    frame = np.stack([tu, tv, n], axis=0).astype(np.float32)
    return anchor, frame


def align_frame_to_normal(
    frame_zyx: np.ndarray,
    target_normal_zyx: np.ndarray,
    *,
    blend: float = 0.65,
    max_deg: float = 45.0,
) -> np.ndarray:
    """Minimally Rodrigues-rotate right-handed [tu, tv, n] so its normal tilts toward target_normal_zyx."""
    n0 = np.asarray(frame_zyx[2], dtype=np.float64)
    n0_len = float(np.linalg.norm(n0))
    nt = np.asarray(target_normal_zyx, dtype=np.float64)
    nt_len = float(np.linalg.norm(nt))
    if n0_len < 1e-6 or nt_len < 1e-6:
        return frame_zyx
    n0 = n0 / n0_len
    nt = nt / nt_len
    if float(np.dot(n0, nt)) < 0.0:
        nt = -nt
    cos_a = float(np.clip(np.dot(n0, nt), -1.0, 1.0))
    ang = math.acos(cos_a)
    if ang < 1e-4 or ang > math.radians(max_deg):
        return frame_zyx

    b = float(np.clip(blend, 0.0, 1.0))
    n1 = (1.0 - b) * n0 + b * nt
    n1_len = float(np.linalg.norm(n1))
    if n1_len < 1e-6:
        return frame_zyx
    n1 /= n1_len

    v = np.cross(n0, n1)
    s2 = float(np.dot(v, v))
    if s2 < 1e-12:
        return frame_zyx
    c = float(np.dot(n0, n1))
    vx = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )
    R = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / s2)
    tu = R @ np.asarray(frame_zyx[0], dtype=np.float64)
    tu = tu - float(np.dot(tu, n1)) * n1
    tu /= max(float(np.linalg.norm(tu)), 1e-8)
    tv = np.cross(n1, tu)
    tv /= max(float(np.linalg.norm(tv)), 1e-8)
    return np.stack([tu, tv, n1], axis=0).astype(np.float32)


def _vertex_max_quad_shear(pts: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute per-vertex max incident quad shear |cos(e_r, e_c)| in [0, 1]."""
    H, W, _ = pts.shape
    vq = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    sh_v = np.zeros((H, W), dtype=np.float32)
    if not vq.any():
        return sh_v
    er0 = pts[1:, :-1] - pts[:-1, :-1]
    ec0 = pts[:-1, 1:] - pts[:-1, :-1]
    er1 = pts[1:, 1:] - pts[:-1, 1:]
    ec1 = pts[1:, 1:] - pts[1:, :-1]
    c0 = np.abs((er0 * ec0).sum(axis=-1)) / np.maximum(
        np.linalg.norm(er0, axis=-1) * np.linalg.norm(ec0, axis=-1), 1e-6
    )
    c1 = np.abs((er1 * ec1).sum(axis=-1)) / np.maximum(
        np.linalg.norm(er1, axis=-1) * np.linalg.norm(ec1, axis=-1), 1e-6
    )
    sh_q = np.where(vq, np.maximum(c0, c1), 0.0).astype(np.float32)
    np.maximum(sh_v[:-1, :-1], sh_q, out=sh_v[:-1, :-1])
    np.maximum(sh_v[1:, :-1], sh_q, out=sh_v[1:, :-1])
    np.maximum(sh_v[:-1, 1:], sh_q, out=sh_v[:-1, 1:])
    np.maximum(sh_v[1:, 1:], sh_q, out=sh_v[1:, 1:])
    return sh_v


def untangle_tangential_pinwheels(
    pts: np.ndarray,
    valid: np.ndarray,
    *,
    n_iters: int = 12,
    alpha: float = 0.5,
    project_every: int = 3,
    max_step_vx: float = 4.0,
) -> np.ndarray:
    """Relax in-plane UV pinwheel / bunching distortions while keeping vertices on the original 3D surface.

    Alternates tangential-only Laplacian smoothing (removing only the in-plane component orthogonal to
    local surface normals) with Gauss-Newton re-projection back onto the exact original piecewise-bilinear
    surface so 3D normal geometry is preserved even on tight folds.
    """
    H, W, _ = pts.shape
    if H < 3 or W < 3 or n_iters <= 0:
        return pts
    interior = np.zeros((H, W), dtype=bool)
    interior[1:-1, 1:-1] = (
        valid[1:-1, 1:-1]
        & valid[:-2, 1:-1]
        & valid[2:, 1:-1]
        & valid[1:-1, :-2]
        & valid[1:-1, 2:]
    )
    if not interior.any():
        return pts

    p0 = pts.astype(np.float64)
    p = p0.copy()
    ii, jj = np.where(interior)
    u = ii.astype(np.float64).copy()
    v = jj.astype(np.float64).copy()

    def _project_back(
        p_cur: np.ndarray, u_cur: np.ndarray, v_cur: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        targets = p_cur[ii, jj]
        uu = u_cur.copy()
        vv = v_cur.copy()
        for _ in range(3):
            pf, du, dv = _bilinear_eval_and_jac(p0, uu, vv)
            res = targets - pf
            j00 = (du * du).sum(axis=-1) + 1e-4
            j01 = (du * dv).sum(axis=-1)
            j11 = (dv * dv).sum(axis=-1) + 1e-4
            r0 = (du * res).sum(axis=-1)
            r1 = (dv * res).sum(axis=-1)
            det = j00 * j11 - j01 * j01
            ok = np.abs(det) > 1e-6
            su = np.where(ok, (j11 * r0 - j01 * r1) / np.where(ok, det, 1.0), 0.0)
            sv = np.where(ok, (-j01 * r0 + j00 * r1) / np.where(ok, det, 1.0), 0.0)
            uu = np.clip(uu + np.clip(su, -1.5, 1.5), 0.0, H - 1.0001)
            vv = np.clip(vv + np.clip(sv, -1.5, 1.5), 0.0, W - 1.0001)
        u0 = np.floor(uu).astype(np.int64)
        v0 = np.floor(vv).astype(np.int64)
        cell_ok = valid[u0, v0] & valid[u0 + 1, v0] & valid[u0, v0 + 1] & valid[u0 + 1, v0 + 1]
        pf_final, _, _ = _bilinear_eval_and_jac(p0, uu, vv)
        p_out = p_cur.copy()
        p_out[ii[cell_ok], jj[cell_ok]] = pf_final[cell_ok]
        uu = np.where(cell_ok, uu, u_cur)
        vv = np.where(cell_ok, vv, v_cur)
        return p_out, uu, vv

    for it in range(1, n_iters + 1):
        nrm, nok = _grid_normals_np(p.astype(np.float32), valid)
        n64 = nrm.astype(np.float64)
        avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        lap = avg - p[1:-1, 1:-1]
        n_int = n64[1:-1, 1:-1]
        lap_tan = lap - (lap * n_int).sum(axis=-1, keepdims=True) * n_int
        # Clamp per-step tangential displacement to avoid jumping across cracks
        step = alpha * lap_tan
        step_norm = np.linalg.norm(step, axis=-1, keepdims=True)
        scale = np.minimum(1.0, max_step_vx / np.maximum(step_norm, 1e-6))
        upd = interior[1:-1, 1:-1] & nok[1:-1, 1:-1]
        p[1:-1, 1:-1][upd] += (step * scale)[upd]
        if it % project_every == 0 or it == n_iters:
            p, u, v = _project_back(p, u, v)

    return p.astype(np.float32)


def _bilinear_eval_and_jac(
    grid: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, W = grid.shape[0], grid.shape[1]
    uc = np.clip(u, 0.0, H - 1.0001)
    vc = np.clip(v, 0.0, W - 1.0001)
    u0 = np.floor(uc).astype(np.int64)
    v0 = np.floor(vc).astype(np.int64)
    fu = (uc - u0)[:, None]
    fv = (vc - v0)[:, None]

    p00 = grid[u0, v0]
    p10 = grid[u0 + 1, v0]
    p01 = grid[u0, v0 + 1]
    p11 = grid[u0 + 1, v0 + 1]

    val = (1.0 - fu) * (1.0 - fv) * p00 + fu * (1.0 - fv) * p10 + (1.0 - fu) * fv * p01 + fu * fv * p11
    du = (1.0 - fv) * (p10 - p00) + fv * (p11 - p01)
    dv = (1.0 - fu) * (p01 - p00) + fu * (p11 - p10)
    return val, du, dv


def _bilinear_sample_2d(arr: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    H, W = arr.shape[0], arr.shape[1]
    uc = np.clip(u, 0.0, H - 1.0001)
    vc = np.clip(v, 0.0, W - 1.0001)
    u0 = np.floor(uc).astype(np.int64)
    v0 = np.floor(vc).astype(np.int64)
    fu = (uc - u0).astype(np.float32)
    fv = (vc - v0).astype(np.float32)
    if arr.ndim == 3:
        fu = fu[..., None]
        fv = fv[..., None]
    p00 = arr[u0, v0]
    p10 = arr[u0 + 1, v0]
    p01 = arr[u0, v0 + 1]
    p11 = arr[u0 + 1, v0 + 1]
    return (1.0 - fu) * (1.0 - fv) * p00 + fu * (1.0 - fv) * p10 + (1.0 - fu) * fv * p01 + fu * fv * p11


def _reparameterize_mesh_to_frame(
    pts_mesh: np.ndarray,
    anc_loc: np.ndarray,
    frame_zyx: np.ndarray,
    spacing: float,
    *,
    n_iters: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample a cube-frame (G, G, 3) surface mesh onto the canvas-aligned (anc_loc, frame_zyx) grid.

    Uses local Jacobian initialization + damped 2D Newton inversion on the bilinear surface so
    `(p(rr, cc) - anc_loc) . tu == u_q` and `(p(rr, cc) - anc_loc) . tv == v_q`.
    Returns `(pts_out, valid_out, rr_map, cc_map)`.
    """
    G = int(pts_mesh.shape[0])
    half_idx = 0.5 * (G - 1)
    half_vx = half_idx * float(spacing)
    pts64 = pts_mesh.astype(np.float64)
    anc64 = anc_loc.astype(np.float64)
    tu = frame_zyx[0].astype(np.float64)
    tv = frame_zyx[1].astype(np.float64)

    # Locate closest mesh vertex to anc_loc and estimate local Jacobian [dp/dr, dp/dc]
    d2_anc = np.sum((pts64 - anc64[None, None, :]) ** 2, axis=-1)
    r0, c0 = np.unravel_index(int(np.argmin(d2_anc)), (G, G))
    r_lo, r_hi = max(0, r0 - 1), min(G - 1, r0 + 1)
    c_lo, c_hi = max(0, c0 - 1), min(G - 1, c0 + 1)
    dr = (pts64[r_hi, c0] - pts64[r_lo, c0]) / max(r_hi - r_lo, 1)
    dc = (pts64[r0, c_hi] - pts64[r0, c_lo]) / max(c_hi - c_lo, 1)

    J2 = np.array([[np.dot(tu, dr), np.dot(tu, dc)], [np.dot(tv, dr), np.dot(tv, dc)]], dtype=np.float64)
    det_j = float(J2[0, 0] * J2[1, 1] - J2[0, 1] * J2[1, 0])
    if abs(det_j) < 1e-6:
        uu_i, vv_i = np.meshgrid(np.arange(G, dtype=np.float32), np.arange(G, dtype=np.float32), indexing="ij")
        return pts_mesh.astype(np.float32), np.zeros((G, G), dtype=bool), uu_i, vv_i
    J2_inv = np.linalg.inv(J2)

    offs = np.linspace(-half_vx, half_vx, G, dtype=np.float64)
    u_q, v_q = np.meshgrid(offs, offs, indexing="ij")
    rel0 = pts64[r0, c0] - anc64
    du0 = u_q - float(np.dot(rel0, tu))
    dv0 = v_q - float(np.dot(rel0, tv))
    rr = (float(r0) + J2_inv[0, 0] * du0 + J2_inv[0, 1] * dv0).reshape(-1)
    cc = (float(c0) + J2_inv[1, 0] * du0 + J2_inv[1, 1] * dv0).reshape(-1)
    uq_f = u_q.reshape(-1)
    vq_f = v_q.reshape(-1)

    for _ in range(n_iters):
        p, dpr, dpc = _bilinear_eval_and_jac(pts64, rr, cc)
        rel = p - anc64[None, :]
        eu = uq_f - (rel @ tu)
        ev = vq_f - (rel @ tv)
        a00 = dpr @ tu
        a01 = dpc @ tu
        a10 = dpr @ tv
        a11 = dpc @ tv
        det = a00 * a11 - a01 * a10
        ok = np.abs(det) > 1e-6
        inv_det = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        sr = np.clip((a11 * eu - a01 * ev) * inv_det, -2.0, 2.0)
        sc = np.clip((-a10 * eu + a00 * ev) * inv_det, -2.0, 2.0)
        rr = np.clip(rr + sr, 0.0, G - 1.0001)
        cc = np.clip(cc + sc, 0.0, G - 1.0001)

    p_fin, _, _ = _bilinear_eval_and_jac(pts64, rr, cc)
    rel_fin = p_fin - anc64[None, :]
    err_uv = np.hypot(uq_f - (rel_fin @ tu), vq_f - (rel_fin @ tv))
    in_b = (rr > 0.01) & (rr < G - 1.01) & (cc > 0.01) & (cc < G - 1.01) & (err_uv <= 0.5 * float(spacing))
    return (
        p_fin.reshape(G, G, 3).astype(np.float32),
        in_b.reshape(G, G),
        rr.reshape(G, G).astype(np.float32),
        cc.reshape(G, G).astype(np.float32),
    )


def align_patch_uv_to_overlap(
    pts_new: np.ndarray,
    valid_new: np.ndarray,
    pts_cur_ov: np.ndarray,
    valid_cur_ov: np.ndarray,
    *,
    n_iters: int = 5,
    ridge: float = 15.0,
    max_disp: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Align a predicted (G, G, 3) patch's UV parameterization to the existing canvas on their overlap."""
    G = pts_new.shape[0]
    half = 0.5 * (G - 1)
    ov_mask = valid_cur_ov & valid_new
    ii, jj = np.where(ov_mask)
    if len(ii) < 12:
        uu, vv = np.meshgrid(np.arange(G, dtype=np.float32), np.arange(G, dtype=np.float32), indexing="ij")
        return pts_new, valid_new, np.stack([uu, vv], axis=-1), 0.0

    pts_f64 = pts_new.astype(np.float64)
    targets = pts_cur_ov[ii, jj].astype(np.float64)
    u = ii.astype(np.float64).copy()
    v = jj.astype(np.float64).copy()

    for _ in range(n_iters):
        p, du, dv = _bilinear_eval_and_jac(pts_f64, u, v)
        res = targets - p
        j00 = (du * du).sum(axis=-1) + 1e-4
        j01 = (du * dv).sum(axis=-1)
        j11 = (dv * dv).sum(axis=-1) + 1e-4
        r0 = (du * res).sum(axis=-1)
        r1 = (dv * res).sum(axis=-1)
        det = j00 * j11 - j01 * j01
        ok = np.abs(det) > 1e-6
        step_u = np.where(ok, (j11 * r0 - j01 * r1) / np.where(ok, det, 1.0), 0.0)
        step_v = np.where(ok, (-j01 * r0 + j00 * r1) / np.where(ok, det, 1.0), 0.0)
        u = np.clip(u + np.clip(step_u, -1.5, 1.5), 0.0, G - 1.0001)
        v = np.clip(v + np.clip(step_v, -1.5, 1.5), 0.0, G - 1.0001)

    p_final, _, _ = _bilinear_eval_and_jac(pts_f64, u, v)
    dist = np.linalg.norm(targets - p_final, axis=-1)
    du_obs = u - ii
    dv_obs = v - jj
    inlier = (
        (dist < 4.0)
        & (u > 0.5) & (u < G - 1.5)
        & (v > 0.5) & (v < G - 1.5)
        & (np.hypot(du_obs, dv_obs) < 4.5)
    )
    if int(inlier.sum()) < 10:
        uu, vv = np.meshgrid(np.arange(G, dtype=np.float32), np.arange(G, dtype=np.float32), indexing="ij")
        return pts_new, valid_new, np.stack([uu, vv], axis=-1), 0.0

    di = (ii[inlier] - half) / half
    dj = (jj[inlier] - half) / half
    X = np.stack([np.ones_like(di), di, dj], axis=1)
    Y = np.stack([du_obs[inlier], dv_obs[inlier]], axis=1)
    w = np.exp(-0.5 * (di * di + dj * dj))
    Xw = X * w[:, None]
    reg = np.diag([ridge * 0.25, ridge, ridge])
    coef = np.linalg.solve(Xw.T @ X + reg, Xw.T @ Y)

    shift_mag = float(np.hypot(coef[0, 0], coef[0, 1]))
    if shift_mag > max_disp:
        coef[0] *= max_disp / shift_mag
        shift_mag = max_disp
    coef[1:] = np.clip(coef[1:], -1.5, 1.5)

    g_lin = np.arange(G, dtype=np.float64)
    gi, gj = np.meshgrid(g_lin, g_lin, indexing="ij")
    ni = (gi - half) / half
    nj = (gj - half) / half
    u_map = (gi + coef[0, 0] + coef[1, 0] * ni + coef[2, 0] * nj).astype(np.float32)
    v_map = (gj + coef[0, 1] + coef[1, 1] * ni + coef[2, 1] * nj).astype(np.float32)

    in_bounds = (u_map >= 0.0) & (u_map <= G - 1.0) & (v_map >= 0.0) & (v_map <= G - 1.0)
    warped_pts = _bilinear_sample_2d(pts_new.astype(np.float32), u_map, v_map)
    warped_v = _bilinear_sample_2d(valid_new.astype(np.float32), u_map, v_map) > 0.75
    warped_valid = in_bounds & warped_v
    return warped_pts, warped_valid, np.stack([u_map, v_map], axis=-1), shift_mag


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    csum = np.cumsum(w)
    if csum[-1] <= 0.0:
        return float(np.median(v))
    idx = int(np.searchsorted(csum, 0.5 * csum[-1]))
    return float(v[min(idx, len(v) - 1)])


def _read_ct_cube(volume: Any, center_zyx: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Read a (side, side, side) uint8 CT cube centered at center_zyx, returning (ct, origin_zyx)."""
    Z, Y, X = (int(v) for v in volume.shape)
    half = side // 2
    z0 = int(round(float(center_zyx[0]))) - half
    y0 = int(round(float(center_zyx[1]))) - half
    x0 = int(round(float(center_zyx[2]))) - half
    if z0 < 0 or y0 < 0 or x0 < 0 or z0 + side > Z or y0 + side > Y or x0 + side > X:
        return None
    ct = np.asarray(volume[z0 : z0 + side, y0 : y0 + side, x0 : x0 + side], dtype=np.uint8)
    if ct.shape != (side, side, side):
        return None
    return ct, np.array([z0, y0, x0], dtype=np.float32)


def _estimate_winding_from_overlap(
    enc: dict[str, torch.Tensor],
    ov_pts_loc: np.ndarray,
    ov_grid_dist2: np.ndarray,
    device: torch.device,
    border: float = 8.0,
    sigma_cells: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Estimate robust (phi_m, emb_m) for the active winding by sampling enc at overlap vertices."""
    side = float(enc["band_p"].shape[2])
    in_c = (
        (ov_pts_loc[:, 0] >= border) & (ov_pts_loc[:, 0] <= side - 1.0 - border)
        & (ov_pts_loc[:, 1] >= border) & (ov_pts_loc[:, 1] <= side - 1.0 - border)
        & (ov_pts_loc[:, 2] >= border) & (ov_pts_loc[:, 2] <= side - 1.0 - border)
    )
    if int(in_c.sum()) < 8:
        return None
    pts_in = ov_pts_loc[in_c]
    d2_in = ov_grid_dist2[in_c]
    pts_t = torch.from_numpy(pts_in[None].astype(np.float32)).to(device)
    ci = torch.zeros(1, dtype=torch.long, device=device)

    c_shape = tuple(int(v) for v in enc["band_p"].shape[2:])
    bp = _sample_grouped_3d(enc["band_p"], ci, pts_t)[0, :, 0].float().cpu().numpy()
    ph = _sample_grouped_3d(enc["phase"], ci, pts_t)[0, :, 0].float().cpu().numpy()
    em = F.normalize(
        _sample_grouped_3d(enc["embedding"], ci, pts_t, coord_shape=c_shape)[0].float(), dim=-1, eps=1e-6
    ).cpu().numpy()

    w_spatial = np.exp(-0.5 * d2_in / (float(sigma_cells) ** 2))
    w = np.maximum(bp, 0.02) * w_spatial
    if float(w.sum()) < 1e-4:
        return None

    phi0 = _weighted_median(ph, w)
    emb0 = (em * w[:, None]).sum(axis=0)
    emb0 /= max(float(np.linalg.norm(emb0)), 1e-6)
    cos0 = em @ emb0
    dphi0 = np.abs(ph - phi0)
    keep = (cos0 > 0.55) & (dphi0 < 0.35)
    if int(keep.sum()) >= 5:
        w2 = w[keep]
        phi_f = _weighted_median(ph[keep], w2)
        emb_f = (em[keep] * w2[:, None]).sum(axis=0)
        emb_f /= max(float(np.linalg.norm(emb_f)), 1e-6)
    else:
        phi_f = phi0
        emb_f = emb0

    phi_t = torch.tensor([phi_f], dtype=torch.float32, device=device)
    emb_t = torch.from_numpy(emb_f[None].astype(np.float32)).to(device)
    return phi_t, emb_t


def _snap_anchor_to_same_winding(
    enc: dict[str, torch.Tensor],
    anc_loc: np.ndarray,
    frame_n: np.ndarray,
    phi_m: torch.Tensor,
    emb_m: torch.Tensor,
    device: torch.device,
    max_shift_vx: float = 2.0,
) -> np.ndarray:
    """Snap anchor along normal within +-max_shift_vx to peak of same-winding band affinity."""
    offs = np.linspace(-max_shift_vx, max_shift_vx, 9, dtype=np.float32)
    pts = anc_loc[None, :] + offs[:, None] * frame_n[None, :]
    side = float(enc["band_p"].shape[2])
    pts = np.clip(pts, 4.0, side - 5.0)
    pts_t = torch.from_numpy(pts[None]).to(device)
    ci = torch.zeros(1, dtype=torch.long, device=device)

    c_shape = tuple(int(v) for v in enc["band_p"].shape[2:])
    bp = _sample_grouped_3d(enc["band_p"], ci, pts_t)[0, :, 0].float()
    ph = _sample_grouped_3d(enc["phase"], ci, pts_t)[0, :, 0].float()
    em = F.normalize(_sample_grouped_3d(enc["embedding"], ci, pts_t, coord_shape=c_shape)[0].float(), dim=-1, eps=1e-6)
    cos = (em @ emb_m[0].float())
    dphi = (ph - phi_m[0].float()).abs()
    score = bp * torch.sigmoid((cos - 0.60) * 8.0) * torch.exp(-0.5 * (dphi / 0.25).square())
    sc_np = score.cpu().numpy()
    bp_np = bp.cpu().numpy()
    best_i = int(np.argmax(sc_np))
    mid_i = len(offs) // 2
    if bp_np[best_i] > 0.35 and sc_np[best_i] > sc_np[mid_i] + 0.05:
        return pts[best_i].astype(np.float32)
    return anc_loc


@torch.no_grad()
def discover_seed_in_cube(
    model: AtlasSurfaceModel,
    volume: Any,
    cube_center_zyx: np.ndarray,
    *,
    cube_side: int | None = None,
    device: str | torch.device = "cuda",
    pick_rank: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Discover windings unprompted in a single CT cube and return (seed_zyx, seed_frame) for one."""
    if getattr(model, "surface_decoder_mode", "transformer") == "implicit_phase":
        raise NotImplementedError("discover_seed_in_cube does not yet support surface_decoder_mode='implicit_phase'")
    dev = torch.device(device)
    side = int(cube_side if cube_side is not None else getattr(model, "cube_side", 128))
    cube = _read_ct_cube(volume, np.asarray(cube_center_zyx, dtype=np.float32), side)
    if cube is None:
        return None
    ct_np, origin_zyx = cube
    ct_t = torch.from_numpy(ct_np)[None].to(dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        inf = model.infer_cube_all_windings(ct_t[0])
    windings = inf["windings"]
    if not windings:
        return None
    order = sorted(range(len(windings)), key=lambda i: int(windings[i]["n_vox"]), reverse=True)
    w = windings[order[min(pick_rank, len(order) - 1)]]
    anc_world = w["anchor_zyx"].float().cpu().numpy() + origin_zyx
    fr = w["frame_zyx"].float().cpu().numpy()
    return anc_world.astype(np.float32), fr.astype(np.float32)


@torch.no_grad()
def grow_surface_from_seed(
    model: AtlasSurfaceModel,
    volume: Any,
    seed_zyx: np.ndarray,
    seed_frame: np.ndarray | None = None,
    *,
    seed_normal_zyx: np.ndarray | None = None,
    config: GrowConfig | None = None,
    device: str | torch.device = "cuda",
) -> GrowResult:
    """Grow a large tifxyz surface by blending overlapping AtlasSurfaceModel predictions."""
    if getattr(model, "surface_decoder_mode", "transformer") == "implicit_phase":
        raise NotImplementedError("grow_surface_from_seed does not yet support surface_decoder_mode='implicit_phase'")
    t_start = time.time()
    cfg = config or GrowConfig()
    dev = torch.device(device)
    encode_fn = getattr(model, "_compiled_encode_cube", model.encode_cube)
    cube_side = int(cfg.cube_side if cfg.cube_side is not None else getattr(model, "cube_side", 128))
    G = model.fine_grid
    half_g = (G - 1) // 2
    eff_half_g = min(half_g, max(4, int((0.5 * cube_side - cfg.cube_border_vx) / max(model.spacing, 1e-3))))
    ov_sigma_cells = max(10.0, 0.625 * eff_half_g)
    max_edge_vx = float(cfg.max_local_edge_vx) if cfg.max_local_edge_vx is not None else 1.875 * float(model.spacing)
    min_edge_vx = float(cfg.min_local_edge_vx) if cfg.min_local_edge_vx is not None else 0.30 * float(model.spacing)
    S = int(cfg.stride_cells)
    R_r = int(cfg.radius_tiles_r if cfg.radius_tiles_r is not None else cfg.radius_tiles)
    R_c = int(cfg.radius_tiles_c if cfg.radius_tiles_c is not None else cfg.radius_tiles)

    half_h = R_r * S + half_g + 4
    half_w = R_c * S + half_g + 4
    H = 2 * half_h + 1
    W = 2 * half_w + 1
    r0_seed = half_h
    c0_seed = half_w

    pts_sum = np.zeros((H, W, 3), dtype=np.float64)
    w_sum = np.zeros((H, W), dtype=np.float64)
    cover_count = np.zeros((H, W), dtype=np.int32)
    indexed_mask = np.zeros((H, W), dtype=bool)
    win_2d = make_blend_window(G, power=cfg.window_power, border_cells=1)
    spatial_index = _SelfOverlapIndex(merge_every=16)

    seed_zyx = np.asarray(seed_zyx, dtype=np.float32).reshape(3)
    tiles_log: list[TileRecord] = []
    loop_closures: list[LoopClosureEvent] = []

    def _current_surface() -> tuple[np.ndarray, np.ndarray]:
        val = w_sum >= cfg.min_valid_weight
        pts = np.zeros((H, W, 3), dtype=np.float32)
        pts[val] = (pts_sum[val] / w_sum[val, None]).astype(np.float32)
        return pts, val

    def _current_surface_slice(ra: int, rb: int, ca: int, cb: int) -> tuple[np.ndarray, np.ndarray]:
        w_sub = w_sum[ra:rb, ca:cb]
        val = w_sub >= cfg.min_valid_weight
        pts = np.zeros((rb - ra, cb - ca, 3), dtype=np.float32)
        if val.any():
            pts[val] = (pts_sum[ra:rb, ca:cb][val] / w_sub[val, None]).astype(np.float32)
        return pts, val

    def _fit_local_frame_at(rc_q: int, cc_q: int, radius: int, max_center_dist: int | None) -> tuple[np.ndarray, np.ndarray] | None:
        ra_f, rb_f = max(0, rc_q - radius), min(H, rc_q + radius + 1)
        ca_f, cb_f = max(0, cc_q - radius), min(W, cc_q + radius + 1)
        sub_pts, sub_val = _current_surface_slice(ra_f, rb_f, ca_f, cb_f)
        sub_w = w_sum[ra_f:rb_f, ca_f:cb_f]
        return fit_local_frame_from_grid(
            sub_pts, sub_val, sub_w, (rc_q - ra_f, cc_q - ca_f),
            radius=radius, max_center_dist=max_center_dist,
        )

    def _run_tile(
        kr: int,
        kc: int,
        anchor_world: np.ndarray,
        frame_zyx: np.ndarray,
        *,
        is_seed: bool = False,
        prefetched_cube: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> TileRecord:
        t0 = time.time()
        rc = r0_seed + kr * S
        cc = c0_seed + kc * S
        rec = TileRecord(
            kr=kr,
            kc=kc,
            center_rc=(rc, cc),
            center_zyx=(float(anchor_world[0]), float(anchor_world[1]), float(anchor_world[2])),
            accepted=False,
            reason="",
        )

        cube = prefetched_cube if prefetched_cube is not None else _read_ct_cube(volume, anchor_world, cube_side)
        if cube is None:
            rec.reason = "out_of_volume"
            rec.elapsed_s = time.time() - t0
            return rec
        ct_np, origin_zyx = cube
        if float(ct_np.std()) < cfg.min_ct_std:
            rec.reason = "low_ct_std"
            rec.elapsed_s = time.time() - t0
            return rec

        ct_t = torch.from_numpy(ct_np)[None].to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            enc = encode_fn(ct_t)

        anc_loc = (anchor_world - origin_zyx).astype(np.float32)
        if is_seed and seed_frame is None and seed_normal_zyx is None:
            ci0 = torch.zeros(1, dtype=torch.long, device=dev)
            pt0 = torch.from_numpy(anc_loc[None, None]).to(dev)
            n_est = _sample_grouped_3d(enc["normal_zyx"], ci0, pt0)[0, 0].float().cpu().numpy()
            frame_zyx = canonical_frame_np(n_est)

        if is_seed and cfg.snap_seed_to_band:
            offs = np.arange(-3, 4, dtype=np.float32)
            pts_p = anc_loc[None] + offs[:, None] * frame_zyx[2][None]
            pi = np.clip(np.round(pts_p).astype(int), 0, cube_side - 1)
            bp = enc["band_p"][0, 0].float().cpu().numpy()
            best = int(np.argmax(bp[pi[:, 0], pi[:, 1], pi[:, 2]]))
            if bp[pi[best, 0], pi[best, 1], pi[best, 2]] > 0.35:
                anc_loc = pts_p[best].astype(np.float32)

        ra, rb = rc - half_g, rc + half_g + 1
        ca, cb = cc - half_g, cc + half_g + 1
        ov_pts_world, ov_val = _current_surface_slice(ra, rb, ca, cb)

        phi_m: torch.Tensor | None = None
        emb_m: torch.Tensor | None = None
        ov_wrong_wrap = np.zeros((G, G), dtype=bool)
        if (not is_seed) and cfg.use_overlap_winding and ov_val.any():
            oi, oj = np.where(ov_val)
            ov_pts_loc = ov_pts_world[oi, oj] - origin_zyx[None, :]
            ov_d2 = (oi - half_g).astype(np.float32) ** 2 + (oj - half_g).astype(np.float32) ** 2
            est = _estimate_winding_from_overlap(enc, ov_pts_loc, ov_d2, dev, sigma_cells=ov_sigma_cells)
            if est is not None:
                phi_m, emb_m = est
                if cfg.snap_anchor_to_winding:
                    anc_loc = _snap_anchor_to_same_winding(enc, anc_loc, frame_zyx[2], phi_m, emb_m, dev)
                if cfg.use_encoder_wrap_verify:
                    in_ov_c = (
                        (ov_pts_loc[:, 0] >= 4.0) & (ov_pts_loc[:, 0] <= cube_side - 5.0)
                        & (ov_pts_loc[:, 1] >= 4.0) & (ov_pts_loc[:, 1] <= cube_side - 5.0)
                        & (ov_pts_loc[:, 2] >= 4.0) & (ov_pts_loc[:, 2] <= cube_side - 5.0)
                    )
                    if in_ov_c.any():
                        ov_t = torch.from_numpy(ov_pts_loc[in_ov_c][None].astype(np.float32)).to(dev)
                        ci_ov = torch.zeros(1, dtype=torch.long, device=dev)
                        bp_ov = _sample_grouped_3d(enc["band_p"], ci_ov, ov_t)[0, :, 0].float().cpu().numpy()
                        ph_ov = _sample_grouped_3d(enc["phase"], ci_ov, ov_t)[0, :, 0].float().cpu().numpy()
                        c_shape_ov = tuple(int(v) for v in enc["band_p"].shape[2:])
                        em_ov = F.normalize(
                            _sample_grouped_3d(enc["embedding"], ci_ov, ov_t, coord_shape=c_shape_ov)[0].float(),
                            dim=-1,
                            eps=1e-6,
                        )
                        cos_ov = (em_ov @ emb_m[0].float()).cpu().numpy()
                        dphi_ov = np.abs(ph_ov - float(phi_m[0].item()))
                        bad_w = (bp_ov >= 0.25) & (dphi_ov >= 0.65) & (cos_ov <= 0.35)
                        if bad_w.any():
                            idx_in = np.where(in_ov_c)[0][bad_w]
                            ov_wrong_wrap[oi[idx_in], oj[idx_in]] = True

        # Encoder-normal frame alignment: minimally tilt tile frame flush with local enc["normal_zyx"]
        # at the snapped anchor so tight bends stay well inside the model's normal training distribution.
        if (not is_seed) and cfg.use_encoder_normal_align:
            if (
                4.0 <= float(anc_loc[0]) <= cube_side - 5.0
                and 4.0 <= float(anc_loc[1]) <= cube_side - 5.0
                and 4.0 <= float(anc_loc[2]) <= cube_side - 5.0
            ):
                ci_a = torch.zeros(1, dtype=torch.long, device=dev)
                pt_a = torch.from_numpy(anc_loc[None, None].astype(np.float32)).to(dev)
                bp_a = float(_sample_grouped_3d(enc["band_p"], ci_a, pt_a)[0, 0, 0].item())
                align_ok = bp_a >= 0.35
                if align_ok and phi_m is not None and emb_m is not None:
                    ph_a = float(_sample_grouped_3d(enc["phase"], ci_a, pt_a)[0, 0, 0].item())
                    c_shape_a = tuple(int(v) for v in enc["band_p"].shape[2:])
                    em_a = F.normalize(
                        _sample_grouped_3d(enc["embedding"], ci_a, pt_a, coord_shape=c_shape_a)[0, 0].float(),
                        dim=-1,
                        eps=1e-6,
                    )
                    cos_a = float((em_a * emb_m[0].float()).sum().item())
                    align_ok = (cos_a >= 0.55) and (abs(ph_a - float(phi_m[0].item())) <= 0.35)
                if align_ok:
                    n_anc = _sample_grouped_3d(enc["normal_zyx"], ci_a, pt_a)[0, 0].float().cpu().numpy()
                    frame_zyx = align_frame_to_normal(
                        frame_zyx,
                        n_anc,
                        blend=cfg.encoder_normal_blend,
                        max_deg=cfg.encoder_normal_max_deg,
                    )

        ci = torch.zeros(1, dtype=torch.long, device=dev)
        anc_t = torch.from_numpy(anc_loc[None]).to(dev)
        fr_t = torch.from_numpy(frame_zyx[None].astype(np.float32)).to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            pred = model.decode_windings(
                enc, ci, anc_t, fr_t, phi_m=phi_m, emb_m=emb_m,
                augment_stack_context=(model.surface_decoder_mode == "tps_stack3d"),
            )

        p_loc = pred["pts_33"][0].float().cpu().numpy()
        reparam_rc: tuple[np.ndarray, np.ndarray] | None = None
        v_reparam: np.ndarray | None = None
        if model.surface_decoder_mode == "tps_stack3d":
            p_loc, v_reparam, rr_m, cc_m = _reparameterize_mesh_to_frame(
                p_loc, anc_loc, frame_zyx, float(model.spacing)
            )
            reparam_rc = (rr_m, cc_m)
            pts_eval_t = torch.from_numpy(p_loc[None]).to(dev)
        else:
            pts_eval_t = pred["pts_33"].detach().float()

        if "valid_mask" in pred and reparam_rc is None:
            v_prob = pred["valid_mask"][0].float().cpu().numpy()
        elif "valid_33" in pred and reparam_rc is None:
            v_prob = pred["valid_33"][0].float().sigmoid().cpu().numpy()
        else:
            from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.surface_model import compute_surface_valid_mask

            v_prob = compute_surface_valid_mask(pts_eval_t, enc, ci, spacing=float(model.spacing))[0].float().cpu().numpy()
        if v_reparam is not None:
            v_prob = np.where(v_reparam, v_prob, 0.0).astype(np.float32)
        phi_used = pred["phi_m"][0]
        emb_used = pred["emb_m"][0]

        # Sample encoder fields at predicted vertices AND quad centers for wrap-ramp & air-bridge cutting
        pts_flat = pts_eval_t.reshape(1, G * G, 3)
        bp_s = _sample_grouped_3d(enc["band_p"], ci, pts_flat)[0, :, 0].float().cpu().numpy().reshape(G, G)
        ph_s = _sample_grouped_3d(enc["phase"], ci, pts_flat)[0, :, 0].float().cpu().numpy().reshape(G, G)
        c_shape_s = tuple(int(v) for v in enc["band_p"].shape[2:])
        em_s = F.normalize(
            _sample_grouped_3d(enc["embedding"], ci, pts_flat, coord_shape=c_shape_s)[0].float(),
            dim=-1,
            eps=1e-6,
        )
        cos_s = (em_s @ emb_used.float()).cpu().numpy().reshape(G, G)
        dphi_s = np.abs(ph_s - float(phi_used.item()))

        n_enc_s = None
        q_band_s = None
        if cfg.filter_local_geometry:
            n_enc_t = F.normalize(_sample_grouped_3d(enc["normal_zyx"], ci, pts_flat)[0].float(), dim=-1, eps=1e-6)
            n_enc_s = n_enc_t.cpu().numpy().reshape(G, G, 3)
            if cfg.min_quad_band_p > 0.0:
                q_mid = 0.25 * (
                    pts_eval_t[:, :-1, :-1]
                    + pts_eval_t[:, 1:, :-1]
                    + pts_eval_t[:, :-1, 1:]
                    + pts_eval_t[:, 1:, 1:]
                ).detach().float().reshape(1, (G - 1) * (G - 1), 3)
                q_band_s = _sample_grouped_3d(enc["band_p"], ci, q_mid)[0, :, 0].float().cpu().numpy().reshape(G - 1, G - 1)

        bdr = cfg.cube_border_vx
        in_cube = (
            (p_loc[..., 0] >= bdr) & (p_loc[..., 0] <= cube_side - 1.0 - bdr)
            & (p_loc[..., 1] >= bdr) & (p_loc[..., 1] <= cube_side - 1.0 - bdr)
            & (p_loc[..., 2] >= bdr) & (p_loc[..., 2] <= cube_side - 1.0 - bdr)
        )
        v_mask = (v_prob >= cfg.valid_thresh) & in_cube
        if cfg.min_vertex_band_p > 0.0:
            v_mask &= (bp_s >= cfg.min_vertex_band_p)
        if cfg.filter_winding_cos > 0:
            v_mask &= (cos_s >= cfg.filter_winding_cos)
        if cfg.filter_winding_dphi > 0:
            v_mask &= (dphi_s <= cfg.filter_winding_dphi)

        p_world = p_loc + origin_zyx[None, None, :]

        # Record pre-untangle shear so clean overlapping tiles dominate any localized pinwheel,
        # then untangle tangential pinwheels on the exact predicted surface before quad filtering.
        raw_shear = _vertex_max_quad_shear(p_world, v_mask) if cfg.pinwheel_shear_downweight else None
        if cfg.untangle_pinwheels and cfg.pinwheel_tile_iters > 0 and v_mask.any():
            p_world = untangle_tangential_pinwheels(
                p_world, v_mask, n_iters=cfg.pinwheel_tile_iters, alpha=0.5, project_every=3
            )

        # Local geometry, encoder-normal alignment, and air-bridge guard
        if cfg.filter_local_geometry and v_mask.any():
            v_mask = filter_patch_local_geometry(
                p_world, v_mask, frame_zyx[2],
                max_edge=max_edge_vx,
                min_edge=min_edge_vx,
                enc_normals_zyx=n_enc_s,
                min_enc_normal_cos=cfg.min_quad_enc_normal_cos,
                max_edge_normal_slope=cfg.max_edge_normal_slope,
                quad_band_p=q_band_s,
                min_quad_band_p=cfg.min_quad_band_p,
            )

        # Connected-component crack guard (cannot teleport across wide air cracks or wrap cuts)
        if cfg.keep_anchor_component and v_mask.any():
            v_mask = keep_connected_component(v_mask, None if is_seed else ov_val, (half_g, half_g))

        rec.n_valid_pred = int(v_mask.sum())
        if rec.n_valid_pred < 25:
            rec.reason = "too_few_valid"
            rec.elapsed_s = time.time() - t0
            return rec

        rec.band_mean = float(bp_s[v_mask].mean())
        rec.cos_mean = float(cos_s[v_mask].mean())
        rec.dphi_mean = float(dphi_s[v_mask].mean())

        # Encoder + refiner-convergence per-vertex confidence map for soft overlap blending
        conf_map = np.ones((G, G), dtype=np.float32)
        if cfg.use_confidence_blending:
            w_band = np.clip(bp_s / 0.65, 0.15, 1.0)
            w_wind = np.clip((cos_s - 0.45) / 0.50, 0.10, 1.0) * np.exp(-0.5 * (dphi_s / 0.22) ** 2)
            refine_steps = pred.get("pts_refine_steps")
            if isinstance(refine_steps, list) and len(refine_steps) >= 2:
                step_d = (refine_steps[-1][0].float() - refine_steps[-2][0].float()).norm(dim=-1).cpu().numpy()
                if reparam_rc is not None:
                    step_d = _bilinear_sample_2d(step_d, reparam_rc[0], reparam_rc[1])
                w_stab = np.exp(-0.5 * (step_d / 1.5) ** 2)
            else:
                w_stab = 1.0
            conf_map = np.clip(w_band * w_wind * w_stab, 0.05, 1.0).astype(np.float32)
        if cfg.pinwheel_shear_downweight and raw_shear is not None:
            ex_sh = np.maximum(raw_shear - 0.25, 0.0)
            w_sh = np.exp(-0.5 * (ex_sh / 0.30) ** 2).astype(np.float32)
            conf_map = np.clip(conf_map * w_sh, 0.05, 1.0).astype(np.float32)

        uv_shift = 0.0
        p_use = p_world
        v_use = v_mask
        w_prob = v_prob
        w_conf = conf_map
        if (not is_seed) and cfg.blend_mode == "uv_aligned":
            p_use, v_use, uv_map, uv_shift = align_patch_uv_to_overlap(
                p_world,
                v_mask,
                ov_pts_world,
                ov_val,
                n_iters=cfg.uv_align_iters,
                ridge=cfg.uv_align_ridge,
                max_disp=cfg.uv_align_max_disp,
            )
            w_prob = _bilinear_sample_2d(v_prob.astype(np.float32), uv_map[..., 0], uv_map[..., 1])
            if cfg.use_confidence_blending or cfg.pinwheel_shear_downweight:
                w_conf = _bilinear_sample_2d(conf_map, uv_map[..., 0], uv_map[..., 1])
            if cfg.keep_anchor_component and v_use.any():
                v_use = keep_connected_component(v_use, ov_val, (half_g, half_g))
        rec.uv_shift_cells = uv_shift

        # 1. Local overlap & multi-branch loop-closure check (with partial corner conflict trimming!)
        n_new_grid, n_new_ok = _grid_normals_np(p_use, v_use)
        if not is_seed:
            both = ov_val & v_use
            n_ov = int(both.sum())
            rec.n_overlap = n_ov
            if n_ov < cfg.min_overlap_cells:
                rec.reason = f"low_overlap({n_ov})"
                rec.elapsed_s = time.time() - t0
                return rec
            diff_all = p_use - ov_pts_world
            n_err_map = np.abs(diff_all @ frame_zyx[2])
            d3_map = np.linalg.norm(diff_all, axis=-1)
            n_err = n_err_map[both]
            d3 = d3_map[both]
            rec.overlap_n_p50 = float(np.median(n_err))
            rec.overlap_n_p95 = float(np.percentile(n_err, 95))
            bad_geom_or_wrap = (n_err > cfg.loop_conflict_thresh_vx) | (ov_wrong_wrap[both] if cfg.use_encoder_wrap_verify else False)
            rec.overlap_bad_frac = float(bad_geom_or_wrap.mean())
            rec.overlap_3d_p50 = float(np.median(d3))

            n_ov_grid, n_ov_ok = _grid_normals_np(ov_pts_world, ov_val)
            n_dot_map = (n_new_grid * n_ov_grid).sum(axis=-1)
            n_both = both & n_new_ok & n_ov_ok
            if int(n_both.sum()) >= 8:
                rec.overlap_normal_cos = float(np.median(n_dot_map[n_both]))
                if rec.overlap_normal_cos < cfg.min_overlap_normal_cos:
                    rec.reason = f"overlap_normal_flip(cos={rec.overlap_normal_cos:.2f})"
                    loop_closures.append(
                        LoopClosureEvent(
                            kr=kr, kc=kc, center_rc=(rc, cc), center_zyx=rec.center_zyx,
                            kind="branch_conflict_rejected", n_hits=int(n_both.sum()),
                            min_3d_dist=rec.overlap_3d_p50, min_grid_dist=0.0,
                            normal_cos=rec.overlap_normal_cos,
                        )
                    )
                    rec.elapsed_s = time.time() - t0
                    return rec

            if rec.overlap_n_p50 > cfg.max_overlap_normal_err or rec.overlap_3d_p50 > cfg.max_overlap_3d_err:
                rec.reason = f"overlap_mismatch(n={rec.overlap_n_p50:.2f},3d={rec.overlap_3d_p50:.2f})"
                rec.elapsed_s = time.time() - t0
                return rec

            has_enc_wrap_conflict = cfg.use_encoder_wrap_verify and bool(ov_wrong_wrap[both].any())
            if (rec.overlap_n_p95 > cfg.max_overlap_normal_p95 or has_enc_wrap_conflict) and rec.overlap_bad_frac > cfg.max_overlap_bad_frac:
                trimmed_ok = False
                if rec.overlap_bad_frac <= cfg.max_trim_bad_frac:
                    bad_ov = both & (
                        (n_err_map > cfg.loop_conflict_thresh_vx)
                        | (n_both & (n_dot_map < 0.35))
                        | (ov_wrong_wrap if cfg.use_encoder_wrap_verify else False)
                    )
                    good_ov = both & (n_err_map <= cfg.max_overlap_normal_err) & ((~n_both) | (n_dot_map >= 0.55)) & (~(ov_wrong_wrap if cfg.use_encoder_wrap_verify else False))
                    if int(good_ov.sum()) >= cfg.min_overlap_cells and bad_ov.any():
                        bad_zone = nd.binary_dilation(bad_ov, iterations=cfg.conflict_trim_margin)
                        v_trim = v_use & (~bad_zone)
                        if cfg.keep_anchor_component and v_trim.any():
                            v_trim = keep_connected_component(v_trim, good_ov, (half_g, half_g))
                        g_both = ov_val & v_trim
                        if int(g_both.sum()) >= cfg.min_overlap_cells and int(v_trim.sum()) >= 36:
                            gn = n_err_map[g_both]
                            if float(np.median(gn)) <= cfg.max_overlap_normal_err and float(np.percentile(gn, 95)) <= cfg.max_overlap_normal_p95:
                                v_use = v_trim
                                n_new_grid, n_new_ok = _grid_normals_np(p_use, v_use)
                                rec.overlap_n_p50 = float(np.median(gn))
                                rec.overlap_n_p95 = float(np.percentile(gn, 95))
                                rec.overlap_bad_frac = float((gn > cfg.loop_conflict_thresh_vx).mean())
                                loop_closures.append(
                                    LoopClosureEvent(
                                        kr=kr, kc=kc, center_rc=(rc, cc), center_zyx=rec.center_zyx,
                                        kind="branch_conflict_trimmed", n_hits=int(bad_ov.sum()),
                                        min_3d_dist=rec.overlap_n_p50, min_grid_dist=0.0,
                                        normal_cos=rec.overlap_normal_cos,
                                    )
                                )
                                trimmed_ok = True
                if not trimmed_ok:
                    rec.reason = f"loop_branch_conflict(p95={rec.overlap_n_p95:.2f},bad={rec.overlap_bad_frac:.2f})"
                    loop_closures.append(
                        LoopClosureEvent(
                            kr=kr, kc=kc, center_rc=(rc, cc), center_zyx=rec.center_zyx,
                            kind="branch_conflict_rejected",
                            n_hits=int((n_err > cfg.loop_conflict_thresh_vx).sum()),
                            min_3d_dist=rec.overlap_n_p50, min_grid_dist=0.0,
                            normal_cos=rec.overlap_normal_cos,
                        )
                    )
                    rec.elapsed_s = time.time() - t0
                    return rec

        # 2. Non-local 3D self-overlap & near-grid two-wrap stacking check
        if (not is_seed) and cfg.check_self_overlap:
            vi, vj = np.where(v_use)
            q_pts = p_use[vi, vj]
            q_rc = np.stack([ra + vi, ca + vj], axis=1).astype(np.int32)
            q_n = np.where(n_new_ok[vi, vj, None], n_new_grid[vi, vj], frame_zyx[2][None, :])
            col_res = spatial_index.query_nonlocal_collisions(
                q_pts,
                q_rc,
                q_n,
                dist_thresh_vx=cfg.self_overlap_dist_vx,
                min_grid_dist=cfg.self_overlap_min_grid_dist,
                check_two_wrap=cfg.check_two_wrap_stacking,
                two_wrap_max_dist_vx=cfg.two_wrap_max_dist_vx,
                two_wrap_min_normal_vx=cfg.two_wrap_min_normal_vx,
                two_wrap_min_grid_dist=cfg.two_wrap_min_grid_dist,
                two_wrap_max_grid_dist=cfg.two_wrap_max_grid_dist,
                spacing=model.spacing,
                return_wrap_ref_pts=cfg.use_encoder_wrap_verify,
            )
            if cfg.use_encoder_wrap_verify:
                hit_self_f, hit_wrap_f, min_d3, min_gd, mean_ncos, wrap_ref_pts = col_res
            else:
                hit_self_f, hit_wrap_f, min_d3, min_gd, mean_ncos = col_res
                wrap_ref_pts = None
            # Suppress false-positive geometric two-wrap hits on tight same-wrap folds when the
            # encoder certifies with high confidence that the matched reference vertex is the same wrap.
            if cfg.use_encoder_wrap_verify and hit_wrap_f.any() and wrap_ref_pts is not None:
                w_idx = np.where(hit_wrap_f)[0]
                ref_loc = wrap_ref_pts[w_idx] - origin_zyx[None, :]
                in_ref = (
                    np.isfinite(ref_loc).all(axis=-1)
                    & (ref_loc[:, 0] >= 4.0) & (ref_loc[:, 0] <= cube_side - 5.0)
                    & (ref_loc[:, 1] >= 4.0) & (ref_loc[:, 1] <= cube_side - 5.0)
                    & (ref_loc[:, 2] >= 4.0) & (ref_loc[:, 2] <= cube_side - 5.0)
                )
                if in_ref.any():
                    ref_t = torch.from_numpy(ref_loc[in_ref][None].astype(np.float32)).to(dev)
                    bp_r = _sample_grouped_3d(enc["band_p"], ci, ref_t)[0, :, 0].float().cpu().numpy()
                    ph_r = _sample_grouped_3d(enc["phase"], ci, ref_t)[0, :, 0].float().cpu().numpy()
                    c_shape_r = tuple(int(v) for v in enc["band_p"].shape[2:])
                    em_r = F.normalize(
                        _sample_grouped_3d(enc["embedding"], ci, ref_t, coord_shape=c_shape_r)[0].float(),
                        dim=-1,
                        eps=1e-6,
                    )
                    cos_r = (em_r @ emb_used.float()).cpu().numpy()
                    dphi_r = np.abs(ph_r - float(phi_used.item()))
                    same_wrap_cert = (bp_r >= 0.35) & (dphi_r < 0.25) & (cos_r > 0.75)
                    if same_wrap_cert.any():
                        hit_wrap_f[w_idx[in_ref][same_wrap_cert]] = False
            hit_any_f = hit_self_f | hit_wrap_f
            if hit_any_f.any():
                hit_2d = np.zeros((G, G), dtype=bool)
                hit_2d[vi[hit_any_f], vj[hit_any_f]] = True
                n_self_hits = int(hit_self_f.sum())
                n_wrap_hits = int(hit_wrap_f.sum())
                rec.self_overlap_hits = n_self_hits
                rec.two_wrap_hits = n_wrap_hits
                new_region = v_use & (~ov_val)
                n_new_verts = int(new_region.sum())
                n_hits_new = int((hit_2d & new_region).sum())

                frac_hit = n_hits_new / max(n_new_verts, 1)
                if n_hits_new >= cfg.max_self_overlap_verts or frac_hit > cfg.max_self_overlap_frac:
                    kind = "two_wrap_rejected" if n_wrap_hits > n_self_hits else "self_overlap_rejected"
                    tag = "two_wrap_stacking" if n_wrap_hits > n_self_hits else "self_overlap_loop_closure"
                    rec.reason = f"{tag}(hits={n_hits_new}/{n_new_verts},d={min_d3:.1f}vx,g={min_gd:.0f})"
                    loop_closures.append(
                        LoopClosureEvent(
                            kr=kr, kc=kc, center_rc=(rc, cc), center_zyx=rec.center_zyx,
                            kind=kind, n_hits=n_hits_new,
                            min_3d_dist=min_d3, min_grid_dist=min_gd, normal_cos=mean_ncos,
                        )
                    )
                    rec.elapsed_s = time.time() - t0
                    return rec

                trim = nd.binary_dilation(hit_2d, iterations=cfg.self_overlap_trim_margin) if cfg.self_overlap_trim_margin > 0 else hit_2d
                v_use = v_use & (~trim)
                if cfg.keep_anchor_component and v_use.any():
                    v_use = keep_connected_component(v_use, ov_val, (half_g, half_g))
                loop_closures.append(
                    LoopClosureEvent(
                        kr=kr, kc=kc, center_rc=(rc, cc), center_zyx=rec.center_zyx,
                        kind="self_overlap_trimmed", n_hits=int(hit_2d.sum()),
                        min_3d_dist=min_d3, min_grid_dist=min_gd, normal_cos=mean_ncos,
                    )
                )
                if int(v_use.sum()) < 25:
                    rec.reason = "self_overlap_trimmed_empty"
                    rec.elapsed_s = time.time() - t0
                    return rec

        # Smooth raised-cosine weighted accumulation into global canvas
        # Include a smooth 3D cube-wall cosine taper so spacing=5.0 grids exiting cube walls blend seamlessly.
        w_patch = win_2d * np.clip(w_prob, 0.0, 1.0)
        if cfg.use_confidence_blending or cfg.pinwheel_shear_downweight:
            w_patch = w_patch * np.clip(w_conf, 0.05, 1.0)
        if cfg.cube_taper_vx > 0.0:
            p_use_loc = p_use - origin_zyx[None, None, :]
            d_wall = np.minimum(p_use_loc - bdr, (cube_side - 1.0 - bdr) - p_use_loc).min(axis=-1)
            t_wall = np.clip(d_wall / float(cfg.cube_taper_vx), 0.0, 1.0)
            w_cube = (0.5 - 0.5 * np.cos(np.pi * t_wall)).astype(np.float32)
            w_patch = w_patch * w_cube
        w_patch = np.where(v_use, w_patch, 0.0).astype(np.float64)
        mask_add = w_patch > 1e-6

        pts_sum[ra:rb, ca:cb][mask_add] += p_use[mask_add].astype(np.float64) * w_patch[mask_add, None]
        w_sum[ra:rb, ca:cb][mask_add] += w_patch[mask_add]
        cover_count[ra:rb, ca:cb][mask_add] += 1

        if cfg.check_self_overlap:
            now_valid = w_sum[ra:rb, ca:cb] >= cfg.min_valid_weight
            newly_idx = now_valid & (~indexed_mask[ra:rb, ca:cb])
            if newly_idx.any():
                ni, nj = np.where(newly_idx)
                add_pts = (pts_sum[ra:rb, ca:cb][ni, nj] / w_sum[ra:rb, ca:cb][ni, nj, None]).astype(np.float32)
                add_rc = np.stack([ra + ni, ca + nj], axis=1).astype(np.int32)
                add_n = np.where(n_new_ok[ni, nj, None], n_new_grid[ni, nj], frame_zyx[2][None, :]).astype(np.float32)
                spatial_index.add_vertices(add_pts, add_rc, add_n)
                indexed_mask[ra:rb, ca:cb][newly_idx] = True

        rec.accepted = True
        rec.reason = "ok"
        rec.elapsed_s = time.time() - t0
        return rec

    # 1. Seed tile at lattice (0, 0)
    init_frame = (
        np.asarray(seed_frame, dtype=np.float32)
        if seed_frame is not None
        else (
            canonical_frame_np(seed_normal_zyx)
            if seed_normal_zyx is not None
            else np.eye(3, dtype=np.float32)
        )
    )
    seed_rec = _run_tile(0, 0, seed_zyx, init_frame, is_seed=True)
    tiles_log.append(seed_rec)
    if not seed_rec.accepted:
        pts_out, val_out = _current_surface()
        return GrowResult(
            pts_zyx=pts_out,
            valid=val_out,
            weights=w_sum.astype(np.float32),
            cover_count=cover_count,
            seed_rc=(r0_seed, c0_seed),
            spacing=model.spacing,
            tiles=tiles_log,
            loop_closures=loop_closures,
            elapsed_s=time.time() - t_start,
        )

    # 2. Support-aware frontier expansion with threaded Zarr prefetch + hole-fill retry passes
    accepted_nodes: set[tuple[int, int]] = {(0, 0)}
    hard_blocked: set[tuple[int, int]] = set()  # rejected for self-overlap / two-wrap (do not retry)
    attempted_main: set[tuple[int, int]] = {(0, 0)}
    enqueued: set[tuple[int, int]] = {(0, 0)}
    pq: list[tuple[int, int, int, int, int]] = []  # (-n_acc_nbrs, ring_d2, manhattan, kr, kc)

    def _count_acc_nbrs(kr: int, kc: int) -> int:
        return sum(1 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if (kr + dr, kc + dc) in accepted_nodes)

    def _push_neighbors(kr: int, kc: int) -> None:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = kr + dr, kc + dc
            if abs(nr) > R_r or abs(nc) > R_c:
                continue
            if (nr, nc) not in attempted_main and (nr, nc) not in hard_blocked:
                nn = _count_acc_nbrs(nr, nc)
                # Preferring compact ring growth with multi-sided support priority
                ring = max(abs(nr), abs(nc))
                heapq.heappush(pq, (ring * 4 - nn * 2, nr * nr + nc * nc, abs(nr) + abs(nc), nr, nc))
                enqueued.add((nr, nc))

    _push_neighbors(0, 0)
    n_accepted = 1

    use_pool = cfg.prefetch_workers > 0 and cfg.prefetch_ahead > 0
    pool = ThreadPoolExecutor(max_workers=cfg.prefetch_workers) if use_pool else None
    prefetched: dict[tuple[int, int], tuple[np.ndarray, Future]] = {}

    def _schedule_prefetches() -> None:
        if pool is None or len(prefetched) >= cfg.prefetch_ahead:
            return
        eff_center_dist = max(cfg.max_frame_center_dist, S - eff_half_g + 4)
        fit_rad = max(4, S // 2)
        # Peek top candidates from PQ without mutating it
        for item in heapq.nsmallest(cfg.prefetch_ahead * 2, pq):
            if len(prefetched) >= cfg.prefetch_ahead:
                break
            _, _, _, pk_r, pk_c = item
            key = (pk_r, pk_c)
            if key in attempted_main or key in prefetched or key in hard_blocked:
                continue
            rc_p = r0_seed + pk_r * S
            cc_p = c0_seed + pk_c * S
            fit_p = _fit_local_frame_at(rc_p, cc_p, fit_rad, eff_center_dist)
            if fit_p is not None:
                anc_p = fit_p[0]
                prefetched[key] = (anc_p, pool.submit(_read_ct_cube, volume, anc_p, cube_side))

    try:
        eff_center_dist = max(cfg.max_frame_center_dist, S - eff_half_g + 4)
        fit_rad = max(4, S // 2)
        while pq and n_accepted < cfg.max_tiles:
            _schedule_prefetches()
            _, _, _, kr, kc = heapq.heappop(pq)
            if (kr, kc) in attempted_main or (kr, kc) in hard_blocked:
                continue
            attempted_main.add((kr, kc))

            rc = r0_seed + kr * S
            cc = c0_seed + kc * S
            fit = _fit_local_frame_at(rc, cc, fit_rad, eff_center_dist)
            pf_entry = prefetched.pop((kr, kc), None)
            if fit is None:
                tiles_log.append(
                    TileRecord(
                        kr=kr, kc=kc, center_rc=(rc, cc),
                        center_zyx=(float("nan"), float("nan"), float("nan")),
                        accepted=False, reason="no_local_frame",
                    )
                )
                continue
            anc_w, fr_w = fit
            pf_cube = None
            if pf_entry is not None:
                anc_pf, fut = pf_entry
                if float(np.linalg.norm(anc_w - anc_pf)) <= 10.0:
                    pf_cube = fut.result()

            rec = _run_tile(kr, kc, anc_w, fr_w, is_seed=False, prefetched_cube=pf_cube)
            tiles_log.append(rec)
            if rec.accepted:
                n_accepted += 1
                accepted_nodes.add((kr, kc))
                _push_neighbors(kr, kc)
            elif rec.reason.startswith(("self_overlap", "two_wrap")):
                hard_blocked.add((kr, kc))
            if cfg.progress_every > 0 and len(tiles_log) % cfg.progress_every == 0:
                dt = time.time() - t_start
                print(
                    f"  [grow] attempted={len(tiles_log)} accepted={n_accepted}/{cfg.max_tiles} "
                    f"pq={len(pq)} guards={len(loop_closures)} elapsed={dt:.1f}s ({len(tiles_log)/max(dt,1e-3):.2f} tiles/s)",
                    flush=True,
                )

        # 3. Hole-fill retry pass: revisit unaccepted tiles now surrounded by >= 2 accepted neighbors
        for _ in range(max(0, int(cfg.hole_fill_rounds))):
            if n_accepted >= cfg.max_tiles:
                break
            holes = []
            for kr in range(-R_r, R_r + 1):
                for kc in range(-R_c, R_c + 1):
                    if (kr, kc) in accepted_nodes or (kr, kc) in hard_blocked:
                        continue
                    nn = _count_acc_nbrs(kr, kc)
                    if nn >= 2:
                        holes.append((-nn, kr * kr + kc * kc, kr, kc))
            if not holes:
                break
            holes.sort()
            filled_any = False
            for _, _, kr, kc in holes:
                if n_accepted >= cfg.max_tiles:
                    break
                rc = r0_seed + kr * S
                cc = c0_seed + kc * S
                fit = _fit_local_frame_at(rc, cc, fit_rad, eff_center_dist)
                if fit is None:
                    continue
                anc_w, fr_w = fit
                rec = _run_tile(kr, kc, anc_w, fr_w, is_seed=False)
                tiles_log.append(rec)
                if rec.accepted:
                    n_accepted += 1
                    accepted_nodes.add((kr, kc))
                    filled_any = True
                elif rec.reason.startswith(("self_overlap", "two_wrap")):
                    hard_blocked.add((kr, kc))
            if not filled_any:
                break
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    pts_out, val_out = _current_surface()
    if cfg.untangle_pinwheels and cfg.pinwheel_final_iters > 0 and val_out.any():
        rs_f, cs_f = np.where(val_out)
        r0_f, r1_f = int(rs_f.min()), int(rs_f.max()) + 1
        c0_f, c1_f = int(cs_f.min()), int(cs_f.max()) + 1
        pts_out[r0_f:r1_f, c0_f:c1_f] = untangle_tangential_pinwheels(
            pts_out[r0_f:r1_f, c0_f:c1_f],
            val_out[r0_f:r1_f, c0_f:c1_f],
            n_iters=cfg.pinwheel_final_iters,
            alpha=0.5,
            project_every=3,
        )
    return GrowResult(
        pts_zyx=pts_out,
        valid=val_out,
        weights=w_sum.astype(np.float32),
        cover_count=cover_count,
        seed_rc=(r0_seed, c0_seed),
        spacing=model.spacing,
        tiles=tiles_log,
        loop_closures=loop_closures,
        elapsed_s=time.time() - t_start,
    )
