from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from vesuvius.ink_detection.stos.data import (
    CELL_SIZE,
    MASK_TILE,
    NEGATIVE_LABELS,
    PAPYRUS_THRESHOLD,
    POSITIVE_LABELS,
    normalize_raw_ct,
    rasterize_polyline_tubes,
    tile_validity,
    try_open_raw_zarr,
)
from vesuvius.ink_detection.stos.infer import tile_starts
from vesuvius.ink_detection.stos.model import ink_logits, load_checkpoint, sample_field
from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

SMOOTHING_SIGMA = 1.0
NORMAL_SIGMA = 2.0
COLUMN_DEPTH = 12
OPPOSITE_DEPTH = 2 * COLUMN_DEPTH
STEP_COSINE = math.cos(math.radians(30.0))
SIDE_COSINE = math.cos(math.radians(60.0))
VETO_RADIUS = 4
PIECE_SPAN = 256
HALO = OPPOSITE_DEPTH + 8
CONVERGENCE_CHECK_STRIDE = 16
DEFAULT_BANDS = (16.0, 32.0, 64.0, 128.0)
OFFSETS_O3 = torch.tensor([o for o in itertools.product((-1, 0, 1), repeat=3) if any(o)], dtype=torch.int64)
AXES_O3 = OFFSETS_O3[OFFSETS_O3.abs().sum(dim=1) == 1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--volume", type=str, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scroll", type=str, default=None)
    parser.add_argument("--resolution", type=int, default=0)
    parser.add_argument("--weights", choices=("teacher", "student"), default="teacher")
    parser.add_argument("--exclude", type=Path, default=None)
    parser.add_argument("--exclude-margin", type=float, default=256.0)
    parser.add_argument("--radius", type=float, default=64.0)
    parser.add_argument("--neg-radius", type=float, default=None)
    parser.add_argument("--tube-radius", type=float, default=1.0)
    parser.add_argument("--high-threshold", type=float, default=0.8)
    parser.add_argument("--low-threshold", type=float, default=0.1)
    parser.add_argument("--papyrus-threshold", type=float, default=PAPYRUS_THRESHOLD)
    parser.add_argument("--column-depth", type=int, default=COLUMN_DEPTH)
    parser.add_argument("--veto-radius", type=int, default=VETO_RADIUS)
    parser.add_argument("--per-band-limit", type=int, default=512)
    parser.add_argument("--neg-per-band-limit", type=int, default=None)
    parser.add_argument("--min-voxels", type=int, default=1)
    parser.add_argument("--skip-labels", type=str, nargs="*", default=["air"])
    parser.add_argument("--grown-only", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--save-candidates", type=Path, default=None)
    parser.add_argument("--merge-candidates", type=Path, nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--cache-max-gb", type=float, default=None)
    parser.add_argument("--auth-json", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def resolve_bands(radius: float) -> tuple[float, ...]:
    bands = [b for b in DEFAULT_BANDS if b < radius]
    bands.append(float(radius))
    return tuple(bands)


def smoothed(ct_DHW: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = math.ceil(3.0 * sigma)
    x_K = torch.arange(-radius, radius + 1, dtype=torch.float32, device=ct_DHW.device)
    kernel_K = torch.exp(-(x_K**2) / (2.0 * sigma**2))
    kernel_K = kernel_K / kernel_K.sum()
    out_11DHW = ct_DHW[None, None]
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = len(kernel_K)
        pad = [0] * 6
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = radius
        out_11DHW = F.conv3d(F.pad(out_11DHW, pad, mode="replicate"), kernel_K.view(shape))
    return out_11DHW[0, 0]


def _pairs(shape_3: tuple[int, int, int], offset_3: list[int]) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    first = tuple(slice(max(0, -o), n - max(0, o)) for n, o in zip(shape_3, offset_3, strict=True))
    second = tuple(slice(max(0, o), n + min(0, o)) for n, o in zip(shape_3, offset_3, strict=True))
    return first, second


def _flat_index(voxel_X3: torch.Tensor, shape_3: tuple[int, int, int]) -> torch.Tensor:
    return (voxel_X3[:, 0] * shape_3[1] + voxel_X3[:, 1]) * shape_3[2] + voxel_X3[:, 2]


def _neighbours(index_DHW: torch.Tensor, voxel_X3: torch.Tensor) -> torch.Tensor:
    shape_3 = torch.tensor(index_DHW.shape, device=voxel_X3.device, dtype=torch.int64)
    at_XO3 = voxel_X3[:, None] + OFFSETS_O3.to(voxel_X3.device)[None]
    inside_XO = ((at_XO3 >= 0) & (at_XO3 < shape_3)).all(dim=2)
    at_XO3 = torch.where(inside_XO[..., None], at_XO3, 0)
    return torch.where(inside_XO, index_DHW[at_XO3[..., 0], at_XO3[..., 1], at_XO3[..., 2]], -1)


def ct_surface(
    ct_DHW: torch.Tensor,
    papyrus_threshold: float = PAPYRUS_THRESHOLD,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    papyrus_DHW = smoothed(ct_DHW, SMOOTHING_SIGMA) >= papyrus_threshold
    grad_3DHW = torch.stack(torch.gradient(smoothed(ct_DHW, NORMAL_SIGMA)))
    length_DHW = grad_3DHW.norm(dim=0)
    normal_3DHW = torch.where(length_DHW > 1e-6, -grad_3DHW / length_DHW.clamp_min(1e-6), 0.0)
    touches_DHW = torch.zeros_like(papyrus_DHW)
    for offset in AXES_O3.tolist():
        a, b = _pairs(tuple(papyrus_DHW.shape), offset)
        touches_DHW[b] |= ~papyrus_DHW[a]
    face_DHW = papyrus_DHW & touches_DHW & (length_DHW > 1e-6)
    return papyrus_DHW, face_DHW, normal_3DHW


def depth_columns(
    papyrus_DHW: torch.Tensor,
    head_F3: torch.Tensor,
    normal_F3: torch.Tensor,
    column_depth: int = COLUMN_DEPTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    opposite_depth = 2 * column_depth
    shape_3 = torch.tensor(papyrus_DHW.shape, device=head_F3.device, dtype=torch.int64)
    step_K = torch.arange(opposite_depth + 1, device=head_F3.device, dtype=torch.int64)
    voxels: list[torch.Tensor] = []
    heads: list[torch.Tensor] = []
    for part in torch.arange(len(head_F3), device=head_F3.device).split(500_000):
        at_FK3 = torch.round(head_F3[part, None].float() - step_K[None, :, None].float() * normal_F3[part, None]).long()
        at_FK3 = torch.minimum(at_FK3.clamp_min(0), shape_3 - 1)
        papyrus_FK = papyrus_DHW[at_FK3[..., 0], at_FK3[..., 1], at_FK3[..., 2]]
        papyrus_FK[:, 0] = True
        air_FK = ~papyrus_FK
        opposite_F = torch.where(air_FK.any(dim=1), air_FK.int().argmax(dim=1), opposite_depth + 1)
        kept_FK = (step_K[None] < opposite_F[:, None]) & (step_K[None] <= column_depth)
        kept_FK &= (opposite_F[:, None] > opposite_depth) | (2 * step_K[None] < opposite_F[:, None])
        voxels.append(_flat_index(at_FK3[kept_FK], tuple(papyrus_DHW.shape)))
        heads.append(part[:, None].expand(-1, len(step_K))[kept_FK])
    if not voxels:
        empty = torch.empty(0, dtype=torch.int64, device=head_F3.device)
        return empty, empty
    return torch.cat(voxels), torch.cat(heads)


def face_geodesic_distance(
    start_G: torch.Tensor,
    normal_G3: torch.Tensor,
    neighbour_GO: torch.Tensor,
    reach: float,
    *,
    check_stride: int = CONVERGENCE_CHECK_STRIDE,
) -> torch.Tensor:
    if check_stride < 1:
        raise ValueError(f"check_stride {check_stride}: expected positive integer")
    step_O = OFFSETS_O3.float().norm(dim=1).to(normal_G3.device)
    joined_GO = neighbour_GO >= 0
    other_GO = neighbour_GO.clamp_min(0)
    joined_GO &= (normal_G3[:, None] * normal_G3[other_GO]).sum(dim=2) >= STEP_COSINE
    distance_G = torch.where(start_G, 0.0, math.inf)
    if len(distance_G) == 0:
        return distance_G
    while True:
        for _ in range(check_stride - 1):
            reached_G = torch.where(joined_GO, distance_G[other_GO] + step_O, math.inf).amin(dim=1)
            distance_G = torch.minimum(distance_G, reached_G)
            distance_G[distance_G > reach] = math.inf
        reached_G = torch.where(joined_GO, distance_G[other_GO] + step_O, math.inf).amin(dim=1)
        updated_G = torch.minimum(distance_G, reached_G)
        updated_G[updated_G > reach] = math.inf
        if torch.equal(updated_G, distance_G):
            return distance_G
        distance_G = updated_G


def oriented_patch(
    ct_DHW: torch.Tensor,
    seed_V3: torch.Tensor,
    reach: float,
    *,
    papyrus_threshold: float = PAPYRUS_THRESHOLD,
    column_depth: int = COLUMN_DEPTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = ct_DHW.device
    shape_3 = tuple(ct_DHW.shape)
    distance_DHW = torch.full(shape_3, math.inf, dtype=torch.float32, device=device)
    used_V = torch.zeros(len(seed_V3), dtype=torch.bool, device=device)
    if len(seed_V3) == 0:
        return distance_DHW, used_V
    papyrus_DHW, face_DHW, normal_3DHW = ct_surface(ct_DHW, papyrus_threshold=papyrus_threshold)
    head_F3 = face_DHW.nonzero()
    if len(head_F3) == 0:
        return distance_DHW, used_V
    normal_F3 = normal_3DHW[:, head_F3[:, 0], head_F3[:, 1], head_F3[:, 2]].T
    voxel_E, head_E = depth_columns(papyrus_DHW, head_F3, normal_F3, column_depth=column_depth)
    if len(voxel_E) == 0:
        return distance_DHW, used_V

    seed_V = _flat_index(seed_V3, shape_3)
    order_V = seed_V.argsort()
    found_E = torch.searchsorted(seed_V[order_V], voxel_E).clamp_max(len(seed_V) - 1)
    under_E = seed_V[order_V][found_E] == voxel_E
    seed_of_E = order_V[found_E[under_E]]
    seed_head_E = head_E[under_E]
    if len(seed_head_E) == 0:
        return distance_DHW, used_V

    side_raw_3 = normal_F3[seed_head_E].median(dim=0).values
    if float(side_raw_3.norm().item()) <= 1e-6:
        return distance_DHW, used_V
    side_3 = F.normalize(side_raw_3, dim=0)
    facing_F = (normal_F3 @ side_3) >= SIDE_COSINE
    start_E = facing_F[seed_head_E]
    if not start_E.any():
        return distance_DHW, used_V
    used_V[seed_of_E[start_E]] = True

    index_DHW = torch.full(shape_3, -1, dtype=torch.int64, device=device)
    facing_head_G3 = head_F3[facing_F]
    index_DHW[facing_head_G3[:, 0], facing_head_G3[:, 1], facing_head_G3[:, 2]] = torch.arange(
        len(facing_head_G3), device=device, dtype=torch.int64
    )
    start_G = torch.zeros(len(facing_head_G3), dtype=torch.bool, device=device)
    start_heads_3 = head_F3[seed_head_E[start_E]]
    start_G[index_DHW[start_heads_3[:, 0], start_heads_3[:, 1], start_heads_3[:, 2]]] = True
    distance_G = face_geodesic_distance(
        start_G,
        normal_F3[facing_F],
        _neighbours(index_DHW, facing_head_G3),
        reach,
    )
    distance_F = torch.full((len(head_F3),), math.inf, dtype=torch.float32, device=device)
    distance_F[facing_F] = distance_G
    distance_E = distance_F[head_E]
    near_E = distance_E <= reach
    distance_DHW.view(-1).scatter_reduce_(0, voxel_E[near_E], distance_E[near_E], "amin")
    return distance_DHW, used_V


def vetoed_mask(opposite_DHW: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0 or not opposite_DHW.any():
        return opposite_DHW.clone()
    axis_K = torch.arange(-radius, radius + 1, device=opposite_DHW.device, dtype=torch.float32)
    ball_KKK = (torch.stack(torch.meshgrid(axis_K, axis_K, axis_K, indexing="ij")).norm(dim=0) <= radius).float()
    near_DHW = F.conv3d(opposite_DHW.float()[None, None], ball_KKK[None, None], padding=radius)[0, 0]
    return near_DHW > 0.5


def minimax_band_reach(
    eligible_P: torch.Tensor,
    source_P: torch.Tensor,
    level_P: torch.Tensor,
    neighbour_PO: torch.Tensor,
    never: int,
    *,
    check_stride: int = CONVERGENCE_CHECK_STRIDE,
) -> torch.Tensor:
    if check_stride < 1:
        raise ValueError(f"check_stride {check_stride}: expected positive integer")
    joined_PO = neighbour_PO >= 0
    other_PO = neighbour_PO.clamp_min(0)
    reach_P = torch.where(source_P, 0, torch.where(eligible_P, never, never + 1)).to(torch.int16)
    if len(reach_P) == 0:
        return torch.where(eligible_P, reach_P, never + 1)
    level_i_P = level_P.to(torch.int16)
    active_P = eligible_P & ~source_P
    while True:
        for _ in range(check_stride - 1):
            nearest_P = torch.where(joined_PO, reach_P[other_PO], never + 1).amin(dim=1)
            candidate_P = torch.maximum(nearest_P, level_i_P)
            reach_P = torch.where(active_P, torch.minimum(reach_P, candidate_P), reach_P)
        nearest_P = torch.where(joined_PO, reach_P[other_PO], never + 1).amin(dim=1)
        candidate_P = torch.maximum(nearest_P, level_i_P)
        updated_P = torch.where(active_P, torch.minimum(reach_P, candidate_P), reach_P)
        if torch.equal(updated_P, reach_P):
            return torch.where(eligible_P, reach_P, never + 1)
        reach_P = updated_P


def _piece_read_bbox(
    bbox_6: tuple[int, int, int, int, int, int],
    *,
    side: int,
    field_stride: int,
    step: int,
) -> tuple[int, int, int, int, int, int]:
    z0, y0, x0, z1, y1, x1 = bbox_6
    reach_side = side - field_stride + 1
    last_wz = tile_starts(0, z1 - z0, reach_side, step)[-1]
    last_wy = tile_starts(0, y1 - y0, reach_side, step)[-1]
    last_wx = tile_starts(0, x1 - x0, reach_side, step)[-1]
    ry0 = (y0 // MASK_TILE) * MASK_TILE
    rx0 = (x0 // MASK_TILE) * MASK_TILE
    rz1 = max(z1, z0 + last_wz + side)
    ry1 = max(y1, -(-(y0 + last_wy + side) // MASK_TILE) * MASK_TILE)
    rx1 = max(x1, -(-(x0 + last_wx + side) // MASK_TILE) * MASK_TILE)
    return (z0, ry0, rx0, rz1, ry1, rx1)


def infer_patch_points(
    model,
    ct_DHW: torch.Tensor,
    valid_DHW: torch.Tensor,
    patch_P3: torch.Tensor,
    patch_shape_3: tuple[int, int, int],
    *,
    batch_size: int,
    step: int,
    use_autocast: bool,
    spacing: float = 1.0,
) -> torch.Tensor:
    dz, dy, dx = (int(v) for v in patch_shape_3)
    side = model.config.view_side
    field_stride = model.config.field_stride
    reach_side = side - field_stride + 1
    if dz <= 0 or dy <= 0 or dx <= 0:
        raise ValueError(f"patch_shape_3 {patch_shape_3} must be positive along all axes")
    if batch_size < 1:
        raise ValueError(f"batch_size {batch_size}: expected positive integer")
    if step < 1 or step > reach_side:
        raise ValueError(f"step {step}: expected integer in [1, {reach_side}]")
    if ct_DHW.ndim != 3 or valid_DHW.dtype != torch.bool or valid_DHW.shape != ct_DHW.shape:
        raise ValueError(
            f"expected matching 3D ct_DHW and bool valid_DHW, got {tuple(ct_DHW.shape)} and {valid_DHW.dtype} {tuple(valid_DHW.shape)}"
        )

    device = ct_DHW.device
    prob_P = torch.zeros(len(patch_P3), dtype=torch.float32, device=device)
    if len(patch_P3) == 0:
        return prob_P

    starts_z = tile_starts(0, dz, reach_side, step)
    starts_y = tile_starts(0, dy, reach_side, step)
    starts_x = tile_starts(0, dx, reach_side, step)

    need_z = max(dz, starts_z[-1] + side)
    need_y = max(dy, starts_y[-1] + side)
    need_x = max(dx, starts_x[-1] + side)
    pad_z = max(0, need_z - ct_DHW.shape[0])
    pad_y = max(0, need_y - ct_DHW.shape[1])
    pad_x = max(0, need_x - ct_DHW.shape[2])
    if pad_z > 0 or pad_y > 0 or pad_x > 0:
        ct_DHW = F.pad(ct_DHW, (0, pad_x, 0, pad_y, 0, pad_z), value=0.0)
        valid_DHW = F.pad(valid_DHW, (0, pad_x, 0, pad_y, 0, pad_z), value=False)

    in_patch_P = (
        (patch_P3[:, 0] >= 0)
        & (patch_P3[:, 0] < dz)
        & (patch_P3[:, 1] >= 0)
        & (patch_P3[:, 1] < dy)
        & (patch_P3[:, 2] >= 0)
        & (patch_P3[:, 2] < dx)
    )
    safe_P3 = torch.where(in_patch_P[:, None], patch_P3, 0)
    valid_P = in_patch_P & valid_DHW[safe_P3[:, 0], safe_P3[:, 1], safe_P3[:, 2]]
    valid_idx_V = valid_P.nonzero()[:, 0]
    if len(valid_idx_V) == 0:
        return prob_P
    pts_V3 = patch_P3[valid_idx_V]

    sz_t = torch.tensor(starts_z, dtype=torch.int64, device=device)
    sy_t = torch.tensor(starts_y, dtype=torch.int64, device=device)
    sx_t = torch.tensor(starts_x, dtype=torch.int64, device=device)
    in_z_ZV = (pts_V3[None, :, 0] >= sz_t[:, None]) & (pts_V3[None, :, 0] < sz_t[:, None] + reach_side)
    in_y_YV = (pts_V3[None, :, 1] >= sy_t[:, None]) & (pts_V3[None, :, 1] < sy_t[:, None] + reach_side)
    in_x_XV = (pts_V3[None, :, 2] >= sx_t[:, None]) & (pts_V3[None, :, 2] < sx_t[:, None] + reach_side)

    grid_idx = [(iz, iy, ix) for iz in range(len(starts_z)) for iy in range(len(starts_y)) for ix in range(len(starts_x))]
    iz_W = torch.tensor([g[0] for g in grid_idx], dtype=torch.int64, device=device)
    iy_W = torch.tensor([g[1] for g in grid_idx], dtype=torch.int64, device=device)
    ix_W = torch.tensor([g[2] for g in grid_idx], dtype=torch.int64, device=device)

    active_chunks = []
    for w0 in range(0, len(grid_idx), 64):
        w1 = min(len(grid_idx), w0 + 64)
        active_chunks.append((in_z_ZV[iz_W[w0:w1]] & in_y_YV[iy_W[w0:w1]] & in_x_XV[ix_W[w0:w1]]).any(dim=1))
    active_ids = torch.cat(active_chunks, dim=0).nonzero()[:, 0].tolist()
    if not active_ids:
        return prob_P

    sigma = side / 8.0
    axis_R = torch.arange(reach_side, dtype=torch.float32, device=device) - (side - 1) / 2.0
    gauss_R = torch.exp(-(axis_R**2) / (2.0 * sigma**2))

    v_count = len(pts_V3)
    total_V = torch.zeros(v_count, dtype=torch.float32, device=device)
    weight_V = torch.zeros(v_count, dtype=torch.float32, device=device)

    with torch.no_grad():
        for i in range(0, len(active_ids), batch_size):
            batch_ids = active_ids[i : i + batch_size]
            b_count = len(batch_ids)
            iz_B = iz_W[batch_ids]
            iy_B = iy_W[batch_ids]
            ix_B = ix_W[batch_ids]
            origins_list = [(starts_z[grid_idx[w][0]], starts_y[grid_idx[w][1]], starts_x[grid_idx[w][2]]) for w in batch_ids]
            ct_BDHW = torch.stack(
                [ct_DHW[wz : wz + side, wy : wy + side, wx : wx + side] for wz, wy, wx in origins_list],
                dim=0,
            )
            valid_BDHW = torch.stack(
                [valid_DHW[wz : wz + side, wy : wy + side, wx : wx + side] for wz, wy, wx in origins_list],
                dim=0,
            )
            spacing_B = None if spacing == 1.0 else torch.full((b_count,), float(spacing), dtype=torch.float32, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                field_BCDHW = model(ct_BDHW, valid_BDHW) if spacing_B is None else model(ct_BDHW, valid_BDHW, spacing_B)
            field_BCDHW = field_BCDHW.float()
            coarse_B1DHW = None
            if field_stride > 1:
                _, C, Df, Hf, Wf = field_BCDHW.shape
                coarse_B1DHW = ink_logits(
                    model.ink,
                    field_BCDHW.permute(0, 2, 3, 4, 1).reshape(-1, C),
                ).view(b_count, 1, Df, Hf, Wf)

            in_BV = in_z_ZV[iz_B] & in_y_YV[iy_B] & in_x_XV[ix_B]
            counts_B = in_BV.sum(dim=1).tolist()
            b_idx_M, v_idx_M = in_BV.nonzero(as_tuple=True)
            origins_B3 = torch.tensor(origins_list, dtype=torch.int64, device=device)
            local_M3 = pts_V3[v_idx_M] - origins_B3[b_idx_M]

            cursor = 0
            for k, cnt in enumerate(counts_B):
                if cnt == 0:
                    continue
                sl = slice(cursor, cursor + cnt)
                cursor += cnt
                v_S = v_idx_M[sl]
                loc_S3 = local_M3[sl]
                if field_stride == 1:
                    feat_SC = field_BCDHW[k, :, loc_S3[:, 0], loc_S3[:, 1], loc_S3[:, 2]].T
                    logit_S = ink_logits(model.ink, feat_SC)
                else:
                    assert coarse_B1DHW is not None
                    logit_S = sample_field(coarse_B1DHW[k], loc_S3.float(), field_stride)[:, 0]
                w_S = gauss_R[loc_S3[:, 0]] * gauss_R[loc_S3[:, 1]] * gauss_R[loc_S3[:, 2]]
                total_V.index_add_(0, v_S, w_S * logit_S)
                weight_V.index_add_(0, v_S, w_S)

    seen_V = weight_V > 0
    logits_seen = (total_V[seen_V] / weight_V[seen_V]).clamp(-40.0, 40.0)
    prob_V = torch.zeros(v_count, dtype=torch.float32, device=device)
    prob_V[seen_V] = torch.sigmoid(logits_seen)
    prob_P[valid_idx_V] = prob_V
    return prob_P


def _index_points_by_cell(points_zyx_N3: np.ndarray) -> dict[tuple[int, int, int], np.ndarray]:
    if len(points_zyx_N3) == 0:
        return {}
    cell_N3 = np.floor(points_zyx_N3 / CELL_SIZE).astype(np.int64)
    keys_N = (cell_N3[:, 0] * 1_000_000 + cell_N3[:, 1]) * 1_000_000 + cell_N3[:, 2]
    order_N = np.argsort(keys_N, kind="stable")
    sorted_keys_N = keys_N[order_N]
    splits = np.flatnonzero(np.diff(sorted_keys_N)) + 1
    starts = np.r_[0, splits]
    stops = np.r_[splits, len(order_N)]
    cells: dict[tuple[int, int, int], np.ndarray] = {}
    for start, stop in zip(starts, stops, strict=True):
        idx_K = order_N[start:stop]
        c = cell_N3[idx_K[0]]
        cells[(int(c[0]), int(c[1]), int(c[2]))] = idx_K
    return cells


def _indices_in_box(
    points_zyx_N3: np.ndarray,
    cells: dict[tuple[int, int, int], np.ndarray],
    low_3: np.ndarray,
    high_3: np.ndarray,
) -> np.ndarray:
    if not cells:
        return np.empty(0, dtype=np.int64)
    c0 = np.floor(low_3 / CELL_SIZE).astype(np.int64)
    c1 = np.floor(high_3 / CELL_SIZE).astype(np.int64)
    parts = []
    for cz in range(int(c0[0]), int(c1[0]) + 1):
        for cy in range(int(c0[1]), int(c1[1]) + 1):
            for cx in range(int(c0[2]), int(c1[2]) + 1):
                hit = cells.get((cz, cy, cx))
                if hit is not None:
                    parts.append(hit)
    if not parts:
        return np.empty(0, dtype=np.int64)
    idx_C = np.concatenate(parts)
    pts_C3 = points_zyx_N3[idx_C]
    inside_C = ((pts_C3 >= low_3) & (pts_C3 < high_3)).all(axis=1)
    return idx_C[inside_C]


def _load_human_rows(path: Path, scroll: str | None) -> tuple[list[str], list[str], list[np.ndarray], list[str] | None]:
    schema_names = set(pq.read_schema(path).names)
    if "points_zyx" not in schema_names or "label" not in schema_names:
        raise KeyError(f"{path}: expected 'points_zyx' and 'label' columns")
    columns = ["points_zyx", "label"]
    if "scribble_id" in schema_names:
        columns.append("scribble_id")
    if "scroll" in schema_names:
        columns.append("scroll")
    if "grown" in schema_names:
        columns.append("grown")
    filters = [("scroll", "=", str(scroll))] if (scroll is not None and "scroll" in schema_names) else None
    table = pq.read_table(path, columns=columns, filters=filters)
    if table.num_rows == 0:
        raise ValueError(f"{path}: no rows matched scroll={scroll!r}")

    pts_col = table["points_zyx"].combine_chunks()
    offsets_M1 = pts_col.offsets.to_numpy().astype(np.int64)
    raw_pts_N3 = pts_col.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3).astype(np.float64)
    if len(raw_pts_N3) == 0 or not np.isfinite(raw_pts_N3).all():
        raise ValueError(f"{path}: points_zyx must be non-empty and finite")
    labels_M = table["label"].to_pylist()
    ids_M = table["scribble_id"].to_pylist() if "scribble_id" in columns else [f"s{i}" for i in range(len(labels_M))]
    scrolls_M = table["scroll"].to_pylist() if "scroll" in columns else None
    grown_M = (
        table["grown"].to_numpy(zero_copy_only=False).astype(np.bool_)
        if "grown" in columns
        else np.zeros(len(labels_M), dtype=np.bool_)
    )

    valid_labels = POSITIVE_LABELS | NEGATIVE_LABELS
    out_ids: list[str] = []
    out_labels: list[str] = []
    out_pts: list[np.ndarray] = []
    out_scrolls: list[str] | None = [] if (scrolls_M is not None or scroll is not None) else None
    for i in range(len(labels_M)):
        if grown_M[i]:
            continue
        lbl = str(labels_M[i])
        if lbl not in valid_labels:
            raise ValueError(f"{path}: unknown label {lbl!r}")
        pts_L3 = raw_pts_N3[offsets_M1[i] : offsets_M1[i + 1]]
        if len(pts_L3) == 0:
            raise ValueError(f"{path}: row {i} has empty points_zyx")
        out_ids.append(str(ids_M[i]))
        out_labels.append(lbl)
        out_pts.append(pts_L3)
        if out_scrolls is not None:
            out_scrolls.append(str(scrolls_M[i]) if scrolls_M is not None else str(scroll))
    if not out_ids:
        raise ValueError(f"{path}: no human rows found")
    seen_labels: dict[str, str] = {}
    for sid, lbl in zip(out_ids, out_labels, strict=True):
        prev = seen_labels.get(sid)
        if prev is not None and prev != lbl:
            raise ValueError(f"{path}: scribble_id {sid!r} has conflicting labels {prev!r} and {lbl!r}")
        seen_labels[sid] = lbl
    return out_ids, out_labels, out_pts, out_scrolls


def _load_exclude_points(path: Path, scroll: str | None) -> np.ndarray:
    schema_names = set(pq.read_schema(path).names)
    if "points_zyx" not in schema_names:
        raise KeyError(f"{path}: missing 'points_zyx' column")
    filters = [("scroll", "=", str(scroll))] if (scroll is not None and "scroll" in schema_names) else None
    table = pq.read_table(path, columns=["points_zyx"], filters=filters)
    if table.num_rows == 0:
        return np.empty((0, 3), dtype=np.float64)
    pts_col = table["points_zyx"].combine_chunks()
    return pts_col.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3).astype(np.float64)


def _split_seed_pieces(seed_S3: np.ndarray) -> list[np.ndarray]:
    span_3 = seed_S3.max(axis=0) - seed_S3.min(axis=0)
    if int(span_3.max()) < PIECE_SPAN:
        return [seed_S3]
    cell_S3 = seed_S3 // PIECE_SPAN
    uniq_cells = np.unique(cell_S3, axis=0)
    pieces = []
    for c_3 in uniq_cells:
        mask_S = (cell_S3 == c_3).all(axis=1)
        pieces.append(seed_S3[mask_S])
    return pieces


def _assign_and_cap(
    vox_Y3: np.ndarray,
    parent_Y: np.ndarray,
    ink_Y: np.ndarray,
    dist_Y: np.ndarray,
    level_Y: np.ndarray,
    *,
    bands: tuple[float, ...],
    per_band_limit: int,
    neg_per_band_limit: int,
    seed: int,
) -> tuple[dict[int, np.ndarray], int]:
    if len(vox_Y3) == 0:
        return {}, 0
    uniq_U3, inv_Y = torch.unique(torch.from_numpy(vox_Y3), dim=0, return_inverse=True)
    inv_np_Y = inv_Y.numpy()
    u_count = len(uniq_U3)

    has_pos_U = np.zeros(u_count, dtype=np.bool_)
    has_neg_U = np.zeros(u_count, dtype=np.bool_)
    has_pos_U[inv_np_Y[ink_Y]] = True
    has_neg_U[inv_np_Y[~ink_Y]] = True
    contested_U = has_pos_U & has_neg_U
    keep_Y = ~contested_U[inv_np_Y]
    dropped_contested = int((~keep_Y).sum())
    if not keep_Y.any():
        return {}, dropped_contested

    vox_K3 = vox_Y3[keep_Y]
    parent_K = parent_Y[keep_Y]
    ink_K = ink_Y[keep_Y]
    dist_K = dist_Y[keep_Y]
    level_K = level_Y[keep_Y]
    uid_K = inv_np_Y[keep_Y]

    order_pair = np.lexsort((level_K, dist_K, parent_K, uid_K))
    p_s = parent_K[order_pair]
    u_s = uid_K[order_pair]
    first_pair = np.r_[True, (p_s[1:] != p_s[:-1]) | (u_s[1:] != u_s[:-1])]
    idx_pair = order_pair[first_pair]

    order_near = idx_pair[np.lexsort((parent_K[idx_pair], dist_K[idx_pair], uid_K[idx_pair]))]
    u_n = uid_K[order_near]
    first_vox = np.r_[True, u_n[1:] != u_n[:-1]]
    kept = order_near[first_vox]

    vox_F3 = vox_K3[kept]
    parent_F = parent_K[kept]
    ink_F = ink_K[kept]
    dist_F = dist_K[kept]
    level_F = level_K[kept]
    band_F = np.searchsorted(np.array(bands, dtype=np.float32), dist_F)

    by_parent = np.argsort(parent_F, kind="stable")
    parent_sorted = parent_F[by_parent]
    uniq_parents = np.unique(parent_sorted)
    starts = np.searchsorted(parent_sorted, uniq_parents)
    ends = np.searchsorted(parent_sorted, uniq_parents, side="right")

    chosen: dict[int, np.ndarray] = {}
    for p_id, a, z in zip(uniq_parents.tolist(), starts.tolist(), ends.tolist(), strict=True):
        slice_idx = by_parent[a:z]
        p_bands = band_F[slice_idx]
        p_levels = level_F[slice_idx]
        limit = per_band_limit if bool(ink_F[slice_idx[0]]) else neg_per_band_limit
        picked_parts = []
        for b in range(len(bands)):
            cand = slice_idx[(p_bands == b) & (p_levels <= b)]
            if len(cand) == 0:
                continue
            if limit > 0 and len(cand) > limit:
                rng = np.random.default_rng([seed, int(p_id), b])
                cand = cand[rng.permutation(len(cand))[:limit]]
            picked_parts.append(vox_F3[cand])
        if picked_parts:
            chosen[int(p_id)] = np.concatenate(picked_parts, axis=0)
    return chosen, dropped_contested


def _write_parquet(
    out_path: Path,
    *,
    scrolls: list[str] | None,
    scribble_ids: list[str],
    labels: list[str],
    grown_flags: list[bool],
    parent_ids: list[str | None],
    points_list: list[np.ndarray],
) -> None:
    pts_arrays = [pts.astype(np.float32, copy=False) for pts in points_list]
    counts = np.array([len(p) for p in pts_arrays], dtype=np.int64)
    flat_N3 = np.concatenate(pts_arrays, axis=0) if pts_arrays else np.empty((0, 3), dtype=np.float32)
    inner = pa.FixedSizeListArray.from_arrays(pa.array(flat_N3.ravel(), type=pa.float32()), 3)
    offsets = pa.array(np.r_[0, np.cumsum(counts)], type=pa.int32())
    pts_col = pa.ListArray.from_arrays(offsets, inner)

    cols: dict[str, pa.Array] = {}
    if scrolls is not None:
        cols["scroll"] = pa.array(scrolls, type=pa.string())
    cols["scribble_id"] = pa.array(scribble_ids, type=pa.string())
    cols["label"] = pa.array(labels, type=pa.string())
    cols["grown"] = pa.array(grown_flags, type=pa.bool_())
    cols["parent_id"] = pa.array(parent_ids, type=pa.string())
    cols["points_zyx"] = pts_col

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), out_path, compression="zstd", compression_level=6)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    neg_radius = args.radius if args.neg_radius is None else float(args.neg_radius)
    neg_per_band_limit = args.per_band_limit if args.neg_per_band_limit is None else int(args.neg_per_band_limit)
    if args.radius <= 0.0 or neg_radius <= 0.0:
        raise ValueError("radius and neg_radius must be positive floats")
    if args.tube_radius < 0.0:
        raise ValueError(f"tube_radius {args.tube_radius}: expected non-negative float")
    if not (0.0 <= args.low_threshold <= args.high_threshold <= 1.0):
        raise ValueError(f"expected 0 <= low_threshold ({args.low_threshold}) <= high_threshold ({args.high_threshold}) <= 1")
    if args.column_depth < 1:
        raise ValueError(f"column_depth {args.column_depth}: expected positive integer")
    if args.veto_radius < 0:
        raise ValueError(f"veto_radius {args.veto_radius}: expected non-negative integer")
    if args.per_band_limit < 0 or neg_per_band_limit < 0:
        raise ValueError("per_band_limit and neg_per_band_limit must be non-negative integers (0 = uncapped)")
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"expected 0 <= shard_index ({args.shard_index}) < num_shards ({args.num_shards})")

    started = time.time()
    max_radius = max(args.radius, neg_radius)
    bands = resolve_bands(max_radius)
    never = len(bands)

    human_ids, human_labels, human_pts_list, human_scrolls = _load_human_rows(args.labels, args.scroll)
    group_ids: list[str] = []
    group_labels: list[str] = []
    group_scrolls: list[str] | None = [] if human_scrolls is not None else None
    sid_to_group: dict[str, int] = {}
    row_group_M = np.empty(len(human_ids), dtype=np.int64)
    for row_idx, sid in enumerate(human_ids):
        g_idx = sid_to_group.get(sid)
        if g_idx is None:
            g_idx = len(group_ids)
            sid_to_group[sid] = g_idx
            group_ids.append(sid)
            group_labels.append(human_labels[row_idx])
            if group_scrolls is not None and human_scrolls is not None:
                group_scrolls.append(human_scrolls[row_idx])
        row_group_M[row_idx] = g_idx

    all_vox: list[np.ndarray] = []
    all_parent: list[np.ndarray] = []
    all_ink: list[np.ndarray] = []
    all_dist: list[np.ndarray] = []
    all_level: list[np.ndarray] = []

    if args.merge_candidates:
        for cand_path in args.merge_candidates:
            with np.load(cand_path, allow_pickle=False) as z:
                if len(z["vox_Y3"]) > 0:
                    all_vox.append(z["vox_Y3"])
                    all_parent.append(z["parent_Y"])
                    all_ink.append(z["ink_Y"])
                    all_dist.append(z["dist_Y"])
                    all_level.append(z["level_Y"])
    else:
        device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = load_checkpoint(args.checkpoint, weights=args.weights, device=device)
        model.eval()
        side = model.config.view_side
        field_stride = model.config.field_stride
        reach_side = side - field_stride + 1
        step = side // 2 if args.step is None else int(args.step)
        if step < 1 or step > reach_side:
            raise ValueError(f"step {step}: expected integer in [1, {reach_side}]")
        if args.batch_size < 1:
            raise ValueError(f"batch_size {args.batch_size}: expected positive integer")
        use_autocast = device.type == "cuda" and args.precision == "bfloat16"

        volume = try_open_raw_zarr(args.volume, args.resolution)
        if volume is None:
            volume = open_volume(
                args.volume,
                args.resolution,
                auth_json_path=args.auth_json,
                cache_dir=args.cache_dir,
                cache_max_gb=args.cache_max_gb,
            )
        vol_shape_3 = np.array([int(v) for v in volume.shape[:3]], dtype=np.int64)

        human_counts = np.array([len(p) for p in human_pts_list], dtype=np.int64)
        human_offsets = np.r_[0, np.cumsum(human_counts)]
        human_flat_N3 = np.concatenate(human_pts_list, axis=0)

        if args.tube_radius > 0.0:
            tube_vox_P3, tube_row_P = rasterize_polyline_tubes(human_flat_N3, human_offsets, args.tube_radius)
        else:
            tube_vox_P3 = np.rint(human_flat_N3).astype(np.int64)
            tube_row_P = np.repeat(np.arange(len(human_ids), dtype=np.int64), human_counts)
        tube_group_P = row_group_M[tube_row_P]
        group_is_ink_G = np.array([lbl in POSITIVE_LABELS for lbl in group_labels], dtype=np.bool_)
        tube_ink_P = group_is_ink_G[tube_group_P]
        human_cells = _index_points_by_cell(tube_vox_P3.astype(np.float64))

        exclude_pts_E3 = (
            _load_exclude_points(args.exclude, args.scroll)
            if args.exclude is not None
            else np.empty((0, 3), dtype=np.float64)
        )
        exclude_cells = _index_points_by_cell(exclude_pts_E3)

        bands_t = torch.tensor(bands, dtype=torch.float32, device=device)
        skip_set = set(args.skip_labels)

        group_order_P = np.argsort(tube_group_P, kind="stable")
        sorted_groups_P = tube_group_P[group_order_P]
        g_starts = np.searchsorted(sorted_groups_P, np.arange(len(group_ids), dtype=np.int64), side="left")
        g_stops = np.searchsorted(sorted_groups_P, np.arange(len(group_ids), dtype=np.int64), side="right")

        for group_idx, lbl in enumerate(group_labels):
            if group_idx % args.num_shards != args.shard_index:
                continue
            if lbl in skip_set:
                continue
            p_a, p_b = int(g_starts[group_idx]), int(g_stops[group_idx])
            if p_b <= p_a:
                continue
            seed_all_S3 = np.unique(tube_vox_P3[group_order_P[p_a:p_b]], axis=0)
            in_vol_S = ((seed_all_S3 >= 0) & (seed_all_S3 < vol_shape_3)).all(axis=1)
            seed_all_S3 = seed_all_S3[in_vol_S]
            if len(seed_all_S3) == 0:
                continue
            is_ink = bool(group_is_ink_G[group_idx])
            cur_radius = float(args.radius if is_ink else neg_radius)
            pad = int(math.ceil(cur_radius)) + max(HALO, 2 * args.column_depth + 8)

            for seed_piece_S3 in _split_seed_pieces(seed_all_S3):
                lo_3 = np.maximum(0, seed_piece_S3.min(axis=0) - pad)
                hi_3 = np.minimum(vol_shape_3, seed_piece_S3.max(axis=0) + pad + 1)
                lo_3[1] = (lo_3[1] // MASK_TILE) * MASK_TILE
                lo_3[2] = (lo_3[2] // MASK_TILE) * MASK_TILE
                hi_3[1] = -(-hi_3[1] // MASK_TILE) * MASK_TILE
                hi_3[2] = -(-hi_3[2] // MASK_TILE) * MASK_TILE
                if any(int(hi_3[a]) <= int(lo_3[a]) for a in range(3)):
                    continue
                bbox_6 = (int(lo_3[0]), int(lo_3[1]), int(lo_3[2]), int(hi_3[0]), int(hi_3[1]), int(hi_3[2]))
                dz, dy, dx = bbox_6[3] - bbox_6[0], bbox_6[4] - bbox_6[1], bbox_6[5] - bbox_6[2]
                read_bbox_6 = _piece_read_bbox(bbox_6, side=side, field_stride=field_stride, step=step)
                oy0 = bbox_6[1] - read_bbox_6[1]
                ox0 = bbox_6[2] - read_bbox_6[2]

                raw_np_DHW, _ = read_bbox_with_padding(volume, read_bbox_6, fill_value=0)
                raw_t_DHW = torch.from_numpy(raw_np_DHW).to(device)
                full_valid_DHW = tile_validity(raw_t_DHW, MASK_TILE)[:, oy0:, ox0:]
                valid_DHW = full_valid_DHW[:dz, :dy, :dx]
                if not valid_DHW.any():
                    continue
                full_ct_DHW = torch.where(full_valid_DHW, normalize_raw_ct(raw_t_DHW[:, oy0:, ox0:]), 0.0)
                ct_DHW = full_ct_DHW[:dz, :dy, :dx]
                del raw_t_DHW

                seed_local_V3 = torch.from_numpy((seed_piece_S3 - lo_3).astype(np.int64)).to(device)
                distance_DHW, used_V = oriented_patch(
                    ct_DHW,
                    seed_local_V3,
                    cur_radius,
                    papyrus_threshold=args.papyrus_threshold,
                    column_depth=args.column_depth,
                )
                patch_P3 = distance_DHW.isfinite().nonzero()
                if len(patch_P3) == 0 or not used_V.any():
                    del ct_DHW, valid_DHW, full_ct_DHW, full_valid_DHW
                    continue

                prob_P = infer_patch_points(
                    model,
                    full_ct_DHW,
                    full_valid_DHW,
                    patch_P3,
                    (dz, dy, dx),
                    batch_size=args.batch_size,
                    step=step,
                    use_autocast=use_autocast,
                )
                del ct_DHW, valid_DHW, full_ct_DHW, full_valid_DHW
                passed_P = (prob_P >= args.high_threshold) if is_ink else (prob_P <= args.low_threshold)

                shape_3 = (dz, dy, dx)
                index_DHW = torch.full(shape_3, -1, dtype=torch.int64, device=device)
                index_DHW[patch_P3[:, 0], patch_P3[:, 1], patch_P3[:, 2]] = torch.arange(
                    len(patch_P3), device=device, dtype=torch.int64
                )

                near_h_idx = _indices_in_box(tube_vox_P3.astype(np.float64), human_cells, lo_3.astype(np.float64), hi_3.astype(np.float64))
                human_P = torch.zeros(len(patch_P3), dtype=torch.bool, device=device)
                opposite_DHW = torch.zeros(shape_3, dtype=torch.bool, device=device)
                if len(near_h_idx) > 0:
                    at_H3 = torch.from_numpy((tube_vox_P3[near_h_idx] - lo_3).astype(np.int64)).to(device)
                    h_idx_H = index_DHW[at_H3[:, 0], at_H3[:, 1], at_H3[:, 2]]
                    human_P[h_idx_H[h_idx_H >= 0]] = True
                    opp_mask_H = torch.from_numpy(tube_ink_P[near_h_idx] != is_ink).to(device)
                    opp_H3 = at_H3[opp_mask_H]
                    if len(opp_H3) > 0:
                        opposite_DHW[opp_H3[:, 0], opp_H3[:, 1], opp_H3[:, 2]] = True
                veto_P = vetoed_mask(opposite_DHW, args.veto_radius)[patch_P3[:, 0], patch_P3[:, 1], patch_P3[:, 2]]

                excluded_P = torch.zeros(len(patch_P3), dtype=torch.bool, device=device)
                if len(exclude_pts_E3) > 0 and args.exclude_margin > 0.0:
                    ex_lo_3 = lo_3.astype(np.float64) - args.exclude_margin
                    ex_hi_3 = hi_3.astype(np.float64) + args.exclude_margin
                    ex_idx = _indices_in_box(exclude_pts_E3, exclude_cells, ex_lo_3, ex_hi_3)
                    if len(ex_idx) > 0:
                        ex_local_X3 = torch.from_numpy((exclude_pts_E3[ex_idx] - lo_3.astype(np.float64)).astype(np.float32)).to(device)
                        cand_pos = (passed_P & ~veto_P & ~human_P).nonzero()[:, 0]
                        m2 = float(args.exclude_margin) ** 2
                        for start in range(0, len(cand_pos), 4096):
                            sub_idx = cand_pos[start : start + 4096]
                            pts_sub = patch_P3[sub_idx].float()
                            d2 = ((pts_sub[:, None, :] - ex_local_X3[None, :, :]) ** 2).sum(dim=2).amin(dim=1)
                            excluded_P[sub_idx[d2 <= m2]] = True

                eligible_P = passed_P & ~veto_P & ~human_P & ~excluded_P
                used_seeds_3 = seed_local_V3[used_V]
                seed_idx_V = index_DHW[used_seeds_3[:, 0], used_seeds_3[:, 1], used_seeds_3[:, 2]]
                source_P = torch.zeros(len(patch_P3), dtype=torch.bool, device=device)
                source_P[seed_idx_V[seed_idx_V >= 0]] = True
                if not source_P.any():
                    continue

                distance_P = distance_DHW[patch_P3[:, 0], patch_P3[:, 1], patch_P3[:, 2]]
                level_P = torch.searchsorted(bands_t, distance_P)
                reach_P = minimax_band_reach(
                    eligible_P,
                    source_P,
                    level_P,
                    _neighbours(index_DHW, patch_P3),
                    never,
                )
                grown_P = reach_P < never
                if grown_P.any():
                    native_G3 = patch_P3[grown_P].cpu().numpy() + lo_3
                    g_count = len(native_G3)
                    all_vox.append(native_G3)
                    all_parent.append(np.full(g_count, group_idx, dtype=np.int64))
                    all_ink.append(np.full(g_count, is_ink, dtype=np.bool_))
                    all_dist.append(distance_P[grown_P].cpu().numpy())
                    all_level.append(reach_P[grown_P].cpu().numpy())

        if args.save_candidates is not None:
            args.save_candidates.parent.mkdir(parents=True, exist_ok=True)
            if all_vox:
                vox_Y3 = np.concatenate(all_vox, axis=0).astype(np.int32)
                parent_Y = np.concatenate(all_parent, axis=0).astype(np.int32)
                ink_Y = np.concatenate(all_ink, axis=0).astype(np.bool_)
                dist_Y = np.concatenate(all_dist, axis=0).astype(np.float32)
                level_Y = np.concatenate(all_level, axis=0).astype(np.int16)
            else:
                vox_Y3 = np.empty((0, 3), dtype=np.int32)
                parent_Y = np.empty(0, dtype=np.int32)
                ink_Y = np.empty(0, dtype=np.bool_)
                dist_Y = np.empty(0, dtype=np.float32)
                level_Y = np.empty(0, dtype=np.int16)
            np.savez(
                args.save_candidates,
                vox_Y3=vox_Y3,
                parent_Y=parent_Y,
                ink_Y=ink_Y,
                dist_Y=dist_Y,
                level_Y=level_Y,
            )
            print(
                json.dumps(
                    {
                        "shard": f"{args.shard_index}/{args.num_shards}",
                        "candidate_voxels": int(len(vox_Y3)),
                        "seconds": round(time.time() - started, 2),
                    }
                ),
                flush=True,
            )
            return

    if all_vox:
        chosen, dropped_contested = _assign_and_cap(
            np.concatenate(all_vox, axis=0).astype(np.int64),
            np.concatenate(all_parent, axis=0).astype(np.int64),
            np.concatenate(all_ink, axis=0).astype(np.bool_),
            np.concatenate(all_dist, axis=0).astype(np.float32),
            np.concatenate(all_level, axis=0).astype(np.int16),
            bands=bands,
            per_band_limit=args.per_band_limit,
            neg_per_band_limit=neg_per_band_limit,
            seed=args.seed,
        )
    else:
        chosen, dropped_contested = {}, 0

    out_scrolls: list[str] | None = [] if human_scrolls is not None else None
    out_ids: list[str] = []
    out_labels: list[str] = []
    out_grown: list[bool] = []
    out_parents: list[str | None] = []
    out_pts: list[np.ndarray] = []

    if not args.grown_only:
        for i in range(len(human_ids)):
            if out_scrolls is not None and human_scrolls is not None:
                out_scrolls.append(human_scrolls[i])
            out_ids.append(human_ids[i])
            out_labels.append(human_labels[i])
            out_grown.append(False)
            out_parents.append(None)
            out_pts.append(human_pts_list[i])

    kept_grown_rows = 0
    kept_grown_voxels = 0
    for group_idx in sorted(chosen.keys()):
        pts_G3 = chosen[group_idx]
        if len(pts_G3) < args.min_voxels:
            continue
        if out_scrolls is not None and group_scrolls is not None:
            out_scrolls.append(group_scrolls[group_idx])
        out_ids.append(f"grown-{group_ids[group_idx]}")
        out_labels.append(group_labels[group_idx])
        out_grown.append(True)
        out_parents.append(group_ids[group_idx])
        out_pts.append(pts_G3)
        kept_grown_rows += 1
        kept_grown_voxels += len(pts_G3)

    _write_parquet(
        args.out,
        scrolls=out_scrolls,
        scribble_ids=out_ids,
        labels=out_labels,
        grown_flags=out_grown,
        parent_ids=out_parents,
        points_list=out_pts,
    )
    print(
        json.dumps(
            {
                "human_rows": len(human_ids),
                "grown_rows": kept_grown_rows,
                "grown_voxels": kept_grown_voxels,
                "dropped_contested": dropped_contested,
                "bands": list(bands),
                "seconds": round(time.time() - started, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
