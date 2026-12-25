from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity, try_open_raw_zarr
from vesuvius.ink_detection.stos.model import ink_logits, load_checkpoint, sample_field
from vesuvius.ink_detection.volume_io import normalized_source_path, open_volume, read_bboxes_with_padding



def _positive_um(text: str) -> float:
    """argparse type for --checkpoint-um: a finite voxel size > 0 (a clear CLI error instead of a later ZeroDivisionError)."""
    import math

    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a voxel size in um, got {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite voxel size > 0 um, got {text!r}")
    return value


def resolution_mismatch(volume: str, resolution: int, checkpoint_um: float) -> str | None:
    """Warning text when CT level ``resolution`` of ``volume`` is not within ±1/6 of ``checkpoint_um``, else None.

    The voxel size is read from the volume name (e.g. ``...-9.362um-...``); a name without one gives no warning."""
    import re

    um = re.search(r"(\d+(?:\.\d+)?)um", volume)
    if not um:
        return None
    level_um = float(um.group(1)) * 2**resolution
    if 5 / 6 <= level_um / checkpoint_um <= 7 / 6:
        return None
    return (
        f"stos: warning: --checkpoint-um is {checkpoint_um:g} um, but --resolution {resolution} of this volume is "
        f"{level_um:.2f} um per voxel (use the level closest to {checkpoint_um:g} um, or pass --checkpoint-um for "
        f"weights trained at another resolution)"
    )

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--volume", type=str, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=0)
    parser.add_argument("--weights", choices=("teacher", "student"), default="teacher")
    parser.add_argument("--bbox", type=int, nargs=6, default=None, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"))
    parser.add_argument("--output-stride", type=int, default=1)
    parser.add_argument("--tifxyz", type=Path, default=None)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--cache-max-gb", type=float, default=None)
    parser.add_argument("--auth-json", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="With --max-ram-gb: continue an interrupted run into the same --out (same command otherwise); slabs already "
        "written are kept, the rest is computed exactly as in an uninterrupted run.",
    )
    parser.add_argument("--retries", type=int, default=5, help="With --max-ram-gb: attempts per read after network errors.")
    parser.add_argument(
        "--read-workers",
        type=int,
        default=1,
        help="With --max-ram-gb: parallel requests per chunk row (helps on slow remote stores; values unchanged).",
    )
    parser.add_argument(
        "--prefetch-rows",
        type=int,
        default=1,
        help="With --max-ram-gb: chunk rows read ahead (each costs 128 x tile height x tile width bytes of RAM).",
    )
    parser.add_argument(
        "--frame",
        choices=("box", "volume"),
        default="box",
        help="With --max-ram-gb: 'box' writes an array of the box size with an OME translation; 'volume' writes the shape of "
        "the CT level the output lies on (sparse, no translation) so vc_render_tifxyz and render_ink.py read it in place.",
    )
    parser.add_argument(
        "--skip-empty",
        action="store_true",
        help="With --max-ram-gb and an s3:// --volume: list which input chunks the bucket holds and do not request the "
        "absent ones; they read as the fill value either way, so the output is unchanged. Other stores are read in full.",
    )
    parser.add_argument(
        "--checkpoint-um",
        type=_positive_um,
        default=2.4,
        help="With --max-ram-gb: voxel size (um) of the CT the checkpoint was trained on (default 2.4, the released stos "
        "checkpoints). Only used to warn when --resolution of --volume does not match it, e.g. pass 9.36 for weights "
        "fine-tuned on 9 um CT.",
    )
    parser.add_argument(
        "--max-ram-gb",
        type=float,
        default=None,
        help="With --bbox (voxels of --resolution, as without this option) and an OME-Zarr --out: stream the result slab by "
        "slab (stos/tiled.py) instead of holding the whole box in RAM; the run is refused before anything is written when "
        "its planned buffers (open slabs, input rows, plus a fixed 1.5 GB for model and runtime) exceed this budget. Not a "
        "cap on process memory: batch activations beyond the fixed share are not counted. The output lies on CT level "
        "--resolution + log2(--output-stride).",
    )
    return parser.parse_args(argv)


def gaussian_window_3d(
    side: int,
    reach_side: int,
    device: torch.device,
    *,
    output_stride: int = 1,
) -> torch.Tensor:
    sigma = side / 8.0
    centers_N = torch.arange(reach_side, dtype=torch.float32, device=device) * float(output_stride) + (output_stride - 1) / 2.0
    axis_N = centers_N - (side - 1) / 2.0
    g_N = torch.exp(-(axis_N**2) / (2.0 * sigma**2))
    return g_N[:, None, None] * g_N[None, :, None] * g_N[None, None, :]


def tile_starts(start: int, stop: int, span: int, step: int) -> list[int]:
    if stop <= start:
        raise ValueError(f"empty interval [{start}, {stop})")
    starts = list(range(start, max(start + 1, stop - span + 1), step))
    last = max(start, stop - span)
    if starts[-1] < last:
        starts.append(last)
    return starts


def _read_aligned_windows(
    volume,
    origins: list[tuple[int, int, int]],
    side: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    bboxes = []
    offsets = []
    for sz, sy, sx in origins:
        ty0 = (sy // MASK_TILE) * MASK_TILE
        tx0 = (sx // MASK_TILE) * MASK_TILE
        ty1 = -(-(sy + side) // MASK_TILE) * MASK_TILE
        tx1 = -(-(sx + side) // MASK_TILE) * MASK_TILE
        bboxes.append((sz, ty0, tx0, sz + side, ty1, tx1))
        offsets.append((sy - ty0, sx - tx0))
    reads = read_bboxes_with_padding(volume, bboxes, fill_value=0)
    if all(oy == 0 and ox == 0 for oy, ox in offsets):
        raw_BDHW = torch.from_numpy(np.stack([r[0] for r in reads], axis=0)).to(device)
        valid_BDHW = torch.stack([tile_validity(raw_BDHW[k], MASK_TILE) for k in range(len(origins))], dim=0)
        return raw_BDHW, valid_BDHW
    raw_list = []
    valid_list = []
    for (arr_DHW, _), (oy, ox) in zip(reads, offsets, strict=True):
        full_DHW = torch.from_numpy(arr_DHW).to(device)
        valid_full_DHW = tile_validity(full_DHW, MASK_TILE)
        raw_list.append(full_DHW[:, oy : oy + side, ox : ox + side])
        valid_list.append(valid_full_DHW[:, oy : oy + side, ox : ox + side])
    return torch.stack(raw_list, dim=0), torch.stack(valid_list, dim=0)


def dense_window_logits(model, field_BCDHW: torch.Tensor, side: int) -> torch.Tensor:
    B, C, D, H, W = field_BCDHW.shape
    reach_side = side - model.config.field_stride + 1
    flat_QC = field_BCDHW.permute(0, 2, 3, 4, 1).reshape(-1, C)
    logit_BDHW = ink_logits(model.ink, flat_QC).view(B, D, H, W)
    if (D, H, W) == (reach_side, reach_side, reach_side):
        return logit_BDHW
    return F.interpolate(
        logit_BDHW[:, None],
        size=(reach_side, reach_side, reach_side),
        mode="trilinear",
        align_corners=True,
    )[:, 0]


def shifted_field_logits(model, field_BCDHW: torch.Tensor) -> torch.Tensor:
    B, C, D, H, W = field_BCDHW.shape
    flat_QC = field_BCDHW.permute(0, 2, 3, 4, 1).reshape(-1, C)
    logit_BDHW = ink_logits(model.ink, flat_QC).view(B, D, H, W)
    stride = model.config.field_stride
    if stride == 1:
        return logit_BDHW
    a = (stride - 1) / (2.0 * stride)
    b = 1.0 - a
    out_BDHW = b * logit_BDHW[:, :-1, :, :] + a * logit_BDHW[:, 1:, :, :]
    out_BDHW = b * out_BDHW[:, :, :-1, :] + a * out_BDHW[:, :, 1:, :]
    out_BDHW = b * out_BDHW[:, :, :, :-1] + a * out_BDHW[:, :, :, 1:]
    return out_BDHW


def infer_bbox(
    model,
    volume,
    bbox_6: tuple[int, int, int, int, int, int],
    *,
    batch_size: int,
    step: int,
    device: torch.device,
    use_autocast: bool,
    output_stride: int = 1,
) -> np.ndarray:
    z0, y0, x0, z1, y1, x1 = bbox_6
    side = model.config.view_side
    field_stride = model.config.field_stride
    if output_stride not in (1, field_stride):
        raise ValueError(f"output_stride {output_stride}: expected 1 or model field_stride ({field_stride})")
    if z1 <= z0 or y1 <= y0 or x1 <= x0:
        raise ValueError(f"bbox {bbox_6} must be positive along all axes")

    if output_stride == 1:
        reach_side = side - field_stride + 1
        if step < 1 or step > reach_side:
            raise ValueError(f"step {step}: expected integer in [1, {reach_side}]")
        cz0, cy0, cx0, cz1, cy1, cx1 = z0, y0, x0, z1, y1, x1
        out_span = reach_side
        out_step = step
    else:
        out_span = side // output_stride - 1
        max_step = out_span * output_stride
        if step < output_stride or step > max_step or step % output_stride != 0:
            raise ValueError(
                f"step {step}: expected multiple of output_stride ({output_stride}) in [{output_stride}, {max_step}]"
            )
        cz0, cy0, cx0 = z0 // output_stride, y0 // output_stride, x0 // output_stride
        cz1, cy1, cx1 = -(-z1 // output_stride), -(-y1 // output_stride), -(-x1 // output_stride)
        out_step = step // output_stride

    shape_3 = (cz1 - cz0, cy1 - cy0, cx1 - cx0)
    starts_z = tile_starts(cz0, cz1, out_span, out_step)
    starts_y = tile_starts(cy0, cy1, out_span, out_step)
    starts_x = tile_starts(cx0, cx1, out_span, out_step)
    grid_origins = [(sz, sy, sx) for sz in starts_z for sy in starts_y for sx in starts_x]

    total_DHW = np.zeros(shape_3, dtype=np.float32)
    weight_DHW = np.zeros(shape_3, dtype=np.float32)
    win_np_DHW = gaussian_window_3d(side, out_span, device, output_stride=output_stride).cpu().numpy()

    with torch.no_grad():
        for i in range(0, len(grid_origins), batch_size):
            batch_grid = grid_origins[i : i + batch_size]
            raw_origins = [(sz * output_stride, sy * output_stride, sx * output_stride) for sz, sy, sx in batch_grid]
            raw_BDHW, valid_BDHW = _read_aligned_windows(volume, raw_origins, side, device)
            if not valid_BDHW.any():
                continue
            ct_BDHW = torch.where(valid_BDHW, normalize_raw_ct(raw_BDHW), 0.0)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                field_BCDHW = model(ct_BDHW, valid_BDHW)
            if output_stride == 1:
                logit_BDHW = dense_window_logits(model, field_BCDHW.float(), side).cpu().numpy()
                valid_np_BDHW = valid_BDHW[:, :out_span, :out_span, :out_span].cpu().numpy()
            else:
                logit_BDHW = shifted_field_logits(model, field_BCDHW.float()).cpu().numpy()
                lim = out_span * output_stride
                valid_np_BDHW = (
                    valid_BDHW[:, :lim, :lim, :lim]
                    .reshape(len(batch_grid), out_span, output_stride, out_span, output_stride, out_span, output_stride)
                    .any(dim=(2, 4, 6))
                    .cpu()
                    .numpy()
                )

            for k, (sz, sy, sx) in enumerate(batch_grid):
                oz0, oz1 = max(cz0, sz), min(cz1, sz + out_span)
                oy0, oy1 = max(cy0, sy), min(cy1, sy + out_span)
                ox0, ox1 = max(cx0, sx), min(cx1, sx + out_span)
                lz0, lz1 = oz0 - sz, oz1 - sz
                ly0, ly1 = oy0 - sy, oy1 - sy
                lx0, lx1 = ox0 - sx, ox1 - sx
                m = valid_np_BDHW[k, lz0:lz1, ly0:ly1, lx0:lx1]
                w = np.where(m, win_np_DHW[lz0:lz1, ly0:ly1, lx0:lx1], 0.0)
                total_DHW[oz0 - cz0 : oz1 - cz0, oy0 - cy0 : oy1 - cy0, ox0 - cx0 : ox1 - cx0] += (
                    w * logit_BDHW[k, lz0:lz1, ly0:ly1, lx0:lx1]
                )
                weight_DHW[oz0 - cz0 : oz1 - cz0, oy0 - cy0 : oy1 - cy0, ox0 - cx0 : ox1 - cx0] += w

    prob_DHW = np.zeros(shape_3, dtype=np.float32)
    seen = weight_DHW > 0
    logits_seen = np.clip(total_DHW[seen] / weight_DHW[seen], -40.0, 40.0)
    prob_DHW[seen] = 1.0 / (1.0 + np.exp(-logits_seen))
    return prob_DHW


def infer_surface(
    model,
    volume,
    tifxyz_dir: Path,
    *,
    scale: float,
    batch_size: int,
    step: int,
    device: torch.device,
    use_autocast: bool,
) -> np.ndarray:
    from vc_reader import tifxyz

    surface = tifxyz.read(tifxyz_dir, mask=False)
    xyz_HW3 = surface.xyz.astype(np.float64) * float(scale)
    pts_zyx_HW3 = xyz_HW3[..., [2, 1, 0]]
    valid_HW = surface.valid
    side = model.config.view_side
    stride = model.config.field_stride
    reach_scalar = float(side - stride)
    if step < 1 or step > int(reach_scalar):
        raise ValueError(f"step {step}: expected integer in [1, {int(reach_scalar)}]")
    defined_HW = valid_HW & np.isfinite(pts_zyx_HW3).all(axis=-1)
    pts_zyx_P3 = pts_zyx_HW3[defined_HW]
    P = len(pts_zyx_P3)
    if P == 0:
        raise ValueError(f"{tifxyz_dir}: no valid surface points")

    cell_P3 = np.floor(pts_zyx_P3 / step).astype(np.int64)
    rem_P3 = pts_zyx_P3 - step * cell_P3
    max_back = int(reach_scalar) // step
    cell_min_3 = cell_P3.min(axis=0)
    cell_max_3 = cell_P3.max(axis=0)
    cell_span_3 = cell_max_3 - cell_min_3 + 1
    c_stride_y = int(cell_span_3[2]) + 1
    c_stride_z = (int(cell_span_3[1]) + 1) * c_stride_y

    def _pack(coords_N3: np.ndarray, origin_3: np.ndarray, sy: int, sz: int) -> np.ndarray:
        s_N3 = coords_N3 - origin_3
        return (s_N3[:, 0] * sz + s_N3[:, 1] * sy + s_N3[:, 2]).astype(np.int64)

    cell_keys_P = _pack(cell_P3, cell_min_3, c_stride_y, c_stride_z)
    order_P = np.argsort(cell_keys_P, kind="stable")
    sorted_keys_P = cell_keys_P[order_P]
    pts_sorted_P3 = pts_zyx_P3[order_P]

    win_min_3 = cell_min_3 - max_back
    w_stride_y = int(cell_span_3[2]) + max_back + 1
    w_stride_z = (int(cell_span_3[1]) + max_back + 1) * w_stride_y
    back_vals = range(-max_back, 1)
    win_key_parts: list[np.ndarray] = []
    for dz in back_vals:
        ok_z_P = rem_P3[:, 0] <= reach_scalar + dz * step
        if not ok_z_P.any():
            continue
        for dy in back_vals:
            ok_zy_P = ok_z_P & (rem_P3[:, 1] <= reach_scalar + dy * step)
            if not ok_zy_P.any():
                continue
            for dx in back_vals:
                ok_P = ok_zy_P & (rem_P3[:, 2] <= reach_scalar + dx * step)
                if not ok_P.any():
                    continue
                w_K3 = cell_P3[ok_P] + np.array([dz, dy, dx], dtype=np.int64)
                win_key_parts.append(np.unique(_pack(w_K3, win_min_3, w_stride_y, w_stride_z)))
    if not win_key_parts:
        raise ValueError(f"{tifxyz_dir}: no windows cover valid surface points")
    uniq_win_keys_U = np.unique(np.concatenate(win_key_parts))
    wz_U = uniq_win_keys_U // w_stride_z
    wrem_U = uniq_win_keys_U - wz_U * w_stride_z
    wy_U = wrem_U // w_stride_y
    wx_U = wrem_U - wy_U * w_stride_y
    windows_U3 = np.stack([wz_U, wy_U, wx_U], axis=1) + win_min_3

    fwd_offsets_F3 = np.array(
        [[dz, dy, dx] for dz in range(max_back + 1) for dy in range(max_back + 1) for dx in range(max_back + 1)],
        dtype=np.int64,
    )
    F_count = len(fwd_offsets_F3)

    total_P = np.zeros(P, dtype=np.float64)
    weight_P = np.zeros(P, dtype=np.float64)
    sigma = side / 8.0
    half = (side - 1) / 2.0

    with torch.no_grad():
        for i in range(0, len(windows_U3), batch_size):
            batch_w_B3 = windows_U3[i : i + batch_size]
            B = len(batch_w_B3)
            origins = [(int(w[0] * step), int(w[1] * step), int(w[2] * step)) for w in batch_w_B3]
            raw_BDHW, valid_BDHW = _read_aligned_windows(volume, origins, side, device)
            if not valid_BDHW.any():
                continue
            ct_BDHW = torch.where(valid_BDHW, normalize_raw_ct(raw_BDHW), 0.0)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                field_BCDHW = model(ct_BDHW, valid_BDHW)
            field_BCDHW = field_BCDHW.float()

            cand_cells_BF3 = batch_w_B3[:, None, :] + fwd_offsets_F3[None, :, :]
            in_bounds_BF = ((cand_cells_BF3 >= cell_min_3) & (cand_cells_BF3 <= cell_max_3)).all(axis=2)
            flat_in_M = np.flatnonzero(in_bounds_BF.ravel())
            left_BF = np.zeros(B * F_count, dtype=np.int64)
            right_BF = np.zeros(B * F_count, dtype=np.int64)
            if len(flat_in_M) > 0:
                q_keys_M = _pack(cand_cells_BF3.reshape(-1, 3)[flat_in_M], cell_min_3, c_stride_y, c_stride_z)
                left_BF[flat_in_M] = np.searchsorted(sorted_keys_P, q_keys_M, side="left")
                right_BF[flat_in_M] = np.searchsorted(sorted_keys_P, q_keys_M, side="right")
            left_2d = left_BF.reshape(B, F_count)
            right_2d = right_BF.reshape(B, F_count)

            for k in range(B):
                slices = [np.arange(a, b, dtype=np.int64) for a, b in zip(left_2d[k], right_2d[k], strict=True) if b > a]
                if not slices:
                    continue
                pos_Q = np.concatenate(slices)
                origin_3 = np.array(origins[k], dtype=np.float64)
                vox_np_Q3 = pts_sorted_P3[pos_Q] - origin_3
                inside_Q = ((vox_np_Q3 >= 0.0) & (vox_np_Q3 <= reach_scalar)).all(axis=1)
                if not inside_Q.any():
                    continue
                pos_I = pos_Q[inside_Q]
                vox_np_I3 = vox_np_Q3[inside_Q].astype(np.float32)
                vox_I3 = torch.from_numpy(vox_np_I3).to(device)
                near_I3 = torch.floor(vox_I3 + 0.5).long().clamp(0, side - 1)
                seen_I = valid_BDHW[k, near_I3[:, 0], near_I3[:, 1], near_I3[:, 2]]
                if not seen_I.any():
                    continue
                seen_np_I = seen_I.cpu().numpy()
                idx_S = order_P[pos_I[seen_np_I]]
                vox_S3 = vox_I3[seen_I]
                feat_SC = sample_field(field_BCDHW[k], vox_S3, stride)
                logit_S = ink_logits(model.ink, feat_SC).cpu().numpy().astype(np.float64)
                gauss_S = np.exp(-((vox_np_I3[seen_np_I].astype(np.float64) - half) ** 2) / (2.0 * sigma**2)).prod(axis=-1)
                total_P[idx_S] += gauss_S * logit_S
                weight_P[idx_S] += gauss_S

    prob_HW = np.full(defined_HW.shape, np.nan, dtype=np.float32)
    seen_P = weight_P > 0
    out_P = np.full(P, np.nan, dtype=np.float32)
    out_P[seen_P] = (1.0 / (1.0 + np.exp(-np.clip(total_P[seen_P] / weight_P[seen_P], -40.0, 40.0)))).astype(np.float32)
    prob_HW[defined_HW] = out_P
    return prob_HW


def write_ome_zarr(output_path: Path, data_u8_DHW: np.ndarray, *, overwrite: bool, levels: int = 4) -> None:
    from vc_reader.reader import create_group, ome_multiscales, write_pyramid_level

    if output_path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output_path}")
    group = create_group(
        output_path,
        attrs={"multiscales": [ome_multiscales(name=output_path.stem, levels=levels - 1)]},
        overwrite=overwrite,
        auth=None,
    )
    shape = tuple(int(v) for v in data_u8_DHW.shape)
    arrays = []
    for level in range(levels):
        chunks = tuple(min(128, s) for s in shape)
        arr = group.create_array(
            str(level),
            shape=shape,
            chunks=chunks,
            dtype=np.uint8,
            cname="zstd",
            level=3,
            shuffle=2,
            separator="/",
            fill_value=0,
            skip_empty=True,
        )
        arr.attrs["_ARRAY_DIMENSIONS"] = ["z", "y", "x"]
        arrays.append(arr)
        shape = tuple((s + 1) // 2 for s in shape)
    arrays[0][:] = data_u8_DHW
    for level in range(1, levels):
        write_pyramid_level(output_path, level, threads=4)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if (args.bbox is None) == (args.tifxyz is None):
        raise ValueError("pass exactly one of --bbox or --tifxyz")
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.checkpoint, weights=args.weights, device=device)
    model.eval()
    step = model.config.view_side // 2 if args.step is None else int(args.step)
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

    if args.bbox is not None and args.max_ram_gb is not None:
        if args.out.suffix == ".npz":
            raise ValueError("--max-ram-gb writes an OME-Zarr; pass a directory --out, not .npz")
        from vesuvius.ink_detection.stos.tiled import StoredChunks, infer_bbox_tiled, read_ct_multiscales

        import sys

        warning = resolution_mismatch(str(args.volume), int(args.resolution), float(args.checkpoint_um))
        if warning:
            print(warning, file=sys.stderr)
        bbox_in = tuple(int(v) for v in args.bbox)  # voxels of --resolution, as without --max-ram-gb
        infer_bbox_tiled(
            model,
            volume,
            bbox_in,
            args.out,
            batch_size=args.batch_size,
            step=step,
            device=device,
            use_autocast=use_autocast,
            output_stride=args.output_stride,
            max_ram_gb=args.max_ram_gb,
            overwrite=args.overwrite,
            input_level=int(args.resolution),
            ct_multiscales=read_ct_multiscales(args.volume, auth_json_path=args.auth_json),
            stored=StoredChunks.open(f"{str(args.volume).rstrip('/')}/{int(args.resolution)}") if args.skip_empty else None,
            frame=args.frame,
            resume=args.resume,
            input_id={"url": normalized_source_path(args.volume), "level": int(args.resolution)},
            retries=args.retries,
            read_workers=args.read_workers,
            prefetch_rows=args.prefetch_rows,
            volume_shape_out=(
                tuple(-(-int(n) // args.output_stride) for n in volume.shape[:3]) if args.frame == "volume" else None
            ),
        )
        return

    if args.bbox is not None:
        prob_DHW = infer_bbox(
            model,
            volume,
            tuple(args.bbox),
            batch_size=args.batch_size,
            step=step,
            device=device,
            use_autocast=use_autocast,
            output_stride=args.output_stride,
        )
        out_u8_DHW = np.rint(np.clip(prob_DHW, 0.0, 1.0) * 255.0).astype(np.uint8)
        if args.out.suffix == ".npz":
            args.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.out,
                prob_DHW=prob_DHW,
                bbox_zyx=np.array(args.bbox, dtype=np.int64),
                output_stride=np.int64(args.output_stride),
            )
        else:
            write_ome_zarr(args.out, out_u8_DHW, overwrite=args.overwrite)
        return

    if args.output_stride != 1:
        raise ValueError("--output-stride is only supported with --bbox")

    prob_HW = infer_surface(
        model,
        volume,
        args.tifxyz,
        scale=args.scale,
        batch_size=args.batch_size,
        step=step,
        device=device,
        use_autocast=use_autocast,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".npz":
        np.savez_compressed(args.out, prob_HW=prob_HW)
    else:
        from vc_reader import images

        out_u8_HW = np.rint(np.nan_to_num(prob_HW, nan=0.0) * 255.0).astype(np.uint8)
        images.write_tiff(args.out, out_u8_HW, compression="lzw")


if __name__ == "__main__":
    main()
