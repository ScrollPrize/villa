from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity, try_open_raw_zarr
from vesuvius.ink_detection.stos.model import ink_logits, load_checkpoint, sample_field
from vesuvius.ink_detection.volume_io import open_volume, read_bboxes_with_padding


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
    parser.add_argument(
        "--surface-offsets", type=float, nargs="+", metavar="D",
        help="Sample the surface along column x row normals at these voxel offsets. Requires --tifxyz and .npz output.",
    )
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--cache-max-gb", type=float, default=None)
    parser.add_argument("--auth-json", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", type=str, default=None)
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


class _SurfacePlane:
    """One offset, with points sorted by ZYX cell and a separate double-precision sum."""

    def __init__(self, xyz, step, reach):
        self.index = np.flatnonzero(((xyz >= 0) & np.isfinite(xyz)).all(axis=1))
        self.windows = defaultdict(list)
        if not len(self.index):
            return
        points = xyz[self.index, ::-1].astype(np.float64)
        cells = np.floor(points / step).astype(np.int64)
        order = np.lexsort(cells.T[::-1])
        self.index = self.index[order]
        points, cells = points[order], cells[order]
        self.points = points
        self.sums = np.zeros(len(points), np.float64)
        self.weights = np.zeros_like(self.sums)

        # A cell may straddle the last sample of a field. A window is needed
        # only if at least one point lies within its reach on all three axes.
        starts = np.r_[0, np.flatnonzero(np.any(cells[1:] != cells[:-1], axis=1)) + 1]
        ends = np.r_[starts[1:], len(points)]
        offsets = points - step * cells
        base = cells[starts] * step
        # The loop order is the forward-cell order used by infer_surface.
        for delta in product(range(0, reach + 1, step), repeat=3):
            fits = (offsets <= reach - np.asarray(delta)).all(axis=1)
            keep = np.flatnonzero(np.logical_or.reduceat(fits, starts))
            for row, origin in zip(keep, (base[keep] - delta).tolist(), strict=True):
                self.windows[tuple(origin)].append(slice(starts[row], ends[row]))

    def accumulate(self, model, origin, field, valid):
        side = model.config.view_side
        stride = model.config.field_stride
        rows = self.windows[origin]
        pos = np.concatenate([np.arange(s.start, s.stop) for s in rows])
        local = self.points[pos] - np.asarray(origin, np.float64)
        take = ((local >= 0) & (local <= side - stride)).all(axis=1)
        local = local[take].astype(np.float32)
        vox = torch.from_numpy(local).to(field.device)
        near = torch.floor(vox + 0.5).long().clamp(0, side - 1)
        seen = valid[near[:, 0], near[:, 1], near[:, 2]]
        good = seen.cpu().numpy()
        if not good.any():
            return
        # Keep each depth's original query shape, even for the linear head.
        features = sample_field(field, vox[seen], stride)
        score = ink_logits(model.ink, features).cpu().numpy().astype(np.float64)
        distance = local[good].astype(np.float64) - (side - 1) / 2.0
        weight = np.exp(-(distance**2) / (2.0 * (side / 8.0)**2)).prod(axis=1)
        at = pos[take][good]
        self.sums[at] += weight * score
        self.weights[at] += weight

    def finish(self, dest):
        if not len(self.index):
            return
        ok = self.weights > 0
        logits = self.sums[ok] / self.weights[ok]
        dest[self.index[ok]] = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def _surface_batches(planes, batch_size):
    """Process each common origin in the same model batch size as its original call."""
    groups = defaultdict(lambda: defaultdict(list))
    for plane in planes:
        origins = sorted(plane.windows)
        end = len(origins) - len(origins) % batch_size
        for i, origin in enumerate(origins):
            size = batch_size if i < end else len(origins) - end
            groups[size][origin].append(plane)
    # Full batches first, then short tails. This preserves the order of
    # additions for every offset without retaining fields between batches.
    for size in sorted(groups, reverse=True):
        group = groups[size]
        origins = sorted(group)
        for start in range(0, len(origins), size):
            batch = origins[start:start + size]
            yield size, batch, [group[origin] for origin in batch]


@torch.no_grad()
def infer_surface_band(
    model,
    volume,
    xyz_HW3: np.ndarray,
    normal_HW3: np.ndarray | None,
    points_HW: np.ndarray,
    offsets: tuple[float, ...] | list[float],
    *,
    batch_size: int,
    step: int,
    device: torch.device,
    use_autocast: bool,
) -> np.ndarray:
    """Return probabilities in offset order, leaving unseen locations NaN.

    XYZ points and normals are in volume coordinates. Each plane samples
    xyz + offset * normal. A zero offset needs no normal. Only CT fields
    from the current forward pass are shared across the requested planes.
    Nonzero offsets round to float32 in volume coordinates, like a shifted
    TIFXYZ at scale 1. Zero keeps the input precision. Negative or nonfinite
    coordinates have no prediction.
    """
    if len(offsets) > 1 and model.training:
        raise ValueError("Use model.eval() for shared inference")
    side = model.config.view_side
    reach = side - model.config.field_stride
    if not 1 <= step <= reach or batch_size < 1:
        raise ValueError(f"Expected a step in [1, {reach}] and positive batch size")
    if not len(offsets) or not np.isfinite(offsets).all():
        raise ValueError("Expected at least one finite offset")
    if points_HW.ndim != 2 or points_HW.dtype != bool or xyz_HW3.shape != (*points_HW.shape, 3):
        raise ValueError("Expected XYZ coordinates and a matching boolean mask")
    if not points_HW.any():
        raise ValueError("No surface points selected")
    xyz = xyz_HW3[points_HW]
    if any(offsets):
        if normal_HW3 is None or normal_HW3.shape != xyz_HW3.shape:
            raise ValueError("Expected one normal per surface point")
        normal = normal_HW3[points_HW]
    # A separate offset surface makes a round trip through float32 TIFXYZ
    # before the model sees it. Preserve the scaled center's original precision.
    planes = [_SurfacePlane((xyz + d * normal).astype(np.float32) if d else xyz, step, reach) for d in offsets]
    for size, origins, users in _surface_batches(planes, batch_size):
        raw, valid = _read_aligned_windows(volume, origins, side, device)
        if not valid.any():
            continue
        ct = torch.where(valid, normalize_raw_ct(raw), 0.0)
        missing = size - len(origins)
        if missing:
            # A merged list may end earlier than the original full batch.
            # Pad on device without any extra CT reads. Ignore padded fields.
            ct = torch.cat((ct, ct[:1].expand(missing, -1, -1, -1)))
            valid = torch.cat((valid, valid[:1].expand(missing, -1, -1, -1)))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
            fields = model(ct, valid).float()
        for i, origin in enumerate(origins):
            for plane in users[i]:
                plane.accumulate(model, origin, fields[i], valid[i])
        del fields
    output = np.full((len(planes), *points_HW.shape), np.nan, np.float32)
    flat = np.empty(len(xyz), np.float32)
    for dest, plane in zip(output, planes, strict=True):
        flat.fill(np.nan)
        plane.finish(flat)
        dest[points_HW] = flat
    return output


def _surface_tangent(xyz, axis):
    """Use the centered difference, or the one remaining edge along this axis."""
    p = xyz.swapaxes(0, axis)
    edge = np.diff(p, axis=0)
    tangent = np.empty_like(p)
    tangent[0], tangent[-1] = edge[0], edge[-1]
    middle = (p[2:] - p[:-2]) * 0.5
    single = np.where(np.isfinite(edge[:-1]), edge[:-1], edge[1:])
    tangent[1:-1] = np.where(np.isfinite(middle), middle, single)
    return tangent.swapaxes(0, axis)


def infer_surface(
    model,
    volume,
    tifxyz_dir: Path,
    *,
    scale: float,
    offsets: tuple[float, ...] | list[float] | None = None,
    batch_size: int,
    step: int,
    device: torch.device,
    use_autocast: bool,
) -> np.ndarray:
    from vc_reader import tifxyz

    surface = tifxyz.read(tifxyz_dir, mask=False)
    xyz_HW3 = surface.xyz.astype(np.float64) * float(scale)
    points_HW = surface.valid & np.isfinite(xyz_HW3).all(axis=-1)
    if not points_HW.any():
        raise ValueError(f"{tifxyz_dir}: no valid surface points")

    # Do not let the -1 sentinel tilt nearby normals. Offset zero keeps
    # every original point, even when its neighboring tangents are missing.
    normals = None
    if offsets is not None and any(offsets):
        if min(points_HW.shape) < 2:
            raise ValueError("Expected at least two rows and two columns for surface normals")
        xyz_HW3[~points_HW] = np.nan
        normals = np.cross(_surface_tangent(xyz_HW3, 1), _surface_tangent(xyz_HW3, 0))
        with np.errstate(invalid="ignore", divide="ignore"):
            normals /= np.linalg.norm(normals, axis=-1, keepdims=True)

    prob_DHW = infer_surface_band(
        model, volume, xyz_HW3, normals, points_HW, (0,) if offsets is None else offsets,
        batch_size=batch_size, step=step, device=device, use_autocast=use_autocast,
    )
    return prob_DHW[0] if offsets is None else prob_DHW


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
    if args.surface_offsets is not None:
        if args.tifxyz is None or args.out.suffix != ".npz":
            raise ValueError("--surface-offsets requires --tifxyz and an .npz output")
        if not np.isfinite(args.surface_offsets).all():
            raise ValueError("Expected finite surface offsets")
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

    prob = infer_surface(
        model,
        volume,
        args.tifxyz,
        scale=args.scale,
        offsets=args.surface_offsets,
        batch_size=args.batch_size,
        step=step,
        device=device,
        use_autocast=use_autocast,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.surface_offsets is not None:
        np.savez_compressed(args.out, prob_DHW=prob, offsets=args.surface_offsets)
    elif args.out.suffix == ".npz":
        np.savez_compressed(args.out, prob_HW=prob)
    else:
        from vc_reader import images

        out_u8_HW = np.rint(np.nan_to_num(prob, nan=0.0) * 255.0).astype(np.uint8)
        images.write_tiff(args.out, out_u8_HW, compression="lzw")


if __name__ == "__main__":
    main()
