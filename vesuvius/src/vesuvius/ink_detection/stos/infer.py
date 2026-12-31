from __future__ import annotations

import argparse
import itertools
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity, try_open_raw_zarr
from vesuvius.ink_detection.stos.model import ink_logits, load_checkpoint, sample_field
from vesuvius.ink_detection.volume_io import open_volume, open_volume_root, read_bboxes_with_padding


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
    parser.add_argument(
        "--surface-margin",
        type=float,
        default=32.0,
        help="with --tifxyz and --output-stride: compute every cell of --step voxels that comes within this many voxels, "
        "along each axis, of a surface vertex. Cells are whole, so the ink reaches further in places (default: 32)",
    )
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


def infer_near_surface(
    model,
    volume,
    pts_zyx_P3: np.ndarray,
    *,
    margin: float,
    batch_size: int,
    step: int,
    device: torch.device,
    use_autocast: bool,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Ink logits on the model's own lattice (voxel ``field_stride * j``), in every cell within ``margin`` of a point.

    Yields, one layer of cells in z at a time so that a large surface fits in memory, the cell indices [C, 3]
    (origin / step) and logits [C, n, n, n], n = step / field_stride, NaN where no window saw CT. On the lattice they
    are the ``infer_surface`` logits; between nodes, interpolating them comes close to it for a linear ink head.
    """
    side, stride = model.config.view_side, model.config.field_stride
    if step < stride or step > side or step % stride:
        raise ValueError(f"step {step}: expected multiple of {stride} in [{stride}, {side}]")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if margin < 0:
        raise ValueError(f"margin {margin} must not be negative")
    # Up to one node further, which interpolation needs; offsets no wider than a cell, so none is skipped.
    offsets = np.linspace(-margin, margin + stride, int(np.ceil((2 * margin + stride) / step)) + 1)
    limit_3 = tuple(-(-int(v) // step) for v in volume.shape[-3:])
    keys = []
    for offset_3 in itertools.product(offsets, repeat=3):
        cell_P3 = np.floor((pts_zyx_P3 + offset_3) / step).astype(np.int64)
        inside_P = ((cell_P3 >= 0) & (cell_P3 < limit_3)).all(axis=1)
        keys.append(np.unique(np.ravel_multi_index(tuple(cell_P3[inside_P].T), limit_3)))
    cells_C3 = np.stack(np.unravel_index(np.unique(np.concatenate(keys)), limit_3), axis=1)
    if len(cells_C3) == 0:
        raise ValueError("the surface does not touch the volume")

    n, nodes = step // stride, side // stride
    backs = list(itertools.product(range((nodes - 1) // n + 1), repeat=3))
    windows_W3 = np.unique(np.concatenate([cells_C3 - back for back in np.array(backs)]), axis=0)
    axis_N = torch.arange(nodes, dtype=torch.float32, device=device) * stride - (side - 1) / 2.0
    g_N = torch.exp(-(axis_N**2) / (2.0 * (side / 8.0) ** 2))
    win_DHW = g_N[:, None, None] * g_N[None, :, None] * g_N[None, None, :]
    layers = {}
    # Windows in z order: a layer of cells is complete after the windows that start in it.
    for z in np.unique(windows_W3[:, 0]).tolist():
        for cell_z in range(z, z + (nodes - 1) // n + 1):
            layer_C3 = cells_C3[cells_C3[:, 0] == cell_z]
            if cell_z not in layers and len(layer_C3):
                total = torch.zeros((len(layer_C3), n, n, n), device=device)
                slot = {tuple(cell): i for i, cell in enumerate(layer_C3[:, 1:].tolist())}
                layers[cell_z] = (layer_C3, slot, total, torch.zeros_like(total))
        layer_W3 = windows_W3[windows_W3[:, 0] == z]
        for i in range(0, len(layer_W3), batch_size):
            batch = layer_W3[i : i + batch_size].tolist()
            raw_BDHW, valid_BDHW = _read_aligned_windows(
                volume, [tuple(v * step for v in w) for w in batch], side, device
            )
            if not valid_BDHW.any():
                continue
            ct_BDHW = torch.where(valid_BDHW, normalize_raw_ct(raw_BDHW), 0.0)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                field_BCDHW = model(ct_BDHW, valid_BDHW)
            with torch.no_grad():
                flat_QC = field_BCDHW.float().movedim(1, -1).flatten(0, 3)
                logit_BDHW = ink_logits(model.ink, flat_QC).view(len(batch), nodes, nodes, nodes)
            w_BDHW = torch.where(valid_BDHW[:, ::stride, ::stride, ::stride], win_DHW, 0.0)
            for k, (wz, wy, wx) in enumerate(batch):
                for back in backs:
                    if wz + back[0] not in layers:
                        continue
                    _, slot, total, weight = layers[wz + back[0]]
                    c = slot.get((wy + back[1], wx + back[2]))
                    if c is None:
                        continue
                    part = tuple(slice(b * n, min((b + 1) * n, nodes)) for b in back)
                    to = (c, *(slice(0, s.stop - s.start) for s in part))
                    total[to] += w_BDHW[(k, *part)] * logit_BDHW[(k, *part)]
                    weight[to] += w_BDHW[(k, *part)]
        if z in layers:
            layer_C3, _, total, weight = layers.pop(z)
            yield layer_C3, total.div_(weight).cpu().numpy()  # 0 / 0 is NaN: no window saw CT


def logits_to_u8(logits: np.ndarray) -> np.ndarray:
    """Grey 128 is probability 0.5 and 12.7 levels are one logit, clipped to 1..255; 0 means no CT, or not computed.

    Logits and not probabilities, because a viewer interpolates between nodes and the sigmoid is steep there.
    """
    grey = np.clip(np.rint(np.nan_to_num(logits) * 12.7) + 128, 1, 255)
    return np.where(np.isnan(logits), 0, grey).astype(np.uint8)


def _halve_logits(data_u8_DHW: np.ndarray) -> np.ndarray:
    """Mean probability of each 2^3 block, as a logit again: a mean of logits would lose thin strokes when zoomed out."""
    fine_DHW = np.pad(data_u8_DHW, [(0, s % 2) for s in data_u8_DHW.shape])
    blocks = fine_DHW.reshape(*(v for s in fine_DHW.shape for v in (s // 2, 2)))
    prob = np.append(0.0, 1.0 / (1.0 + np.exp(-(np.arange(1, 256) - 128) / 12.7))).astype(np.float32)[blocks]
    count_DHW = (blocks > 0).sum(axis=(1, 3, 5))
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_DHW = prob.sum(axis=(1, 3, 5)) / count_DHW
        return logits_to_u8(np.log(mean_DHW / (1.0 - mean_DHW)))


def _level_transforms(multiscales: dict | None, resolution: int) -> list[dict]:
    """Validate the requested level and return VC3D's physical frame for the first dataset."""
    multiscales = multiscales or {}
    axes = [a.get("name") if isinstance(a, dict) else a for a in multiscales.get("axes") or "zyx"]
    if axes != ["z", "y", "x"]:
        raise ValueError(f"the CT has OME axes {axes}: 3D ink around a surface needs z, y, x")
    datasets = multiscales.get("datasets", [])
    levels = {str(d.get("path")): d.get("coordinateTransformations") for d in datasets}
    series = multiscales.get("coordinateTransformations") or []
    if not any(levels.values()) and not series:
        return []
    if not levels.get(str(resolution)):
        raise ValueError(
            f"--resolution {resolution}: the CT declares OME transforms for "
            f"{'level(s) ' + ', '.join(k for k, v in levels.items() if v) if any(levels.values()) else 'the whole series'} "
            "and not for this one, so the ink cannot be placed over it"
        )
    selected = levels[str(resolution)]
    reference = datasets[0].get("coordinateTransformations") or []
    for t in selected + reference + series:
        kind = t.get("type")
        if kind == "identity":
            continue
        if kind not in ("scale", "translation"):
            raise ValueError(f"the CT has an OME transform of type {kind!r}: only scale and translation are supported")
        values = t.get(kind)
        if (
            not isinstance(values, list) or len(values) != 3
            or not all(type(v) in (int, float) and np.isfinite(v) and (v > 0 or kind == "translation") for v in values)
        ):
            raise ValueError(f"the CT has an OME {kind} of {values}: expected three finite{' positive' * (kind == 'scale')} numbers")
    if all(t.get("type") != "scale" for t in selected):
        raise ValueError(f"--resolution {resolution}: the CT declares no OME scale for this level")
    if datasets[0].get("path") in (None, "") or all(t.get("type") != "scale" for t in reference):
        raise ValueError("the first dataset needs a path and an OME scale for VC3D to place the ink")
    return reference + series


def write_cells(
    output_path: Path, cells_C3: np.ndarray, data_u8_CDHW: np.ndarray, *, volume_shape, stride: int,
    ct_root, resolution: int, overwrite: bool, levels: int = 4,
) -> None:
    """Sparse OME-Zarr over the whole volume: node j of level 0 lies on input voxel stride * j; only cell chunks exist."""
    from vc_reader.reader import create_group, ome_multiscales

    if output_path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output_path}")
    entry = ome_multiscales(name=output_path.stem, levels=levels - 1)
    multiscales = getattr(ct_root, "multiscales", [])
    ct_multiscales = multiscales[0] if multiscales else None
    transforms = _level_transforms(ct_multiscales, resolution)
    if transforms:
        scale, origin = ct_root.placement(str(resolution))
    else:
        scale, origin = [float(2**resolution)] * 3, [0.0] * 3
    for t in transforms:
        if t["type"] == "scale":
            scale, origin = ([v * f for v, f in zip(values, t["scale"])] for values in (scale, origin))
        elif t["type"] == "translation":
            origin = [v + f for v, f in zip(origin, t["translation"])]
    if ct_multiscales and ct_multiscales.get("axes"):
        entry["axes"] = ct_multiscales["axes"]
    for level, dataset in enumerate(entry["datasets"]):
        f = stride * 2**level
        dataset["coordinateTransformations"] = [
            {"type": "scale", "scale": [s * f for s in scale]},
            {"type": "translation", "translation": [o + s * (f - stride) / 2 for o, s in zip(origin, scale)]},
        ]
    group = create_group(output_path, attrs={"multiscales": [entry]}, overwrite=overwrite, auth=None)
    shape = tuple(-(-int(v) // stride) for v in volume_shape[-3:])
    chunk = 128
    n = data_u8_CDHW.shape[1]
    # The chunks that cells reach. Cells can be far apart, so the space between them is never visited.
    first_C3 = cells_C3 * n // chunk
    last_C3 = (np.minimum((cells_C3 + 1) * n, shape) - 1) // chunk
    occupied = {
        index_3 for first_3, last_3 in zip(first_C3.tolist(), last_C3.tolist())
        for index_3 in itertools.product(*(range(a, b + 1) for a, b in zip(first_3, last_3)))
    }
    arrays = []
    for level in range(levels):
        array = group.create_array(
            str(level), shape=shape, chunks=tuple(min(chunk, s) for s in shape), dtype=np.uint8, cname="zstd", level=3,
            shuffle=2, separator="/", fill_value=0, skip_empty=True,
        )
        array.attrs["_ARRAY_DIMENSIONS"] = ["z", "y", "x"]
        arrays.append(array)
        shape = tuple((s + 1) // 2 for s in shape)
    # One region of chunks at a time: a cell may straddle chunks when 128 is not a multiple of n.
    for index_3 in sorted(occupied):
        start_3 = np.array(index_3) * chunk
        size_3 = np.minimum(chunk, np.array(arrays[0].shape) - start_3)
        hit_C = ((cells_C3 * n < start_3 + size_3) & ((cells_C3 + 1) * n > start_3)).all(axis=1)
        block_DHW = np.zeros(size_3, dtype=np.uint8)
        for cell_3, data_DHW in zip(cells_C3[hit_C] * n - start_3, data_u8_CDHW[hit_C]):
            a, b = np.maximum(cell_3, 0), np.minimum(cell_3 + n, size_3)
            block_DHW[tuple(map(slice, a, b))] = data_DHW[tuple(map(slice, a - cell_3, b - cell_3))]
        arrays[0][tuple(map(slice, start_3, start_3 + size_3))] = block_DHW
    for below, array in zip(arrays, arrays[1:]):
        occupied = {tuple(v // 2 for v in index_3) for index_3 in occupied}
        for index_3 in sorted(occupied):
            start_3 = np.array(index_3) * chunk
            stop_3 = np.minimum(start_3 + chunk, array.shape)
            fine_DHW = np.asarray(below[tuple(map(slice, 2 * start_3, np.minimum(2 * stop_3, below.shape)))])
            if fine_DHW.any():
                array[tuple(map(slice, start_3, stop_3))] = _halve_logits(fine_DHW)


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
        if args.output_stride != model.config.field_stride:
            raise ValueError(f"--output-stride {args.output_stride}: expected 1 or {model.config.field_stride}")
        from vc_reader import tifxyz

        surface = tifxyz.read(args.tifxyz, mask=False)
        pts_zyx_P3 = surface.xyz[surface.valid & np.isfinite(surface.xyz).all(axis=-1)][:, ::-1] * float(args.scale)
        if len(pts_zyx_P3) == 0:
            raise ValueError(f"{args.tifxyz}: no valid surface points")
        if args.out.exists() and not args.overwrite:
            raise FileExistsError(f"output already exists: {args.out}")
        ct_root = open_volume_root(args.volume, args.auth_json)
        multiscales = getattr(ct_root, "multiscales", [])
        if not _level_transforms(multiscales[0] if multiscales else None, args.resolution):
            print("warning: the CT declares no OME transforms, so VC3D will not place this ink over it")
        layers = infer_near_surface(
            model,
            volume,
            pts_zyx_P3,
            margin=args.surface_margin,
            batch_size=args.batch_size,
            step=step,
            device=device,
            use_autocast=use_autocast,
        )
        cells, data = zip(*((cells_C3, logits_to_u8(logits_CDHW)) for cells_C3, logits_CDHW in layers))
        write_cells(
            args.out,
            np.concatenate(cells),
            np.concatenate(data),
            volume_shape=volume.shape,
            stride=args.output_stride,
            ct_root=ct_root,
            resolution=args.resolution,
            overwrite=args.overwrite,
        )
        return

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
