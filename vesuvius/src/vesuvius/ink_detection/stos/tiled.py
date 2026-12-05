"""Bounded-memory bbox inference for stos: stream z-slabs straight into an OME-Zarr.

``infer_bbox`` keeps float32 sum and weight arrays for the whole box, so a large
box (a z-third of a scroll) needs more host RAM than most machines have. This
module visits exactly the same Gaussian-blended windows in the same order, but
only keeps the z-slabs that a window can still reach. A slab is finished as soon
as every later window starts below it; it is converted to uint8 and written to
level 0 of the output, then dropped. If one slab of the whole y/x extent does
not fit in ``max_ram_gb``, the y/x extent is split into tiles processed one
after another (windows touching two tiles are evaluated for both).

The output is an OME-Zarr in the box frame whose levels copy the scale of the CT
pyramid level they lie on, with the CT translation shifted by the box origin, so
viewers place it exactly over that CT level.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from vesuvius.ink_detection.stos.infer import (
    _read_aligned_windows,
    dense_window_logits,
    gaussian_window_3d,
    shifted_field_logits,
    tile_starts,
)
from vesuvius.ink_detection.stos.data import normalize_raw_ct

ZARR_CHUNK = 128


def read_ct_multiscales(volume: str, *, auth_json_path=None) -> dict | None:
    """First ``multiscales`` entry of the CT OME-Zarr, or None when it has none or cannot be read."""

    try:
        from vc_reader.reader import open_group

        attrs = dict(open_group(volume, auth=None).attrs) if auth_json_path is None else dict(open_group(volume).attrs)
        ms = attrs.get("multiscales")
        return ms[0] if ms else None
    except Exception:
        return None


def output_grid(model, bbox_6, *, step: int, output_stride: int):
    """Output frame, window span/step and window origins exactly as ``infer_bbox``."""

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
        c0 = (z0, y0, x0)
        c1 = (z1, y1, x1)
        out_span, out_step = reach_side, step
    else:
        out_span = side // output_stride - 1
        max_step = out_span * output_stride
        if step < output_stride or step > max_step or step % output_stride != 0:
            raise ValueError(
                f"step {step}: expected multiple of output_stride ({output_stride}) in [{output_stride}, {max_step}]"
            )
        c0 = (z0 // output_stride, y0 // output_stride, x0 // output_stride)
        c1 = (-(-z1 // output_stride), -(-y1 // output_stride), -(-x1 // output_stride))
        out_step = step // output_stride
    starts = [tile_starts(a, b, out_span, out_step) for a, b in zip(c0, c1)]
    origins = [(sz, sy, sx) for sz in starts[0] for sy in starts[1] for sx in starts[2]]
    return c0, c1, out_span, origins


def plan_tiles(c0, c1, out_span: int, *, max_ram_gb: float, slab: int = ZARR_CHUNK):
    """y/x tiles (multiples of the zarr chunk) whose open slabs fit in ``max_ram_gb``."""

    open_slabs = math.ceil(out_span / slab) + 1
    budget = max_ram_gb * 2**30 * 0.6  # sums/weights; the rest is model, reads and cache
    ny, nx = c1[1] - c0[1], c1[2] - c0[2]
    ty, tx = ny, nx
    while open_slabs * slab * ty * tx * 8 > budget and (ty > ZARR_CHUNK or tx > ZARR_CHUNK):
        if ty >= tx and ty > ZARR_CHUNK:
            ty = max(ZARR_CHUNK, -(-ty // 2 // ZARR_CHUNK) * ZARR_CHUNK)
        else:
            tx = max(ZARR_CHUNK, -(-tx // 2 // ZARR_CHUNK) * ZARR_CHUNK)
    return [(c0[1] + a, min(c1[1], c0[1] + a + ty), c0[2] + b, min(c1[2], c0[2] + b + tx))
            for a in range(0, ny, ty) for b in range(0, nx, tx)]


def ct_transforms(ct_multiscales: dict | None, level: int) -> tuple[list[float], list[float]]:
    """scale/translation of CT level ``level`` (level-0 voxel units); defaults 2**level / 0."""

    if ct_multiscales:
        for ds in ct_multiscales.get("datasets", []):
            if str(ds.get("path")) == str(level):
                sc = [float(2**level)] * 3
                tr = [0.0, 0.0, 0.0]
                for t in ds.get("coordinateTransformations", []):
                    if t.get("type") == "scale":
                        sc = [float(v) for v in t["scale"]]
                    elif t.get("type") == "translation":
                        tr = [float(v) for v in t["translation"]]
                return sc, tr
    return [float(2**level)] * 3, [0.0, 0.0, 0.0]


def open_output(out_path: Path, shape, *, out_level: int, origin_c, overwrite: bool, ct_multiscales: dict | None = None, levels: int = 4):
    """OME-Zarr whose level k lies on CT level ``out_level + k``.

    Output voxel ``origin_c + j`` is CT voxel ``origin_c + j`` of level ``out_level`` (stos aligns its stride-4 output to
    the input level + 2), so each output level copies the CT level's scale and shifts the CT translation by the box
    origin in physical (level-0 voxel) units.
    """

    from vc_reader.reader import create_group, ome_multiscales

    if out_path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {out_path}")
    ms = ome_multiscales(name=out_path.stem, levels=levels - 1)
    base_scale, _ = ct_transforms(ct_multiscales, out_level)
    for k, ds in enumerate(ms["datasets"]):
        sc, tr = ct_transforms(ct_multiscales, out_level + k)
        ds["coordinateTransformations"] = [
            {"type": "scale", "scale": sc},
            {"type": "translation", "translation": [t + o * b for t, o, b in zip(tr, origin_c, base_scale)]},
        ]
    ms["metadata"] = {"stos_output_level_of_ct": int(out_level), "box_origin_at_output_level": [int(v) for v in origin_c]}
    group = create_group(out_path, attrs={"multiscales": [ms]}, overwrite=overwrite, auth=None)
    arrays, s = [], tuple(int(v) for v in shape)
    for level in range(levels):
        arr = group.create_array(
            str(level), shape=s, chunks=tuple(min(ZARR_CHUNK, v) for v in s), dtype=np.uint8,
            cname="zstd", level=3, shuffle=2, separator="/", fill_value=0, skip_empty=True,
        )
        arr.attrs["_ARRAY_DIMENSIONS"] = ["z", "y", "x"]
        arrays.append(arr)
        s = tuple((v + 1) // 2 for v in s)
    return arrays


def _to_u8(total: np.ndarray, weight: np.ndarray) -> np.ndarray:
    prob = np.zeros(total.shape, dtype=np.float32)
    seen = weight > 0
    logits = np.clip(total[seen] / weight[seen], -40.0, 40.0)
    prob[seen] = 1.0 / (1.0 + np.exp(-logits))
    return np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)


def infer_bbox_tiled(
    model,
    volume,
    bbox_6,
    out_path: Path,
    *,
    batch_size: int,
    step: int,
    device: torch.device,
    use_autocast: bool,
    output_stride: int = 1,
    max_ram_gb: float = 8.0,
    overwrite: bool = False,
    input_level: int = 0,
    ct_multiscales: dict | None = None,
    slab: int = ZARR_CHUNK,
    tile_yx: int | None = None,
    levels: int = 4,
    log=print,
) -> dict:
    """Write the ``infer_bbox`` result for ``bbox_6`` (input-level voxels) to ``out_path`` slab by slab.

    ``input_level`` is the CT pyramid level the volume was opened at; the output then lies on CT level
    ``input_level + log2(output_stride)`` (stos: 2.4 um in, level 2 = 9.6 um out).
    """

    from vc_reader.reader import write_pyramid_level

    side = model.config.view_side
    c0, c1, out_span, origins = output_grid(model, bbox_6, step=step, output_stride=output_stride)
    shape = tuple(b - a for a, b in zip(c0, c1))
    out_level = input_level + int(round(math.log2(output_stride)))
    arrays = open_output(out_path, shape, out_level=out_level, origin_c=c0, overwrite=overwrite, ct_multiscales=ct_multiscales, levels=levels)
    win = gaussian_window_3d(side, out_span, device, output_stride=output_stride).cpu().numpy()
    if tile_yx is None:
        tiles = plan_tiles(c0, c1, out_span, max_ram_gb=max_ram_gb, slab=slab)
    else:  # explicit y/x tile size (tests: force tile seams)
        tiles = [(a, min(c1[1], a + tile_yx), b, min(c1[2], b + tile_yx)) for a in range(c0[1], c1[1], tile_yx) for b in range(c0[2], c1[2], tile_yx)]
    stats = {"tiles": len(tiles), "windows": len(origins), "evaluated": 0, "shape": shape}
    log(f"stos tiled: output {shape} (stride {output_stride}), {len(origins)} windows, {len(tiles)} y/x tile(s)")
    with torch.no_grad():
        for ty0, ty1, tx0, tx1 in tiles:
            wins = [o for o in origins if o[1] < ty1 and o[1] + out_span > ty0 and o[2] < tx1 and o[2] + out_span > tx0]
            buf: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            written: set[int] = set()

            def flush(upto_z: int) -> None:
                for k in sorted(buf):
                    za = c0[0] + k * slab
                    if za + slab <= upto_z:
                        total, weight = buf.pop(k)
                        zb = min(c1[0], za + slab)
                        arrays[0][za - c0[0]:zb - c0[0], ty0 - c0[1]:ty1 - c0[1], tx0 - c0[2]:tx1 - c0[2]] = _to_u8(total, weight)[: zb - za]
                        written.add(k)

            for i in range(0, len(wins), batch_size):
                batch = wins[i:i + batch_size]
                flush(batch[0][0])
                raw_origins = [(sz * output_stride, sy * output_stride, sx * output_stride) for sz, sy, sx in batch]
                raw_BDHW, valid_BDHW = _read_aligned_windows(volume, raw_origins, side, device)
                if not valid_BDHW.any():
                    continue
                ct_BDHW = torch.where(valid_BDHW, normalize_raw_ct(raw_BDHW), 0.0)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                    field_BCDHW = model(ct_BDHW, valid_BDHW)
                if output_stride == 1:
                    logit = dense_window_logits(model, field_BCDHW.float(), side).cpu().numpy()
                    valid = valid_BDHW[:, :out_span, :out_span, :out_span].cpu().numpy()
                else:
                    logit = shifted_field_logits(model, field_BCDHW.float()).cpu().numpy()
                    lim = out_span * output_stride
                    valid = (
                        valid_BDHW[:, :lim, :lim, :lim]
                        .reshape(len(batch), out_span, output_stride, out_span, output_stride, out_span, output_stride)
                        .any(dim=(2, 4, 6)).cpu().numpy()
                    )
                stats["evaluated"] += len(batch)
                for k, (sz, sy, sx) in enumerate(batch):
                    oy0, oy1 = max(ty0, sy), min(ty1, sy + out_span)
                    ox0, ox1 = max(tx0, sx), min(tx1, sx + out_span)
                    if oy1 <= oy0 or ox1 <= ox0:
                        continue
                    oz0_all, oz1_all = max(c0[0], sz), min(c1[0], sz + out_span)
                    for s_idx in range((oz0_all - c0[0]) // slab, (oz1_all - 1 - c0[0]) // slab + 1):
                        za = c0[0] + s_idx * slab
                        oz0, oz1 = max(oz0_all, za), min(oz1_all, za + slab)
                        if s_idx not in buf:
                            buf[s_idx] = (np.zeros((slab, ty1 - ty0, tx1 - tx0), np.float32), np.zeros((slab, ty1 - ty0, tx1 - tx0), np.float32))
                        total, weight = buf[s_idx]
                        lz = slice(oz0 - sz, oz1 - sz); ly = slice(oy0 - sy, oy1 - sy); lx = slice(ox0 - sx, ox1 - sx)
                        m = valid[k, lz, ly, lx]
                        w = np.where(m, win[lz, ly, lx], 0.0)
                        dst = (slice(oz0 - za, oz1 - za), slice(oy0 - ty0, oy1 - ty0), slice(ox0 - tx0, ox1 - tx0))
                        total[dst] += w * logit[k, lz, ly, lx]
                        weight[dst] += w
            flush(c1[0] + slab)
    for level in range(1, levels):
        write_pyramid_level(out_path, level, threads=4)
    log(f"stos tiled: done, {stats['evaluated']} window evaluations")
    return stats
