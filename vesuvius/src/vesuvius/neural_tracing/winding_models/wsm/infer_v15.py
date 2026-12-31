"""Atlas v15 inference on a ZYX volume or region, with optional synchronous neighbor conditioning.

Only first-pass predictions can be inputs. Final (unwrapped) phase is registered
separately, using a single sign and integer translation per tile. Component IDs
identify regions whose winding numbers can be compared.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from vc_reader.reader import create_group, open_zarr

from .dataset import _coerce_raw_ct
from .model import V15, build_v9_model
from .neighbors import add_neighbor, overlap, prediction_features


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = ck["cfg"]
    if cfg.get("architecture") != V15:
        raise ValueError("Expected an Atlas v15 checkpoint")
    model = build_v9_model(dict(cfg, phase_snap_triton=False), init_backbone="none", grad_checkpointing=False)
    model.load_state_dict(ck["ema_model"], strict=True)
    model.to(device).eval()
    if device.type == "cuda":
        model.enable_channels_last_3d()
    return model, cfg


def _adjacent(origin, tiles, stride):
    for axis, direction in product(range(3), (-1, 1)):
        shift = tuple(direction * stride if a == axis else 0 for a in range(3))
        other = tuple(x + y for x, y in zip(origin, shift))
        if other in tiles:
            yield other, shift


def _condition(origin, tiles, side, stride):
    result = torch.zeros((3, side // 2, side // 2, side // 2))
    for other, shift in _adjacent(origin, tiles, stride):
        features = np.load(tiles[other] / "input.npy", mmap_mode="c")
        add_neighbor(result, torch.from_numpy(features), shift)
    # Count only valid contributions at edges/corners. One neighbor gives
    # exactly the training input, and no neighbors gives all zeros.
    return (result / result[2:].clamp_min(1)).unsqueeze(0)


def _relation(a, b):
    """Estimate a.phase = s*b.phase + k on the common band. Reject ambiguous signs.

    Score the joint vote for one sign and integer, never the wrapped residual
    alone. A slip by a whole winding must count as a disagreement.
    """
    mask = np.minimum(a[1], b[1]) > .15
    if np.count_nonzero(mask) < 32:
        return None
    x, y = a[0][mask], b[0][mask]
    scores = []
    for s in (1, -1):
        delta = x - s * y
        k = int(np.rint(np.median(delta)))
        residual = np.abs(delta - k)
        scores.append((float(np.maximum(0., 1. - residual / .35).mean()), s, k))
    (score, s, k), (other, _, _) = sorted(scores, reverse=True)
    if score < .4 or score - other < .1:
        return None
    return (score - other) * np.sqrt(len(x)), s, k


def _fields(path):
    return np.load(path / "fields.npy", mmap_mode="r")


def _gauges(tiles, side, stride):
    """Maximum-confidence spanning forest. Compose discrete transforms exactly."""
    edges = defaultdict(list)
    for origin, path in tiles.items():
        for other, shift in _adjacent(origin, tiles, stride):
            if origin >= other:
                continue
            dst, src = overlap(side, shift)
            def samples(p, box):
                return _fields(p)[(slice(0, 2), *(slice(x.start, x.stop, 2) for x in box))]
            rel = _relation(samples(path, dst), samples(tiles[other], src))
            if rel is not None:
                score, sign, k = rel
                edges[origin].append((-score, other, sign, k))
                edges[other].append((-score, origin, sign, -sign * k))

    import heapq
    gauges = {}
    component = 0
    for root in sorted(tiles):
        if root in gauges:
            continue
        component += 1
        queue = [(0., root, 1, 0)]
        while queue:
            _, tile, sign, offset = heapq.heappop(queue)
            if tile in gauges:
                continue
            gauges[tile] = (component, sign, offset)
            for cost, other, s, k in edges[tile]:
                if other not in gauges:
                    heapq.heappush(queue, (cost, other, sign * s, offset + sign * k))
    conflicts = sum(
        gauges[b][1:] != (gauges[a][1] * s, gauges[a][2] + gauges[a][1] * k)
        for a, adj in edges.items() for _, b, s, k in adj if a < b
    )
    return gauges, component, conflicts


def _blend(parts, shape, taper):
    """Prefer the most central estimate. Never interpolate different components or slips."""
    owner = np.zeros(shape, np.int32)
    reference = np.zeros(shape, np.float32)
    best = np.zeros(shape, np.float32)
    for fields, (component, sign, offset), src, dst in parts:
        weight = taper[src] * (fields[1][src] >= 0)
        take = weight > best[dst]
        best[dst][take] = weight[take]
        owner[dst][take] = component
        reference[dst][take] = sign * fields[0][src][take] + offset

    sums = np.zeros((7, *shape), np.float32)
    total = np.zeros(shape, np.float32)
    for fields, (component, sign, offset), src, dst in parts:
        phase = sign * fields[0][src] + offset
        valid = (fields[1][src] >= 0) & (owner[dst] == component) & (np.abs(phase - reference[dst]) < .35)
        weight = taper[src] * valid
        total[dst] += weight
        sums[0][dst] += phase * weight
        sums[1:][(slice(None), *dst)] += fields[1:][(slice(None), *src)] * weight
    sums /= np.where(total > 0, total, 1)
    return sums, owner


def _write(tiles, shape, side, stride, output, attrs):
    gauges, components, conflicts = _gauges(tiles, side, stride)
    output.mkdir(parents=True, exist_ok=False)
    group = create_group(output, attrs=dict(attrs, components=components, conflicting_edges=conflicts))
    chunks = (stride,) * 3
    arrays = {key: group.create_array(key, shape=shape, chunks=chunks, dtype=dtype, skip_empty=True)
              for key, dtype in (("phase", "float32"), ("band", "float32"), ("component", "int32"))}
    q = group.create_array("Q", shape=(5, *shape), chunks=(5, *chunks), dtype="float32", skip_empty=True)
    t = np.sin(np.pi * (np.arange(side, dtype=np.float32) + .5) / side) ** 2
    taper = t[:, None, None] * t[None, :, None] * t[None, None, :]
    for low in product(*(range(0, n, stride) for n in shape)):
        size = tuple(min(stride, n - l) for l, n in zip(low, shape))
        parts = []
        for origin in product(*(range(max(0, l - ((side - 1) // stride) * stride), l + 1, stride) for l in low)):
            if origin not in tiles:
                continue
            start = tuple(l - o for l, o in zip(low, origin))
            src = tuple(slice(i, min(side, i + n)) for i, n in zip(start, size))
            dst = tuple(slice(0, s.stop - s.start) for s in src)
            parts.append((_fields(tiles[origin]), gauges[origin], src, dst))
        if parts:
            fields, component = _blend(parts, size, taper)
            box = tuple(slice(l, l + n) for l, n in zip(low, size))
            arrays["phase"][box] = fields[0]
            arrays["band"][box] = fields[1]
            arrays["component"][box] = component
            q[(slice(None), *box)] = fields[2:]
    group.attrs["complete"] = True
    return dict(tiles=len(tiles), components=components, conflicting_edges=conflicts)


@torch.inference_mode()
def predict_volume(model, volume, output, *, device, side, stride, conditioned=True,
                   origin=(0, 0, 0), shape=None, scratch=None, level=0):
    """Stream one tile at a time. Temporary predictions live on disk until blending."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if model.training or not 0 < stride < side or stride % 2 or side % 8:
        raise ValueError("Use eval mode, a side divisible by 8 and a positive even stride below side")
    if shape is None:
        shape = tuple(n - x for x, n in zip(origin, volume.shape))
    if len(volume.shape) != 3 or len(origin) != 3 or len(shape) != 3 or any(
        x < 0 or m <= 0 or x + m > n for x, m, n in zip(origin, shape, volume.shape)
    ):
        raise ValueError("Expected an in-bounds ZYX region")
    grid = [range(0, max(n - side, 0) + stride, stride) for n in shape]
    with TemporaryDirectory(dir=scratch, prefix="atlas-v15-") as tmp:
        tiles = {}
        for first in ([True, False] if conditioned else [False]):
            for i, low in enumerate(product(*grid)):
                if conditioned and not first and low not in tiles:
                    continue
                box = tuple(slice(x + l, x + min(l + side, n)) for x, l, n in zip(origin, low, shape))
                raw = _coerce_raw_ct(volume[box])
                if not raw.any():
                    continue
                path = Path(tmp) / str(i)
                path.mkdir(exist_ok=True)
                hint = _condition(low, tiles, side, stride).to(device) if conditioned and not first else None
                tiles[low] = path
                if raw.shape != (side,) * 3:
                    raw = np.pad(raw, [(0, side - n) for n in raw.shape])
                ct = torch.from_numpy(raw).unsqueeze(0).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pred = model(ct, neighbor=hint)
                if first:
                    features = prediction_features(pred, ct)[0].cpu().numpy()
                    if not np.isfinite(features).all():
                        raise ValueError(f"Nonfinite prediction at {low}")
                    np.save(path / "input.npy", features)
                else:
                    fields = torch.cat((pred["phi_192"], pred["band"].sigmoid(), pred["Q"]), dim=1)
                    fields = fields[0].float().cpu().numpy()
                    if not np.isfinite(fields).all():
                        raise ValueError(f"Nonfinite prediction at {low}")
                    fields[1, raw == 0] = -1
                    np.save(path / "fields.npy", fields)
                del pred
        attrs = dict(origin_zyx=list(origin), level=level, side=side, stride=stride, conditioned=conditioned,
                     Q_channels=["zz", "yy", "zy", "zx", "yx"])
        return _write(tiles, shape, side, stride, output, attrs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--volume", required=True)
    p.add_argument("--level", type=int, default=0)
    p.add_argument("--origin", nargs=3, type=int, default=(0, 0, 0))
    p.add_argument("--shape", nargs=3, type=int)
    p.add_argument("--out", required=True)
    p.add_argument("--scratch")
    p.add_argument("--ct-only", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    model, cfg = load_model(args.ckpt, device)
    volume = open_zarr(args.volume, level=args.level)
    print(predict_volume(model, volume, args.out, device=device, side=cfg["side"], stride=cfg["neighbor_stride"],
                         conditioned=not args.ct_only, origin=args.origin, shape=args.shape,
                         scratch=args.scratch, level=args.level))


if __name__ == "__main__":
    main()
