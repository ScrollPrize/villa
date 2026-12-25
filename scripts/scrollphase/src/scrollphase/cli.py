"""Fit a registered box of recto evidence and export one tifxyz per sheet."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .anchors import constraints
from .choices import Choices
from .io import digest, read_box, save_sheet
from .phase import Phase, count, grid


def axes(depth):
    # row, column, depth in ZYX. For a positive Y normal visit Z in reverse.
    return {"x": (0, 1, 2), "y": (0, 2, 1), "z": (1, 2, 0)}[depth]


def trace(
    values,
    origin,
    depth,
    layers,
    gap,
    pitch,
    weights,
    reverse=False,
    spread=2,
    threshold=128,
    limit=128,
    margin=None,
    anchors=None,
    graph_out=None,
    replay=None,
):
    if (
        values.ndim != 3
        or values.dtype != np.uint8
        or min(layers, gap, pitch) < 1
        or layers > 1000
        or not 1 <= threshold <= 255
        or len(weights) != 2
        or min(weights) < 0
        or spread < 0
        or limit <= 0
        or (margin is not None and margin < 0)
    ):
        raise ValueError("invalid settings")
    if len(origin) != 3 or not all(type(t) == int and t >= 0 for t in origin):
        raise ValueError("nonnegative integer ZYX origin required")
    if max(s + k for s, k in zip(origin, values.shape)) > 2**24:
        raise ValueError("coordinates exceed exact float32 integer range")
    row, col, normal = axes(depth)
    coords = [np.arange(n) + v for v, n in zip(origin, values.shape)]
    data = values.transpose(row, col, normal)
    # Reverse only the direction the rows are traversed, not the scan itself.
    # The chosen normal affects the tifxyz handedness, not the layer indices.
    flip = (depth == "y") ^ reverse
    m = data[::pitch, ::pitch, :]
    if flip:
        m = m[::-1]
    rr = coords[row][::pitch]
    if flip:
        rr = rr[::-1]
    cc = coords[col][::pitch]
    h, w, d = m.shape
    if min(h, w) < 2 or d < 2 or (layers - 1) * gap >= d:
        raise ValueError("empty chart or infeasible sheet count")
    if m.size > 4_000_000:
        raise ValueError("split the patch or increase the transverse pitch")
    blur = gaussian_filter1d(m.astype("f"), 0.8, axis=2)
    cost = 255 - np.rint(blur).astype(np.int64)
    room = (d - 1 - (layers - 1) * gap) // 2
    edge = min(room, 5)
    base = np.rint(np.linspace(edge, d - 1 - edge, layers)).astype(int)
    if layers == 1:
        base[0] = (d - 1) // 2
    annotations = [] if anchors is None else anchors
    seed, lo, hi = constraints(
        rr,
        cc,
        int(origin[normal]),
        (row, col, normal),
        layers,
        gap,
        d,
        annotations,
        base,
    )
    problem = Phase(cost, layers, gap, grid(seed.shape, weights), lo=lo, hi=hi)
    if replay is None:
        opt, report = problem.solve(seed, limit)
        if not report["certified"]:
            raise RuntimeError("cut budget exhausted, refusing uncertified output")
        choices = Choices.compile(problem, opt)
        low, high = choices.low, choices.high
        report["answers"] = []
    else:
        choices, original, answers = replay
        if digest(values) != original["evidence_sha256"]:
            raise ValueError("evidence has changed since the fit")
        if choices.low.shape != (h, w, layers) or choices.d != d:
            raise ValueError("choice graph shape")
        low, high = choices.resolve(answers)
        report = dict(original, answers=answers)
        for bound in (low, high):
            if problem.value(count(bound, d)) != report["value"]:
                raise ValueError("answers changed the primary cost")
    if graph_out is not None:
        graph_out.append(choices)

    # Use the joint shallowest optimum. Averaging or mixing the endpoints
    # could produce a surface that is not an optimum.
    z = low
    confidence = np.take_along_axis(m, z, axis=2)
    mask = (confidence >= threshold) & (high - low <= spread)
    xyz = np.empty(z.shape + (3,), np.float32)
    xyz[..., 2 - row] = rr[:, None, None]
    xyz[..., 2 - col] = cc[None, :, None]
    xyz[..., 2 - normal] = z + origin[normal]
    if margin is not None:
        # Suppress both endpoints of any edge with a depth jump above the limit.
        for ax in (0, 1):
            bad = abs(np.diff(z, axis=ax)) > margin
            x = np.moveaxis(mask, ax, 0)
            x[1:] &= ~np.moveaxis(bad, ax, 0)
            x[:-1] &= ~np.moveaxis(bad, ax, 0)
    report.update(
        origin_zyx=list(origin),
        depth=depth,
        reverse=bool(reverse),
        pitch=pitch,
        threshold=threshold,
        weights=list(weights),
        max_spread=spread,
        max_jump=margin,
        anchors=annotations,
        evidence_sha256=digest(values),
        shape=list(values.shape),
        optimal_span_histogram=np.bincount((high - low).ravel()).tolist(),
        total=int(mask.size),
        retained=int(mask.sum()),
    )
    return {
        "xyz": xyz,
        "valid": mask,
        "low": low + origin[normal],
        "high": high + origin[normal],
        "score": confidence,
        "score_start": np.take_along_axis(m, choices.low, axis=2),
        "score_deeper": m.reshape(-1, d)[choices.slot // layers, choices.threshold + 1],
    }, report


def run(args):
    out = Path(args.output)
    if out.exists():
        raise FileExistsError("new output folder required")
    image = read_box(args.input, args.box)
    origin = tuple(a + b for a, b in zip(args.box[:3], args.origin))
    anchor_data = (
        [] if args.anchors is None else json.loads(Path(args.anchors).read_text())
    )
    if not isinstance(anchor_data, list):
        raise TypeError("expected JSON list of anchors")
    graphs = []
    data, r = trace(
        image,
        origin,
        args.depth,
        args.layers,
        args.gap,
        args.pitch,
        args.penalty,
        args.reverse,
        args.max_spread,
        args.threshold,
        args.moves,
        args.max_jump,
        anchor_data,
        graphs,
    )
    r["local_box_zyx"] = args.box
    r.update(volume=args.volume_id, voxel_um=args.voxel_um)
    return emit(out, r, data, graphs[0])


def emit(out, r, data, graph):
    from .choices import fingerprint

    if out.exists():
        raise FileExistsError("new output folder required")
    r["graph_id"] = fingerprint(graph, r)
    r["sheets"] = []
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "fit"
        stage.mkdir()
        np.savez_compressed(stage / "fit.npz", **data)
        graph.save(stage / "choices.npz")
        for j in range(r["layers"]):
            q = data["xyz"][:, :, j]
            mask = data["valid"][:, :, j]
            name = f"sheet-{j:03d}"
            if not mask.any():
                r["sheets"].append(
                    {"name": name, "vertices": 0, "quads": 0, "skipped": "unsupported"}
                )
                continue
            r["sheets"].append(
                save_sheet(
                    stage / name, q, mask, r["pitch"], r["voxel_um"], r["volume"]
                )
            )
        (stage / "fit.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
        if out.exists():
            raise FileExistsError("new output folder required")
        stage.rename(out)
    return r


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "input", help="Local uint8 Z,Y,X recto scores as a Zarr v2 array or .npy"
    )
    p.add_argument("output", help="Fresh directory for meshes and diagnostics")
    p.add_argument(
        "--box",
        type=int,
        nargs=6,
        required=True,
        metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"),
        help="Half-open input voxel box",
    )
    p.add_argument(
        "--origin",
        type=int,
        nargs=3,
        default=(0, 0, 0),
        help="World ZYX offset of the input array",
    )
    p.add_argument("--volume-id", required=True)
    p.add_argument("--voxel-um", type=float, required=True)
    p.add_argument(
        "--depth",
        choices=list("xyz"),
        required=True,
        help="Axis crossing every sheet once",
    )
    p.add_argument(
        "--anchors", help="JSON list of exact XYZ constraints on sampled rays"
    )
    p.add_argument(
        "--reverse",
        action="store_true",
        help="Flip exported normals toward decreasing depth",
    )
    p.add_argument("--layers", type=int, required=True)
    p.add_argument(
        "--gap",
        type=int,
        required=True,
        help="Minimum distance along depth rays in voxels",
    )
    p.add_argument(
        "--pitch", type=int, default=8, help="Row and column pitch in voxels"
    )
    p.add_argument(
        "--penalty",
        type=int,
        nargs=2,
        default=(19, 17),
        help="Row and column displacement costs",
    )
    p.add_argument(
        "--max-spread",
        type=int,
        default=2,
        help="Maximum optimal depth range in voxels",
    )
    p.add_argument(
        "--max-jump", type=int, help="Mask ends of larger neighbor jumps in voxels"
    )
    p.add_argument(
        "--threshold",
        type=int,
        default=128,
        help="Minimum raw recto score at retained coordinates",
    )
    p.add_argument("--moves", type=int, default=128)
    return p


def main():
    args = options().parse_args()
    if (
        min(args.origin) < 0
        or not 0 < args.voxel_um < 1e6
        or not args.volume_id.strip()
    ):
        raise ValueError("invalid origin, volume identifier or scale")
    r = run(args)
    print(
        f"Retained {r['retained']:,} of {r['total']:,} vertices across {r['layers']} surfaces"
    )


if __name__ == "__main__":
    main()
