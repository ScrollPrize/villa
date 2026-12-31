"""Export additional disconnected charts from one verified trace.

python -m scrollphase.pieces export TRACE CT NEW_FOLDER [--rules corrections.json]
python -m scrollphase.pieces check TRACE CT NEW_FOLDER
"""

from __future__ import annotations

import json
import tempfile
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from . import refine
from .atlas import export, intervals, projection
from .correct import basis, load_inputs, load_json, resolve
from .io import digest
from .partition import paint
from .repairs import audit, repair
from .volume import contents, output_dir, profiles, settings_check, write_json
from .voxel_io import origin_xyz, write_nrrd

FORMAT = "scrollphase/pieces/1"


def relative(vol):
    # Repeat the broad mask of the uncalibrated CT reader exactly.
    lo, hi = np.percentile(vol[::3, ::3, ::3], [1.0, 99.5])
    if hi - lo <= 1:
        raise ValueError("insufficient contrast")
    return (
        nd.gaussian_filter(
            (vol.astype("f") - np.float32(lo)) / np.float32(hi - lo),
            1.25,
            mode="nearest",
        )
        > 0.5
    )


def extend(labels, near, ranks, base, broad, tied):
    """Use a less stringent mask for geometry only. Original decisions take precedence."""
    if (
        near.shape != labels.shape
        or broad.shape != labels.shape
        or broad.dtype != bool
        or tied.shape != ranks.shape
        or tied.dtype != bool
    ):
        raise ValueError("shape")
    support = (labels != 0) | broad
    out = paint(near, support, ranks, base)
    if not np.array_equal(out[labels != 0], labels[labels != 0]):
        raise ValueError("material labels")
    return out, (out > 0) & tied[near]


def dominant(cols, start, stop, shape, amb, axis):
    """Exactly one run of three or more, untouched by optimal ties."""
    run = stop - start + 1
    thick = run >= 3
    n = np.bincount(cols[thick], minlength=int(np.prod(shape)))
    usable = thick & (n[cols] == 1) & (run <= 28)
    if not usable.any() or amb is None:
        return usable
    # Reject the entire interval if even one of its assigned voxels is tied.
    ii = np.flatnonzero(usable)
    q = np.moveaxis(amb, axis, -1)
    for k in range(int(run[ii].max())):
        j = ii[run[ii] > k]
        u, v = np.divmod(cols[j], shape[1])
        usable[j] &= ~q[u, v, start[j] + k]
    return usable


def parts(cells, minimum, additional):
    cc, n = nd.label(cells)
    if not n:
        return
    size = np.bincount(cc.ravel())[1:]
    order = np.argsort(-size, kind="stable")
    if size[order[0]] < minimum:
        return
    for i, k in enumerate(order):
        if i and size[k] < max(minimum, additional):
            break
        yield int(size[k]), cc == k + 1


def material_charts(
    labels, amb, origin, *, step=3, face="mid", minimum=20, limit=32, additional=65
):
    """Choose one projection per sheet. Keep distinct components in distinct meshes."""
    if (
        labels.ndim != 3
        or min(labels.shape) < 8
        or labels.size > 512**3
        or labels.dtype not in (np.uint8, np.uint16)
    ):
        raise ValueError("unsigned label volume")
    if amb is not None and (amb.shape != labels.shape or amb.dtype != bool):
        raise ValueError("ambiguity")
    if not 1 <= limit <= 2048 or minimum < 4 or additional < 4 or step < 1 or step > 16:
        raise ValueError("chart limits")
    origin = origin_xyz(origin)
    if amb is not None and not amb.any():
        amb = None
    sizes = np.bincount(labels.ravel())
    active = set(1 + np.argsort(-sizes[1:], kind="stable")[:limit])
    chosen = {}
    for axis in range(3):
        for code, shape, cols, start, stop, _ in intervals(labels, axis):
            if code not in active or len(cols) < minimum:
                continue
            good = dominant(cols, start, stop, shape, amb, axis)
            if not good.any():
                continue
            grid, cells = projection(
                shape, cols, start, stop, good, step=step, face=face
            )
            cc, n = nd.label(cells)
            if not n:
                continue
            count = int(np.bincount(cc.ravel())[1:].max())
            if count < minimum or (code in chosen and chosen[code][0] >= count):
                continue
            chosen[code] = (count, axis, grid, cells)
    for code, (_, axis, grid, cells) in sorted(
        chosen.items(), key=lambda kv: (-kv[1][0], kv[0])
    ):
        xyz = np.zeros((*grid.shape, 3), "f")
        xyz[..., axis] = grid
        r, c = (j for j in range(3) if j != axis)
        xyz[..., r] = np.arange(len(grid))[:, None] * step
        xyz[..., c] = np.arange(grid.shape[1])[None, :] * step
        xyz = np.ascontiguousarray(xyz[..., ::-1] + np.asarray(origin, "f"))
        for index, (n, mask) in enumerate(parts(cells, minimum, additional)):
            yield code, axis, index, n, xyz, mask


def project(root, labels, amb, vol, origin, opts, additional):
    settings_check(dict(opts, mesh=True))
    folder = Path(root) / "meshes"
    folder.mkdir()
    keep = []
    skip = []
    for code, axis, idx, n, xyz, cells in material_charts(
        labels,
        amb,
        origin,
        step=opts["grid"],
        face=opts["face"],
        minimum=opts["minimum"],
        limit=opts["limit"],
        additional=additional,
    ):
        name = f"sheet-{code:05d}-part-{idx:04d}"
        result = dict(
            code=code, part=idx, cells=n, projection_axis="zyx"[axis], face=opts["face"]
        )
        try:
            mesh = export(
                folder / name,
                xyz,
                cells,
                opts["voxel_um"],
                opts["volume_id"],
                pitch=opts["grid"],
                minimum=opts["minimum"],
            )
        except ValueError as err:
            if (folder / name).exists() or str(err) not in (
                "invalid flattening",
                "increasing distortion",
                "empty mesh",
                "degenerate face",
                "mesh shape",
                "zero direction",
                "shape or empty sheet",
            ):
                raise
            skip.append(dict(**result, reason=str(err)))
            continue
        mesh.pop("seconds", None)
        mesh.update(result)
        if opts["radius"] is not None:
            mesh["profiles"] = profiles(folder / name, vol, origin, opts["radius"])
        keep.append(mesh)
    seen = {q["code"] for q in keep + skip}
    skip.extend(
        dict(code=int(c), reason="below chart size or support limit")
        for c in np.unique(labels)
        if c and int(c) not in seen
    )
    return keep, skip


def build(root, src, rules, additional):
    info, d, labels, vol, idx, weights = src
    origin = d["origin"]
    params = dict(info["settings"], mesh=True)
    settings_check(params)
    rank = d["rank"]
    tied = refine.tied(d)
    base = d["base"]
    if rules is not None:
        eq, points = resolve(d, rules)
        ans = repair(d["problem"], rank, eq, weights)
        audit(d["problem"], rank, eq, weights, ans)
        rank = ans.rank
        tied = refine.lift(d, ans.low != ans.high)
        if "parent" in d:
            tied = tied | (d["parent"]["low"] != d["parent"]["high"])
        base = min(base, int(rank.min()) - 1)
        labels = paint(idx, labels > 0, refine.lift(d, rank), base)
        write_json(root / "equations.json", rules)
    u, amb = extend(labels, idx, refine.lift(d, rank), base, relative(vol), tied)
    write_nrrd(root / "geometry.nrrd", u, origin)
    write_nrrd(root / "auxiliary.nrrd", ((u > 0) & (labels == 0)).astype("u1"), origin)
    meshes, omitted = project(root, u, amb, vol, origin, params, additional)
    return dict(
        format=FORMAT,
        basis=basis(d),
        ct=d["ct"],
        labels=digest(labels),
        base=base,
        settings=params,
        changes=bool(rules),
        additional=additional,
        geometry=digest(u),
        ties=digest(amb),
        material=int((labels > 0).sum()),
        extra_voxels=int(((u > 0) & (labels == 0)).sum()),
        meshes=meshes,
        omitted=omitted,
        area_cm2=sum(m["area_cm2"] for m in meshes),
        files=contents(root),
    )


def summary(path, obj):
    return dict(
        folder=str(path),
        meshes=len(obj["meshes"]),
        extra_meshes=sum(m["part"] > 0 for m in obj["meshes"]),
        sheets=len({m["code"] for m in obj["meshes"]}),
        area_cm2=obj["area_cm2"],
        extra_voxels=obj["extra_voxels"],
    )


def generate(trace, ct, out, *, rules=None, additional=65):
    with output_dir(out) as root:
        obj = build(
            root,
            load_inputs(trace, ct),
            load_json(rules) if rules is not None else None,
            additional,
        )
        write_json(root / "run.json", obj)
    return summary(out, obj)


def check(trace, ct, out):
    root = Path(out)
    obj = load_json(root / "run.json")
    if obj["format"] != FORMAT or obj["files"] != contents(root):
        raise ValueError("missing or altered piece")
    rules = load_json(root / "equations.json") if obj["changes"] else None
    with tempfile.TemporaryDirectory() as d:
        new = build(Path(d), load_inputs(trace, ct), rules, obj["additional"])
        if new != obj:
            raise ValueError("different piece replay")
    return dict(summary(out, obj), verified=True)


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="action", required=True)
    for k in ("export", "check"):
        a = s.add_parser(k)
        a.add_argument("trace", type=Path, help="original trace folder")
        a.add_argument("input", type=Path, help="original CT file")
        a.add_argument("folder", type=Path)
        if k == "export":
            a.add_argument("--rules", type=Path, help="optional saved corrections")
            a.add_argument(
                "--additional",
                type=int,
                default=65,
                help="minimum projected cell count for secondary charts",
            )
    opt = p.parse_args(argv)
    try:
        if opt.action == "export":
            r = generate(
                opt.trace,
                opt.input,
                opt.folder,
                rules=opt.rules,
                additional=opt.additional,
            )
        else:
            r = check(opt.trace, opt.input, opt.folder)
    except (OSError, RuntimeError, ValueError, KeyError) as e:
        p.error(str(e))
    print(json.dumps(r, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
