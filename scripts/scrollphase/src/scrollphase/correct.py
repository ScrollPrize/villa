"""Apply or verify a set of operator corrections without replacing a reconstruction.

python -m scrollphase.correct template TRACE rules.json
python -m scrollphase.correct apply TRACE CT rules.json OUTPUT
python -m scrollphase.correct check TRACE CT OUTPUT
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import refine
from .io import digest
from .partition import paint
from .repairs import Repair, audit, repair
from .volume import (
    contents,
    output_dir,
    point_info,
    read_run,
    unwrap,
    verify_input,
    write_json,
)
from .voxel_io import write_nrrd

FORMAT = "scrollphase/corrections/1"
RESULT = "scrollphase/repaired/1"


def basis(data):
    """Bind point identifiers to the matching CT, sparse graph, and label export."""
    p = data["problem"]
    parts = [data["ct"], data["labels"], list(data["origin"]), list(data["shape"])]
    for v in (
        data["frame"].points,
        data["rank"],
        data["low"],
        data["high"],
        p.lo,
        p.hi,
    ):
        parts.append(digest(v))
    if "group" in data:
        parts.append(digest(data["group"]))
    for e in p.edges:
        parts.extend(digest(v) for v in (e.i, e.j, e.m, e.w))
    return hashlib.sha256(
        json.dumps(parts, separators=(",", ":")).encode("ascii")
    ).hexdigest()


def template(data):
    return dict(
        format=FORMAT,
        basis=basis(data),
        ct=data["ct"],
        labels=data["labels"],
        origin_xyz=list(data["origin"]),
        equations=[],
    )


def resolve(data, document):
    check = template(data)
    if (
        not isinstance(document, dict)
        or set(document) != set(check)
        or any(document[k] != v for k, v in check.items() if k != "equations")
    ):
        raise ValueError("instructions are for a different reconstruction")
    actions = document["equations"]
    if not isinstance(actions, list) or not 1 <= len(actions) <= 10000:
        raise ValueError("provide one to 10000 equations")

    def point(k):
        if (
            type(k) is not int
            or not 0 <= k < len(data["extrapolated"])
            or data["extrapolated"][k]
        ):
            raise ValueError("only measured point IDs inside the crop may be picked")
        return refine.index(data, k)

    eq = []
    descriptions = []
    for a in actions:
        if (
            not isinstance(a, dict)
            or set(a) != {"a", "b", "delta"}
            or type(a["delta"]) is not int
        ):
            raise ValueError("each equation needs a, b and integer delta")
        i, j, d = a["a"], a["b"], a["delta"]
        p = point(i)
        q = None if j is None else point(j)
        if p == q and d != 0:
            raise ValueError(
                "both points already share one graph node, use the original measurement graph to split a region"
            )
        eq.append((p, q, d))
        descriptions.append(dict(a=point_info(data, i), b=point_info(data, j), delta=d))
    return eq, descriptions


def footprint(data, nearest, labels):
    """Count assigned material voxels on each node, including inferred centers."""
    if nearest.shape != labels.shape:
        raise ValueError("grid mismatch")
    m = labels > 0
    targets = nearest[m]
    n = len(data["frame"].points)
    if not len(targets) or targets.min() < 0 or targets.max() >= n:
        raise ValueError("assignment range")
    if "group" in data:
        targets = data["group"][targets]
    return np.bincount(targets, minlength=len(data["rank"])).astype("i8")


def volume_maps(data, labels, nearest, edit):
    q = refine.lift(data, edit.rank)
    base = min(data["base"], int(q.min()) - 1)
    out = paint(nearest, labels > 0, q, base)
    live = out > 0
    moved = live & ((out.astype("i4") + base) != (labels.astype("i4") + data["base"]))
    if int(moved.sum()) != edit.stats["weight"] or not np.array_equal(live, labels > 0):
        raise RuntimeError("changed material count disagrees with the graph")
    amb = refine.lift(data, edit.low != edit.high)
    if "parent" in data:
        prior = data["parent"]
        amb = amb | (prior["low"] != prior["high"])
    tied = live & amb[nearest]
    return out, base, moved, tied


def load_json(path):
    if Path(path).stat().st_size > 32000000:
        raise ValueError("record too large")

    def unique(items):
        d = {}
        for k, v in items:
            if k in d:
                raise ValueError("duplicate field")
            d[k] = v
        return d

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def load_inputs(path, source):
    record, data, labels, _ = read_run(path)
    vol, nearest = verify_input(record, data, source)
    weights = footprint(data, nearest, labels)
    return record, data, labels, vol, nearest, weights


_FIELDS = ("rank", "low", "high", "flow", "reduced_rank", "reduced_low", "reduced_high")


def certificate(file, edit):
    with Path(file).open("xb") as f:
        np.savez_compressed(f, **{k: getattr(edit, k) for k in _FIELDS})


def decode(file, stats):
    with np.load(file, allow_pickle=False) as f:
        return Repair(**{k: f[k] for k in _FIELDS}, stats=stats)


def render(folder, source, edit, export):
    record, data, labels, vol, nearest, _ = source
    out, base, changed, ties = volume_maps(data, labels, nearest, edit)
    for filename, values in [
        ("labels", out),
        ("changed", changed.astype("u1")),
        ("ties", ties.astype("u1")),
    ]:
        write_nrrd(folder / (filename + ".nrrd"), values, data["origin"])
    opts = dict(record["settings"])
    opts["mesh"] = opts["mesh"] and export
    results, skipped = unwrap(folder, out, ties, vol, data["origin"], opts)
    for m in results:
        m.pop("seconds", None)
    return dict(
        base=base,
        settings=opts,
        shift=base - data["base"],
        changed_voxels=int(changed.sum()),
        material_voxels=int((labels > 0).sum()),
        tied_voxels=int(ties.sum()),
        moved_observations=int(refine.lift(data, edit.rank != data["rank"]).sum()),
        labels=digest(out),
        changed=digest(changed),
        ties=digest(ties),
        meshes=results,
        omitted=skipped,
        area_cm2=sum(m["area_cm2"] for m in results),
    )


def summary(info, folder):
    stats = info["optimization"]
    view = info["reconstruction"]
    return dict(
        output=str(folder),
        initial_cost=stats["base"],
        new_cost=stats["cost"],
        changed_voxels=view["changed_voxels"],
        changed_observations=view["moved_observations"],
        material_voxels=view["material_voxels"],
        tied_voxels=view["tied_voxels"],
        base=view["base"],
        area_cm2=view["area_cm2"],
        meshes=len(view["meshes"]),
        equations=len(info["points"]),
    )


def apply(args):
    document = load_json(args.rules)
    with output_dir(args.out) as folder:
        src = load_inputs(args.trace, args.input)
        record, data, labels, vol, nearest, weights = src
        eq, points = resolve(data, document)
        edit = repair(data["problem"], data["rank"], eq, weights)
        if edit.stats["cost"] < data["energy"]:
            raise RuntimeError("improved a verified optimum")
        write_json(folder / "equations.json", document)
        certificate(folder / "correction.npz", edit)
        restored = decode(folder / "correction.npz", edit.stats)
        audit(data["problem"], data["rank"], eq, weights, restored)
        results = render(folder, src, restored, not args.no_mesh)
        files = contents(folder)
        info = dict(
            format=RESULT,
            basis=basis(data),
            points=points,
            optimization=edit.stats,
            reconstruction=results,
            files=files,
        )
        write_json(folder / "run.json", info)
    return summary(info, args.out)


def check(args):
    folder = Path(args.out)
    meta = load_json(folder / "run.json")
    if meta["format"] != RESULT or meta["files"] != contents(folder):
        raise ValueError("missing or changed correction file")
    src = load_inputs(args.trace, args.input)
    data = src[1]
    eq, points = resolve(data, load_json(folder / "equations.json"))
    if points != meta["points"] or meta["basis"] != basis(data):
        raise ValueError("inconsistent corrections or point positions")
    edit = decode(folder / "correction.npz", meta["optimization"])
    cost = audit(data["problem"], data["rank"], eq, src[-1], edit)
    if cost < data["energy"]:
        raise ValueError("inconsistent primary optimum")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        results = render(root, src, edit, meta["reconstruction"]["settings"]["mesh"])
        files = {
            k: v
            for k, v in meta["files"].items()
            if k not in ("equations.json", "correction.npz")
        }
        if results != meta["reconstruction"] or contents(root) != files:
            raise ValueError("replay differs from stored corrected volume")
    return dict(summary(meta, folder), verified=True)


def create(args):
    data = read_run(args.trace)[1]
    write_json(args.out, template(data))
    return dict(
        output=str(args.out),
        basis=basis(data),
        graph="regions" if "group" in data else "observations",
    )


def parser():
    p = ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="command", required=True)
    t = s.add_parser(
        "template", help="create a run-specific empty corrections document"
    )
    t.add_argument("trace", type=Path)
    t.add_argument("out", type=Path)
    t.set_defaults(fn=create)
    for key, fn in [("apply", apply), ("check", check)]:
        a = s.add_parser(key)
        a.add_argument(
            "trace", type=Path, help="original scrollphase-volume trace folder"
        )
        a.add_argument("input", type=Path, help="original local CT source")
        if key == "apply":
            a.add_argument("rules", type=Path, help="saved JSON corrections")
            a.add_argument(
                "--no-mesh", action="store_true", help="render only NRRD files"
            )
        a.add_argument(
            "out",
            type=Path,
            help="new folder" if key == "apply" else "correction folder",
        )
        a.set_defaults(fn=fn)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        result = args.fn(args)
    except (OSError, RuntimeError, ValueError, KeyError) as e:
        p.error(str(e))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
