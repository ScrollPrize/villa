"""Resolve many local sheet IDs into consistent identities across neighboring volumes.

A cube is a coordinate tile, not a separate scan. Input NRRDs must already
share one lattice, voxel spacing, orientation and source scan. No resampling.

python -m scrollphase.stitch join study.json output
python -m scrollphase.stitch check study.json output
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import multicut as mc
from .correct import load_json
from .io import digest
from .volume import contents, output_dir, write_json
from .voxel_io import origin_xyz, read_nrrd, write_nrrd


@dataclass
class Tile:
    name: str
    origin: tuple
    shape: tuple
    ids: list
    counts: list
    faces: dict
    checksum: str


def tile(name, values, origin):
    """Keep interface planes only. Input array ZYX, origin in global XYZ."""
    y = np.asarray(values)
    if (
        not isinstance(name, str)
        or not name.strip()
        or len(name) > 200
        or any(ord(c) < 32 for c in name)
        or y.ndim != 3
        or min(y.shape) < 2
        or y.size > 512**3
        or y.dtype.kind not in "iu"
        or y.min() < 0
        or y.max() > 65535
    ):
        raise ValueError("invalid tile or sheet IDs")
    y = y.astype("<u2", copy=False)
    mass = np.bincount(y.ravel())
    ids = np.flatnonzero(mass[1:]) + 1
    o = origin_xyz(origin)
    if any(a + n > 2**23 for a, n in zip(o, y.shape[::-1])):
        raise ValueError("outside supported coordinates")
    faces = {
        (axis, end): np.take(y, offset, axis=2 - axis)
        for axis in range(3)
        for end, offset in ((-1, 0), (1, -1))
    }
    return Tile(
        name,
        o,
        tuple(y.shape[::-1]),
        ids.tolist(),
        mass[ids].tolist(),
        faces,
        digest(y),
    )


def order(tiles):
    items = sorted(tiles, key=lambda x: x.origin)
    if (
        not items
        or len(items) > 4096
        or len(set(t.name for t in items)) != len(items)
        or len(set(t.origin for t in items)) != len(items)
    ):
        raise ValueError("duplicate or missing tile")
    if sum(len(t.ids) for t in items) > 65535:
        raise ValueError("too many local labels for a uint16 mosaic")
    ref = items[0]
    for t in items:
        if t.shape != ref.shape or any(
            (x - y) % q for x, y, q in zip(t.origin, ref.origin, t.shape)
        ):
            raise ValueError("unaligned tile lattice")
    return items


def neighbors(tiles):
    lookup = {t.origin: i for i, t in enumerate(tiles)}
    for i, t in enumerate(tiles):
        for k in range(3):
            q = list(t.origin)
            q[k] += t.shape[k]
            if tuple(q) in lookup:
                yield i, lookup[tuple(q)], k


def contacts(a, b):
    """One-to-one lattice positions on the two sides. Include unmatched margins."""
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("incompatible faces")
    x = a.ravel().astype("i8")
    y = b.ravel().astype("i8")
    if not (0 <= x.min() <= x.max() <= 65535 and 0 <= y.min() <= y.max() <= 65535):
        raise ValueError("label range")
    m = (x > 0) & (y > 0)
    l, r = np.bincount(x), np.bincount(y)
    u, v = x[m], y[m]
    row, col = np.bincount(u), np.bincount(v)
    code, freq = np.unique((u << 16) + v, return_counts=True)
    for c, n in zip(code.tolist(), freq.tolist()):
        i, j = divmod(c, 65536)
        yield i, j, n, int(l[i]), int(r[j]), int(row[i]), int(col[j])


def reward(m, a, b, r, c):
    """Integer objective and hard minimum support requirements."""
    if m < 24 or 6 * m < r + c or 40 * m < 3 * (a + b):
        return 0
    return (4000 * m * m * m) // ((a + b) * (r + c))


def assemble(tiles):
    """Build a deterministic sparse contact graph in XYZ tile order."""
    items = order(tiles)
    nodes = []
    records = []
    lut = {}
    for i, t in enumerate(items):
        records.append(
            dict(
                name=t.name,
                origin=list(t.origin),
                shape=list(t.shape),
                sha256=t.checksum,
            )
        )
        for u, v in zip(t.ids, t.counts):
            lut[i, u] = len(nodes)
            nodes.append([i, u, v])
    pairs = []
    faces = []
    links = []
    for i, j, k in neighbors(items):
        face = len(faces)
        faces.append([i, j, k])
        a, b = items[i].faces[k, 1], items[j].faces[k, -1]
        for x, y, m, l, h, r, c in contacts(a, b):
            w = reward(m, l, h, r, c)
            u, v = lut[i, x], lut[j, y]
            pairs.append([face, u, v, m, l, h, r, c, w])
            if w:
                links.append((u, v, w))
    info = dict(tiles=records, nodes=nodes, faces=faces, contacts=pairs)
    return info, mc.Problem([n[0] for n in nodes], links)


def blocks(p):
    """Separate independent link components. Exclusions never cross the split."""
    label = p.components(range(len(p.links)))
    chunks = {}
    for e, (a, b, w) in enumerate(p.links):
        n = label[a]
        if n not in chunks:
            chunks[n] = (set(), [])
        nodes, edges = chunks[n]
        nodes.update((a, b))
        edges.append(e)
    for key in sorted(chunks):
        nodes, edges = chunks[key]
        ns = sorted(nodes)
        tab = {u: i for i, u in enumerate(ns)}
        sub = mc.Problem(
            [p.colors[i] for i in ns],
            [(tab[a], tab[b], w) for a, b, w in (p.links[e] for e in edges)],
        )
        yield ns, edges, sub


def _bundle(p, results):
    out = list(range(p.n))
    strong = out.copy()
    n = 0
    proofs = []
    count = 0
    total = 0
    lower = 0
    upper = 0
    kept = []
    for ns, edges, sub in blocks(p):
        rec = next(results, None)
        if rec is None:
            raise ValueError("missing component")
        mc.audit(sub, rec)
        n += 1
        count += rec["branches"]
        total += rec["total"]
        lower += rec["lower"]
        upper += rec["upper"]
        for t, i in enumerate(ns):
            out[i] = ns[rec["group"][t]]
            strong[i] = ns[rec["strong"][t]]
        kept.extend(edges[i] for i in rec["mandatory"])
        proofs.append(rec)
    if next(results, False) is not False:
        raise ValueError("unexpected component")
    if p.loss(out) != upper or p.components(kept) != strong or total != sum(p.weight):
        raise ValueError("mosaic")
    return dict(
        blocks=n,
        branches=count,
        group=out,
        strong=strong,
        mandatory=sorted(kept),
        total=total,
        lower=lower,
        upper=upper,
        gap=upper - lower,
        exact=upper == lower,
        proofs=proofs,
    )


def join(p, *, limit=4096):
    if type(limit) is not int or not 1 <= limit <= 200000:
        raise ValueError("search limit")
    return _bundle(p, (mc.solve(z, limit=limit) for ns, es, z in blocks(p)))


def audit(p, report):
    if (
        not isinstance(report, dict)
        or not isinstance(report.get("proofs"), list)
        or any(not isinstance(z, dict) for z in report["proofs"])
    ):
        raise ValueError("join proof")
    restored = _bundle(p, iter(report["proofs"]))
    if _encode(report) != _encode(restored):
        raise ValueError("joined partition differs from proof")
    return restored["gap"]


def _encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True
    )


def mapping(info, group):
    """Compact the component IDs globally, preserving zero as missing."""
    if len(group) != len(info["nodes"]):
        raise ValueError("number of nodes")
    key = {k: i + 1 for i, k in enumerate(sorted(set(group)))}
    maps = [{} for _ in info["tiles"]]
    for i, (k, value, n) in enumerate(info["nodes"]):
        maps[k][value] = key[group[i]]
    if any(len(set(r.values())) != len(r) for r in maps):
        raise ValueError("tile identity conflict")
    return maps


def remap(values, table):
    x = np.asarray(values)
    if (
        x.ndim != 3
        or not x.size
        or x.dtype.kind not in "iu"
        or x.min() < 0
        or x.max() > 65535
    ):
        raise ValueError("invalid local labels")
    if (
        set(np.unique(x).tolist()) - {0} != set(table)
        or any(type(j) is not int or not 1 <= j <= 65535 for j in table.values())
        or not all(type(k) is int and 1 <= k <= 65535 for k in table)
        or len(set(table.values())) != len(table)
    ):
        raise ValueError("label map")
    lut = np.zeros(int(x.max()) + 1, "u2")
    for k, value in table.items():
        lut[k] = value
    return lut[x]


def _study(path):
    path = Path(path)
    spec = load_json(path)
    if (
        not isinstance(spec, dict)
        or set(spec) != {"format", "volume_id", "voxel_um", "tiles"}
        or spec["format"] != "scrollphase/tiles/1"
    ):
        raise ValueError("tile manifest")
    if (
        not isinstance(spec["volume_id"], str)
        or not spec["volume_id"].strip()
        or type(spec["voxel_um"]) not in (int, float)
        or not 0 < spec["voxel_um"] <= 10000
        or not isinstance(spec["tiles"], list)
        or not 1 <= len(spec["tiles"]) <= 4096
    ):
        raise ValueError("require scan and voxel size")
    root = path.parent.resolve()
    tiles = []
    sources = {}
    for q in spec["tiles"]:
        if (
            not isinstance(q, dict)
            or set(q) != {"name", "path"}
            or not isinstance(q["path"], str)
            or Path(q["path"]).is_absolute()
        ):
            raise ValueError("relative name and path required")
        f = (root / q["path"]).resolve()
        if not f.is_relative_to(root) or not f.is_file():
            raise ValueError("supply local NRRD below manifest directory")
        a, o = read_nrrd(f)
        if o is None:
            raise ValueError("missing tile origin")
        t = tile(q["name"], a, o)
        tiles.append(t)
        sources[t.name] = f
    info, p = assemble(tiles)
    info.update(volume_id=spec["volume_id"], voxel_um=spec["voxel_um"])
    return info, p, sources


def _write(path, info, sources, group, *, verify=False):
    rows = []
    for k, (m, q) in enumerate(zip(mapping(info, group), info["tiles"])):
        y, o = read_nrrd(sources[q["name"]])
        if (
            o != tuple(q["origin"])
            or digest(y.astype("<u2", copy=False)) != q["sha256"]
        ):
            raise ValueError("tile changed while reading")
        out = remap(y, m)
        name = f"labels-{k:04d}.nrrd"
        file = path / name
        if not verify:
            write_nrrd(file, out, o)
        actual, origin = read_nrrd(file)
        if origin != o or not np.array_equal(out, actual):
            raise ValueError("global label export differs")
        rows.append(
            dict(
                name=q["name"],
                file=name,
                origin=list(o),
                mapping=[[i, j] for i, j in m.items()],
                labels=digest(actual),
            )
        )
    return rows


def summary(meta):
    r = meta["proof"]
    h = meta["evidence"]
    return dict(
        tiles=len(h["tiles"]),
        seams=len(h["faces"]),
        nodes=len(h["nodes"]),
        links=sum(row[-1] > 0 for row in h["contacts"]),
        cost=r["upper"],
        gap=r["gap"],
        exact=r["exact"],
        mode=meta["mode"],
        groups=len(set(r[meta["mode"]])),
        mandatory=len(r["mandatory"]),
    )


def generate(manifest, out, *, strong=False, limit=4096):
    with output_dir(out) as root:
        info, p, sources = _study(manifest)
        proof = join(p, limit=limit)
        audit(p, proof)
        mode = "strong" if strong else "group"
        rows = _write(root, info, sources, proof[mode])
        meta = dict(
            format="scrollphase/stitch/1",
            mode=mode,
            evidence=info,
            proof=proof,
            outputs=rows,
            files=contents(root),
        )
        write_json(root / "run.json", meta)
    return summary(meta)


def check(manifest, out):
    root = Path(out)
    meta = load_json(root / "run.json")
    if (
        not isinstance(meta, dict)
        or set(meta) != {"format", "mode", "evidence", "proof", "outputs", "files"}
        or meta["format"] != "scrollphase/stitch/1"
        or meta["mode"] not in ("group", "strong")
        or meta["files"] != contents(root)
    ):
        raise ValueError("inconsistent join files")
    info, p, sources = _study(manifest)
    if _encode(info) != _encode(meta["evidence"]):
        raise ValueError("coordinate or label mismatch")
    audit(p, meta["proof"])
    records = _write(root, info, sources, meta["proof"][meta["mode"]], verify=True)
    if _encode(meta["outputs"]) != _encode(records) or set(meta["files"]) != {
        r["file"] for r in records
    }:
        raise ValueError("global label map")
    return dict(summary(meta), verified=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    for op in ("join", "check"):
        s = sub.add_parser(op)
        s.add_argument("manifest", type=Path)
        s.add_argument("folder", type=Path)
        if op == "join":
            s.add_argument(
                "--strong",
                action="store_true",
                help="retain only connections certified invariant by the root packing",
            )
            s.add_argument(
                "--limit",
                type=int,
                default=4096,
                help="number of proof nodes per connected block",
            )
    a = parser.parse_args(argv)
    try:
        result = (
            check(a.manifest, a.folder)
            if a.op == "check"
            else generate(a.manifest, a.folder, strong=a.strong, limit=a.limit)
        )
    except (KeyError, ValueError, RuntimeError, OSError, TypeError, IndexError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
