"""Reconnect measured sheet IDs across one unannotated CT box.

python -m scrollphase.reconnect propose study.json result
python -m scrollphase.reconnect check study.json result

The exported gap volume contains only paths between distinct neighboring
tiles. Numbers are global proposal IDs. All original files remain untouched.
"""

from __future__ import annotations

import json
import tempfile
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import bridge, continuity, gap, relay, stitch, strand
from .correct import load_json
from .io import digest
from .partition import partition
from .volume import contents, output_dir, write_json
from .voxel_io import read_nrrd, write_nrrd

INPUT = "scrollphase/gap/1"
OUTPUT = "scrollphase/reconnection/1"


def _local(folder, name):
    if not isinstance(name, str) or Path(name).is_absolute():
        raise ValueError("relative NRRD path required")
    path = (folder / name).resolve()
    if (
        not path.is_relative_to(folder)
        or not path.is_file()
        or path.suffix.lower() != ".nrrd"
    ):
        raise ValueError("use a local NRRD below the study folder")
    return path


def _image(folder, name, origin=None, shape=None):
    a, o = read_nrrd(_local(folder, name))
    if (
        o is None
        or (origin is not None and o != origin)
        or (shape is not None and shape != a.shape[::-1])
    ):
        raise ValueError("check the NRRD origin and shape")
    return a, o


def _read(path):
    d = load_json(path)
    if (
        not isinstance(d, dict)
        or set(d)
        != {"format", "volume_id", "voxel_um", "gap", "tiles", "initial", "method"}
        or d["format"] != INPUT
    ):
        raise ValueError("invalid gap manifest")
    if (
        not isinstance(d["volume_id"], str)
        or not d["volume_id"].strip()
        or type(d["voxel_um"]) not in (int, float)
        or not 0 < d["voxel_um"] <= 10000
        or d["method"] not in ("connected26", "connected6", "rank")
        or d["initial"] not in ("individual", "shared", "given", "qualified", "gated")
        or not isinstance(d["tiles"], list)
        or not 2 <= len(d["tiles"]) <= 4096
    ):
        raise ValueError("invalid study settings")
    folder = Path(path).resolve().parent
    ct, o = _image(folder, d["gap"])
    if min(ct.shape) < 8 or any(t + n > 2**23 for t, n in zip(o, ct.shape[::-1])):
        raise ValueError("CT dimensions")
    tiles = []
    sources = {}
    extra = {"gated": {"ct"}, "given": {"groups"}}.get(d["initial"], set())
    for row in d["tiles"]:
        if not isinstance(row, dict) or set(row) != {"name", "labels"} | extra:
            raise ValueError("invalid tile row")
        a, x = _image(folder, row["labels"], shape=ct.shape[::-1])
        tile = stitch.tile(row["name"], a, x)
        if not tile.ids:
            raise ValueError("a measured tile must contain at least one label")
        if d["initial"] == "given":
            z = row["groups"]
            if (
                not isinstance(z, dict)
                or set(z) != {str(i) for i in tile.ids}
                or any(type(u) != int or not 1 <= u <= 2**31 - 1 for u in z.values())
            ):
                raise ValueError(
                    "groups must map every nonzero local ID to a positive integer"
                )
        tiles.append(tile)
        sources[tile.name] = row
    ordered = stitch.order(tiles)
    colors, borders = gap.borders(ordered, o, ct.shape[::-1])
    if len(borders) < 2:
        raise ValueError("two or more adjacent tiles are required")
    return d, folder, ct, o, ordered, sources, colors, borders


def _gate(info, items, read):
    """Gate surviving faces with an independent midpoint reconstruction."""
    lookup = {(i, x): j for j, (i, x, n) in enumerate(info["nodes"])}
    observations = []
    details = []
    for i, j, k in info["faces"]:
        left, right = items[i], items[j]
        a, ba = read(left)
        b, bb = read(right)
        vol, origin = bridge.shifted(a, b, left.origin, right.origin, k)
        _, levels, receipt = next(bridge.projections(vol))
        x, y = bridge.compare(ba, bb, levels, k)

        def table(rows, side):
            result = {}
            for t, l, n in rows:
                if l:
                    result.setdefault(l, {})[1 + lookup[side, t]] = n
            return result

        by = {
            (lookup[i, u], lookup[j, v]): (m, bool(stitch.reward(m, cl, cr, l, r)))
            for u, v, m, cl, cr, l, r in stitch.contacts(
                left.faces[k, 1], right.faces[k, -1]
            )
        }
        z = bridge.transport(table(x, i), table(y, j), vol.shape[2 - k] // 2)
        z = {(u - 1, v - 1): count for (u, v), count in z.items()}
        observations.append(continuity.candidates(by, z))
        details.append(dict(origin=origin, receipt=receipt, axis=k, tiles=[i, j]))
    solution = continuity.connect(info["nodes"], observations, "gated")
    return solution["ids"], dict(boxes=details, accepted=solution["joins"])


def initial(d, items, info, sources, root):
    choice = d["initial"]
    hashes = {}
    if choice == "individual":
        return list(range(len(info["nodes"]))), {}
    if choice in ("shared", "given"):
        ids = [
            code if choice == "shared" else sources[items[t].name]["groups"][str(code)]
            for t, code, n in info["nodes"]
        ]
        return relay.canonical(ids), {}
    if choice == "qualified":
        rows = [[] for f in info["faces"]]
        for f, u, v, n, s, t, r, c, w in info["contacts"]:
            if w:
                rows[f].append((u, v, {"overlap": n}))
        solution = continuity.connect(info["nodes"], rows, "overlap")
        return solution["ids"], dict(accepted=solution["joins"])

    def read(t):
        row = sources[t.name]
        a, _ = _image(root, row["ct"], t.origin, t.shape)
        code = digest(a)
        if hashes.setdefault(t.name, code) != code:
            raise ValueError("CT changed during evaluation")
        lab, _ = _image(root, row["labels"], t.origin, t.shape)
        if digest(lab.astype("<u2", copy=False)) != t.checksum:
            raise ValueError("labels changed")
        return a, lab

    for t in items:
        read(t)
    ids, meta = _gate(info, items, read)
    return ids, dict(meta, ct=hashes)


def _supported(ranks, result, groups, info):
    """Export only segments that touch at least two assigned measured sides."""
    used = defaultdict(dict)
    seen = defaultdict(set)
    occupied = {}
    for record in result["reports"]:
        for a, b, count in record["used"]:
            if b < len(groups) or a >= len(groups):
                raise ValueError("unexpected continuation")
            gid = groups[a]
            if occupied.setdefault(b, gid) != gid:
                raise ValueError("witness identity")
    for a, b, count in result["links"]:
        if b not in occupied or occupied[b] != groups[a]:
            continue
        tile, local, _ = info["nodes"][a]
        seen[b].add(tile)
        used[b][a] = dict(
            name=info["tiles"][tile]["name"], tile=tile, local=local, count=count
        )
    marks = np.zeros_like(ranks)
    witnesses = []
    for b, gid in sorted(occupied.items()):
        if len(seen[b]) < 2:
            continue
        v = b - len(groups)
        if "neighbors" in result:
            rank, part = result["components"][v]
            field, sl = strand.recover(ranks, rank, part, result["neighbors"])
        else:
            rank = result["local"][v]
            part = None
            field, sl = ranks == rank, np.s_[:, :, :]
        if np.any(marks[sl][field] != 0):
            raise ArithmeticError("overlap")
        marks[sl][field] = gid
        witnesses.append(
            dict(
                id=gid,
                rank=rank,
                part=part,
                volume=int(field.sum()),
                contacts=list(used[b].values()),
            )
        )
    if sum(w["volume"] for w in witnesses) != np.count_nonzero(marks):
        raise ArithmeticError("support")
    return marks, witnesses


def propose(spec, dest):
    with output_dir(dest) as out:
        d, folder, ct, o, tiles, sources, colors, borders = _read(spec)
        info, _ = stitch.assemble(tiles)
        groups, base = initial(d, tiles, info, sources, folder)
        trace = partition(ct)
        ranks = trace.render()
        item = stitch.tile("gap", ranks, o)
        mode = d["method"]
        if mode == "rank":
            report = gap.connect(colors, groups, borders, item)
        else:
            report = strand.connect(
                colors,
                groups,
                borders,
                item,
                ranks,
                neighbors=26 if mode == "connected26" else 6,
            )
        ids = report["ids"]
        if report["initial"] != report["collisions"]:
            raise ArithmeticError("added a collision")
        compact = {v: k + 1 for k, v in enumerate(sorted(set(ids)))}
        if len(compact) > 65535:
            raise ValueError("too many distinct output IDs")
        merged = [compact[u] for u in ids]
        marks, witnesses = _supported(ranks, report, merged, info)
        write_nrrd(out / "continuations.nrrd", marks, o)
        write_nrrd(out / "local-ranks.nrrd", ranks, o)
        write_json(
            out / "evidence.json",
            dict(order=info, base=base, before=groups, result=report),
        )
        table = []
        # Conflicted components can be inspected. Never collapse measured IDs in a tile.
        export = report["initial"] == 0
        if export:
            maps = stitch.mapping(info, ids)
        for idx, tile in enumerate(tiles):
            mapping = {
                v: merged[j] for j, (i, v, n) in enumerate(info["nodes"]) if i == idx
            }
            filename = None
            if export:
                if maps[idx] != mapping:
                    raise ArithmeticError("compact labels")
                a, _ = _image(
                    folder, sources[tile.name]["labels"], tile.origin, tile.shape
                )
                if digest(a.astype("<u2", copy=False)) != tile.checksum:
                    raise ValueError("source changed")
                filename = f"tile-{idx:04d}.nrrd"
                write_nrrd(out / filename, stitch.remap(a, mapping), tile.origin)
            table.append(
                dict(name=tile.name, origin=tile.origin, file=filename, labels=mapping)
            )
        stats = dict(
            merges=report["merges"],
            initial_conflicts=report["initial"],
            new_conflicts=report["collisions"] - report["initial"],
            extensions=len(witnesses),
            voxels=int(np.count_nonzero(marks)),
            exported_tiles=export,
            connected=mode != "rank",
        )
        write_json(
            out / "run.json",
            dict(
                format=OUTPUT,
                study=d,
                origin=o,
                ct=digest(ct),
                rank=digest(trace.rank),
                flow=digest(trace.flow),
                shape_xyz=item.shape,
                summary=stats,
                assignments=table,
                witnesses=witnesses,
                outputs=contents(out),
            ),
        )
    return stats


def check(spec, dest):
    """Replay segmentation, matching, collision guard, witness selection and outputs."""
    path = Path(dest)
    rec = load_json(path / "run.json")
    if rec.get("format") != OUTPUT or contents(path) != rec.get("outputs"):
        raise ValueError("result files changed")
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td) / "replay"
        report = propose(spec, folder)
        if rec != load_json(folder / "run.json"):
            raise ValueError("result replay changed")
    return report


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["propose", "check"])
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = (propose if args.mode == "propose" else check)(args.study, args.output)
    except (
        ValueError,
        TypeError,
        RuntimeError,
        ArithmeticError,
        OSError,
        KeyError,
    ) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
