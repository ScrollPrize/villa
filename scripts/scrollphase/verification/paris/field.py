"""Regenerate the missing-block baseline and physical paths on all 18 opposed omissions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path

from scrollphase import bridge, continuity, gap, stitch, strand
from tomography import (
    Reader,
    check,
    digest,
    encode,
    here,
    pt,
    read,
    save,
    segment,
    sha,
    voxel_io,
)
from truth import contacts, inventory, load


def project(i, j, axis, tiles, arrays, lookup):
    left, right = tiles[i], tiles[j]
    a, p = arrays[i]
    b, q = arrays[j]
    volume, origin = bridge.shifted(a, b, left.origin, right.origin, axis)
    _, ranks, rec = next(bridge.projections(volume))
    x, y = bridge.compare(p, q, ranks, axis)

    def tabulate(rows, k):
        out = {}
        for u, r, n in rows:
            if r:
                out.setdefault(r, {})[u] = n
        return out

    weights = bridge.transport(
        tabulate(x, i), tabulate(y, j), volume.shape[2 - axis] // 2
    )
    values = {(lookup[i, u], lookup[j, v]): w for (u, v), w in weights.items()}
    return values, dict(origin=list(origin), receipt=rec)


def observed(info, pins, cache):
    tiles = []
    arrays = {}
    by_face = {}
    rec = {}
    lookup = {(i, j): k for k, (i, j, _) in enumerate(info["nodes"])}
    history = {i: [] for i in range(len(info["tiles"]))}
    last = {i: i for i in history}
    for f, (i, j, k) in enumerate(info["faces"]):
        check(i < j, "origin order")
        history[j].append((f, i, k))
        last[i] = max(last[i], j)
    for j, t in enumerate(info["tiles"]):
        k = t["name"]
        pin = pins[k]
        path = cache / (k + ".nrrd") if cache else None
        if path and path.is_file():
            b = path.read_bytes()
            check(sha(b) == pin["hash"], "cached CT")
            a, o = voxel_io.from_nrrd(io.BytesIO(b), axes="zyx")
            check(o is None or o == tuple(pin["origin"]), "registered origin")
            del b
        else:
            a = load(pin, "volume", pin["hash"])[0]
        check(digest(a) == pin["ct"], "measured input " + k)
        p = segment(a)
        check(digest(p) == pin["labels"] == t["sha256"], "automatic " + k)
        arrays[j] = (a, p)
        tiles.append(stitch.tile(k, p, pin["origin"]))
        for f, i, axis in history[j]:
            by_face[f], rec[str(f)] = project(i, j, axis, tiles, arrays, lookup)
        for u in [i for i in arrays if last[i] == j]:
            del arrays[u]
        print("reconstructed", j + 1, k, len(by_face), "interfaces", flush=True)
    return tiles, by_face, rec


def baseline(bank, tiles, projected):
    h, _ = stitch.assemble(tiles)
    for name in ["tiles", "faces", "nodes"]:
        check(h[name] == bank[name], "3D labels " + name)
    curves = []
    for f, (i, j, k) in enumerate(h["faces"]):
        raw = {
            (u, v): (m, bool(w))
            for row, u, v, m, _, _, _, _, w in h["contacts"]
            if f == row
        }
        curves.append(continuity.candidates(raw, projected[f]))
    return h, curves


def replay(h, curves, v, tiles, name, labels):
    r = v["removed"]
    check(tiles[r].name == name and tuple(v["xyz"]) == tiles[r].origin, "target")
    use = [k for k, (t, u, m) in enumerate(h["nodes"]) if t != r]
    check(use == v["use"], "node order")
    reindex = {n: j for j, n in enumerate(use)}
    kept = [[t - int(t > r), u, m] for t, u, m in h["nodes"] if t != r]
    # Drop every interface incident on the hidden tile. The surviving evidence
    # for one face depends only on its two adjacent volumes.
    rows = []
    for (i, j, k), records in zip(h["faces"], curves, strict=True):
        if r in (i, j):
            continue
        rows.append([(reindex[u], reindex[w], *rest) for u, w, *rest in records])
    grouped = continuity.connect(kept, rows, "gated")["ids"]
    check(grouped == v["ids"]["missing"], "surviving groups " + name)
    colors, near = gap.borders(tiles[:r] + tiles[r + 1 :], tiles[r].origin, (256,) * 3)
    check(
        colors == [t for t, u, m in kept]
        and sorted(t.index + (t.index >= r) for t in near) == sorted(v["neighbors"]),
        "visible neighbors",
    )
    missed = stitch.tile("gap", labels, tiles[r].origin)
    all_ids = {
        "missing": grouped,
        "ct": gap.connect(colors, grouped, near, missed)["ids"],
    }
    for n in (6, 26):
        trial = strand.connect(colors, grouped, near, missed, labels, neighbors=n)
        if n == 26:
            import json
            recorded = json.loads((here / "contacts.json").read_bytes())
            check(trial["legs"] == recorded[name], "measured contacts " + name)
        all_ids["connected" + str(n)] = trial["ids"]
    for key, ids in all_ids.items():
        check(ids == v["ids"][key], name + " " + key)
    return dict(
        survivors=len(kept),
        neighbors=len(near),
        assignment={k: sha(encode(v)) for k, v in all_ids.items()},
        ranks=missed.checksum,
    )


def run(a):
    obj = Reader(a.release)
    _, bank, *_ = contacts.read_index(a.release)
    pins = read(here / "registered.json", inventory)
    check(a.fetch, "pass --fetch to retrieve CT")
    obj.metadata()
    tiles, projected, recs = observed(bank, pins, a.cache)
    h, curves = baseline(bank, tiles, projected)
    check(
        len(pins) == len(tiles) == 58 and len(h["faces"]) == len(projected) == 52,
        "interfaces",
    )
    tests = {name: v for name, v in bank["trials"].items() if v["pairs"]}
    check(set(tests) == set(obj.register["cubes"]), "opposed cases")
    result = {}
    with ThreadPoolExecutor(2) as pool:
        for name, v in sorted(tests.items()):
            ranks = pt.partition(obj.center(name, pool)).render()
            check(digest(ranks) == obj.register["cubes"][name]["local"], "gap ranks")
            result[name] = replay(h, curves, v, tiles, name, ranks)
            print(
                name,
                result[name]["survivors"],
                "assignments for each of four methods",
                flush=True,
            )
    doc = encode(
        dict(blocks=len(tiles), nodes=len(h["nodes"]), faces=recs, omissions=result)
    )
    if a.reference:
        check(a.reference.read_bytes() == doc, "results changed")
    save(a.output, doc)
    print(
        "verified",
        len(tests),
        "opposed omissions",
        sum(r["survivors"] for r in result.values()),
        "surviving IDs per method",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument(
        "--cache",
        type=Path,
        help="Optional local historical CT files named by case with the .nrrd extension",
    )
    p.add_argument("--release", default=here.parents[1], type=Path)
    p.add_argument("--fetch", action="store_true")
    run(p.parse_args())
