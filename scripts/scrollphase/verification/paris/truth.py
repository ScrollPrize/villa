"""Count labeled voxels again, starting with archived historical CT and the public masks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys
import numpy as np
from tomography import (
    Reader,
    check,
    digest,
    encode,
    get,
    here,
    nrrd,
    pt,
    read,
    save,
    segment,
    sha,
    voxel_io,
)

sys.path.insert(0, str(here.parent))
import contacts

inventory = "b987b70ac75bbbc89938386b4e37bb7776170ec0c91f9f28d26af2a47009c89f"
accounting = "cd56c27b13c7e2218659cd56b863bfe47df41cbd3df4272aacad3922ccb38ae2"


def load(entry, kind, sig):
    name = "_".join("%05d" % i for i in reversed(entry["origin"]))
    raw = get(nrrd + name + "/" + name + "_" + kind + ".nrrd", 38000000, sig)
    field, origin = voxel_io.from_nrrd(io.BytesIO(raw), axes="zyx")
    check(
        field.shape == (256,) * 3
        and (origin is None or origin == tuple(entry["origin"])),
        "registration " + name,
    )
    return field, origin is not None, len(raw)


def table(truth, labels):
    check(
        truth.shape == labels.shape == (256,) * 3
        and labels.max() < 2048
        and truth.max() < 32768,
        "bounds",
    )
    # One count for every voxel including either or both background channels.
    k = int(labels.max()) + 1
    pairs = np.bincount((truth.astype("i4") * k + labels).ravel())
    check(pairs.sum() == 256**3, "cube")
    return [[i // k, i % k, int(pairs[i])] for i in np.flatnonzero(pairs).tolist()]


def remap(rows, lut):
    values = Counter()
    for i, j, n in rows:
        values[i, lut[str(j)] if j else 0] += n
    return [[i, j, n] for (i, j), n in sorted(values.items())]


def offsets(archive, scan):
    # Fixed interior samples. Compare unchanged coordinates with every one-voxel shift.
    check(archive.shape == scan.shape == (256,) * 3, "shape")
    y = archive[2:254:4, 2:254:4, 2:254:4].astype("d")
    y -= y.mean()
    scale = np.sqrt(np.sum(y * y))
    results = []
    for z, x, j in np.ndindex(3, 3, 3):
        v = scan[1 + z : 253 + z : 4, 1 + x : 253 + x : 4, 1 + j : 253 + j : 4].astype(
            "d"
        )
        v -= v.mean()
        results.append(
            round(float((v * y).sum() / (scale * np.sqrt((v * v).sum()))), 8)
        )
    return dict(
        samples=y.size,
        at_origin=results[13],
        other=max(results[:13] + results[14:]),
        correlations_zyx=results,
    )


def start(a):
    obj = Reader(a.release)
    index, bank, _, _, _, ref = contacts.read_index(a.release)
    summaries = read(
        a.release / "results/reconnect/drop/accounting.json",
        accounting,
    )
    pins = read(here / "registered.json", inventory)
    check(
        len(pins) == 58 and {e["name"] for e in bank["tiles"]} == set(pins),
        "tile roster",
    )
    cases = defaultdict(list)
    for tag, meta in obj.study.items():
        name = tag[:-2]
        cases[name].append(tag)
        check(
            name == ref[tag]["name"]
            and ref[tag]["automatic"] == summaries[name]["pairs"],
            "center record",
        )
        for side, d in zip(
            ["left", "right"], meta["record"]["run"]["assignments"], strict=True
        ):
            check(
                remap(summaries[d["name"]]["pairs"], d["labels"]) == ref[tag][side],
                "side " + tag,
            )
    for e in bank["tiles"]:
        pin = pins[e["name"]]
        check(
            pin["origin"] == e["origin"] and pin["labels"] == e["sha256"],
            "committed data",
        )
    return obj, index, ref, pins, summaries, cases


def run(a):
    obj, index, ref, pins, summaries, cases = start(a)
    print("Local inputs checked, including all side mappings.", flush=True)
    if a.only:
        check(a.only in pins, "unknown name")
    a.folder.mkdir(exist_ok=True, parents=True)
    selected = sorted(pins, key=lambda k: (k not in cases, k))
    paths = {}
    receipts = {}
    active = [n for n in selected if not a.only or a.only == n]
    for name in active:
        f = a.folder / (name + ".json")
        if a.resume and f.is_file():
            b = f.read_bytes()
            r = json.loads(b)
            check(
                encode(r) == b
                and r["tile"] == pins[name]
                and r["mask"] == summaries[name]["truth"]
                and r["path"] == sorted(cases.get(name, [])),
                "earlier receipt",
            )
            receipts[name] = r
    todo = [n for n in active if n not in receipts]
    if todo:
        check(a.fetch, "pass --fetch to retrieve CT and masks")
        if set(todo) & set(cases):
            check(a.fields or set(todo) & set(cases) == {"external_08"},
                  "use tomography.py --fields first for other centers")
            for tag, _, pred, _ in contacts.volumes(index, replay=a.fields):
                if tag[:-2] in todo:
                    paths[tag] = pred.copy()
            obj.metadata()
    with ThreadPoolExecutor(2) as pool:
        for name in todo:
            entry = pins[name]
            ct, has_o, length = load(entry, "volume", entry["hash"])
            check(digest(ct) == entry["ct"], "CT " + name)
            lab = segment(ct)
            check(digest(lab) == entry["labels"], "segmentation " + name)
            keys = sorted(cases.get(name, []))
            if keys:
                check(
                    entry["origin"] == obj.register["cubes"][name]["origin"],
                    "center origin",
                )
                scan = obj.center(name, pool)
                rank = pt.partition(scan).render()
                check(
                    digest(rank) == obj.register["cubes"][name]["local"], "rank " + name
                )
                align = offsets(ct, scan)
                del scan
            expected = summaries[name]
            truth, has_label_o, size = load(entry, "mask", expected["truth"])
            check(table(truth, lab) == expected["pairs"], "field " + name)
            for tag in keys:
                record = ref[tag]
                check(record["source"] == digest(truth), "reference ID " + name)
                check(
                    table(truth, rank) == record["rank"], "local correspondence " + tag
                )
                check(
                    table(truth, paths.pop(tag)) == record["path"],
                    "path correspondence " + tag,
                )
            rec = dict(
                tile=entry,
                mask=expected["truth"],
                volume_origin=has_o,
                mask_origin=has_label_o,
                ct_bytes=length,
                mask_bytes=size,
                path=keys,
                alignment=align if keys else None,
            )
            save(a.folder / (name + ".json"), encode(rec))
            receipts[name] = rec
            print(
                "recounted",
                name,
                keys,
                (align["at_origin"], align["other"]) if keys else "",
                flush=True,
            )
    if a.only:
        return
    rows = {
        k: v["alignment"] for k, v in receipts.items() if v["alignment"] is not None
    }
    check(len(rows) == 18 and len(receipts) == 58, "study size")
    result = dict(
        inputs={k: sha(encode(t)) for k, t in receipts.items()},
        alignment=rows,
        missing_origins={
            f: [k for k in selected if not receipts[k][f]]
            for f in ("volume_origin", "mask_origin")
        },
        bytes={
            f: sum(v[f] for v in receipts.values()) for f in ("ct_bytes", "mask_bytes")
        },
        pairs=sum(len(t["path"]) for t in receipts.values()),
        voxels=len(receipts) * 256**3,
    )
    save(a.folder / "summary.json", encode(result))
    if a.reference:
        check(encode(result) == a.reference.read_bytes(), "reference")
    print(
        len(todo),
        "recomputed in this invocation",
        len(rows),
        "locations",
        sum(x["at_origin"] > x["other"] for x in rows.values()),
        "with best correlation at zero offset",
        min(x["at_origin"] for x in rows.values()),
        max(x["at_origin"] for x in rows.values()),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--release", type=Path, default=here.parents[1])
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--only")
    p.add_argument("--reference", type=Path)
    p.add_argument("--fields", type=Path, help="Predictions from tomography.py --fields")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
