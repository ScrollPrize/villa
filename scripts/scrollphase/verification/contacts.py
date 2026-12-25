"""Recount the archived external_08-x path field, or a full saved CT replay."""

import argparse
import csv
import hashlib
import json
import lzma
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib
import numpy as np
from scipy.ndimage import label, generate_binary_structure, find_objects

here = Path(__file__).resolve().parent
index_hash = "7e868140267beaa9e7843ba4aea4dc1ebea2b2451ca9f7a7e9ec9f22da126751"
cube = 256**3
side = 256**2
stride = cube + 2 * side


def check(expr, reason):
    if not expr:
        raise ValueError(reason)


def h(x):
    return hashlib.sha256(x).hexdigest()


def canonical(x):
    return (json.dumps(x, sort_keys=True, indent=1, allow_nan=False) + "\n").encode()


def fetch(path, key):
    raw = path.read_bytes()
    check(h(raw) == key, path.name)
    return raw


def read_index(release):
    base = release
    data = base / "results/reconnect"
    sub = data / "two-sides"
    packed = fetch(
        data / "partitions.json.zlib",
        "055bebe5fb0db3debb7354b5f02dc849c423f3b3440a98d7b692c464bddb2b37",
    )
    bank = json.loads(zlib.decompress(packed))["nondev"]
    index = json.loads(fetch(here / "paths/index.json", index_hash))
    code = h((base / "src/scrollphase/reconnect.py").read_bytes())
    scores = json.loads(
        fetch(
            sub / "scores.json",
            "7c2bccd4b933a7bf0e5faab62e9dcd31a716357bce6b75d93e2ff751079b26ce",
        )
    )
    check(
        h(canonical(index["registration"])) == scores["commit"], "experiment register"
    )
    pairs = {
        r["pair"]: r
        for r in csv.DictReader(
            fetch(sub / "pairs.csv", scores["pairs"]).decode().splitlines()
        )
    }
    witnesses = {
        (r["pair"], int(r["id"])): r
        for r in csv.DictReader(
            fetch(sub / "witnesses.csv", scores["witnesses"]).decode().splitlines()
        )
    }
    ref = json.loads(fetch(sub / "reference.json", scores["references"]))
    check(
        len(witnesses) == 65
        and len(pairs) == 20
        and set(index["study"])
        == set(pairs)
        == set(ref)
        == set(index["registration"]["records"]),
        "trial set",
    )
    return index, bank, pairs, witnesses, code, ref


def volumes(index, only=None, *, replay=None):
    """Rehydrate the one archived example or consume reconstructed predictions."""
    if replay is None:
        check(only in (None, "external_08-x"), "other pairs require --fields")
        names = ["external_08-x"]
    else:
        names = [only] if only else sorted(index["study"])
    for tag in names:
        d = index["study"][tag]
        if replay is None:
            raw = fetch(
                here / "paths/external_08-x.xz",
                "fe3118870462414fadd1060744631489dd6538e695a879a0acd5f9f14cadc1ba",
            )
        else:
            raw = (replay / (tag + ".xz")).read_bytes()
        dec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64 * 2**20)
        b = dec.decompress(raw, max_length=stride + 1)
        check(len(b) == stride and dec.eof and not dec.unused_data, "length")
        grid = np.frombuffer(b, "u1")
        paths = grid[:cube].reshape(256, 256, 256)
        faces = grid[cube:].reshape(2, 256, 256)
        check(
            h(paths) == d["path"] and list(map(h, faces)) == d["raw_faces"],
            "label field",
        )
        yield tag, d, paths, faces


def check_sides(tag, record, sides, bank, pair):
    doc = record["run"]
    trial = bank["trials"][tag[:-2]]
    m = doc["summary"]
    check(
        doc["origin"] == trial["xyz"]
        and doc["study"]["method"] == "connected26"
        and doc["study"]["initial"] == "individual"
        and not m["new_conflicts"]
        and not m["initial_conflicts"],
        "setup",
    )
    targets = [(s["name"], s["origin"]) for s in doc["assignments"]]
    check(
        [k for k, _ in targets] == [pair["a"], pair["b"]]
        and targets
        in [
            [(bank["tiles"][k]["name"], bank["tiles"][k]["origin"]) for k in p]
            for p in trial["pairs"]
        ],
        "neighbor identity",
    )
    delta = np.eye(3, dtype=int)["xyz".index(tag[-1])] * 256
    for j, (d, side) in enumerate(zip(doc["assignments"], sides)):
        check(
            np.array_equal(np.array(d["origin"]) - doc["origin"], delta * (2 * j - 1)),
            "origin",
        )
        check(
            len(d["labels"]) == len(set(d["labels"].values()))
            and set(np.unique(side)) - {0} <= set(map(int, d["labels"])),
            "label mapping",
        )
    return 2 - "xyz".index(tag[-1])


def verify(release, export=None, exact=False, replay=None):
    index, bank, pairs, witnesses, code, ref = read_index(release)
    results = []
    links = []
    seen = set()
    total = 0
    for tag, info, paths, faces in volumes(index, replay=replay):
        record = info["record"]
        check(
            h(canonical(record)) == index["registration"]["records"][tag]
            and record["tool"] == code,
            "run " + tag,
        )
        axis = check_sides(tag, record, faces, bank, pairs[tag])
        doc = record["run"]
        if exact or export:
            from scrollphase.voxel_io import write_nrrd

            with TemporaryDirectory() as d:
                dest = Path(d) / "continuations.nrrd"
                write_nrrd(dest, paths.astype("<u2"), tuple(doc["origin"]))
                payload = dest.read_bytes()
                if exact:
                    check(
                        h(payload) == doc["outputs"]["continuations.nrrd"],
                        tag + " NRRD bytes",
                    )
                if export:
                    export.mkdir(exist_ok=True, parents=True)
                    with (export / (tag + ".nrrd")).open("xb") as f:
                        f.write(payload)
        counts = np.bincount(paths.ravel())
        actual = set(np.flatnonzero(counts)) - {0}
        cards = doc["witnesses"]
        check(
            {w["id"] for w in cards} == actual
            and len(cards)
            == len(actual)
            == int(pairs[tag]["n"])
            == doc["summary"]["merges"],
            "path list",
        )
        positives = int(counts[1:].sum())
        check(
            positives == doc["summary"]["voxels"] == int(pairs[tag]["path_pred"]),
            "volume",
        )
        total += positives
        bboxes = find_objects(paths)
        for w in cards:
            ident = w["id"]
            check((tag, ident) not in seen, "duplicate")
            seen.add((tag, ident))
            n = int(counts[ident])
            ref_count = sum(v for _, target, v in ref[tag]["path"] if target == ident)
            check(
                n == ref_count == w["volume"] == int(witnesses[tag, ident]["voxels"]),
                "volume identity",
            )
            rect = bboxes[ident - 1]
            check(rect[axis] == slice(0, 256), "span")
            local = paths[rect] == ident
            fields, components = label(local, generate_binary_structure(3, 3))
            check(
                components == 1 and int(np.count_nonzero(fields)) == n,
                "disconnected " + tag,
            )
            del fields
            endpoints = []
            for j in [0, 1]:
                (entry,) = [t for t in w["contacts"] if t["tile"] == j]
                mapping = doc["assignments"][j]
                check(
                    entry["name"] == mapping["name"]
                    and mapping["labels"][str(entry["local"])] == ident,
                    "assignment",
                )
                boundary = np.take(paths, -j, axis=axis)
                contacts = int(
                    np.count_nonzero((boundary == ident) & (faces[j] == entry["local"]))
                )
                check(contacts == entry["count"] and contacts >= 24, "contact")
                endpoints.append(contacts)
            (saved,) = [s for s in record["verified"] if s["id"] == ident]
            check(
                saved == dict(id=ident, reached=n, contacts=endpoints),
                "previous witness",
            )
            print(tag, "path", ident, "contacts", *endpoints, "voxels", n)
            links.extend(endpoints)
            results.append([tag, ident, n, *endpoints])
        print(tag, len(cards), positives, flush=True)
    if replay is None:
        expected = [r for r in json.loads((here / "contacts.json").read_bytes())["records"]
                    if r[0] == "external_08-x"]
        check(sorted(results) == expected and len(results) == 4, "single example")
        return {"records": sorted(results), "paths": len(results), "voxels": total,
                "contacts": len(links), "pairs": 1}
    check(
        seen == set(witnesses) and len(links) == 130 and total == 30060851, "coverage"
    )
    return dict(
        index=index_hash,
        pairs=len(pairs),
        empty=sum(int(p["n"]) == 0 for p in pairs.values()),
        paths=len(results),
        voxels=total,
        contacts=len(links),
        minimum=min(links),
        maximum=max(links),
        contact_voxels=sum(links),
        order=["pair", "id", "voxels", "low_contacts", "high_contacts"],
        records=sorted(results),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, default=here.parent)
    p.add_argument(
        "--exact",
        action="store_true",
        help="Re-encode each NRRD and compare its SHA-256 with the original record",
    )
    p.add_argument(
        "--export",
        type=Path,
        help="Save the continuation fields as 16-bit NRRDs using the original origins",
    )
    p.add_argument(
        "--out", type=Path, help="Write a new result for comparison with contacts.json"
    )
    p.add_argument("--fields", type=Path, help="All 20 fields from tomography.py --fields")
    a = p.parse_args()
    out = verify(a.release, a.export, a.exact, a.fields)
    if a.out:
        with a.out.open("xb") as f:
            f.write(canonical(out))
    elif a.fields:
        check(canonical(out) == (here / "contacts.json").read_bytes(), "contacts")
    print({k: v for k, v in out.items() if k not in ("order", "records")})
