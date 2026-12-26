"""Group the opposed tests by shared field and quantify sensitivity to omission."""

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
import zlib
from argparse import ArgumentParser
from hashlib import sha256

here = Path(__file__).resolve().parent
src = here.parents[1] / "results/reconnect"
keys = ("opposite_truth", "opposite_pred", "opposite_tp")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def groups():
    blob = (src / "partitions.json.zlib").read_bytes()
    check(
        sha256(blob).hexdigest()
        == "055bebe5fb0db3debb7354b5f02dc849c423f3b3440a98d7b692c464bddb2b37",
        "source",
    )
    d = json.loads(zlib.decompress(blob))["nondev"]
    reach = [{i} for i in range(len(d["tiles"]))]
    for a, b, k in d["faces"]:
        check(
            [t - s for s, t in zip(d["tiles"][a]["origin"], d["tiles"][b]["origin"])]
            == [256 * int(j == k) for j in range(3)],
            "adjacency",
        )
        u = reach[a] | reach[b]
        for i in u:
            reach[i] = u
    result = defaultdict(list)
    for name, v in d["trials"].items():
        r = v["removed"]
        expected = reach[r]
        check(expected == set(v["component"]) | {r}, "shared field")
        if v["pairs"]:
            result[tuple(sorted(expected))].append(name)
    return [
        (sorted(d["tiles"][j]["name"] for j in ns), sorted(names))
        for ns, names in sorted(result.items(), key=lambda item: len(item[0]))
    ]


def pool(items):
    t, p, x = [sum(int(r[k]) for r in items) for k in keys]
    check(0 <= x <= min(t, p), "pair counts")
    return dict(
        cases=len(items),
        positive_cases=sum(int(r[keys[0]]) > 0 for r in items),
        tp=x,
        truth=t,
        proposed=p,
        f1=2 * x / (t + p) if t + p else None,
        dice=statistics.mean(float(r["dice"]) for r in items),
    )


def count(table, ids):
    rows = {k: pool([m[n] for n in ids]) for k, m in table.items()}
    if rows["connected26"]["f1"] is not None and rows["missing"]["f1"] is not None:
        rows["f1_delta"] = rows["connected26"]["f1"] - rows["missing"]["f1"]
    else:
        rows["f1_delta"] = None
    rows["dice_delta"] = rows["connected26"]["dice"] - rows["missing"]["dice"]
    rows["trials"] = ids
    return rows


def analyze():
    fields = groups()
    check(
        len(fields) == 2 and not set(fields[0][0]) & set(fields[1][0]), "field counts"
    )
    ids = sorted(k for _, cases in fields for k in cases)
    check(len(ids) == len(set(ids)) == 18, "test IDs")
    tables = {m: {} for m in ("missing", "connected26", "ct")}
    with (src / "strand/metrics.csv").open() as f:
        for r in csv.DictReader(f):
            if (
                r["dataset"] == "nondev"
                and r["category"] == "opposed"
                and r["method"] in tables
            ):
                a = tables[r["method"]]
                check(r["name"] not in a, "duplicate")
                a[r["name"]] = r
    check(all(sorted(m) == ids for m in tables.values()), "roster")
    whole = count(tables, ids)
    parts = [dict(tiles=tiles, **count(tables, group)) for tiles, group in fields]
    drop = {j: count(tables, [k for k in ids if k != j]) for j in ids}
    return dict(
        pooled=whole,
        fields=parts,
        leave_one={
            k: [min(v[k] for v in drop.values()), max(v[k] for v in drop.values())]
            for k in ("f1_delta", "dice_delta")
        },
        by_omission={
            k: {q: v[q] for q in ("f1_delta", "dice_delta")} for k, v in drop.items()
        },
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = analyze()
    blob = (
        json.dumps(result, allow_nan=False, indent=1, sort_keys=True) + "\n"
    ).encode()
    if a.output:
        with a.output.open("xb") as f:
            f.write(blob)
    else:
        check((here / "dependence.json").read_bytes() == blob, "omission")
    print(
        "fields",
        [
            (
                len(r["tiles"]),
                len(r["trials"]),
                r["missing"]["f1"],
                r["connected26"]["f1"],
                r["dice_delta"],
            )
            for r in result["fields"]
        ],
    )
    print("drop any one", result["leave_one"])
