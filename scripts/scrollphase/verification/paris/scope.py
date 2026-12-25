"""Recompute paired identity Dice and export conflicts on two explicit supports.

Use the same guarded joins for each comparison. Derive the region from the
registered origins before omitting the center. No center counts enter a score.
"""

from collections import Counter
import csv
import io
import json
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from rejoin import DATA, HERE, counts, reconnect, records, require


def region(origins, center):
    reached = {center}
    todo = [center]
    while todo:
        origin = origins[todo.pop()]
        for key, point in origins.items():
            if key not in reached:
                step = sorted(abs(u - v) for u, v in zip(origin, point, strict=True))
                if step == [0, 0, 256]:
                    reached.add(key)
                    todo.append(key)
    return reached - {center}


def measure(tiles, table, mapping):
    """Match reference IDs to groups once on the entire requested support."""
    ref, pred, overlap = Counter(), Counter(), Counter()
    conflicts = 0
    for tile in sorted(tiles):
        a, b, c = counts(table, tile, mapping)
        ref.update(a)
        pred.update(b)
        overlap.update(c)
        local = {i for _, i, n in table[tile]["pairs"] if i and n}
        conflicts += len(local) - len(b)
    i = {key: pos for pos, key in enumerate(ref)}
    j = {key: pos for pos, key in enumerate(pred)}
    mass = np.zeros((len(i), len(j)), dtype=np.int64)
    for (label, group), n in overlap.items():
        mass[i[label], j[group]] = n
    matched = int(mass[linear_sum_assignment(mass, maximize=True)].sum())
    return matched, sum(ref.values()) + sum(pred.values()), conflicts


def recount():
    # Run the solver before opening any reference counts.
    assignments = reconnect()
    origins = {k: v["origin"] for k, v in json.loads((HERE / "registered.json").read_bytes()).items()}
    require(len(origins) == len({tuple(p) for p in origins.values()}) == 58, "field")
    table = json.loads((DATA / "drop/accounting.json").read_bytes())
    out = []
    for name, (_, before, after) in sorted(assignments.items()):
        field = set(origins) - {name}
        require(before.keys() == after.keys() and {k for k, _ in before} == field, "survivors")
        for scope, tiles in (("region", region(origins, name)), ("field", field)):
            require(name not in tiles and tiles <= field, "center leakage")
            a, d, x = measure(tiles, table, before)
            b, e, y = measure(tiles, table, after)
            require(d == e and d > 0 and x == y, "support or conflicts")
            out.append(dict(omission=name, scope=scope, tiles=len(tiles),
                            open_matched=a, connected_matched=b, denominator=d,
                            conflicts_before=x, conflicts_after=y))
    return out


def check(out):
    expected = {(r["name"], r["method"]): r for r in records(DATA / "strand/metrics.csv")
                if r["dataset"] == "nondev" and r["category"] == "opposed"}
    for scope in ("region", "field"):
        rows = [r for r in out if r["scope"] == scope]
        sizes = Counter(r["tiles"] for r in rows)
        require(sizes == ({10: 4, 24: 14} if scope == "region" else {57: 18}), "coverage")
        if scope == "region":
            for r in rows:
                for col, method in (("open_matched", "missing"), ("connected_matched", "connected26")):
                    original = expected[r["omission"], method]
                    require(r[col] == int(original["matched"])
                            and r["conflicts_before"] == int(original["conflicts"])
                            and abs(2 * r[col] / r["denominator"] - float(original["dice"])) < 1e-12,
                            "regional comparison")
        else:
            conflicts = [r["conflicts_before"] for r in rows]
            require((min(conflicts), max(conflicts)) == (5, 11), "full-field conflicts")
            print("Starting conflicts across all 57 tiles prevent remapped exports in all 18 trials.")
        before, after = [mean(2 * r[k] / r["denominator"] for r in rows)
                         for k in ("open_matched", "connected_matched")]
        wins = sum(r["open_matched"] < r["connected_matched"] for r in rows)
        ties = sum(r["open_matched"] == r["connected_matched"] for r in rows)
        print(f"{scope}   {before:.5f} -> {after:.5f}   {wins} improvements, {ties} ties")


if __name__ == "__main__":
    rows = recount()
    check(rows)
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    require(data.getvalue().encode() == (HERE / "scope.csv").read_bytes(), "scope.csv")
    print("All 36 rows match the integer counts.")
