"""Recompute the scores from frozen partitions and count tables. No model inference or network."""

import csv
import hashlib
import itertools
import json
import math
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

D = Path(__file__).resolve().parent


def ratio(a, b):
    return a / b if b else None


def compare(a, b):
    n = None if b is None or b == "" else float(b)
    if a is None and n is None:
        return
    if a is None or n is None or not math.isclose(a, n, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError((a, b))


def table(rows):
    counts = Counter()
    for i, j, n in rows:
        counts[i, j] += n
    if sum(counts.values()) != 256**3:
        raise ValueError("array support")
    return counts


def counts(rows):
    t, p, x = Counter(), Counter(), Counter()
    for (a, b), n in rows.items():
        if a:
            t[a] += n
        if b:
            p[b] += n
        if a and b:
            x[a, b] += n
    return t, p, x


def assign(rows):
    t, p, x = counts(rows)
    ia, ib = sorted(t), sorted(p)
    if not ia or not ib:
        return {}, 0
    m = np.zeros((len(ia), len(ib)), "i8")
    i = {k: z for z, k in enumerate(ia)}
    j = {k: z for z, k in enumerate(ib)}
    for (a, b), n in x.items():
        m[i[a], j[b]] = n
    u, v = linear_sum_assignment(m, maximize=True)
    return {ib[b]: ia[a] for a, b in zip(u, v) if m[a, b]}, int(m[u, v].sum())


def pairs(x, y):
    return [sum(n * v.get(k, 0) for k, n in u.items()) for u, v in zip(x, y)]


def f1(q):
    return ratio(2 * q[2], q[0] + q[1])


def read(path):
    return json.loads((D / path).read_bytes())


def csvs(path):
    with (D / path).open() as f:
        return list(csv.DictReader(f))


def wide():
    maps = json.loads(zlib.decompress((D / "partitions.json.zlib").read_bytes()))
    data = {k: table(v["pairs"]) for k, v in read("drop/accounting.json").items()}
    records = csvs("strand/metrics.csv")
    for e in records:
        h = maps[e["dataset"]]
        v = h["trials"][e["name"]]
        ids = v["ids"][e["method"]]
        lookup = {
            (h["nodes"][k][0], h["nodes"][k][1]): j + 1
            for k, j in zip(v["use"], ids, strict=True)
        }
        cube = {}
        survey = Counter()
        conflicts = 0
        for k in v["component"]:
            rows = Counter()
            if k == v["removed"]:
                raise ValueError("leakage")
            used = set()
            for (a, b), n in data[h["tiles"][k]["name"]].items():
                rows[a, lookup[k, b] if b else 0] += n
                if b:
                    used.add(b)
            cube[k] = counts(rows)
            survey += rows
            conflicts += len(used) - len(cube[k][1])
        _, n = assign(survey)
        compare(n, e["matched"])
        compare(conflicts, e["conflicts"])
        t, p, x = counts(survey)
        compare(ratio(2 * n, sum(t.values()) + sum(p.values())), e["dice"])
        dist = {tuple(sorted((i, j))) for i, j, k in h["faces"]}
        opp = {tuple(sorted(p)) for p in v["pairs"]}
        totals = {k: [0, 0, 0] for k in ("all", "opposite", "remote")}
        for i, j in itertools.combinations(sorted(cube), 2):
            z = pairs(cube[i], cube[j])
            for key, q in totals.items():
                if (
                    key == "opposite"
                    and (i, j) not in opp
                    or key == "remote"
                    and (i, j) in dist
                ):
                    continue
                for z0 in range(3):
                    q[z0] += z[z0]
        for key, q in totals.items():
            for n, z in zip(q, ("truth", "pred", "tp")):
                compare(n, e[key + "_" + z])
            compare(f1(q), e["f1" if key == "all" else key])
    if len(records) != 975:
        raise ValueError("rows")
    print(
        "Verified",
        len(records),
        "rows scored on surviving tiles in each omission's original face-connected region",
    )
    for s in csvs("strand/summary.csv"):
        ls = [
            t
            for t in records
            if t["method"] == s["method"]
            and t["dataset"] == s["dataset"]
            and s["category"] in ("both", t["category"])
        ]
        compare(len(ls), s["n"])
        for name in ("opposite", "remote", "all"):
            q = [
                sum(int(t[name + "_" + x]) for t in ls) for x in ("truth", "pred", "tp")
            ]
            compare(f1(q), s[name + "_pooled_f1"])
        for key in ("dice", "remote", "opposite"):
            v = [float(x[key]) for x in ls if x[key] != "" and x["change_" + key] != ""]
            compare(ratio(sum(v), len(v)), s[key + "_mean"])
        if s["category"] == "opposed" and s["dataset"] == "nondev":
            print(
                s["method"],
                "n",
                s["n"],
                "mean regional Dice",
                round(float(s["dice_mean"]), 5),
                "pooled opposing F1",
                round(float(s["opposite_pooled_f1"]), 5),
            )


def standalone():
    g = read("two-sides/reference.json")
    totals = Counter()
    s = read("two-sides/scores.json")["summary"]
    for e in csvs("two-sides/pairs.csv"):
        trial = g[e["pair"]]
        a, b, m = map(lambda k: table(trial[k]), ("left", "right", "path"))
        ends = pairs(counts(a), counts(b))
        inside = pairs(counts(m), counts(a + b))
        for tag, q in [("ends", ends), ("center", inside)]:
            compare(f1(q), e[tag + "_f1"])
            for j, k in enumerate(["truth", "pred", "tp"]):
                compare(q[j], e[tag + "_" + k])
                totals[tag + "_" + k] += q[j]
        mapping, _ = assign(a + b)
        n = sum(m[k, v] for v, k in mapping.items())
        compare(n, e["path_frozen"])
        t, p, x = counts(m)
        compare(sum(t.values()), e["path_truth"])
        compare(sum(p.values()), e["path_pred"])
        compare(ratio(n, sum(p.values())), e["path_path_precision"])
        totals.update(tp=n, truth=sum(t.values()), pred=sum(p.values()))
        for scope in ("path", "rank", "automatic"):
            q = table(trial[scope])
            _, c = assign(q)
            t, p, x = counts(q)
            compare(c, e[scope + "_matched"])
            compare(ratio(2 * c, sum(t.values()) + sum(p.values())), e[scope + "_dice"])
    for k in ("ends", "center"):
        compare(f1([totals[k + "_" + v] for v in ("truth", "pred", "tp")]), s[k]["f1"])
    compare(totals["tp"] / totals["pred"], s["path"]["precision"])
    compare(totals["tp"] / totals["truth"], s["path"]["recall"])
    print(
        "Verified",
        len(g),
        "two-neighbor tests,",
        totals["tp"],
        "matched of",
        totals["pred"],
        "proposed voxels",
    )


def verify():
    manifest = D.parents[1] / "SCROLLPHASE.sha256"
    entries = {
        key: h
        for h, key in (
            line.split("  ", 1) for line in manifest.read_text().splitlines()
        )
    }
    names = [
        "partitions.json.zlib",
        "drop/accounting.json",
        "strand/metrics.csv",
        "strand/summary.csv",
        "two-sides/reference.json",
        "two-sides/scores.json",
        "two-sides/pairs.csv",
        "two-sides/witnesses.csv",
    ]
    for name in names:
        p = D / name
        k = p.relative_to(manifest.parent).as_posix()
        if hashlib.sha256(p.read_bytes()).hexdigest() != entries[k]:
            raise ValueError(k)
    print("Verified", len(names), "input digests")


def paths():
    rows = csvs("two-sides/witnesses.csv")
    study = {e["pair"]: e for e in csvs("two-sides/pairs.csv")}
    seen = set()
    same = strict = 0
    for e in rows:
        key = e["pair"], int(e["id"])
        if key in seen or key[0] not in study:
            raise ValueError("path key")
        seen.add(key)
        modes = [int(e[x + "_mode"]) for x in ("left", "center", "right")]
        shares = [float(e[x + "_share"]) for x in ("left", "center", "right")]
        consistent = len(set(modes)) == 1 and modes[0] > 0
        if str(consistent) != e["consistent"]:
            raise ValueError(key)
        same += int(consistent)
        strict += int(consistent and min(shares) > 0.5)
        compare(ratio(int(e["correct"]), int(e["voxels"])), e["precision"])
    for pair, ref in study.items():
        group = [e for e in rows if e["pair"] == pair]
        if len(group) != int(ref["n"]):
            raise ValueError("incomplete paths")
        for key, col in [("voxels", "path_pred"), ("correct", "path_frozen")]:
            compare(sum(int(e[key]) for e in group), ref[col])
    print("Paths", len(rows), "same positive modes", same, "strict majorities", strict)


if __name__ == "__main__":
    verify()
    wide()
    standalone()
    paths()
