"""Audit the retrospective transition count with the Python standard library."""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import gzip

ROOT = Path(__file__).resolve().parent / "evidence"
KINDS = ("absent", "unknown", "other", "detached", "strict")


def require(ok, key):
    if not ok:
        raise ValueError(key)


def read(name):
    with gzip.open(ROOT / (name + ".csv.gz"), "rt", encoding="utf8") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["case"], int(r["corner"])


def counts(rows, choice):
    c = Counter()
    for r in rows:
        c[choice(r)] += int(r["sites"])
    return c


def verify(rows, subjects=None):
    reference = read("starts")
    expected = {
        key(r)
        for r in reference
        if r["status"] == "assigned" and (subjects is None or r["case"] in subjects)
    }
    result = defaultdict(list)
    for r in rows:
        require(int(r["sites"]) > 0 and int(r["flag"]) in (0, 1), "range")
        require(r["before"] in KINDS and r["after"] in KINDS, "class")
        require(not int(r["flag"]) or r["before"] != "absent", "no ordinary vertex")
        result[key(r)].append(r)
    require(set(result) == expected and expected, "missing starts")
    grades = {
        (key(r), r["method"]): r
        for r in read("scores")
        if r["radius"] == "64" and r["triangles"] == "0"
    }
    reviews = {key(r): r for r in read("review")}
    for k, group in result.items():
        require(
            len({(int(x["flag"]), x["before"], x["after"]) for x in group})
            == len(group),
            "duplicate",
        )
        for side, method in (("before", "ct"), ("after", "order")):
            ref = grades[k, method]
            c = counts(group, lambda r: r[side])
            goal = Counter(
                strict=int(ref["strict"]),
                other=int(ref["other"]),
                unknown=int(ref["unknown"]),
                absent=int(ref["total"]) - int(ref["accepted"]),
                detached=int(ref["right"]) - int(ref["strict"]),
            )
            require(c.total() == 3096 and c == goal, (k, method, c, goal))
        marked = [x for x in group if int(x["flag"])]
        a = counts(marked, lambda r: r["before"])
        require(a.total() == int(reviews[k]["reviewed"]), (k, "budget"))
        for tier in KINDS[1:]:
            require(a[tier] == int(reviews[k]["order_" + tier]), (k, tier))
    return result


def show(rows):
    print("Old vs new", *KINDS)
    matrix = counts(rows, lambda x: (x["before"], x["after"]))
    for before in KINDS:
        print(before, *(matrix[before, x] for x in KINDS))
    print(
        "new other from elsewhere",
        sum(matrix[x, "other"] for x in KINDS if x != "other"),
    )
    print("old other leaving", sum(matrix["other", x] for x in KINDS if x != "other"))


def main():
    rows = read("transitions")
    result = verify(rows)
    print(
        "Reconciled",
        len(result),
        "paired starts and",
        sum(int(x["sites"]) for x in rows),
        "rays",
    )
    show(rows)
    print("Flagged only")
    show([r for r in rows if int(r["flag"])])
    print("Cubes where other increased")
    with (ROOT / "cubes.csv").open() as f:
        for x in csv.DictReader(f):
            if int(x["order_delta_other"]) <= 0:
                continue
            z = [q for q in rows if q["case"] == x["case"]]
            more = [q for q in z if q["after"] == "other" and q["before"] != "other"]
            print(
                x["case"],
                x["order_delta_other"],
                "new from",
                dict(counts(more, lambda q: q["before"])),
            )
    print("Ray comparison complete")


if __name__ == "__main__":
    main()
