"""Regenerate every correction, inspection decision and interval without raw data."""

import argparse
from pathlib import Path
import json
from .. import tally as t

HERE = Path(__file__).resolve().parent
METHODS = ("path", "quality", "outer")
PARTS = ("section", "points")
OUT = ("other", "strict", "unknown", "detached")
GROUPS = ("all", "quiet", "flagged")


def numeric(path, assigned, keys):
    rows = t.read(path)
    t.require(
        [(r["case"], int(r["corner"])) for r in rows] == assigned, path.name + " cases"
    )
    need = {"case", "corner", *keys}
    values = {}
    for k, r in zip(assigned, rows, strict=True):
        t.require(set(r) == need, path.name + " columns")
        nums = {j: int(r[j]) for j in keys}
        t.require(min(nums.values()) >= 0, "negative count")
        values[k] = nums
    return values


def verify(before, after, action, ct):
    amount = before["reviewed"]
    remaining = ct["accepted"] - amount
    t.require(remaining == action["available"], "unmarked count")
    t.require(action["reordered"] <= min(amount, remaining), "exchanged set")
    for field in t.COUNTS:
        if not field.startswith("quality_"):
            t.require(before[field] == after[field], "changed historic rule " + field)
    t.require(
        sum(after["quality_" + k] for k in OUT) == amount, "unequal quality budget"
    )
    change = sum(abs(after["quality_" + k] - before["quality_" + k]) for k in OUT)
    t.require(change <= 2 * action["reordered"], "replacement count")
    limit = {**ct, "detached": ct["right"] - ct["strict"]}
    for k in OUT:
        t.require(0 <= after["quality_" + k] <= limit[k], "quality category")
    for m in METHODS:
        for part in PARTS:
            prefix = m + "_" + part + "_"
            seen = action[prefix + "seen"]
            t.require(sum(action[prefix + k] for k in OUT) == seen, "class support")
            if part == "section":
                t.require(
                    bool(seen) == bool(remaining) and seen <= min(remaining, 65),
                    "row coverage",
                )
            else:
                t.require(seen == min(remaining, 32), "point cap")
            for k in OUT:
                t.require(
                    0 <= action[prefix + k] <= limit[k] - before["order_" + k],
                    "eligible class",
                )


def inspect(bank, assigned, scores, old, actions):
    by_group = {
        "all": assigned,
        "quiet": [i for i in assigned if not old[i]["reviewed"]],
        "flagged": [i for i in assigned if old[i]["reviewed"]],
    }
    full = []
    results = {}

    def news(k):
        return scores[k, "ct", 64, 0]["other"] - old[k]["order_other"]

    for group, select in by_group.items():
        for m in METHODS:
            for part in PARTS:
                prefix = m + "_" + part + "_"

                def count(k, cat):
                    return actions[k][prefix + cat]

                r = dict(
                    group=group,
                    review=m,
                    unit=part,
                    starts=len(select),
                    eligible=sum(bool(actions[k]["available"]) for k in select),
                    with_misses=sum(news(k) > 0 for k in select),
                    available=sum(actions[k]["available"] for k in select),
                    missed=sum(news(k) for k in select),
                    exposed=sum(count(k, "other") > 0 for k in select),
                    added=sum(
                        count(k, "other") > 0 and old[k]["order_other"] == 0
                        for k in select
                    ),
                    **{
                        cat: sum(count(k, cat) for k in select)
                        for cat in ("seen", *OUT)
                    },
                )
                full.append(r)
                results[group, m, part] = r
    intervals = []
    contrasts = [
        (g, m, part, key)
        for g in GROUPS
        for m in METHODS[1:]
        for part in PARTS
        for key in ("exposed", "other", "strict")
    ]
    groups = {k: [] for k in bank}
    for k in assigned:
        groups[k[0]].append(k)

    def diff(case, g, m, part, key):
        def value(k, method):
            cat = "other" if key == "exposed" else key
            v = actions[k][method + "_" + part + "_" + cat]
            return int(v > 0) if key == "exposed" else v

        return sum(
            value(k, "path") - value(k, m)
            for k in groups[case]
            if g == "all" or (g == "quiet") == bool(old[k]["reviewed"] == 0)
        )

    values = [[diff(c, *args) for args in contrasts] for c in bank]
    for (g, m, part, key), row in zip(contrasts, t.intervals(values), strict=True):
        t.require(
            row["delta"] == results[g, "path", part][key] - results[g, m, part][key],
            "partition sum",
        )
        intervals.append(dict(group=g, control=m, unit=part, measure=key, **row))
    passed = all(
        results[g, "path", "section"]["exposed"] > results[g, m, "section"]["exposed"]
        for g in ("all", "quiet")
        for m in METHODS[1:]
    ) and all(
        results["all", "path", "section"]["other"]
        >= results["all", m, "section"]["other"]
        for m in METHODS[1:]
    )
    return full, intervals, passed


def output(dest, name, rows):
    data = t.table(rows)
    if dest is not None:
        with (dest / name).open("xb") as f:
            f.write(data)
    else:
        t.require((HERE / name).read_bytes() == data, "changed " + name)


def main(source=HERE, target=None):
    print("Verified inputs", t.hashes(HERE / "FIXED.sha256"))
    if target:
        t.require(not target.resolve().is_relative_to(t.ROOT), "external outputs only")
        target.mkdir(parents=True, exist_ok=False)
    bank = {
        k: v
        for k, v in sorted(
            json.loads((t.ROOT / "study/inputs.json").read_text()).items()
        )
        if v["group"] != "development"
    }
    a, per, scores, old, n = t.audit(t.DATA, bank)
    t.require(
        len(bank) == 58 and len(a) == 462 and n == {"assigned": 462, "no seed": 2},
        "roster",
    )
    fixed = numeric(source / "corrected.csv.gz", a, t.COUNTS)
    cols = ["available", "reordered"] + [
        m + "_" + unit + "_" + cat
        for m in METHODS
        for unit in PARTS
        for cat in ("seen", *OUT)
    ]
    actions = numeric(source / "actions.csv.gz", a, cols)
    for k in a:
        verify(old[k], fixed[k], actions[k], scores[k, "ct", 64, 0])
    cube, totals, flags, _ = t.summaries(bank, a, per, scores, fixed)
    t.require(
        t.table(totals) == (t.DATA / "totals.csv").read_bytes(), "geometry changed"
    )
    intervals = t.compare_cubes(cube, bank)
    for r in t.read(t.DATA / "differences.csv"):
        if r["control"] != "quality":
            t.require(
                any({k: str(v) for k, v in row.items()} == r for row in intervals),
                "historic interval",
            )
    full, paired, passed = inspect(bank, a, scores, old, actions)
    for name, rows in [
        ("flags", flags),
        ("differences", intervals),
        ("cases", cube),
        ("inspection", full),
        ("paired", paired),
    ]:
        output(target, name + ".csv", rows)
    print(
        "Starts with different vertices, exchanged sites",
        sum(actions[k]["reordered"] > 0 for k in a),
        sum(actions[k]["reordered"] for k in a),
    )
    for rule in t.RULES:
        key = rule + "_other"
        print(rule, "other, strict, starts exposing an error")
        for source_name, table in (("historical", old), ("planned", fixed)):
            print(
                source_name,
                sum(table[k][key] for k in a),
                sum(table[k][rule + "_strict"] for k in a),
                sum(table[k][key] > 0 for k in a),
            )
    ok = all(
        flags[0]["other"] > r["other"] and flags[0]["strict"] <= r["strict"]
        for r in flags[1:3]
    )
    for r in full:
        print(
            *(
                r[k]
                for k in (
                    "group",
                    "review",
                    "unit",
                    "starts",
                    "with_misses",
                    "exposed",
                    "added",
                    "seen",
                    "other",
                    "strict",
                )
            )
        )
    print("Corrected review criterion", ok)
    print("One section criterion", passed)
    print("Recount complete")
    return ok, passed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=HERE)
    ap.add_argument("--write", type=Path)
    args = ap.parse_args()
    main(args.source, args.write)
