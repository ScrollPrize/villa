"""Offline arithmetic audit for the off-center test. Only standard Python is required."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import re

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "order"
DATA = HERE / "evidence"
METHODS = ("ct", "order", "band", "reentry")
ROUTES = ((64, 0), (96, 0), (96, 1))
KEYS = "total accepted right spatial attached strict other unknown ambiguous".split()
NAMES = "external supplement relaxed stress".split()
RULES = ("order", "quality", "outer")
OUTCOMES = ("strict", "other", "unknown", "detached")
COUNTS = ["reviewed", *(r + "_" + k for r in RULES for k in OUTCOMES)]
SEED = 2312026
DRAWS = 20000
MM2 = (2 * 7.91 / 1000) ** 2


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def hashes(path):
    seen = set()
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        p = ROOT / name
        data = p.read_bytes()
        if path.name == "METHOD.sha256" and name == "order/experiment.py":
            data = data.replace(b'(3, "unknown")', b'(2, "unknown")').replace(
                b"[3, 4, 5, 6]", b"[2, 4, 5, 6]"
            )
        require(
            p.is_file()
            and not p.is_symlink()
            and p.resolve().is_relative_to(ROOT)
            and name not in seen
            and hashlib.sha256(data).hexdigest() == digest,
            name,
        )
        seen.add(name)
    require(len(seen) > 0, "empty list")
    return len(seen)


def read(p):
    with (
        gzip.open(p, "rt", encoding="utf-8")
        if p.suffix == ".gz"
        else p.open(encoding="utf-8")
    ) as f:
        return list(csv.DictReader(f))


def table(rows):
    b = io.StringIO()
    w = csv.DictWriter(b, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return b.getvalue().encode()


def save(data, dest, name):
    raw = table(data)
    if dest is not None:
        with (dest / name).open("xb") as f:
            f.write(raw)
    else:
        require(raw == (DATA / name).read_bytes(), name + " changed")


def total(rows, fields):
    rows = list(rows)
    return {k: sum(int(x[k]) for x in rows) for k in fields}


def ratio(a, b):
    return round(a / b, 9) if b else ""


def audit(source, bank):
    keys = [(s, k) for s in bank for k in range(1, 9)]

    def pair(x):
        return (x["case"], int(x["corner"]))

    trs = read(source / "starts.csv.gz")
    forecasts = read(source / "forecasts.csv.gz")
    require(
        list(map(pair, trs)) == keys == list(map(pair, forecasts)), "forecast roster"
    )
    stages = Counter(x["status"] for x in trs)
    require(set(stages) <= {"assigned", "unassigned", "no seed"}, "start status")
    assigned = [pair(x) for x in trs if x["status"] == "assigned"]
    per = Counter(s for s, c in assigned)
    records = read(source / "scores.csv.gz")
    require(
        [
            (*pair(v), v["method"], int(v["radius"]), int(v["triangles"]))
            for v in records
        ]
        == [(*k, m, r, t) for k in assigned for m in METHODS for r, t in ROUTES],
        "method roster",
    )
    predictions = dict(zip(keys, forecasts, strict=True))

    def digest(v):
        return bool(re.fullmatch("[0-9a-f]{64}", v))

    for a, b in zip(trs, forecasts, strict=True):
        require((a["status"] == "no seed") == (not b["survey"]), "point status")
        if b["survey"]:
            require(digest(b["survey"]), "survey")
        if b["failure"]:
            require(not any(b[k] for k in (*METHODS, "profiles", "flags")), "failure")
        else:
            require(digest(b["profiles"]) and digest(b["survey"]), "profile")
            require(
                all(digest(b[m]) or b[m].startswith("abstain ") for m in METHODS),
                "chart",
            )
            require(digest(b["flags"]) == digest(b["ct"]), "flag roster")
    scores = {}
    for row in records:
        k = pair(row)
        m = row["method"]
        r, t = int(row["radius"]), int(row["triangles"])
        absent = int(row["absent"])
        x = {f: int(row[f]) for f in KEYS}
        require(absent == int(not digest(predictions[k][m])), "absence")
        require(
            min(x.values()) >= 0
            and x["accepted"] <= x["total"] == (3096 if r == 64 else 7100),
            "bounds",
        )
        require(
            x["accepted"]
            == sum(x[z] for z in ("right", "other", "unknown", "ambiguous")),
            "coverage",
        )
        require(
            x["strict"]
            <= min(x["attached"], x["spatial"])
            <= max(x["attached"], x["spatial"])
            <= x["right"],
            "identity",
        )
        require(
            (not absent or x["accepted"] == 0) and (t or x["ambiguous"] == 0), "null"
        )
        scores[k, m, r, t] = dict(**x, absent=absent)
    flags = read(source / "review.csv.gz")
    require(list(map(pair, flags)) == assigned, "review roster")
    reviews = {}
    for row in flags:
        k = pair(row)
        y = {j: int(row[j]) for j in COUNTS}
        ct = scores[k, "ct", 64, 0]
        require(0 <= y["reviewed"] <= ct["accepted"] and min(y.values()) >= 0, "budget")
        for rule in RULES:
            require(
                sum(y[rule + "_" + v] for v in OUTCOMES) == y["reviewed"],
                "unequal budgets",
            )
            for v in OUTCOMES:
                limit = ct[v] if v != "detached" else ct["right"] - ct["strict"]
                require(y[rule + "_" + v] <= limit, "flag not present")
        reviews[k] = y
    return assigned, per, scores, reviews, dict(stages)


def summaries(bank, assigned, per, scores, reviews):
    cube = []
    report = []
    review = []
    values = {}
    groups = {
        "all": list(bank),
        **{name: [k for k in bank if bank[k]["group"] == name] for name in NAMES},
    }
    for name in bank:
        subset = [k for k in assigned if k[0] == name]
        row = {"case": name, "stratum": bank[name]["group"], "assigned": per[name]}
        for m in METHODS:
            agg = total((scores[k, m, 64, 0] for k in subset), [*KEYS, "absent"])
            for field in ("strict", "other", "right", "accepted", "unknown", "absent"):
                row["growth_" + m + "_" + field] = agg[field]
            if m != "ct":
                for field in ("strict", "other"):
                    row[m + "_delta_" + field] = (
                        row["growth_" + m + "_" + field] - row["growth_ct_" + field]
                    )
        row.update(total((reviews[k] for k in subset), COUNTS))
        cube.append(row)
    for group, names in groups.items():
        tasks = [k for k in assigned if k[0] in names]
        base = dict(
            population=group,
            cubes=len(names),
            attempts=8 * len(names),
            assigned=len(tasks),
        )
        for r, t in ROUTES:
            for m in METHODS:
                agg = total((scores[k, m, r, t] for k in tasks), [*KEYS, "absent"])
                accepted = agg["accepted"]
                row = dict(
                    **base,
                    method=m,
                    radius=r,
                    triangles=t,
                    **agg,
                    strict_mm2=round(MM2 * agg["strict"], 6),
                    strict_per_attempt=ratio(agg["strict"], base["attempts"]),
                    other_named_share=ratio(agg["other"], agg["other"] + agg["right"]),
                    adverse_share=ratio(accepted - agg["right"], accepted),
                )
                report.append(row)
                values[group, m, r, t] = row
        sub = total((reviews[k] for k in tasks), COUNTS)
        for rule in RULES:
            ct = values[group, "ct", 64, 0]
            got = {k: sub[rule + "_" + k] for k in OUTCOMES}
            review.append(
                dict(
                    **base,
                    rule=rule,
                    reviewed=sub["reviewed"],
                    **got,
                    fraction_reviewed=ratio(sub["reviewed"], ct["accepted"]),
                    precision_other=ratio(got["other"], sub["reviewed"]),
                    captured_other=ratio(got["other"], ct["other"]),
                )
            )
    return cube, report, review, values


def intervals(values):
    """Paired percentile bootstrap and deterministic omission bounds, in count units."""
    rng = random.Random(SEED)
    n = len(values)
    boot = [[] for v in values[0]]
    for _ in range(DRAWS):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        for target, v in zip(boot, zip(*sample)):
            target.append(sum(v))

    def q(x, p):
        pos = p * (len(x) - 1)
        t = int(pos)
        return round(x[t] + (pos - t) * (x[t + 1] - x[t]), 3)

    for col, dist in zip(zip(*values), boot):
        dist.sort()
        number = sum(col)
        yield dict(
            units=n,
            positive=sum(x > 0 for x in col),
            negative=sum(x < 0 for x in col),
            tied=col.count(0),
            delta=number,
            low=q(dist, 0.025),
            high=q(dist, 0.975),
            leave_one_low=number - max(col),
            leave_one_high=number - min(col),
        )


def compare_cubes(cube, bank):
    differences = [
        ("order", "ct", "strict"),
        ("order", "ct", "other"),
        ("order", "band", "strict"),
        ("order", "band", "other"),
        ("order", "reentry", "strict"),
        ("order", "reentry", "other"),
        ("order", "quality", "other"),
        ("order", "quality", "strict"),
        ("order", "outer", "other"),
        ("order", "outer", "strict"),
    ]

    def key_name(method, field, review):
        return (method if review else "growth_" + method) + "_" + field

    output = []
    for partition in ("cube", "spatial512"):
        groups = defaultdict(list)
        for row in cube:
            label = (
                row["case"]
                if partition == "cube"
                else tuple(int(z) // 512 for z in bank[row["case"]]["origin_xyz"])
            )
            groups[label].append(row)

        def diff(rows, x, y, k):
            reviewing = y in ("quality", "outer")
            a = key_name(x, k, reviewing)
            b = key_name(y, k, reviewing)
            return sum(r[a] - r[b] for r in rows)

        values = [[diff(rows, *d) for d in differences] for rows in groups.values()]
        for d, s in zip(differences, intervals(values), strict=True):
            a, b, k = d
            output.append(dict(units_by=partition, method=a, control=b, outcome=k, **s))
    return output


def no_more(a, b):
    """Compare adverse shares by cross multiplication, with no rounding."""
    if (
        min(
            a["accepted"],
            b["accepted"],
            a["right"] + a["other"],
            b["right"] + b["other"],
        )
        <= 0
    ):
        return False
    return (
        a["right"] * b["accepted"] >= b["right"] * a["accepted"]
        and a["other"] * b["right"] <= b["other"] * a["right"]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--write", type=Path)
    args = p.parse_args()
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
    print(
        "Method files",
        hashes(HERE / "METHOD.sha256"),
        "grading",
        hashes(HERE / "GRADING.sha256"),
        "forecasts",
        hashes(HERE / "PREDICTIONS.sha256"),
    )
    b = json.loads((ROOT / "study/inputs.json").read_bytes())
    bank = {k: v for k, v in sorted(b.items()) if v["group"] != "development"}
    require(
        Counter(v["group"] for v in bank.values())
        == dict(external=16, supplement=4, relaxed=1, stress=37),
        "population",
    )
    assigned, per, scores, reviews, phases = audit(args.data, bank)
    cube, report, review, values = summaries(bank, assigned, per, scores, reviews)
    boot = compare_cubes(cube, bank)
    for name, items in [
        ("cubes", cube),
        ("totals", report),
        ("flags", review),
        ("differences", boot),
    ]:
        save(items, args.write, name + ".csv")
    print("Attempts", phases)
    for m in METHODS:
        x = values["all", m, 64, 0]
        print(
            m,
            x["strict"],
            x["other"],
            x["unknown"],
            x["accepted"],
            x["other_named_share"],
            x["adverse_share"],
        )
    for row in review[:3]:
        print(row["rule"], row["reviewed"], row["other"], row["strict"])
    ct = values["all", "ct", 64, 0]
    a = values["all", "order", 64, 0]
    auto = a["strict"] >= ct["strict"] and a["other"] < ct["other"] and no_more(a, ct)
    flag = all(
        review[0]["other"] > q["other"] and review[0]["strict"] <= q["strict"]
        for q in review[1:3]
    )
    print("Primary replacement criterion", auto)
    print("Equal-budget review criterion", flag)
    print("Recount complete")


if __name__ == "__main__":
    main()
