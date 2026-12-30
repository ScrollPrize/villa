"""Recompute all headline geometry totals, paired outcomes, budgets and failure lists.
Only the Python standard library is needed. The separate replay runs the actual fitter.
"""

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path
import re

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
METHODS = "guided repair auto center_v1 center bit inverted pin minus2 plus2 center_minus2 center_plus2 center_bit coarse half_step".split()
COUNT = {"dev": 48, "fresh": 127, "control": 12, "additional": 54}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def text(table):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    return f.getvalue().encode()


def document(path):
    return json.loads(path.read_bytes())


def data():
    groups = defaultdict(dict)
    for folder in ("dev", "new", "extension"):
        section = EVIDENCE / folder
        records = document(section / "locked.json")
        table = {x["case"]: {"lock": x} for x in records}
        check(len(table) == len(records), "duplicate lock")
        for row in read(section / "counts.csv"):
            r = table[row["case"]]
            name = row["method"]
            check(name in METHODS and name not in r, "unexpected or duplicate method")
            check(
                all(
                    row[k] == r["lock"][k]
                    for k in ("case", "cohort", "scroll", "winding")
                ),
                "case differs",
            )
            for k in ("within3", "over10", "euclidean3", "n"):
                row[k] = int(row[k])
            check(
                row["n"] == 4096
                and 0
                <= row["euclidean3"]
                <= row["within3"]
                <= 4096 - row["over10"]
                <= 4096,
                "different denominators",
            )
            for k in ("sum_square", "maximum"):
                row[k] = float(row[k])
                check(math.isfinite(row[k]) and row[k] >= 0, "invalid distance")
            check(re.fullmatch("[0-9a-f]{64}", row["output"]), "invalid mesh hash")
            r[name] = row
        for key, r in table.items():
            check(set(r) == set(METHODS + ["lock"]), "missing method")
            for method in METHODS:
                if r[method]["refused"]:
                    base = "repair" if method in ("center_v1", "auto") else "auto"
                    check(
                        r[method]["output"] == r[base]["output"],
                        "refusal changed geometry",
                    )
            group = r["lock"]["cohort"]
            check(key not in groups[group], "duplicate cohort case")
            groups[group][key] = r
    check({g: len(v) for g, v in groups.items()} == COUNT, "incomplete cohorts")
    rows = read(EVIDENCE.parent / "verification/sources/primary-coverage.csv")
    check(
        Counter(r["status"] for r in rows)
        == {"covered": 127, "overlap": 40, "absent": 569},
        "selection mismatch",
    )
    check(
        set(groups["fresh"])
        == {
            "-".join([r["chart"], r["row"], r["col"]])
            for r in rows
            if r["status"] == "covered"
        },
        "primary roster",
    )
    absent = document(EVIDENCE / "extension/excluded.json")
    check(
        len(absent) == 77
        and {r["case"] for r in absent}
        == {f"PHerc0841-{num:03d}" for num in range(13, 132)}
        - groups["additional"].keys(),
        "extension exclusion mismatch",
    )
    return groups


def total(rows, m, f):
    return sum(r[m][f] for r in rows.values())


def results(groups):
    summary = []
    paired = []
    risks = []
    changes = []
    sensitivity = []
    for group, rows in groups.items():
        names = sorted(
            {(r["lock"]["scroll"], r["lock"]["winding"]) for r in rows.values()}
        )
        parts = [("all", "all", rows)]
        for scroll, w in names:
            parts.append(
                (
                    scroll,
                    w,
                    {
                        k: v
                        for k, v in rows.items()
                        if v["lock"]["scroll"] == scroll and v["lock"]["winding"] == w
                    },
                )
            )
        for scroll, wind, rr in parts:
            n = len(rr) * 4096
            info = dict(
                cohort=group, scroll=scroll, winding=wind, regions=len(rr), knots=n
            )
            for method in METHODS:
                a, b, c = [
                    total(rr, method, key)
                    for key in ("within3", "over10", "euclidean3")
                ]
                summary.append(
                    dict(
                        **info,
                        method=method,
                        within3=a,
                        percent=f"{100 * a / n:.4f}",
                        over10=b,
                        euclidean3=c,
                        rms=f"{math.sqrt(total(rr, method, 'sum_square') / n):.6f}",
                        maximum=f"{max(r[method]['maximum'] for r in rr.values()):.6f}",
                        refused=sum(bool(r[method]["refused"]) for r in rr.values()),
                    )
                )
                for base in ("repair", "auto", "center"):
                    if method == base:
                        continue
                    row = dict(**info, method=method, against=base)
                    for score, sign, tag in (
                        ("within3", 1, "gain"),
                        ("over10", -1, "prevented"),
                    ):
                        d = {
                            k: sign * (r[method][score] - r[base][score])
                            for k, r in rr.items()
                        }
                        most = max(sorted(d), key=d.get)
                        row.update(
                            {
                                tag: sum(d.values()),
                                tag + "_wins": sum(v > 0 for v in d.values()),
                                tag + "_ties": sum(v == 0 for v in d.values()),
                                tag + "_losses": sum(v < 0 for v in d.values()),
                                tag + "_largest": most,
                                tag + "_omit_best": sum(d.values()) - d[most],
                                tag + "_omit_worst": sum(d.values()) - min(d.values()),
                            }
                        )
                    paired.append(row)
            for score in ("within3", "over10"):
                a, b, c = (total(rr, m, score) for m in ("bit", "inverted", "auto"))
                sensitivity.append(
                    dict(
                        **info,
                        metric=score,
                        correct_bit=a,
                        reversed_bit=b,
                        automatic=c,
                        equal_at_p="undefined"
                        if a == b
                        else f"{(c - b) / (a - b):.8f}",
                        higher_p_helps=(a > b if score == "within3" else a < b),
                    )
                )
        for metric in ("priority", "plate_max"):
            keys = sorted(rows, key=lambda k: (-rows[k]["lock"][metric], k))[
                : math.ceil(len(rows) / 4)
            ]
            for m in ("bit", "pin", "center", "half_step"):
                item = dict(cohort=group, ranking=metric, review=m, budget=len(keys))
                for k in ("within3", "over10"):
                    item[k] = sum(
                        r[m if u in keys else "auto"][k] for u, r in rows.items()
                    )
                risks.append({**item, "chosen": " ".join(keys)})
        for key, r in sorted(rows.items()):
            item = dict(
                cohort=group,
                case=key,
                winding=r["lock"]["winding"],
                pin_voxels=r["pin"]["voxels"],
                fallback=r["pin"]["refused"],
            )
            for mode in ("repair", "auto", "pin", "half_step", "center", "bit"):
                item[mode + "_within3"] = r[mode]["within3"]
                item[mode + "_over10"] = r[mode]["over10"]
            item["pin_minus_repair"] = r["pin"]["within3"] - r["repair"]["within3"]
            item["severe_prevented"] = r["repair"]["over10"] - r["pin"]["over10"]
            changes.append(item)
    return {
        "scores": summary,
        "paired": paired,
        "budget": risks,
        "sign": sensitivity,
        "regions": changes,
    }


def supports():
    rows = document(EVIDENCE / "support/counts.json")
    check(len(rows) == 65, "support roster")
    readkeys = set()
    for key, d in rows.items():
        b = d["bound"]
        e = d["sampling"]
        y = e["counts"]
        check(
            len(y) == 97 and b["case"] == key and e["index"] == b["location"],
            "location",
        )
        check(
            b["min_unresolved"]
            == b["neither"] + min(b["must_decrease"], b["must_increase"]),
            "bound",
        )
        check(
            b["neither"]
            <= b["anchor_no"]
            == e["unreachable"]
            <= min(y)
            == b["anchor_best"]
            <= b["current"]
            == y[48],
            "step counts",
        )
        check(0 <= b["min_unresolved"] <= min(y) <= 4096, "lower bound exceeded")
        readkeys.update(d["ct"])
    check(
        readkeys == set(document(EVIDENCE / "support/ct.json")["sha256"]) - {".zarray"},
        "CT inventory",
    )
    return len(rows), sum(x["bound"]["min_unresolved"] for x in rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="create a separate summary folder")
    args = parser.parse_args()
    groups = data()
    tables = results(groups)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        filename = name + ".csv"
        if args.write:
            (args.write / filename).write_bytes(text(rows))
        else:
            check(
                text(rows) == (EVIDENCE / "summary" / filename).read_bytes(),
                "changed " + name,
            )
    print("Primary PHerc. 1447    127 artificial omissions    520,192 knots")
    print(
        "Method        within 3        %    over 10   Euclid 3     RMS      max  refused"
    )
    for row in tables["scores"]:
        if row["cohort"] == "fresh" and row["winding"] == "all":
            print(
                "{method:<14} {within3:>7,} {percent:>8} {over10:>10,} {euclidean3:>10,} {rms:>8.5} {maximum:>8.5} {refused:>5}".format(
                    **row
                )
            )
    count = sum(map(len, groups.values()))
    print(
        f"PASS   {count} scored regions   {15 * count:,} rows   77 additional exclusions"
    )
    n, minimum = supports()
    print(
        f"PASS   {n} support regions   at least {minimum} points below the per-patch CT cutoff"
    )


if __name__ == "__main__":
    main()
