"""Recompute transfer totals and decisions from the published counts. No CT needed."""

from pathlib import Path
import csv
import json
import hashlib
import random
import re
import argparse

HERE = Path(__file__).resolve().parent
ARMS = ("ct", "order", "band", "reentry", "plane")
CATEGORIES = ("missing", "near", "middle", "far")
KEYS = [(i, h) for i in range(1, 52) for h in (0, 1)]


def need(cond, name):
    if not cond:
        raise ValueError(name)


def code():
    for line in (HERE / "FIXED.sha256").read_text().splitlines():
        value, file = line.split("  ", 1)
        p = HERE.parents[1] / file
        need(
            p.is_file()
            and not p.is_symlink()
            and hashlib.sha256(p.read_bytes()).hexdigest() == value,
            file,
        )


def table(path, k):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    d = {k(r): r for r in rows}
    need(len(rows) == len(d), "duplicate rows")
    return d


def key(r):
    return (int(r["line"]), int(r["half"]))


def receipt():
    ledger = [
        json.loads(l) for l in (HERE / "forecasts.jsonl").read_text().splitlines()
    ]
    need([key(r) for r in ledger] == KEYS, "forecast keys")
    volumes = {}
    lines = {}
    dig = lambda s: bool(re.fullmatch("[a-f0-9]{64}", s))
    for r in ledger:
        i, h = key(r)
        need(dig(r["samples"]) and dig(r["source"]), "case digest")
        need(lines.setdefault(i, r["source"]) == r["source"], "line hash")
        need(set(r["charts"]) == set(ARMS[:-1]), "operators")
        u = (
            int(hashlib.sha256(f"growpatch-332/{i}/{h}".encode()).hexdigest()[:8], 16)
            / 2**32
        )
        need(r["index"] == int((0.15 + 0.5 * h + 0.20 * u) * r["points"]), "index")
        if r["survey"]:
            need(
                dig(r["survey"]) and dig(r["volume"]) and len(r["blocks"]) == 8,
                "volume",
            )
        else:
            need("survey" in r["failure"], "absent survey")
        for k, v in r["blocks"].items():
            need(dig(v) and volumes.setdefault(k, v) == v, "block hash")
        for name, sig in r["charts"].items():
            need(
                dig(sig) or any(x in r["failure"] for x in ("ct_run", "survey", name)),
                "unaccounted abstention",
            )
    need(len(set(lines.values())) == 51, "duplicate line sources")
    return ledger, len(volumes)


def check(folder, ledger):
    outcomes = table(folder / "outcomes.csv", lambda r: (key(r), r["method"]))
    changes = table(folder / "changes.csv", key)
    need(list(changes) == KEYS, "change keys")
    need(list(outcomes) == [(k, m) for k in KEYS for m in ARMS], "outcome keys")
    for r in ledger:
        k = key(r)
        for m in ARMS:
            row = outcomes[k, m]
            need(
                sum(int(row[i]) for i in CATEGORIES) == 50
                and min(int(row[i]) for i in CATEGORIES) >= 0,
                "support",
            )
            need(0 <= int(row["remote"]) <= int(row["far"]), "remote")
            if m == "plane":
                need(int(row["missing"]) == (0 if r["survey"] else 50), "plane")
            elif not r["charts"][m]:
                need(int(row["missing"]) == 50, "abstention")
        for a in CATEGORIES:
            parts = [int(changes[k][a + "_to_" + b]) for b in CATEGORIES]
            need(
                min(parts) >= 0 and sum(parts) == int(outcomes[k, "ct"][a]),
                "row marginal",
            )
            need(
                sum(int(changes[k][b + "_to_" + a]) for b in CATEGORIES)
                == int(outcomes[k, "order"][a]),
                "column marginal",
            )
    return outcomes, changes


def sums(t, keys, m):
    return tuple(
        sum(int(t[k, m][f]) for k in keys)
        for f in ("near", "middle", "far", "missing", "remote")
    )


def gate(a, b):
    # Compare without rounding fractions. The last category is a subset of far.
    na, nb = sum(a[:3]), sum(b[:3])
    return na > 0 and nb > 0 and b[0] >= a[0] and b[2] < a[2] and b[2] * na <= a[2] * nb


def interval(values):
    gen = random.Random(33223)
    n = len(values)
    sample = sorted(
        sum(values[gen.randrange(n)] for _ in range(n)) for _ in range(20000)
    )

    def q(p):
        v = p * 19999
        i = int(v)
        return sample[i] + (v - i) * (sample[i + 1] - sample[i])

    return q(0.025), q(0.975)


def review(folder=HERE):
    code()
    ledger, blocks = receipt()
    outcomes, changes = check(folder, ledger)
    print(
        "Lines, attempts, distinct CT addresses, recorded failures",
        len(ledger) // 2,
        len(ledger),
        blocks,
        sum(bool(x["failure"]) for x in ledger),
    )
    decision = []
    print("Group, method, near, middle, far, missing, remote (subset of far)")
    for group, keys in [("all", KEYS), ("first", KEYS[::2]), ("second", KEYS[1::2])]:
        for m in ARMS:
            print(group, m, *sums(outcomes, keys, m))
        decision.append(gate(*(sums(outcomes, keys, m) for m in ARMS[:2])))
    print("Full and halves", *decision)
    omissions = []
    for i in range(1, 52):
        group = [k for k in KEYS if k[0] != i]
        omissions.append(gate(*(sums(outcomes, group, m) for m in ARMS[:2])))
    print("Omissions passing", sum(omissions), "/ 51")
    for i in (0, 2):
        diffs = []
        for line in range(1, 52):
            keys = [(line, 0), (line, 1)]
            diffs.append(
                sums(outcomes, keys, "order")[i] - sums(outcomes, keys, "ct")[i]
            )
        print(
            ("near", "middle", "far")[i],
            "delta, interval, positive, negative, tied",
            sum(diffs),
            interval(diffs),
            sum(d > 0 for d in diffs),
            sum(d < 0 for d in diffs),
            diffs.count(0),
        )
    print("ordinary against bounded", *CATEGORIES)
    for a in CATEGORIES:
        print(
            a,
            *(
                sum(int(row[a + "_to_" + b]) for row in changes.values())
                for b in CATEGORIES
            ),
        )
    passed = all(decision) and all(omissions)
    print("Transfer criterion", passed)
    print("Recount complete")
    return passed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HERE)
    opt = p.parse_args()
    review(opt.folder)
