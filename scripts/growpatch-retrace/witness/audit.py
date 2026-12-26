"""Recount all posted numbers with the Python standard library. Run within retrace."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from collections import Counter, defaultdict

from order import tally as old
from order.focus import audit as corrected

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
METHODS = ("return", "matched", "warning", "quality", "gradient", "outer")
BUDGETS = ("panel", "top32", "equal")
GROWTH = ("ct", "order", "band", "matched", "return")
COUNTS = ("other", "strict", "detached", "unknown")
ACTIONS = ("seen", "hits") + COUNTS
LANDINGS = ("missing",) + COUNTS
require = old.require


def verify_digest(root, manifest):
    seen = set()
    for line in Path(manifest).read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        p = root / name
        require(p.is_file() and not p.is_symlink() and
                p.resolve().is_relative_to(root.resolve()), name)
        require(p.resolve() not in seen, "duplicate path")
        seen.add(p.resolve())
        require(hashlib.sha256(p.read_bytes()).hexdigest() == digest, name)
    require(seen, "empty manifest")
    return len(seen)


def key(r):
    return r["case"], int(r["corner"])


def study():
    inputs = json.loads((old.ROOT / "study/inputs.json").read_text())
    bank = {n: v for n, v in sorted(inputs.items()) if v["group"] != "development"}
    training = sorted(set(inputs) - set(bank))
    dev = old.read(EVIDENCE / "development.csv")
    require([key(r) for r in dev] == [(n, i) for n in training for i in range(1, 9)],
            "development roster")
    require(len(training) == 16 and all(r["status"] == "scored" for r in dev)
            and old.total(dev, ("sites", "other")) == {"sites": 381270, "other": 6978},
            "development numbers")
    for n in training:
        for row in bank.values():
            u = inputs[n]["origin_xyz"]
            require(max(abs(a - b) for a, b in zip(u, row["origin_xyz"], strict=True))
                    >= 256, "overlap")
    a, _, scores, raw, status = old.audit(old.DATA, bank)
    require(len(bank) == 58 and len(a) == 462 and status == {"assigned": 462, "no seed": 2},
            "assignment")
    fixed = corrected.numeric(corrected.HERE / "corrected.csv.gz", a, old.COUNTS)
    for k in a:
        require(raw[k]["reviewed"] == fixed[k]["reviewed"], "review size")
        for control in ("order", "outer"):
            for c in COUNTS:
                t = control + "_" + c
                require(raw[k][t] == fixed[k][t], "historical control")
    return bank, a, scores, fixed


def landings(scores, k, method):
    original = scores[k, method, 64, 0]
    require(not original["absent"] and not original["ambiguous"] and
            original["total"] == 3096, "unavailable chart")
    result = {c: original[c] for c in ("other", "strict", "unknown")}
    result.update(detached=original["right"] - original["strict"],
                  missing=original["total"] - original["accepted"])
    require(sum(result.values()) == 3096 and min(result.values()) >= 0, "landings")
    return result


def verify_forecasts(rows, bank, assigned):
    all_keys = [(n, i) for n in bank for i in range(1, 9)]
    require([key(r) for r in rows] == all_keys, "missing or repeated forecast")
    picks = {}
    for r in rows:
        require(set(r) == {"case", "corner", "digest", "pick", "ablation"},
                "forecast schema")
        k = key(r)
        if k in assigned:
            require(re.fullmatch(r"[0-9a-f]{64}", r["digest"]) and
                    r["pick"] in ("ct", "order") and r["ablation"] in ("ct", "order"),
                    "invalid prediction")
            picks[k] = {"return": r["pick"], "matched": r["ablation"]}
        else:
            require(not (r["digest"] or r["pick"] or r["ablation"]), "unseeded")
    return picks


def installed_checks(records, forecasts):
    frozen = {key(r): r for r in forecasts}
    require([key(r) for r in records] == [("external_01", n) for n in range(1, 9)],
            "installed roster")
    for r in records:
        expected = frozen[key(r)]
        require(all(r[k] == expected[k] for k in ("digest", "pick", "ablation")),
                ("installed method differs", key(r)))
        require(all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("comparison", "review")),
                "installed source or output")
        require(0 <= int(r["flags"]) <= int(r["eligible"]) <= 3096,
                "installed map support")
    return len(records)


def verify_panels(rows, assigned, scores, fixed):
    expected = [(k, m, b) for k in assigned for m in METHODS for b in BUDGETS]
    require([(key(r), r["method"], r["budget"]) for r in rows] == expected,
            "panel roster")
    measured = {}
    for (k, m, b), r in zip(expected, rows, strict=True):
        require(set(r) == {"case", "corner", "budget", "method", "seen", *COUNTS},
                "panel schema")
        values = {c: int(r[c]) for c in ("seen", *COUNTS)}
        amount = values["seen"]
        ct = landings(scores, k, "ct")
        support = 3096 - ct["missing"]
        require(sum(values[c] for c in COUNTS) == amount and amount <= support and
                all(0 <= values[c] <= ct[c] for c in COUNTS), "panel support")
        if b == "panel":
            require(0 < amount <= 81, "window cost")
        elif b == "top32":
            require(amount == min(support, 32), "individual cost")
        else:
            require(amount == fixed[k]["reviewed"], "warning budget")
            if m in ("warning", "quality", "outer"):
                control = "order" if m == "warning" else m
                require(all(values[c] == fixed[k][control + "_" + c] for c in COUNTS),
                        ("control drift", k, m))
        values["hits"] = int(values["other"] > 0)
        measured[k, m, b] = values
    return measured


def aggregate(assigned, scores, fixed, measured, picks):
    growth, panels, by_case = [], [], []
    locations = defaultdict(list)
    for k in assigned:
        locations[k[0]].append(k)
    subsets = {"all": assigned}
    subsets["quiet"] = [k for k in assigned if fixed[k]["reviewed"] == 0]
    subsets["flagged"] = [k for k in assigned if fixed[k]["reviewed"] > 0]
    require([len(subsets[g]) for g in subsets] == [462, 251, 211], "groups")

    def chosen(k, name):
        return picks[k].get(name, name)

    for label, keys in [*subsets.items(), *locations.items()]:
        for m in GROWTH:
            total = old.total((landings(scores, k, chosen(k, m)) for k in keys), LANDINGS)
            row = dict(group=label, method=m, starts=len(keys),
                       use_bound=sum(chosen(k, m) == "order" for k in keys), **total)
            if label in subsets:
                growth.append(row)
            else:
                by_case.append({"case": label, "task": "growth", "method": m,
                                "starts": len(keys), "seen": 3096 * len(keys) - total["missing"],
                                "hits": "", **total})
        for b in BUDGETS:
            for m in METHODS:
                total = old.total((measured[k, m, b] for k in keys), ACTIONS)
                if label in subsets:
                    panels.append(dict(
                        group=label, budget=b, method=m, starts=len(keys),
                        affected=sum(scores[k, "ct", 64, 0]["other"] > 0 for k in keys),
                        available=sum(scores[k, "ct", 64, 0]["other"] for k in keys),
                        **total,
                    ))
                else:
                    by_case.append({"case": label, "task": b, "method": m,
                                    "starts": len(keys), "missing": "", **total})
    return panels, growth, by_case


def contrasts():
    for method in ("return", "matched"):
        opponents = list(METHODS[2:])
        if method == "return":
            opponents.append("matched")
        for other in opponents:
            for field in ("other", "hits"):
                yield "panel", method, other, field
        for b in ("top32", "equal"):
            for other in (("warning", "matched") if method == "return" else ("warning",)):
                for field in ("other", "hits"):
                    yield b, method, other, field
        for other in (("ct", "order", "band", "matched") if method == "return"
                      else ("ct", "order", "band")):
            for field in ("other", "strict", "missing"):
                yield "growth", method, other, field


def uncertainty(bank, by_case):
    keys = list(contrasts())
    values = {(r["case"], r["task"], r["method"]): r for r in by_case}
    for grouping in ("cube", "spatial512"):
        groups = defaultdict(list)
        for n, entry in bank.items():
            where = n if grouping == "cube" else tuple(x // 512 for x in entry["origin_xyz"])
            groups[where].append(n)
        require(len(groups) == (58 if grouping == "cube" else 32), "grouping")
        array = [[sum(values[n, b, m][k] - values[n, b, other][k] for n in names)
                  for b, m, other, k in keys] for _, names in sorted(groups.items())]
        for (b, m, other, k), info in zip(keys, old.intervals(array), strict=True):
            yield dict(unit=grouping, budget=b, method=m, control=other, metric=k, **info)


def decision(intervals):
    ix = {(r["budget"], r["method"], r["control"], r["metric"]): r
          for r in intervals if r["unit"] == "cube"}

    def better(name, control, key="delta"):
        return all(ix["panel", name, control, c][key] > 0 for c in ("hits", "other"))

    observed = [ix["panel", "return", "matched", c]["delta"] for c in ("hits", "other")]
    controls = all(better("return", m) for m in METHODS[2:])
    ablation = min(observed) >= 0 and max(observed) > 0
    omissions = better("return", "warning", "leave_one_low")
    growth = all(ix["growth", "return", m, "other"]["delta"] < 0 and
                 ix["growth", "return", m, "strict"]["delta"] >= 0
                 for m in ("ct", "order"))
    return {"all_panel_controls": controls, "return_ablation": ablation,
            "warning_omissions": omissions, "panel_pass": controls and ablation and omissions,
            "matched_vs_warning": better("matched", "warning"), "proposal_pass": growth}


def recompute(source, output=None):
    print("Locked files", verify_digest(HERE, HERE / "METHOD.sha256"))
    print("Reference files", verify_digest(old.ROOT, HERE / "REFERENCE.sha256"))
    print("Prediction files", verify_digest(EVIDENCE, HERE / "FORECAST.sha256"))
    if not output:
        print("Result files", verify_digest(EVIDENCE, HERE / "RESULTS.sha256"))
        require(old.read(source / "scores.csv.gz") == old.read(EVIDENCE / "scores.csv.gz"),
                "per-start scores changed")
    bank, a, scores, fixed = study()
    require((source / "forecast.csv.gz").read_bytes() ==
            (EVIDENCE / "forecast.csv.gz").read_bytes(), "forecast file changed")
    forecasts = old.read(source / "forecast.csv.gz")
    picks = verify_forecasts(forecasts, bank, a)
    print("Installed workflows", installed_checks(old.read(EVIDENCE / "installed.csv"), forecasts))
    measured = verify_panels(old.read(source / "scores.csv.gz"), a, scores, fixed)
    panels, growth, cases = aggregate(a, scores, fixed, measured, picks)
    intervals = list(uncertainty(bank, cases))
    passed = decision(intervals)
    if output:
        require(not output.resolve().is_relative_to(HERE.parent) and
                not output.resolve().is_relative_to(old.ROOT), "use a fresh external folder")
        output.mkdir(parents=True)
    for k, rows in (("inspection", panels), ("growth", growth), ("cases", cases),
                    ("intervals", intervals), ("decision", [passed])):
        raw = old.table(rows)
        if output:
            (output / (k + ".csv")).write_bytes(raw)
        else:
            require(raw == (EVIDENCE / (k + ".csv")).read_bytes(), k + " changed")
    print("Reconciled", len(picks), "assigned starts and", len(measured), "selections")
    for r in panels:
        if r["group"] == "all" and r["budget"] == "panel":
            print(r["method"], r["other"], "wrong positions,", r["hits"], "affected starts")
    print(passed)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=EVIDENCE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    recompute(args.source, args.output)
