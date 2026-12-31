"""Independent offline recount. Standard library only, no raw or private source inputs.

Recalculate totals, denominators, differences and leave-group-out checks from
the reported case rows. Re-running per-voxel measurements needs the originals.
Run the source protocols to regenerate bootstrap percentiles.
"""

import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import argparse

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
EPS = 1e-9
CELL = 4 * 0.00791**2
AREAS = "reference accepted correct connected known_other incorrect unassigned ambiguous".split()


def check(test, *context):
    if not test:
        raise ValueError(context)


def eq(x, y, *context):
    if y is None:
        check(x in ("", None), x, y, *context)
    else:
        check(
            math.isclose(float(x), float(y), abs_tol=1e-9, rel_tol=1e-11),
            x,
            y,
            *context,
        )


def frac(x, y):
    return x / y if y else None


def doc(f):
    return json.loads((E / f).read_bytes())


def table(f):
    with (E / f).open(newline="") as rows:
        return list(csv.DictReader(rows))


def verify_hashes(manifest):
    seen = set()
    for line in (ROOT / manifest).read_text().splitlines():
        digest, rel = line.split("  ", 1)
        item = ROOT / rel
        check(
            item.is_file()
            and not item.is_symlink()
            and item.resolve().is_relative_to(ROOT)
            and rel not in seen,
            "invalid entry",
            rel,
        )
        check(
            hashlib.sha256(item.read_bytes()).hexdigest() == digest,
            "SHA-256 differs",
            rel,
        )
        seen.add(rel)
    check(bool(seen), "empty manifest")
    return len(seen)


def totals(rows):
    x = {k: math.fsum(float(r[k]) for r in rows) for k in AREAS}
    x.update(
        n=len(rows),
        withheld=x["reference"] - x["accepted"],
        disconnected=x["correct"] - x["connected"],
        connected_share=frac(x["connected"], x["reference"]),
        incorrect_share=frac(x["incorrect"], x["accepted"]),
        named_other_share=frac(x["known_other"], x["known_other"] + x["correct"]),
    )
    return x


def test(a, b):
    keys = ["known_other", "incorrect_share", "named_other_share"]
    return a["connected"] > b["connected"] + EPS and all(
        a[k] is not None and b[k] is not None and a[k] <= b[k] + 1e-12 for k in keys
    )


def study():
    cases = table("results/paired.csv")
    data = defaultdict(dict)
    roster = doc("forecasts.json")
    perf = table("results/performance.csv")
    signed = {(n, m): v for n, k in roster.items() for m, v in k["methods"].items()}
    check(len(roster) == 74 and len(perf) == len(signed) == 427, "roster")
    check(
        {(r["case"], r["method"]) for r in perf} == set(signed), "performance records"
    )
    for r in perf:
        q = signed[r["case"], r["method"]]
        check(r["outcome"] == q.get("failure", "ok"), "failed method", r)
        if "failure" not in q:
            check(len(bytes.fromhex(q["xyz"])) == 32, "geometry hash")
    check(sum("failure" in q for q in signed.values()) == 3, "abstentions")
    calculated = set()
    for r in cases:
        g, m, z, n = (r[k] for k in ("group", "method", "zone", "case"))
        check(roster[n]["site"]["group"] == g, "wrong group")
        if r["source"] == "recalculated":
            calculated.add((n, m))
            if "failure" in signed[n, m]:
                eq(r["accepted"], 0)
        else:
            check(r["source"] == "published", "source")
        area = {k: float(r[k]) for k in AREAS}
        check(all(math.isfinite(v) and v >= 0 for v in area.values()), "area")
        eq(area["accepted"], area["correct"] + area["incorrect"])
        eq(
            area["incorrect"],
            area["known_other"] + area["unassigned"] + area["ambiguous"],
        )
        check(
            area["connected"] <= area["correct"] + EPS
            and area["accepted"] <= area["reference"] + EPS,
            "bounds",
        )
        check(n not in data[g, z, m], "duplicate")
        data[g, z, m][n] = r
    check(calculated == set(signed), "missing forecast")
    check(
        Counter(r["source"] for r in cases) == {"recalculated": 1059, "published": 444},
        "source totals",
    )
    summaries = table("results/aggregate.csv")
    keys = set(data)
    for row in summaries:
        key = row["group"], row["zone"], row["method"]
        keys.remove(key)
        group = list(data[key].values())
        for field, value in totals(group).items():
            eq(row[field], value, key, field)
        for field in ("far_named", "eligible_rays", "excluded_rays", "outside_rays"):
            if all(r[field] for r in group):
                eq(row[field], math.fsum(float(r[field]) for r in group))
    check(not keys, "missing group")
    contrasts = doc("results/contrasts.json")
    for tag, item in contrasts.items():
        g, z, x, y = tag.split("/")
        a, b = data[g, z, x], data[g, z, y]
        check(
            set(a) == set(b) == set(item["paired"]) and len(a) == item["n"],
            "pair selection",
            tag,
        )
        A, B = totals(list(a.values())), totals(list(b.values()))
        for n in a:
            eq(a[n]["reference"], b[n]["reference"])
            eq(item["paired"][n], float(a[n]["connected"]) - float(b[n]["connected"]))
        d = A["connected"] - B["connected"]
        eq(item["gain_mm2"], d)
        eq(item["gain_pct"], frac(d * 100, B["connected"]))
        eq(item["named_change_mm2"], A["known_other"] - B["known_other"])
        check(item["gate"] == test(A, B), "condition", tag)
        signed_diffs = list(item["paired"].values())
        check(
            item["wins"] == sum(v > EPS for v in signed_diffs)
            and item["losses"] == sum(v < -EPS for v in signed_diffs)
            and item["ties"] == sum(abs(v) <= EPS for v in signed_diffs),
            "signs",
            tag,
        )
        for label, rule in item.get("intervals", {}).items():
            field = {"site": "case", "identity": "target", "spatial": "cluster"}[label]
            blocks = {r[field] for r in a.values()}
            check(len(blocks) == rule["units"], tag, label)
            if len(blocks) > 1:
                check(blocks == set(rule["omitted"]), tag, label, "omissions")
            for block, v in rule["omitted"].items():
                keep = [n for n in a if a[n][field] != block]
                left, right = (totals([samples[n] for n in keep]) for samples in (a, b))
                eq(v["gain"], left["connected"] - right["connected"], tag, block)
                check(v["gate"] == test(left, right), tag, block)
    check(len(summaries) == 144 and len(contrasts) == 140, "missing contrasts")
    print(
        "Local   74 cubes, 427 forecasts, 3 declined, 1,503 case rows, 144 totals, 140 paired contrasts"
    )
    for m in ("stock_1", "midpoints", "ct", "reentry", "patch", "prior", "tiled_1"):
        out = totals(list(data["external", "r96", m].values()))
        cpu = [
            float(r["cpu_seconds"])
            for r in perf
            if r["group"] == "external" and r["method"] == m and r["cpu_seconds"]
        ]
        timing = round(median(cpu), 3) if cpu else "n/a"
        print(
            f"  {m:10s}  attached {out['connected']:.6f}  other {out['known_other']:.6f}  incorrect {out['incorrect_share']:.3%}  median CPU s {timing}"
        )
    rc = table("installed.csv")
    check(len(rc) == 16 and len(set(i["case"] for i in rc)) == 16, "installed controls")
    for r in rc:
        s = roster[r["case"]]["methods"]["patch"]
        check(
            s.get("xyz", "") == r["xyz_sha256"]
            and s.get("failure", "") == r["abstention"],
            "installed",
        )
    print(
        "CLI     stock imports",
        sum(bool(r["xyz_sha256"]) for r in rc),
        "of",
        len(rc),
        "quads",
        sum(int(r["quads"] or 0) for r in rc),
    )
    return roster


def boundaries():
    for g, qty in (("development", 58), ("comparison", 98)):
        root = "boundaries/" + g + "/"
        states = table(root + "directions.csv")
        forecast = doc(root + "traversals.json")
        accepted = {r["key"] for r in states if r["status"] == "scored"}
        check(
            len(states) == len(forecast) == qty
            and {r["key"] for r in states} == set(forecast),
            g,
        )
        check(
            accepted
            == {n for n, item in forecast.items() if "unavailable" not in item},
            g,
        )
        for r in states:
            f = forecast[r["key"]]
            for key in ("lo", "hi", "axis", "sign"):
                check(r[key] == str(f[key]), key)
        counts = table(root + "strips.csv")
        by = defaultdict(dict)
        for r in counts:
            n, m = r["key"], r["method"]
            check(n in accepted and n not in by[m], n)
            check(int(r["abstention"]) == (forecast[n]["pred"][m] is None), n)
            eq(
                r["supply"],
                sum(int(r[k]) for k in ("right", "unknown", "other", "ambiguous")),
            )
            check(
                0
                <= int(r["strict"])
                <= int(r["attached"])
                <= int(r["right"])
                <= int(r["supply"])
                <= int(r["total"]),
                n,
            )
            by[m][n] = r
        check(
            len(by) == 7 and all(set(x) == accepted for x in by.values()), "records", g
        )

        def sumup(m, bases):
            tot = {
                k: sum(int(by[m][n][k]) for n in bases)
                for k in "total supply ambiguous attached strict right other unknown reach corridor abstention".split()
            }
            return dict(
                **tot,
                n=len(bases),
                attached_mm2=tot["strict"] * CELL,
                named_other_mm2=tot["other"] * CELL,
                attached_share=frac(tot["strict"], tot["total"]),
                named_other_share=frac(tot["other"], tot["other"] + tot["right"]),
                incorrect_share=frac(tot["supply"] - tot["right"], tot["supply"]),
            )

        for r in table(root + "strip-totals.csv") + table(root + "pair-totals.csv"):
            bases = [
                n
                for n in accepted
                if r["axis"] in ("all", "XYZ"[forecast[n]["axis"]])
                and (
                    "lo" not in r
                    or (forecast[n]["lo"], forecast[n]["hi"]) == (r["lo"], r["hi"])
                )
            ]
            for k, v in sumup(r["method"], bases).items():
                eq(r[k], v, g, k)
        case = doc(root + "boundary-checks.json")
        for r in table(root + "omit-cube.csv") + [
            dict(exclude="", **case["compared_to"]["bare"])
        ]:
            keys = [
                n
                for n in accepted
                if r["exclude"] not in (forecast[n]["lo"], forecast[n]["hi"])
            ]
            a, b = [sumup(m, keys) for m in ("coupled", "bare")]
            for k in (
                "attached_mm2",
                "named_other_mm2",
                "incorrect_share",
                "named_other_share",
            ):
                eq(r[k], a[k] - b[k])
            yes = (
                a["strict"] > b["strict"]
                and a["other"] <= b["other"]
                and a["named_other_share"] <= b["named_other_share"]
            )
            check(str(yes) == str(r["gate"]), g, "gate")
        print(
            f"Cross   {g}, {len(accepted)}/{qty} directions, {len(counts)} method rows, change {a['attached_mm2'] - b['attached_mm2']:+.6f} mm2, gate {yes}"
        )


def unique(rows, *columns):
    found = {tuple(row[k] for k in columns): row for row in rows}
    check(len(found) == len(rows), "repeated key", columns)
    return found


def bound():
    rows = table("ceiling.csv")
    bycase = defaultdict(list)
    for r in table("results/paired.csv"):
        if r["group"] != "stress":
            bycase[r["case"], r["zone"]].append(r)
    check(set(bycase) == set(unique(rows, "case", "zone")))
    for r in rows:
        points = bycase[r["case"], r["zone"]]
        eq(len(points), int(r["methods_checked"]))
        eq(max(float(t["connected"]) for t in points), r["max_connected"])
        check(float(r["max_connected"]) <= float(r["reachable"]) + EPS)
        eq(float(r["excluded"]) + float(r["reachable"]), r["reference"])
        for t in points:
            eq(t["reference"], r["reference"])
    for z in ("r96", "r128"):
        grp = [r for r in rows if r["zone"] == z and r["group"] == "external"]
        val = sum(
            float(r["connected"])
            for g in grp
            for r in bycase[g["case"], z]
            if r["method"] == "ct"
        )
        cap = sum(float(g["reachable"]) for g in grp)
        print(
            f"Bound   {z} external, {val:.6f} of {cap:.6f} mm2 in reachable reference mask ({100 * val / cap:.3f}%)"
        )


def registered():
    pred = doc("north/predictions.json")
    ids = doc("north/identities.json")
    original = doc("forecasts.json")
    source_files = doc("../study/inputs.json")
    axes = unique(table("axes.csv"), "case")
    summary = unique(table("wider-inputs.csv"), "case")
    wider = unique(table("wider.csv"), "case")
    check(set(summary) == set(wider))
    installed = unique(table("registered-cli.csv"), "case")
    check(set(axes) == set(installed) and len(axes) == 80 and len(wider) == 5)
    for (name,), row in axes.items():
        i = installed[name,]
        cube = row["cube"]
        wide = bool(row["review"])
        check(wide == ((name,) in wider) == bool(int(i["wide"])))
        final = wider[name,] if wide else row
        check(
            final["flips"] == "000"
            and i["order"] == final["order" if wide else "reader_zyx_order"]
        )
        if wide:
            check(
                row["registered_sha256"] == ""
                and source_files[name]["ct"]["sha256"]
                == row["raw_sha256"]
                == summary[name,]["file_sha256"]
                and summary[name,]["ct_sha256"] == i["ct_sha256"],
                name,
            )
        else:
            check(row["registered_sha256"] == i["ct_sha256"], name)
        if name.startswith("north"):
            f = pred[cube]
            for source in [f["source"], ids[cube]]:
                order = "".join(str(k) for k in source["layout"]["order"])
                check(
                    order == i["order"] and not any(source["layout"]["flips"]),
                    "axes",
                    name,
                )
            expected = f["starts"][0]
            check(row["raw_sha256"] == f["source"]["sha256"])
        else:
            expected = original[name]
            check(i["order"] == "012")
        check(i["xyz_sha256"] == expected["methods"]["ct"]["xyz"])
    print(
        "Axes    ",
        len(axes),
        "installed meshes,",
        sum(int(i["quads"]) for i in installed.values()),
        "quads,",
        Counter(i["order"] for i in installed.values()),
    )
    starts = unique(table("north/starts.csv"), "cube", "start")
    retained = unique(table("north/retention.csv"), "cube", "start")
    check(set(starts) == set(retained) == {(k, str(i)) for k in pred for i in range(9)})
    totals = doc("north/summary.json")
    check(Counter(v["status"] for v in starts.values()) == totals["start_status"])
    for (c, j), r in retained.items():
        p = pred[c]["starts"][int(j)]
        for k, v in p["rerun"].items():
            eq(r[k], v, c, j)
        eq(r["parent_quads"], p["parent"]["quads"])
        eq(r["extra_quads"], p["extra_quads"])
        eq(r["grown"], int(int(r["extra_quads"]) > 0))
        check(
            int(r["moved_two_voxels"])
            <= int(r["moved_quarter_voxel"])
            <= int(r["moved"])
            <= int(r["accepted"]) - int(r["dropped"])
        )
    for k, v in totals["retention"].items():
        if k == "n":
            eq(v, len(retained))
        else:
            eq(
                v,
                (max if k == "max_motion" else sum)(
                    float(row[k]) for row in retained.values()
                ),
            )
    cubes = set(pred)
    methods = set(next(iter(pred.values()))["starts"][0]["methods"])
    check(len(methods) == 6)
    series = {
        "all": ("64", "vertices"),
        "centers": ("96", "vertices"),
        "raster": ("96", "triangles"),
    }
    t = table("north/trials.csv")
    raw = table("north/raw-axes.csv")
    allrows = unique(t + raw, "cube", "start", "method", "radius", "project")
    expected = {
        (c, j, m, rad, mode)
        for (c, j), seed in starts.items()
        if int(seed["target"]) > 0
        for s, (rad, mode) in series.items()
        if s == "all" or j == "0"
        for m in methods | ({"raw_axes"} if s == "all" else set())
    }
    check(set(allrows) == expected, "site or method omitted")
    eq(len(t), totals["measurements"])
    fields = "total accepted right spatial attached strict other unknown ambiguous absent".split()
    count = {
        str(r): sum(
            12**2 < x * x + y * y <= r * r
            for x in range(-r, r + 1, 2)
            for y in range(-r, r + 1, 2)
        )
        for r in [64, 96]
    }
    for (c, j, m, r, mode), row in allrows.items():
        z = {k: int(row[k]) for k in fields}
        p = pred[c]["starts"][int(j)]
        src = p["raw_axes"] if m == "raw_axes" else p["methods"][m]
        eq(z["absent"], int("failure" in src))
        eq(z["total"], count[r])
        eq(z["accepted"], sum(z[k] for k in ("right", "other", "unknown", "ambiguous")))
        check(0 <= min(z.values()) and z["accepted"] <= count[r])
        check(
            z["strict"]
            <= min(z["spatial"], z["attached"])
            <= max(z["spatial"], z["attached"])
            <= z["right"]
        )
        check(not z["absent"] or z["accepted"] == 0)
    rec = unique(table("north/totals.csv"), "series", "scope", "method")
    scopes = cubes | {"omit-" + c for c in cubes} | {"all"}
    check(set(rec) == {(s, b, m) for s in series for b in scopes for m in methods})
    for (s, b, m), r in rec.items():
        selected = (
            cubes if b == "all" else cubes - {b[5:]} if b.startswith("omit-") else {b}
        )
        rad, mode = series[s]
        seen = [
            u
            for u in t
            if u["cube"] in selected
            and (u["radius"], u["project"], u["method"]) == (rad, mode, m)
        ]
        n = len(selected) * (9 if rad == "64" else 1) * count[rad]
        eq(r["all_sites"], n)
        eq(r["n"], len(seen))
        sums = {k: sum(int(u[k]) for u in seen) for k in fields}
        for k, v in sums.items():
            eq(r[k], v, k, m)
        a, b0 = sums["strict"], sums["other"]
        eq(r["attached_mm2"], CELL * a)
        eq(r["other_mm2"], CELL * b0)
        eq(r["share_all"], a / n)
        eq(r["share_named_starts"], frac(a, sums["total"]))
        eq(r["named_share"], frac(b0, sums["right"] + b0))
        eq(
            r["incorrect_share"],
            frac(sums["accepted"] - sums["right"], sums["accepted"]),
        )
    eq(totals["cell_mm2"], CELL)
    check(
        totals["first"] == totals["comparisons"]["all/ct/reentry"]
        and len(totals["comparisons"]) == 15
    )
    for name, v in totals["comparisons"].items():
        s, m, k = name.split("/")

        def diff(scope, what="attached_mm2"):
            return float(rec[s, scope, m][what]) - float(rec[s, scope, k][what])

        costs = ("other_mm2", "incorrect_share", "named_share")

        def passes(scope):
            return diff(scope) > 0 and all(diff(scope, col) <= 0 for col in costs)

        for key in (*costs, "attached_mm2"):
            eq(v[key], diff("all", key))
        eq(v["pct"], 100 * diff("all") / float(rec[s, "all", k]["attached_mm2"]))
        eq(v["passed"], passes("all"))
        eq(v["passed_without_one"], sum(passes("omit-" + c) for c in cubes))
        eq(v["min_without_one"], min(diff("omit-" + c) for c in cubes))
        eq(v["higher"], sum(diff(c) > 0 for c in cubes))
        eq(v["lower"], sum(diff(c) < 0 for c in cubes))
        eq(v["ties"], sum(diff(c) == 0 for c in cubes))
        eq(v["missing"], 0)
    a = rec["all", "all", "ct"]
    rr = totals["retention"]
    print(
        f"North   {len(t)} trials, {len(rec)} totals, {a['strict']}/{a['total']} strict, {a['other']} other-ID. Primary gate {totals['first']['passed']}"
    )
    print(
        "Axis control",
        len(raw),
        "tasks,",
        *(
            f"{k} {sum(int(row[k]) for row in raw)}"
            for k in ("absent", "strict", "other")
        ),
    )
    print(
        "Review ",
        rr["grown"],
        "grown,",
        rr["accepted"],
        "retained,",
        rr["extra_quads"],
        "new faces. Rerun loses",
        rr["dropped"],
        "and moves",
        rr["moved_two_voxels"],
        "over two voxels",
    )


def wide():
    for lock in (
        "span/LOCK.sha256",
        "evidence/span/VERIFIED.sha256",
        "evidence/span/DISPLAY.sha256",
    ):
        print(lock, verify_hashes(lock))
    src = doc("span/forecasts.json")
    check(len(src["chunks"]) == 385)
    pairs = ["window", "method"]
    geom = unique(table("span/geometry.csv"), *pairs)
    movement = unique(table("span/movement.csv"), *pairs)
    installed = unique(table("span/installed.csv"), *pairs)
    blocks = table("span/cells.csv")
    ids = table("span/identity.csv")
    check(set(src["regions"]) == {"first", "second", "development"})
    exp = {(n, m) for n in src["regions"] for m in ("spline", "peak", "transport")}
    check(set(geom) == set(movement) == set(installed) == exp)
    check({(r["window"], r["method"]) for r in ids} == exp)
    indexed = unique(ids, "window", "method", "scope", "reference_id")
    hand = "target right other unassigned outside".split()
    cells = unique(blocks, "window", "row", "col")
    uid = unique(
        [json.loads(t) for t in (E / "span/simulation.jsonl").read_text().splitlines()],
        "scenario",
        "method",
    )
    check(len(uid) == 18)
    for m in ("spline", "peak", "transport"):
        for name in ("bend", "contact", "shadow", "flat", "wider", "contrast"):
            datum = uid[name, m]
            eq(datum["under2"] / datum["sites"], datum["hit"])
            eq(datum["over5"] / datum["sites"], datum["tail"])
    passes = []
    ids_ok = []
    for name, xx in src["regions"].items():
        a, b = xx["anchor_grid"]
        eq(xx["anchors"], a * b)
        parts = [x for (key, y, xpos), x in cells.items() if key == name]
        check(len(parts) == (a - 1) * (b - 1))
        for meth, rep in xx["results"].items():
            r = geom[name, meth]
            h = installed[name, meth]
            check(
                h["published_xyz"] == rep["xyz_sha256"]
                and h["rays"] == xx["ct_rays_sha256"]
            )
            eq(h["anchors"], a * b)
            eq(h["quads"], rep["quads"])
            eq(h["quads"], len(parts) * 32 * 32)
            eq(rep["vertices"], int(r["sites"]) + int(r["excluded"]))
            eq(rep["vertices"], (32 * (a - 1) + 1) * (32 * (b - 1) + 1))
            check(
                rep["min_projected"] > 0.1
                and rep["shortest_edge"] > 0.35
                and rep["longest_edge"] < 8
            )
            total = sum(int(x["n"]) for x in parts)
            eq(total, r["sites"])
            avg = (
                sum(float(x[meth]) * int(x["n"]) for x in parts if int(x["n"])) / total
            )
            eq(avg, r["mean_abs_voxels"])
            eq(float(r["under2"]) / total, r["hit"])
            eq(float(r["over5"]) / total, r["tail"])
            check(0 <= int(r["under2"]) + int(r["over5"]) <= total)
            m = movement[name, meth]
            eq(sum(int(m[k]) for k in ("improves", "worsens", "unchanged")), total)
            eq(m["sites"], total)
            eq(m["bias"], r["signed_mean"])
            eq(
                float(m["rms"]) ** 2 - float(movement[name, "spline"]["rms"]) ** 2,
                m["change_mse"],
            )
            eq(
                float(m["movement_cost"]) - float(m["alignment_credit"]),
                m["change_mse"],
            )
            matched = [j for j in ids if j["window"] == name and j["method"] == meth]
            for j in matched:
                eq(sum(int(j[k]) for k in hand[1:]), j["target"])
                if j["reference_id"]:
                    continue
                eq(
                    int(j["target"]) + int(j["ref_unassigned"]) + int(j["ref_outside"]),
                    j["eligible"],
                )
                if j["scope"] == "all":
                    sub = [
                        u
                        for u in matched
                        if u["scope"] != "all" and not u["reference_id"]
                    ]
                    eq(j["eligible"], total)
                else:
                    sub = [
                        u
                        for u in matched
                        if u["scope"] == j["scope"] and u["reference_id"]
                    ]
                for k in hand:
                    eq(sum(int(u[k]) for u in sub), j[k])
        val = [
            geom[name, m]["mean_abs_voxels"] for m in ("spline", "peak", "transport")
        ]
        s, p, t = map(float, val)
        iscores = [indexed[name, m, "all", ""] for m in ("spline", "peak", "transport")]
        ok = [int(row["right"]) for row in iscores]
        bad = [int(row["other"]) for row in iscores]
        if name != "development":
            passes.append(t < s)
            ids_ok.append(ok[2] > ok[0] and bad[2] <= bad[0])
        cells_better = sum(float(x["transport"]) < float(x["spline"]) for x in parts)
        print(
            f"Span    {name}, normal MAE {s:.6f} / {p:.6f} / {t:.6f}, transport beats spline in {cells_better}/{len(parts)} cells. IDs {ok} other {bad}"
        )
    print(
        "Span    compared with spline, both geometry gates",
        all(passes),
        "both hand ID gates",
        all(ids_ok),
    )


def transfer():
    from transfer_audit import check_record

    for lock in (
        "span/TRANSFER.sha256",
        "evidence/transfer/FROZEN.sha256",
        "evidence/transfer/RESULTS.sha256",
        "evidence/transfer/INSTALL.sha256",
    ):
        print(lock, verify_hashes(lock))
    check_record()
    rows = []
    summary = doc("transfer/comparison.json")
    roster = doc("../span/transfer.json")
    for n in roster:
        lock = doc(f"transfer/forecasts/{n}.json")
        verify = table(f"transfer/installed/{n}.csv")
        check(
            len(verify) == 5 and {v["method"] for v in verify} == set(lock["results"])
        )
        for r in verify:
            t = lock["results"][r["method"]]
            check(
                r["version"] == "0.2.0"
                and n == r["key"]
                and r["scan"] == roster[n]["volume"]
            )
            check(
                t["xyz_sha256"] == r["xyz_sha256"]
                and lock["ct_rays"] == r["rays_sha256"]
            )
            eq(t["quads"], r["quads"])
            eq(math.prod(lock["shape"]), r["anchors"])
        rows.extend(verify)
    cases = [r for r in rows if r["method"] == "balance"]
    eq(sum(int(v["anchors"]) for v in cases), summary["totals"]["survey_points"])
    eq(sum(int(v["quads"]) for v in cases), summary["totals"]["cells"] * 32**2)
    cli = doc("transfer/installed/cli.json")
    check(
        cli["cli"]["ok"] is True
        and cli["cli"]["method"] == "balance"
        and cli["cli"]["quads"] == 25600
    )
    print(
        "Wheel   ",
        len(rows),
        "XYZ outputs and rays match, median calibrated CPU",
        round(median(float(r["cpu"]) for r in cases), 4),
        "s",
    )
    hist = unique(table("span/geometry.csv"), "window", "method")
    additions = unique(table("transfer/retrospective/geometry.csv"), "window", "method")
    check(len(additions) == 15)
    for key, r in hist.items():
        check(additions[key] == r, key, "changed earlier geometry")
    base = table("span/identity.csv")
    allids = table("transfer/retrospective/identity.csv")
    check(
        [r for r in allids if r["method"] not in ("half", "balance")] == base,
        "changed annotations",
    )
    for m in ("spline", "peak", "transport", "half", "balance"):
        h = [
            j
            for j in allids
            if j["method"] == m and j["scope"] == "all" and j["window"] != "development"
        ]
        check(len(h) == 2)
        for r in h:
            eq(
                r["target"],
                sum(int(r[t]) for t in ("right", "other", "unassigned", "outside")),
            )
        print(
            "Reused  ",
            m,
            "retrospective first + second,",
            sum(int(r["right"]) for r in h),
            "matched,",
            sum(int(r["other"]) for r in h),
            "other",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", action="store_true")
    args = p.parse_args()
    if args.manifest:
        print("Inventory", verify_hashes("SHA256SUMS"))
    for lock in ("LOCK", "BOUNDARY", "NORTH", "REGISTERED"):
        print(lock, verify_hashes("study/" + lock + ".sha256"))
    study()
    boundaries()
    bound()
    registered()
    wide()
    transfer()
    print("Offline arithmetic checks passed")


if __name__ == "__main__":
    main()
