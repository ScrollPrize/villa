"""Rebuild both field scores from surviving IDs, contacts and voxel counts.

Run from a checkout with NumPy and SciPy. This check replays the actual
guarded joins before reading any annotations. Use field.py to estimate the
contacts and initial groups from the public CT again.
"""
import csv
import hashlib
import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "results/reconnect"
sys.path.insert(0, str(ROOT / "src"))
from scrollphase import strand  # noqa: E402


def require(value, why):
    if not value:
        raise ValueError(why)


def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def signature(ids):
    return hashlib.sha256((json.dumps(ids, indent=1) + "\n").encode()).hexdigest()


def reconnect():
    data = json.loads(zlib.decompress((DATA / "partitions.json.zlib").read_bytes()))["nondev"]
    tiles = data["tiles"]
    start = defaultdict(list)
    cases = defaultdict(list)
    for r in records(DATA / "assignments.csv"):
        start[r["case"]].append(r)
    for row in records(DATA / "omissions.csv"):
        cases[row["case"]].append(row)
    contacts = json.loads((HERE / "contacts.json").read_bytes())
    limits = json.loads((HERE / "field.json").read_bytes())["omissions"]
    trials = {k: t for k, t in data["trials"].items() if t["pairs"]}
    require(set(cases) == set(start) == set(trials) == set(limits) == set(contacts), "roster")
    require(len(cases) == 18 and sum(map(len, cases.values())) == 20, "omissions")
    require(len(tiles) == 58 and len(data["nodes"]) == 884, "field")
    output = {}
    merges = 0
    for name, t in sorted(trials.items()):
        removed = t["removed"]
        origin = tiles[removed]["origin"]
        require(tiles[removed]["name"] == name and t["xyz"] == origin, "missing center")
        keep = [i for i, node in enumerate(data["nodes"]) if node[0] != removed]
        require(t["use"] == keep and len(keep) == limits[name]["survivors"], "omitted IDs")
        nodes = [data["nodes"][idx] for idx in keep]
        keys = [(tiles[i]["name"], local) for i, local, size in nodes]
        require(keys == [(r["tile"], int(r["local_id"])) for r in start[name]], "ID order")
        colors = [i - int(i > removed) for i, _, _ in nodes]
        initial = [int(r["starting_group"]) for r in start[name]]
        require(initial == t["ids"]["missing"], "initial groups")
        require(signature(initial) == limits[name]["assignment"]["missing"], "initial digest")
        pairs = []
        for row, (i, j) in zip(cases[name], t["pairs"], strict=True):
            axis = "xyz".index(row["axis"])
            sides = (tiles[i]["name"], tiles[j]["name"])
            require([int(row[k]) for k in "xyz"] == origin and
                    sides == (row["low"], row["high"]) and
                    int(row["survivors"]) == len(keys), "location")
            require(row["all_neighbors"].split() == [tiles[k]["name"] for k in t["neighbors"]],
                    "neighbors")
            for sign, k in [(-1, i), (1, j)]:
                target = origin.copy()
                target[axis] += sign * 256
                require(tiles[k]["origin"] == target, "opposing faces")
            pairs.append(sides)
        legs = contacts[name]
        for leg in legs:
            u = leg["measured"]
            require(0 <= u < len(keys) and nodes[u][0] in t["neighbors"]
                    and colors[u] == leg["tile"] and nodes[u][1] == leg["local"], "contact ID")
            require(0 < leg["mass"] <= leg["full"] and
                    leg["pass_leg"] == (leg["mass"] >= 24 and 2 * leg["mass"] > leg["full"]),
                    "contact majority")
        # Replay from starting IDs without consulting the saved final grouping.
        result = strand.project(colors, initial, legs, guard="all")
        final = result["ids"]
        require(result["initial"] == result["collisions"], "new conflict")
        require(final == [int(row["connected_group"]) for row in start[name]]
                == t["ids"]["connected26"], "reconnection " + name)
        require(signature(final) == limits[name]["assignment"]["connected26"], "final digest")
        merges += result["merges"]
        output[name] = (pairs, dict(zip(keys, initial)), dict(zip(keys, final)))
    total = sum(len(row[1]) for row in output.values())
    require(total == 15623, "surviving assignments")
    print(f"18 omissions, 20 axes, {total} surviving IDs, {merges} joins, no new conflicts")
    return output


def counts(table, tile, mapping):
    truth, estimate, joint = Counter(), Counter(), Counter()
    for ref, local, n in table[tile]["pairs"]:
        if ref:
            truth[ref] += n
        if local:
            # Zero is a legitimate group, unlike a zero local or reference label.
            group = mapping[tile, local]
            estimate[group] += n
            if ref:
                joint[ref, group] += n
    return truth, estimate, joint


def f1(total):
    ref, pred, both = total
    return 2 * both / (ref + pred) if ref + pred else None


def measure(output):
    table = json.loads((DATA / "drop/accounting.json").read_bytes())
    records_ = records(DATA / "strand/metrics.csv")
    sums = []
    for method, col in [("missing", 1), ("connected26", 2)]:
        expected = {r["name"]: r for r in records_ if r["dataset"] == "nondev"
                    and r["category"] == "opposed" and r["method"] == method}
        require(set(output) == set(expected), "evaluation cases")
        pooled = [0, 0, 0]
        undefined = 0
        for name, case in output.items():
            totals = [0, 0, 0]
            for low, high in case[0]:
                require(name not in (low, high), "center label in score")
                a, b = [counts(table, side, case[col]) for side in [low, high]]
                for idx in range(3):
                    totals[idx] += sum(n * b[idx][k] for k, n in a[idx].items())
            target = expected[name]
            require(totals == [int(target["opposite_" + k]) for k in ("truth", "pred", "tp")],
                    method + " " + name)
            score = f1(totals)
            if score is None:
                undefined += 1
                require(not target["opposite"], "undefined F1")
            else:
                require(abs(float(target["opposite"]) - score) < 1e-12, "case F1")
            pooled = [x + y for x, y in zip(pooled, totals)]
            if name == "external_08":
                print(name, method, "reference, predicted, correct", totals, "F1", score)
        require(undefined == 5, "empty cases")
        sums.append(pooled)
        print(method, "reference, predicted, correct", pooled, "pooled F1", f1(pooled))
    require(sums == [[18149441369273, 794994161227, 487738085079],
                     [18149441369273, 15145629049088, 10555751824348]], "pooled counts")
    return sums


if __name__ == "__main__":
    measure(reconnect())
