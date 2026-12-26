"""Grade sealed predictions in the same physical frame as the hand trace."""

import argparse
import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from . import trial as t
from .trial import require

CLASSES = ("missing", "near", "middle", "far")


def status(pred, target, remote):
    require(
        pred.shape == target.shape and pred.ndim == 2 and pred.shape[1] == 3,
        "alignment",
    )
    valid = (pred >= 0).all(1)
    require(np.all(valid | (pred == -1).all(1)) and np.isfinite(pred).all(), "vertex")
    d = np.linalg.norm(pred - target, axis=1)
    kinds = np.select([~valid, d <= 3.0, d <= 7.0], [0, 1, 2], 3)
    counts = {name: int(np.sum(kinds == i)) for i, name in enumerate(CLASSES)}
    distant = pred[kinds == 3]
    counts["remote"] = (
        int(np.sum(cKDTree(remote).query(distant)[0] <= 3.0))
        if len(remote) and len(distant)
        else 0
    )
    return kinds, counts


def assess(line, arc, rows, record):
    outcomes = []
    changes = []
    for r, view in zip(rows, record, strict=True):
        num, h = r["line"], r["half"]
        i = t.place(num, h, len(line))
        require(i == r["index"] and len(line) == r["points"], "survey vertex")
        if r["survey"]:
            _, p, frame, _ = t.survey(num, h, line, arc)
            require(
                t.mesh.fingerprint(np.vstack((p, frame)).astype("<f8")) == r["survey"],
                "survey hash",
            )
        target = t.at(line, arc, arc[i] + t.DISTANCES)
        remote = line[abs(arc - arc[i]) > 512]
        codes = {}
        for name, pred in zip(t.ALL, view, strict=True):
            codes[name], counts = status(pred, target, remote)
            outcomes.append(dict(line=num, half=h, method=name, **counts))
        changes.append(
            dict(
                line=num,
                half=h,
                **{
                    a + "_to_" + b: int(
                        np.sum((codes["ct"] == u) & (codes["order"] == v))
                    )
                    for u, a in enumerate(CLASSES)
                    for v, b in enumerate(CLASSES)
                },
            )
        )
    return outcomes, changes


def score(folder, number, locked):
    r, values = t.load_pair(folder, number)
    require(r == locked[number], "different predictions")
    name = r[0]["name"]
    require(name == r[1]["name"] and "/" not in name and ".." not in name, "name")
    b = t.get(t.SRC + name, 64000000)
    require(t.digest(b) == r[0]["source"] == r[1]["source"], "line source changed")
    return assess(*t.decode(b), r, values)


def csv_data(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def run(folder, dest, workers, only=None):
    require(
        1 <= workers <= 5 and not dest.resolve().is_relative_to(t.REPO),
        "use 1..5 workers outside checkout",
    )
    require(
        (folder / "code.sha256").read_bytes() == t.code().encode(), "changed source"
    )
    whole = [json.loads(l) for l in t.RECEIPT.read_text().splitlines()]
    require(
        [(r["line"], r["half"]) for r in whole]
        == [(i, h) for i in t.NAMES for h in (0, 1)],
        "incomplete forecasts",
    )
    chosen = t.NAMES if only is None else [only]
    locked = {i: [r for r in whole if r["line"] == i] for i in chosen}
    require(
        (folder / "forecasts.jsonl").read_bytes()
        == b"".join(t.encoded(r) for i in chosen for r in locked[i]),
        "forecast lock",
    )
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda i: score(folder, i, locked), chosen))
    dest.mkdir(parents=True, exist_ok=False)
    for k, name in enumerate(("outcomes", "changes")):
        data = csv_data([x for pair in results for x in pair[k]])
        t.save(dest / (name + ".csv"), data)
        print(name, t.digest(data))


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("folder", type=Path)
    q.add_argument("output", type=Path)
    q.add_argument("--workers", type=int, default=2)
    q.add_argument(
        "--download",
        action="store_true",
        required=True,
        help="retrieve the public hand traces again",
    )
    q.add_argument("--only", type=int, choices=t.NAMES)
    opt = q.parse_args()
    run(opt.folder, opt.output, opt.workers, opt.only)
