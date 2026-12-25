"""Train the two small review rankers on the 16 designated development cubes only."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from growpatch_retrace import Unsupported
from growpatch_retrace_order import compare
from growpatch_witness.features import measure, BASIC, NAMES
from order import experiment as exp, transitions as tr
from study.sources import array, Cache, DIR, read


def development():
    source = read(DIR / "inputs.json")
    dev = {k: r for k, r in source.items() if r["group"] == "development"}
    if len(dev) != 16 or len(source) != 74:
        raise ValueError("development roster")
    for t in dev.values():
        for s in exp.population().values():
            if max(abs(np.subtract(t["origin_xyz"], s["origin_xyz"]))) < 256:
                raise ValueError("overlapping cubes")
    return dev


def collect(name, entry, get):
    if entry["group"] != "development":
        raise ValueError("not a training cube")
    origin = np.array(entry["origin_xyz"])
    a = array(get, name, "ct", entry["ct"], origin)
    ids = array(get, name, "truth", read(DIR / "labels.json")[name]["truth"], origin)
    rows = []
    X, Y = [], []
    for i in exp.CORNERS:
        row = dict(case=name, corner=i, status="unsupported", sites=0, other=0)
        rows.append(row)
        try:
            p, f = exp.frame(a, origin, i)
            pair = compare(a, p, f[2], tangent=f[0], guide=f[1], origin=origin)
        except Unsupported:
            continue
        base = pair.charts["ct"]
        if base is None:
            continue
        item = measure(a, origin, base, pair.charts["order"])
        center = tuple(np.floor((p - origin)[::-1] + 0.5).astype(int))
        if not ids[center]:
            row["status"] = "unlabeled_seed"
            continue
        code = tr.ray_classes(base, ids, origin, *tr.seed_mask(ids, p, origin))
        if not np.array_equal(item.valid, (code > 0) & tr.REGION):
            raise ValueError("development support")
        x = item.x[item.valid]
        y = (code[item.valid] == 2).astype(float)
        row.update(status="scored", sites=len(x), other=int(y.sum()))
        X.append(x)
        Y.append(y)
    return rows, np.vstack(X), np.concatenate(Y)


def coefficients(x, y, penalty=40.0):
    if not 0 < y.sum() < len(y):
        raise ValueError("both outcomes required")
    w = np.zeros(x.shape[1])
    w[0] = np.log(y.mean() / (1 - y.mean()))
    ridge = penalty * np.eye(len(w))
    ridge[0, 0] = 0
    for _ in range(60):
        prob = expit(x @ w)
        g = x.T @ (prob - y) + ridge @ w
        if np.max(np.abs(g)) < 1e-7:
            return np.round(w, 7).tolist()
        h = (x.T * (prob * (1 - prob))) @ x + ridge
        delta = np.linalg.solve(h, g)
        w -= delta / max(1.0, np.max(abs(x @ delta)) / 2.0)
    raise RuntimeError("fit did not converge")


def run(get, jobs, dest):
    dest = Path(dest).resolve()
    if dest.is_relative_to(DIR.parent) or not 1 <= jobs <= 8:
        raise ValueError("external output, jobs between 1 and 8")
    dest.mkdir(parents=True)
    train = development()
    result = {}
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        handles = {pool.submit(collect, n, v, get): n for n, v in train.items()}
        for fut in as_completed(handles):
            n = handles[fut]
            result[n] = fut.result()
            print(len(result), n, len(result[n][2]), int(result[n][2].sum()), flush=True)
    data = [result[n] for n in sorted(result)]
    rows = [row for part, _, _ in data for row in part]
    print("rows", exp.write(dest / "development.csv", rows))
    x = np.vstack([m for _, m, _ in data])
    y = np.concatenate([v for _, _, v in data])
    print(len(y), "sites", int(y.sum()), "wrong")
    terms = {
        "fields": NAMES, "matched": coefficients(x[:, :len(BASIC)], y),
        "return": coefficients(x, y),
    }
    out = json.dumps(terms, indent=2) + "\n"
    print(out)
    (dest / "weights.json").write_text(out, encoding="utf8")


def main(get=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cache", type=Path, required=get is None)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(Cache(args.cache, args.download) if get is None else get, args.jobs, args.output)


if __name__ == "__main__":
    main()
