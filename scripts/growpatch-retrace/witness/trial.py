"""Predict without ID volumes, then independently replay every decision before grading."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np

from growpatch_retrace.mesh import canonical, sha, fingerprint
from growpatch_witness import policy
from growpatch_witness.return_path import square, RING
from order import experiment as exp, transitions as tr, tally
from study.sources import DIR, Cache, array, read

HERE = Path(__file__).resolve().parent
LOCK = HERE / "evidence/forecast.csv.gz"
BUDGETS = ("panel", "top32", "equal")
MODELS = ("return", "matched")


def require(test, message):
    if not test:
        raise ValueError(message)


def selections(item):
    valid = item.measurements.valid
    slots = int(item.measurements.conflict.sum())
    members = np.flatnonzero(valid)
    out = {}
    for name in policy.METHODS:
        d = item.decisions[name]
        require(np.array_equal(np.sort(d.order), members), "not a permutation")
        panel = np.flatnonzero(valid & square(d.view))
        require(0 < len(panel) <= 81 and valid[d.view], "empty panel")
        out[name, "panel"] = panel
        out[name, "top32"] = d.order[:32]
        out[name, "equal"] = d.order[:slots]
    require(
        np.array_equal(np.sort(out["warning", "equal"]),
                       np.flatnonzero(item.measurements.conflict)),
        "unreconciled warning ranking",
    )
    return out


def decision_hash(items):
    """Commit to maps, rankings, panel coordinates and forecast scores without exporting geometry."""
    layers = []
    for item in items:
        if item is None:
            layers.append(None)
            continue
        layers.append({
            "valid": fingerprint(item.measurements.valid),
            "flags": fingerprint(item.measurements.conflict),
            "maps": {k: fingerprint(v.astype("<i8")) for k, v in item.risks.items()},
            "score": item.scores,
            "choices": {
                k: [v.view, fingerprint(v.order.astype("<i8"))]
                for k, v in item.decisions.items()
            },
        })
    return sha(canonical(layers))


def forecast(name, corner, a, origin, previous):
    historical, (point, _, run) = exp.attempt(a, origin, name, corner)
    require(historical == previous, ("old forecast changed", name, corner))
    row = dict(case=name, corner=str(corner), digest="", pick="", ablation="")
    if point is None:
        return row, None
    require(run is not None and all(run.charts[k] is not None for k in ("ct", "order")),
            "missing historical pair")
    first, second = policy.review(a, origin, run.charts["ct"], run.charts["order"])
    row.update(
        digest=decision_hash((first, second)),
        pick=policy.recommend(first, second),
        ablation=policy.recommend(first, second, "matched"),
    )
    return row, (point, run.charts["ct"], selections(first))


def score(row, saved, ids, origin, reference):
    p, chart, choices = saved
    target, component = tr.seed_mask(ids, p, origin)
    code = tr.ray_classes(chart, ids, origin, target, component)
    require(np.array_equal(RING, tr.REGION), "border")
    counts = np.bincount(code[RING], minlength=5).tolist()
    r = reference
    require(counts == [
        r["total"] - r["accepted"], r["unknown"], r["other"],
        r["right"] - r["strict"], r["strict"],
    ], ("class drift", row["case"], row["corner"]))
    results = []
    for (method, budget), ix in choices.items():
        values = code.ravel()[ix]
        freq = np.bincount(values, minlength=5)
        require(freq[0] == 0 and int(sum(freq)) == len(ix), "selected missing")
        results.append(dict(
            case=row["case"], corner=row["corner"], method=method, budget=budget,
            seen=len(ix), unknown=int(freq[1]), other=int(freq[2]),
            detached=int(freq[3]), strict=int(freq[4]),
        ))
    return results


def cube(name, entry, get, previous, locked, reference):
    start = time.process_time()
    origin = np.array(entry["origin_xyz"])
    a = array(get, name, "ct", entry["ct"], origin)
    parts = [forecast(name, i, a, origin, prior)
             for i, prior in zip(exp.CORNERS, previous, strict=True)]
    forecasts = [x for x, _ in parts]
    elapsed = time.process_time() - start
    if locked is None:
        return forecasts, [], elapsed
    require(forecasts == locked, "review changed before truth " + name)
    require([int(row["corner"]) for row, saved in parts if saved is not None]
            == list(reference), "assignment drift")
    ids = array(get, name, "truth", read(DIR / "labels.json")[name]["truth"], origin)
    rows = []
    for row, saved in parts:
        if saved is not None:
            rows.extend(score(row, saved, ids, origin, reference[int(row["corner"])]))
    return forecasts, rows, elapsed


def run(out, jobs, get, *, grade=False, lock=LOCK, only=None):
    bank = exp.population()
    previous = exp.load_lock(exp.RECEIPT, bank)
    reference = {}
    locked = {}
    if grade:
        locked = exp.load_lock(lock, bank)
        assigned, _, scores, _, _ = tally.audit(tally.DATA, bank)
        for n, i in assigned:
            reference.setdefault(n, {})[i] = scores[(n, i), "ct", 64, 0]
    names = [only] if only else list(bank)
    require(set(names) <= set(bank) and 1 <= jobs <= 8, "invalid case or workers")
    out = Path(out).resolve()
    require(not out.is_relative_to(DIR.parent), "use fresh external output")
    out.mkdir(parents=True)
    done = {}
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        tasks = {pool.submit(cube, n, bank[n], get, previous[n],
                             locked.get(n), reference.get(n)): n for n in names}
        for fut in as_completed(tasks):
            n = tasks[fut]
            done[n] = fut.result()
            print("verified", len(done), "/", len(names), n, round(done[n][-1], 2),
                  flush=True)
    for i, k in enumerate(("forecast", "scores")):
        if grade or not i:
            rows = [r for n in names for r in done[n][i]]
            print(k, len(rows), exp.write(out / (k + ".csv.gz"), rows))
    times = [dict(case=n, seconds=f"{done[n][2]:.5f}") for n in names]
    exp.write(out / "cpu.csv", times)


def main(get=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["predict", "grade"])
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, required=get is None)
    p.add_argument("--download", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--only")
    p.add_argument("--lock", type=Path, default=LOCK)
    args = p.parse_args()
    run(
        args.output, args.jobs, Cache(args.cache, args.download) if get is None else get,
        grade=args.mode == "grade", lock=args.lock, only=args.only,
    )


if __name__ == "__main__":
    main()
