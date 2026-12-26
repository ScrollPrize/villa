"""Recreate historical counts, correct one comparator and score a single inspection."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from growpatch_retrace_order import flags
from study.sources import array, Cache, DIR, read
from .. import experiment as exp, transitions as tr, tally
from . import paths as p

METHODS = ("path", "quality", "outer")


def require(ok, source):
    if not ok:
        raise ValueError(source)


def controls(chart, members):
    match, span, den = (
        a[p.EXT] for a in (chart.agreement, chart.spread, chart.support)
    )
    require(
        all(np.isfinite(x.ravel()[members]).all() for x in (match, span, den)),
        "quality",
    )
    corrected = p.rank(members, match, -span, den)
    old = p.rank(members, match, -span, -den)
    literal = sorted(
        members.tolist(),
        key=lambda i: (int(match.flat[i]), -float(span.flat[i]), float(den.flat[i]), i),
    )
    require(corrected.tolist() == literal, "tie order")
    return corrected, old


def selection(scan, origin, base, alt):
    """This step has no access to reference labels."""
    if base is None:
        emp = np.empty(0, int)
        return emp, emp, emp, emp, emp, {k: emp for k in METHODS}
    marks = flags(base, alt)
    keep = p.RING & base.valid[p.EXT]
    members = np.flatnonzero(keep)
    flagged = np.flatnonzero(keep & marks[p.EXT])
    k = len(flagged)
    fixed, old = controls(base, members)
    radius = p.rank(members, -p.R2)
    eligible = keep & ~marks[p.EXT]
    remaining = np.flatnonzero(eligible)
    path = remaining
    if len(remaining):
        dist, local = p.measure(scan, origin, base.axes[2], base.xyz[p.EXT])
        path = p.rank(remaining, -dist, -local)
        panel = tuple(x + 32 for x in p.choose(path))
        require(
            panel == p.propose_row(scan, origin, base.axes[2], base.xyz, marks),
            "operator selection",
        )
    ranks = dict(
        path=path,
        quality=fixed[eligible.ravel()[fixed]],
        outer=radius[eligible.ravel()[radius]],
    )
    for m, rank in ranks.items():
        require(np.array_equal(np.sort(rank), remaining), "support of " + m)
    return flagged, old[:k], fixed[:k], radius[:k], remaining, ranks


def counts(code, idx):
    values = code.ravel()[idx]
    bins = np.bincount(values, minlength=len(tr.KINDS))
    require(not bins[0] and bins.sum() == len(idx) and len(bins) == 5, "categories")
    return {k: int(c) for k, c in zip(tr.KINDS[1:], bins[1:], strict=True)}


def grade(where, prepared, code, prev, baseline):
    flags, old, fixed, edge, remaining, ranks = prepared
    require(
        len(flags) == prev["reviewed"] == len(fixed) == len(old) == len(edge), "budget"
    )
    accepted = np.flatnonzero((code != 0) & p.RING)
    require(np.array_equal(np.sort(np.r_[flags, remaining]), accepted), "map support")
    for k, n in counts(code, accepted).items():
        expected = (
            baseline[k] if k != "detached" else baseline["right"] - baseline["strict"]
        )
        require(expected == n, "class " + k)
    for key, sites in (("order", flags), ("quality", old), ("outer", edge)):
        for k, n in counts(code, sites).items():
            require(prev[key + "_" + k] == n, (where, key, k, n, prev[key + "_" + k]))
    update = {**where, **prev}
    for k, n in counts(code, fixed).items():
        update["quality_" + k] = n
    action = {
        **where,
        "reordered": len(np.setdiff1d(fixed, old)),
        "available": len(remaining),
    }
    for method, rank in ranks.items():
        row, col = p.choose(rank)
        section = remaining[remaining // p.N == row]
        if len(rank):
            require(row * p.N + col in section, "section")
        else:
            require((row, col) == (-1, -1), "unexpected choice")
        for part, idx in (("section", section), ("points", rank[:32])):
            prefix = method + "_" + part + "_"
            action[prefix + "seen"] = len(idx)
            for k, n in counts(code, idx).items():
                action[prefix + k] = n
    return update, action


def one(name, entry, cache, forecasts, scores, old):
    origin = np.array(entry["origin_xyz"])
    a = array(cache, name, "ct", entry["ct"], origin)
    pieces = [exp.attempt(a, origin, name, i) for i in exp.CORNERS]
    require([x[0] for x in pieces] == forecasts, "forecast " + name)
    plans = []
    for corner, (_, (point, frame, run)) in zip(exp.CORNERS, pieces, strict=True):
        if point is None:
            continue
        base, bound = (
            run.charts[m] if run is not None else None for m in ("ct", "order")
        )
        sel = selection(a, origin, base, bound)
        plans.append((corner, point, base, sel))
    require([x[0] for x in plans] == list(old), "assignment roster")
    record = read(DIR / "labels.json")[name]["truth"]
    ids = array(cache, name, "truth", record, origin)
    result = []
    for corner, point, base, sel in plans:
        label, mask = tr.seed_mask(ids, point, origin)
        code = tr.ray_classes(base, ids, origin, label, mask)
        where = dict(case=name, corner=corner)
        result.append(grade(where, sel, code, old[corner], scores[corner]))
    return result


def run(out, jobs, cache, only=None):
    bank = exp.population()
    assigned, _, scores, reviews, _ = tally.audit(tally.DATA, bank)
    forecasts = exp.load_lock(exp.RECEIPT, bank)
    names = [only] if only is not None else list(bank)
    require(set(names) <= set(bank) and 1 <= jobs <= 8, "case or workers")
    out = Path(out).resolve()
    require(not out.is_relative_to(DIR.parent), "use an external directory")
    out.mkdir(parents=True, exist_ok=False)
    complete = {}
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        queue = {}
        for name in names:
            old = {i: reviews[k, i] for k, i in assigned if k == name}
            ct = {i: scores[(name, i), "ct", 64, 0] for i in old}
            queue[
                pool.submit(one, name, bank[name], cache, forecasts[name], ct, old)
            ] = name
        for job in as_completed(queue):
            name = queue[job]
            complete[name] = job.result()
            print("Verified", len(complete), "/", len(names), name, flush=True)
    for i, key in enumerate(("corrected", "actions")):
        rows = [item[i] for name in names for item in complete[name]]
        print(key, exp.write(out / (key + ".csv.gz"), rows))


def main(get=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--cache", type=Path, required=get is None)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only")
    args = ap.parse_args()
    run(
        args.output,
        args.jobs,
        Cache(args.cache, args.download) if get is None else get,
        args.only,
    )


if __name__ == "__main__":
    main()
