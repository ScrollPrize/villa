"""Run the fixed 58-cube test. Use from retrace with the order wheel installed.

The first pass reads only intensity. The second pass must reconstruct each
cube's full forecast before requesting its identity volume.
"""

from __future__ import annotations
import argparse
import csv
import gzip
import io
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import time
import numpy as np
from growpatch_retrace import propose, Unsupported
from growpatch_retrace.mesh import fingerprint
from growpatch_retrace_order import compare, flags
from growpatch_retrace_order.trace import METHODS
from study.sources import DIR, array, read, sha, Cache
from study import north as n

ROOT = Path(__file__).resolve().parent
RECEIPT = ROOT / "evidence/forecasts.csv.gz"
CORNERS = tuple(range(1, 9))
FIELDS = "total accepted right spatial attached strict other unknown ambiguous".split()
TESTS = ((64, False), (96, False), (96, True))


def population():
    b = read(DIR / "inputs.json")
    pool = {k: d for k, d in b.items() if d["group"] != "development"}
    if len(b) != 74 or len(pool) != 58 or len(n.CENTERS) != 9:
        raise ValueError("invalid roster")
    return dict(sorted(pool.items()))


def encode(rows):
    b = io.StringIO()
    w = csv.DictWriter(b, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return b.getvalue().encode("utf8")


def write(path, rows):
    data = encode(rows)
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=9, mtime=0)
    with path.open("xb") as f:
        f.write(data)
    return sha(data)


def load_lock(path, names):
    with gzip.open(path, "rt", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    intended = [(name, str(c)) for name in names for c in CORNERS]
    if [(r["case"], r["corner"]) for r in rows] != intended:
        raise ValueError("incomplete forecast roster")
    return {name: [x for x in rows if x["case"] == name] for name in names}


def frame(a, o, index):
    offset = np.array(n.CENTERS[index]) - 64
    box = tuple(slice(i, i + 128) for i in offset)
    p, f, _ = propose(a[box], o + offset[::-1])
    return p, f


def attempt(a, o, name, index):
    row = dict(case=name, corner=str(index), survey="", profiles="", failure="")
    row.update(dict.fromkeys(METHODS, ""))
    row["flags"] = ""
    p = f = run = None
    try:
        p, f = frame(a, o, index)
        row["survey"] = fingerprint(np.vstack((p, f)).astype("<f8"))
        run = compare(a, p, f[2], tangent=f[0], guide=f[1], origin=o, controls=True)
    except Unsupported as ex:
        row["failure"] = ("point " if p is None else "run ") + str(ex)
        return row, (p, f, run)
    row["profiles"] = sha(
        json.dumps(run.profiles, sort_keys=True, separators=(",", ":")).encode()
    )
    for method in METHODS:
        x = run.charts[method]
        if x is None:
            row[method] = "abstain " + run.unavailable[method]
            continue
        support = n.vertices(x.xyz, p, f)
        if not np.array_equal(support, x.valid):
            raise ValueError("vertex support")
        row[method] = fingerprint(x.xyz)
    if run.charts["ct"] is not None:
        row["flags"] = fingerprint(flags(run.charts["ct"], run.charts["order"]))
    return row, (p, f, run)


def review(a, b, code):
    """Count equally many unique ordinary vertices under all three rules."""
    ii, jj = np.indices(code.shape) * 2 - 64
    rr = ii**2 + jj**2
    valid = (code >= 2) & (rr > 144) & (rr <= 4096)
    members = np.flatnonzero(valid)
    sl = np.s_[32:97, 32:97]
    if a is None:
        if valid.any():
            raise ValueError("points without a chart")
        agreement = spread = support = rr
        chosen = np.array([], int)
    else:
        if np.any(valid & ~a.valid[sl]):
            raise ValueError("absent review site")
        agreement, spread, support = (x[sl] for x in (a.agreement, a.spread, a.support))
        chosen = np.flatnonzero(flags(a, b)[sl] & valid)
    k = len(chosen)

    def top(*keys):
        ix = np.lexsort((members, *(x.ravel()[members] for x in keys[::-1])))
        return members[ix[:k]]

    groups = dict(
        order=chosen, quality=top(agreement, -spread, -support), outer=top(-rr)
    )
    row = {"reviewed": k}
    for rule, ids in groups.items():
        if len(np.unique(ids)) != k:
            raise ValueError("budget")
        v = code.ravel()[ids]
        for value, key in (
            (4, "other"),
            (6, "strict"),
            (3, "unknown"),
            (5, "detached"),
        ):
            row[rule + "_" + key] = int((v == value).sum())
        if not np.isin(v, [3, 4, 5, 6]).all():
            raise ValueError("wrong class")
    return row


def assess(ids, o, name, charts):
    roster = []
    grades = []
    reviews = []
    for index, (p, f, run) in zip(CORNERS, charts, strict=True):
        where = dict(case=name, corner=index)
        if p is None:
            roster.append(dict(**where, status="no seed"))
            continue
        target, mask = n.same_material(ids, p - o)
        roster.append(dict(**where, status="assigned" if target else "unassigned"))
        if not target:
            continue
        rec = run.charts if run is not None else dict.fromkeys(METHODS)
        for method in METHODS:
            v = rec[method]
            for radius, tri in TESTS:
                tally, code = n.grade(
                    None if v is None else v.xyz,
                    p,
                    f,
                    o,
                    ids,
                    target,
                    mask,
                    radius,
                    tri,
                )
                if radius == 64 and method == "ct":
                    reviews.append(dict(**where, **review(v, rec["order"], code)))
                grades.append(
                    dict(
                        **where,
                        method=method,
                        radius=radius,
                        triangles=int(tri),
                        absent=int(v is None),
                        **tally,
                    )
                )
    return roster, grades, reviews


def worker(name, entry, get, prior):
    start = time.process_time()
    o = np.array(entry["origin_xyz"])
    a = array(get, name, "ct", entry["ct"], o)
    forecasts = []
    charts = []
    for index in CORNERS:
        row, values = attempt(a, o, name, index)
        forecasts.append(row)
        charts.append(values)
    elapsed = time.process_time() - start
    if prior is None:
        return forecasts, elapsed, None
    if prior != forecasts:
        raise ValueError("forecast mismatch before identity access " + name)
    record = read(DIR / "labels.json")[name]["truth"]
    ids = array(get, name, "truth", record, o)
    return forecasts, elapsed, assess(ids, o, name, charts)


def run(out, jobs, get, *, grade=False, lock=RECEIPT, only=None):
    bank = population()
    if only is not None and only not in bank:
        raise ValueError("unknown case")
    if not 1 <= jobs <= 16:
        raise ValueError("workers")
    prior = load_lock(lock, bank) if grade else {}
    subjects = [only] if only else list(bank)
    out = Path(out).resolve()
    if out.is_relative_to(DIR.parent):
        raise ValueError("write outside the repository")
    out.mkdir(parents=True, exist_ok=False)
    staging = out / "parts"
    staging.mkdir()
    completed = {}
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        futures = {
            pool.submit(worker, name, bank[name], get, prior.get(name)): name
            for name in subjects
        }
        for job in as_completed(futures):
            name = futures[job]
            item = completed[name] = job.result()
            snap = json.dumps(item, separators=(",", ":"), allow_nan=False).encode()
            with (staging / (name + ".json.gz")).open("xb") as dest:
                dest.write(gzip.compress(snap, mtime=0))
            print(len(completed), name, len(item[0]), round(item[1], 2), flush=True)
    order = [completed[name] for name in subjects]
    print(
        "forecasts", write(out / "forecasts.csv.gz", [r for x in order for r in x[0]])
    )
    write(
        out / "cpu.csv",
        [dict(case=k, cpu_seconds=f"{completed[k][1]:.6f}") for k in subjects],
    )
    if grade:
        for i, title in enumerate(("starts", "scores", "review")):
            values = [r for x in order for r in x[2][i]]
            if values:
                print(title, write(out / (title + ".csv.gz"), values))


def main(get=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "grade"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=get is None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--only")
    parser.add_argument("--lock", type=Path, default=RECEIPT)
    opt = parser.parse_args()
    if get is None:
        get = Cache(opt.cache, opt.download)
    run(
        opt.output,
        opt.jobs,
        get,
        grade=opt.phase == "grade",
        lock=opt.lock,
        only=opt.only,
    )


if __name__ == "__main__":
    main()
