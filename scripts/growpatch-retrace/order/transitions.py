"""Decompose the locked result. Never update a chart, flag or rule.

A second grader uses constrained propagation to traverse connected components
from their anchors. Each individual marginal must match the released counts.
The only output is a table of paired class counts on the same survey rays.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from . import experiment as exp
from study.sources import DIR, array, Cache, read

KINDS = ("absent", "unknown", "other", "detached", "strict")
DEST = exp.ROOT / "evidence"
EXT = np.s_[32:97, 32:97]
Y, X = np.mgrid[-64:66:2, -64:66:2]
R2 = X**2 + Y**2
REGION = (R2 > 144) & (R2 <= 4096)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def seed_mask(ids, p, origin):
    pt = np.asarray(p) - np.asarray(origin)
    center = tuple(np.floor(pt[::-1] + 0.5).astype(int))
    target = int(ids[center])
    require(target > 0, "missing start label")
    start = np.zeros(ids.shape, bool)
    start[center] = True
    within = ndi.binary_propagation(
        start, structure=np.ones((3, 3, 3), bool), mask=ids == target
    )
    return target, within


def ray_classes(chart, ids, origin, target, mask):
    """0..4 in KINDS order. The center is used for paths but never counted."""
    r = np.zeros(REGION.shape, np.uint8)
    if chart is None:
        return r
    v = chart.xyz[EXT]
    valid = (v >= 0).all(axis=-1)
    require(np.array_equal(valid, chart.valid[EXT]), "coordinate validity")
    pos = np.floor(v[valid].astype("d") - origin + 0.5).astype(int)
    inside = ((pos >= 0) & (pos < np.array(ids.shape)[::-1])).all(1)
    index = tuple(pos[inside].T[::-1])
    identity = np.zeros(len(pos), ids.dtype)
    identity[inside] = ids[index]
    r[valid] = np.where(identity == target, 3, np.where(identity, 2, 1))
    keep = np.zeros(len(pos), bool)
    keep[inside] = mask[index]
    traverse = np.zeros_like(valid)
    traverse[valid] = keep
    traverse &= R2 <= 4096
    within = ndi.binary_propagation(
        traverse & (R2 <= 16),
        mask=traverse,
        structure=ndi.generate_binary_structure(2, 1),
    )
    r[within] = 4
    return r


def pair(base, other, normal):
    if base is None:
        return np.zeros_like(REGION)
    a = base.xyz[EXT].astype("d")
    valid = (a >= 0).all(-1)
    if other is None:
        return valid
    b = other.xyz[EXT].astype("d")
    return valid & ((b < 0).any(-1) | (abs((b - a) @ normal) >= 4.0))


def tabulate(name, corner, old, new, marked):
    # Write only occupied cells. Disjoint integer encodings avoid ordering ties.
    require(old.shape == new.shape == marked.shape == REGION.shape, "dimensions")
    require(not np.any(marked & (old == 0)), "flag on absent baseline")
    require(old.max() < 5 and new.max() < 5, "class")
    codes = (25 * marked.astype(int) + 5 * old + new)[REGION]
    return [
        dict(
            case=name,
            corner=corner,
            flag=i // 25,
            before=KINDS[i // 5 % 5],
            after=KINDS[i % 5],
            sites=int(count),
        )
        for i, count in enumerate(np.bincount(codes, minlength=50))
        if count
    ]


def worker(name, entry, get, prior):
    origin = np.asarray(entry["origin_xyz"])
    a = array(get, name, "ct", entry["ct"], origin)
    pieces = [exp.attempt(a, origin, name, i) for i in exp.CORNERS]
    require([x[0] for x in pieces] == prior, "forecast mismatch " + name)
    record = read(DIR / "labels.json")[name]["truth"]
    ids = array(get, name, "truth", record, origin)
    result = []
    for corner, (_, (p, f, run)) in zip(exp.CORNERS, pieces, strict=True):
        if p is None:
            continue
        target, mask = seed_mask(ids, p, origin)
        base, other = (run.charts[k] for k in ("ct", "order"))
        old, new = (ray_classes(q, ids, origin, target, mask) for q in (base, other))
        marked = pair(base, other, base.axes[2] if base is not None else f[2])
        result.extend(tabulate(name, corner, old, new, marked))
    return result


def main(get=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=get is None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--only")
    opts = parser.parse_args()
    if get is None:
        get = Cache(opts.cache, opts.download)
    require(
        1 <= opts.jobs <= 12
        and str(opts.output).endswith(".csv.gz")
        and not opts.output.exists(),
        "arguments",
    )
    roster = exp.population()
    lock = exp.load_lock(exp.RECEIPT, roster)
    if opts.only:
        roster = {opts.only: roster[opts.only]}
    found = {}
    from .transition_check import verify

    with ProcessPoolExecutor(
        max_workers=opts.jobs, mp_context=get_context("spawn")
    ) as service:
        futures = {
            service.submit(worker, k, r, get, lock[k]): k for k, r in roster.items()
        }
        for future in as_completed(futures):
            k = futures[future]
            result = future.result()
            verify(result, {k})
            found[k] = result
            print(len(found), k, len(result), flush=True)
    output = [v for k in roster for v in found[k]]
    verify(output, set(roster))
    print("Ray transition hash", exp.write(opts.output, output))


if __name__ == "__main__":
    main()
