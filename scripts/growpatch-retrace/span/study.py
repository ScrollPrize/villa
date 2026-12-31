"""Run the sparse-survey comparison without copying source material into the project."""

import argparse, json
import gc, time
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from study.compare import write_csv
from study.sources import DIR, read, Cache, array
from study.run import canonical
from . import reference as ref
from .base import digest, sha
from .surface import interpolate, sample
from .archive import Field, ROOT
from .proposal import METHODS, propose
from .measure import compare_geometry, by_cell, hand_checks

BLOCKS = {
    "development": ["blind_33", "external_09"],
    "first": ["blind_17", "blind_29"],
    "second": ["blind_17", "blind_29"],
}


def blocks(get, name):
    loc = read(DIR / "inputs.json")
    labels = read(DIR / "labels.json")
    result = []
    for key in BLOCKS[name]:
        origin = loc[key]["origin_xyz"]
        a = array(get, key, "truth", labels[key]["truth"], origin)
        result.append((key, np.array(origin), a))
    return result


def fit(field, anchors, step=32, methods=METHODS):
    q, n = interpolate(anchors, step)
    field.load(field.plan(q, n))
    start = time.process_time()
    ct = sample(q, n, field)
    times = {"samples": time.process_time() - start}
    out = {}
    for m in methods:
        start = time.process_time()
        out[m] = propose(q, n, ct, step, anchors, m)
        times[m] = time.process_time() - start
        print(
            m,
            "quads",
            out[m].report["quads"],
            "scale",
            out[m].report["scale"],
            "CPU",
            round(times[m], 3),
            flush=True,
        )
    return out, q, n, ct, times


def fetch_public(url, limit):
    if not url.startswith((ROOT, ref.HISTORIC)):
        raise ValueError("not the selected public dataset")
    with urlopen(url, timeout=120) as f:
        if not f.geturl().startswith((ROOT, ref.HISTORIC)):
            raise ValueError("redirection")
        x = f.read(limit + 1)
    if not 0 < len(x) <= limit:
        raise ValueError("response size")
    return x


def predict(field, mesh, win):
    anchors = ref.sample(mesh, win, 64).astype("<f4")
    out, q, n, ct, elapsed = fit(field, anchors)
    entry = dict(
        name=win.name,
        mesh=win.mesh,
        anchor_grid=list(anchors.shape[:2]),
        anchors=int(anchors.size // 3),
        anchor_xyz_sha256=digest(anchors),
        source_sha256=ref.MESHES[win.mesh][1],
        ct_rays_sha256=digest(ct),
        results={m: d.report for m, d in out.items()},
    )
    return entry, anchors, out, q, n, ct, elapsed


def assess(win, mesh, out, n, get):
    # Only use the full chart after matching all forecast digests.
    t = ref.sample(mesh, win, 2)
    rows = []
    for m, surf in out.items():
        stats, d = compare_geometry(surf.xyz, t, n, m, 32)
        print(
            win.name,
            m,
            "sites",
            stats["sites"],
            "MAE",
            round(stats["mean_abs_voxels"], 6),
            "tail",
            round(stats["tail"], 6),
            flush=True,
        )
        rows.append(dict(window=win.name, **stats))
    differences = by_cell(t, n, out, 32)
    identity, maps, ref_id, where = hand_checks(blocks(get, win.name), t, out, 32)
    for r in identity:
        if r["scope"] == "all":
            print(
                "ID",
                win.name,
                r["method"],
                r["target"],
                r["right"],
                r["other"],
                flush=True,
            )
    return (
        rows,
        [dict(window=win.name, **r) for r in differences],
        [dict(window=win.name, **r) for r in identity],
        (t, maps, ref_id, where),
    )


def record(windows, source, get, folder, lock=None, render=None):
    if folder.exists():
        raise ValueError("choose a new directory")
    folder.mkdir(parents=True)
    known = read(lock) if lock else None
    field = Field(source, known["chunks"] if known else None)
    lookup = lru_cache(maxsize=1)(ref.get_object)
    forecasts = {}
    geometry, cell, identity, performance = [], [], [], []
    for win in windows:
        mesh = lookup(source, win.mesh)
        entry, anchors, out, q, n, ct, elapsed = predict(field, mesh, win)
        name = win.name
        forecasts[name] = entry
        performance.append(dict(window=name, **elapsed))
        if known is not None:
            if canonical(known["regions"][name]) != canonical(entry):
                raise ValueError("changed proposal " + name)
            rows, pieces, ids, views = assess(win, mesh, out, n, get)
            geometry.extend(rows)
            cell.extend(pieces)
            identity.extend(ids)
            if render:
                render(folder, win, anchors, q, n, ct, out, field, views)
            del rows, pieces, ids, views
        del anchors, out, q, n, ct, mesh
        gc.collect()
    book = dict(regions=forecasts, chunks=field.receipts)
    if known is not None and canonical(book) != canonical(known):
        raise ValueError("roster or input set changed")
    with (folder / "forecasts.json").open("xb") as f:
        f.write(canonical(book))
    write_csv(folder / "cpu.csv", performance)
    if known:
        write_csv(folder / "geometry.csv", geometry)
        write_csv(folder / "cells.csv", cell)
        write_csv(folder / "identity.csv", identity)


def main(private=None, local=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--verify",
        type=Path,
        help="enables scoring and checks locked data and geometry",
    )
    p.add_argument("--figures", action="store_true")
    if private is None:
        p.add_argument("--download", action="store_true", required=True)
        p.add_argument(
            "--cache",
            type=Path,
            required=True,
            help="private source directory for hand labels",
        )
    a = p.parse_args()
    if a.figures:
        if a.verify is None:
            raise ValueError("requires --verify")
        from .plates import render
    else:
        render = None
    record(
        ref.WINDOWS,
        local or fetch_public,
        private or Cache(a.cache, a.download),
        a.output,
        a.verify,
        render,
    )


if __name__ == "__main__":
    main()
