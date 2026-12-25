"""Re-run configured development variants. Keep this separate from the 58-cube evaluation."""

from __future__ import annotations
import argparse
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from growpatch_retrace_order import compare
from growpatch_retrace.mesh import fingerprint
from study.sources import read, DIR, array, Cache
from study import north as n, registered as reg
from . import discovery
from .experiment import frame, write, review

DIAGNOSTIC = {(n.CUBES[0], 4), (n.CUBES[0], 5), (n.CUBES[5], 8)}
E = DIR.parent / "evidence/north"


def same(a, b):
    if (a is None) != (b is None) or (
        a is not None and not np.array_equal(a.xyz, b.xyz)
    ):
        raise ValueError("algorithm drift")


def charts(a, o, p, f, explore):
    result = compare(a, p, f[2], tangent=f[0], guide=f[1], origin=o, controls=True)
    out = dict(result.charts)
    if explore:
        early = discovery.fragments(a, p, f, o)
        selected = discovery.choices(a, p, f, o)
        same(out["ct"], early.pop("ct"))
        same(out["ct"], selected.pop("ct"))
        same(out["order"], selected.pop("guard"))
        out.update(early, **selected)
    return out


def run(name, get, north_get):
    northern = name in n.CUBES
    if northern:
        a, _, _ = reg.member(north_get, name, "volume")
        starts = read(E / "predictions.json")[name]["starts"]
        o = n.origin(name)
        sets = []
        for i in range(9):
            p, f = frame(a, o, i)
            runs = charts(a, o, p, f, (name, i) in DIAGNOSTIC)
            for m in ("ct", "reentry"):
                if fingerprint(runs[m].xyz) != starts[i]["methods"][m]["xyz"]:
                    raise ValueError((name, i, "different archived control", m))
            sets.append((p, f, runs))
        ids, r, _ = reg.member(north_get, name, "mask", a)
        ref = read(E / "identities.json")[name]
        if any(r[k] != ref[k] for k in ("voxels", "sha256")):
            raise ValueError(name + " identities")
    else:
        entry = read(DIR / "inputs.json")[name]
        if entry["group"] != "development":
            raise ValueError("unknown development case")
        o = np.array(entry["origin_xyz"])
        a = array(get, name, "ct", entry["ct"], o)
        p = np.asarray(entry["seed_xyz"])
        f = np.stack(
            [entry[k] for k in ("tangent_u_xyz", "tangent_v_xyz", "normal_xyz")]
        )
        sets = [(p, f, charts(a, o, p, f, True))]
        ids = array(get, name, "truth", read(DIR / "labels.json")[name]["truth"], o)
    scores = []
    marks = []
    for i, (p, f, methods) in enumerate(sets):
        t, mask = n.same_material(ids, p - o)
        status = dict(
            case=name,
            start=i,
            group="north" if northern else "development",
            selected=int((name, i) in DIAGNOSTIC),
        )
        radius = 64 if northern else 96
        for method, v in methods.items():
            values, code = (
                n.grade(
                    v.xyz if v is not None and t else None,
                    p,
                    f,
                    o,
                    ids,
                    t,
                    mask,
                    radius,
                )
                if t
                else (
                    dict.fromkeys(
                        (
                            "total",
                            "accepted",
                            "right",
                            "spatial",
                            "attached",
                            "strict",
                            "other",
                            "unknown",
                            "ambiguous",
                        ),
                        0,
                    ),
                    None,
                )
            )
            scores.append(
                dict(
                    **status,
                    method=method,
                    radius=radius,
                    assigned=int(t != 0),
                    xyz=fingerprint(v.xyz) if v is not None else "",
                    **values,
                )
            )
            if t and northern and method == "ct":
                marks.append(dict(**status, **review(v, methods["order"], code)))
    return scores, marks


def main(get=None, north_get=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, required=get is None or north_get is None)
    p.add_argument("--download", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    opt = p.parse_args()
    if get is None:
        get = Cache(opt.cache, opt.download)
    if north_get is None:
        north_get = n.Archive(opt.cache, opt.download)
    if not 1 <= opt.jobs <= 8:
        raise ValueError("jobs")
    if opt.output.resolve().is_relative_to(DIR.parent):
        raise ValueError("use a new external folder")
    opt.output.mkdir(parents=True, exist_ok=False)
    cases = [
        k
        for k, d in sorted(read(DIR / "inputs.json").items())
        if d["group"] == "development"
    ]
    if len(cases) != 16:
        raise ValueError("development set")
    names = [*cases, *n.CUBES]
    done = {}
    with ProcessPoolExecutor(opt.jobs, mp_context=get_context("spawn")) as w:
        futures = {w.submit(run, k, get, north_get): k for k in names}
        for f in as_completed(futures):
            k = futures[f]
            done[k] = f.result()
            print(len(done), k, len(done[k][0]), flush=True)
    for j, title in enumerate(("development", "northern_reviews")):
        rows = [s for k in names for s in done[k][j]]
        print(title, write(opt.output / (title + ".csv"), rows))


if __name__ == "__main__":
    main()
