"""Recreate fixed alternative fits. Only needed for the nine-way comparison.

Requires the optional ordered-surfaces module and its C++ flow solver.
The released Repair method remains the profile-transport fit.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ray_transport import prepare, relax, solve
from scrollphase_repair.fit import geometry
from scrollphase_repair.mesh import load
from scrollphase_repair.volume import Volume, digest

options = {
    "ridge": (dict(weight=0, flat=0.22), dict(motion=0)),
    "motion": (
        dict(weight=1.9, flat=0.05, prior=0.0005, attraction=0.35),
        dict(motion=1.8, bend=0.40, guide=0.08),
    ),
}


def alternate(chart, missing, volume):
    plate, collar, normals = geometry(chart, missing)
    crop = np.s_[3:-3, 3:-3]
    sample = volume.sample(collar[crop], normals[crop], 44)
    field = prepare(sample, 24, fix=~missing[crop])
    for name, (a, b) in options.items():
        discrete, _ = solve(field, **a)
        shift = relax(field, discrete, **b)
        if not np.isfinite(shift).all() or shift[field.anchor].any():
            raise ValueError("displacement")
        alt = collar.copy()
        alt[crop] += normals[crop] * shift[..., None]
        yield name, alt
    yield "plate", plate
    yield "collar", collar


def reconstruct(original, vol):
    others = {name: original.copy() for name in (*options, "plate", "collar")}
    m = np.zeros((72, 72), bool)
    m[4:-4, 4:-4] = True
    for i, j in np.ndindex(3, 4):
        y, x = i * 96 + 12, j * 96 + 12
        sl = np.s_[y : y + 72, x : x + 72]
        chart = original[sl]
        if not (chart[m] == -1).all() or (chart[~m] < 0).any():
            raise ValueError("only the registered benchmark layout is supported")
        for name, filled in alternate(chart, m, vol):
            others[name][sl][m] = filled[m]
        print("gap", i * 4 + j + 1, flush=True)
    return others


def run(examples, group, out):
    refs = json.loads(
        (
            Path(__file__).resolve().parents[1] / "results/ink/geometry-lock.json"
        ).read_bytes()
    )
    vol = Volume(group / "0")
    out.mkdir(exist_ok=True, parents=True)
    for case in ("w058", "w060"):
        original = load(examples / "examples" / case / "masked")[0]
        dest = out / (case + "-alternatives.npz")
        if dest.exists():
            with np.load(dest, allow_pickle=False) as z:
                others = dict(z)
        else:
            others = reconstruct(original, vol)
        if set(others) != {"plate", "collar", "ridge", "motion"}:
            raise ValueError("missing method")
        for name, arr in others.items():
            expected = refs["cut" if name in options else "plain"][case][name]
            print(case, name, digest(arr), flush=True)
            if digest(arr) != expected:
                raise ValueError("geometry changed")
        if not dest.exists():
            with dest.open("xb") as f:
                np.savez_compressed(f, **others)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("m7", type=Path, help="local Zarr group, same as benchmark.py --m7")
    p.add_argument("results", type=Path)
    a = p.parse_args()
    run(a.inputs, a.m7, a.results)
