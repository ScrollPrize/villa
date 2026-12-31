"""Descriptive only. Revisit the three development charts with the frozen 0.2.0 wheel."""

from pathlib import Path
import argparse, json, tempfile, time
from functools import lru_cache

import numpy as np
from growpatch_retrace_span import operator as op

from study.compare import write_csv
from study.sources import Cache, read
from study.run import canonical
from . import study
from . import reference as ref
from .demo import make_grid
from .base import digest
from .proposal import Surface
from .measure import compare_geometry, hand_checks
from .transfer import HERE


def main(private=None, remote=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    if private is None:
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--download", action="store_true", required=True)
    args = p.parse_args()
    if op.VERSION != "0.2.0":
        raise ValueError("install Span 0.2.0")
    get = private or Cache(args.cache, args.download)
    source = remote or study.fetch_public
    dst = args.dest
    if dst.exists():
        raise FileExistsError(dst)
    book = read(HERE.parent / "evidence/span/forecasts.json")
    field = study.Field(source, book["chunks"])
    lookup = lru_cache(maxsize=1)(ref.get_object)
    control = []
    identities = []
    trace = []
    for w in ref.WINDOWS:
        mesh = lookup(source, w.mesh)
        rec, a, out, q, n, ct, times = study.predict(field, mesh, w)
        if canonical(rec) != canonical(book["regions"][w.name]):
            raise ValueError("base changed")
        vid = "54keV_7.91um_Scroll1A"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "survey"
            make_grid(path, a, vid)
            for m in ("half", "balance"):
                start = time.process_time()
                xyz, meta, r = op.reconstruct(path, field, vid, 7.91, 32, m)
                if (
                    r["rays_sha256"] != rec["ct_rays_sha256"]
                    or r["anchor_xyz_sha256"] != rec["anchor_xyz_sha256"]
                ):
                    raise ValueError("different observations")
                if xyz[::32, ::32].tobytes() != a.tobytes():
                    raise ValueError("anchor drift")
                out[m] = Surface(xyz, np.sum((xyz - q) * n, -1), r["geometry"])
                trace.append(
                    dict(
                        window=w.name,
                        method=m,
                        gain=r["geometry"]["gain"],
                        seconds=time.process_time() - start,
                        xyz_sha256=digest(xyz),
                        rays=r["rays_sha256"],
                    )
                )
        t = ref.sample(mesh, w, 2)
        for m, surf in out.items():
            row, _ = compare_geometry(surf.xyz, t, n, m, 32)
            control.append(dict(window=w.name, **row))
        layers = study.blocks(get, w.name)
        measured, _, _, _ = hand_checks(layers, t, out, 32)
        identities.extend(dict(window=w.name, **j) for j in measured)
        print(
            "descriptive",
            w.name,
            [
                (z["method"], z["right"], z["other"])
                for z in measured
                if z["scope"] == "all"
            ],
        )
        del mesh, a, out, q, n, ct, t, layers, xyz
    dst.mkdir(parents=True)
    for name, rows in (
        ("geometry", control),
        ("identity", identities),
        ("installed", trace),
    ):
        write_csv(dst / (name + ".csv"), rows)


if __name__ == "__main__":
    main()
