"""Real-data exercise of the installed sparse-survey package and figure renderer.

Use --save-local on a new path outside the repository only. Default creates
temporary tifxyz directories, verifies the saved surfaces, then discards them.
"""

import argparse, json, tempfile, time
from pathlib import Path
import numpy as np
import growpatch_retrace_span.operator as op
from growpatch_retrace.mesh import save_plane, read_xyz, canonical
from study.compare import write_csv
from study.sources import Cache, read
from .base import digest
from .plates import render
from .study import record, fetch_public, ref
from .measure import valid_reference
from .proposal import METHODS

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "evidence/span/forecasts.json"


def make_grid(dest, anchors, vid):
    dest.mkdir(parents=True)
    for j, k in enumerate("xyz"):
        save_plane(dest / (k + ".tif"), anchors[..., j])
    (dest / "meta.json").write_bytes(
        canonical(
            dict(
                format="tifxyz",
                target_volume=vid,
                scale=[1 / 64, 1 / 64],
                type="seg",
                name="survey",
            )
        )
    )


def audit(win, out, ct, t, n, folder):
    """Post hoc decomposition, no parameters are selected by this evaluation."""
    valid = valid_reference(t, 32)
    err = {
        m: np.sum((s.xyz.astype(float) - t) * n, axis=2)[valid] for m, s in out.items()
    }
    orig = err["spline"]
    rows = []
    for m, e in err.items():
        delta = e - orig
        benefit = abs(e) < abs(orig) - 1e-6
        harm = abs(e) > abs(orig) + 1e-6
        rows.append(
            dict(
                window=win.name,
                method=m,
                sites=e.size,
                improves=int(benefit.sum()),
                worsens=int(harm.sum()),
                unchanged=int((~benefit & ~harm).sum()),
                bias=float(e.mean()),
                rms=float(np.sqrt((e**2).mean())),
                phase_movement=float(np.mean(abs(delta))),
                movement_cost=float(np.mean(delta**2)),
                alignment_credit=float(-2 * np.mean(orig * delta)),
                change_mse=float(np.mean(e**2 - orig**2)),
                n_wrong_direction=int((delta * orig > 1e-5).sum()),
                n_overshoot=int(((delta * orig < -1e-5) & harm).sum()),
            )
        )
    return rows


def main(private=None, source=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--save-local", type=Path)
    if private is None:
        p.add_argument("--download", required=True, action="store_true")
        p.add_argument("--cache", type=Path, required=True)
    a = p.parse_args()
    if a.save_local:
        if a.save_local.resolve().is_relative_to(ROOT.parent):
            p.error("outside the repo only")
        a.save_local.mkdir(parents=True)
    rows = []
    decomposition = []
    print("Installed package", op.VERSION)

    def check(folder, win, anchors, q, n, ct, out, field, views):
        render(folder, win, anchors, q, n, ct, out, field, views)
        decomposition.extend(audit(win, out, ct, views[0], n, folder))
        with tempfile.TemporaryDirectory() as tmp:
            base = a.save_local / win.name if a.save_local else Path(tmp)
            inputs = base / "survey"
            vid = "54keV_7.91um_Scroll1A"
            make_grid(inputs, anchors, vid)
            for m in METHODS:
                with tempfile.TemporaryDirectory() as alt:
                    result = base / m if a.save_local else Path(alt) / "proposal"
                    now = time.process_time()
                    model = op.reconstruct(inputs, field, vid, 7.91, 32, m)
                    op.write(result, *model)
                    rec = op.verify(result)
                    seconds = time.process_time() - now
                    pos = read_xyz(result / "surface")
                    if (
                        pos.tobytes() != out[m].xyz.tobytes()
                        or rec["anchor_xyz_sha256"] != digest(anchors)
                        or rec["geometry"] != out[m].report
                        or rec["rays_sha256"] != digest(ct)
                    ):
                        raise ValueError("installed package drift")
                    rows.append(
                        dict(
                            window=win.name,
                            method=m,
                            anchors=rec["anchors"],
                            quads=rec["geometry"]["quads"],
                            published_xyz=rec["geometry"]["xyz_sha256"],
                            rays=rec["rays_sha256"],
                            cpu=seconds,
                        )
                    )
                    print("Verified", win.name, m, rec["geometry"]["quads"])
                    del pos, model

    record(
        ref.WINDOWS,
        source or fetch_public,
        private or Cache(a.cache, a.download),
        a.folder,
        LOCK,
        check,
    )
    write_csv(a.folder / "installed.csv", rows)
    write_csv(a.folder / "movement.csv", decomposition)
    for key in ("forecasts.json", "identity.csv", "cells.csv", "geometry.csv"):
        if (a.folder / key).read_bytes() != (LOCK.parent / key).read_bytes():
            raise ValueError("mismatch " + key)
    print("Source measurements and all installed files agreed")


if __name__ == "__main__":
    main()
