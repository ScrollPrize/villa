"""FoldFix stage 2 — geometry quality.

(a) Signal values at the ground-truth quad (1610, 6987) on the FIXED
    output (stage 1 measured 176.17 deg intra / det -16.08 on the
    Hermite output, 45.28 deg on the linear regeneration).
(b) Leave-out test adjacent to the span: in a fully traced window at the
    GT span's own rows (1602-1619) in the flank columns left of the gap,
    carve a hole of the GT mask's exact shape (2 vertex rows x 8 cols),
    refill it three ways, and score against the traced truth:
      - linear bridge (47f03ad code, method="linear"),
      - #3135 geometry stage (fit.geometry, verbatim),
      - #3135 geometry + mesh profile transport (deviation measured at
        traced knots in the hole columns, 3 rows above / 3 below, held
        out of a second geometry solve; interpolated along rows).
    Metrics per method over the 16 held-out knots: 3D error mean/max,
    normal error |n_true . (x - r)| mean/max (n_true from fit.normal on
    the true chart, sigma 2.5, #3135's convention), and the localizer
    signals over the hole quads.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
JUNE = Path.home() / ("workspace/vesuvius-builds/foldfix-gate/june-mesh/"
                      "20260623143441-on-20260411134726-2.4um.tifxyz")
sys.path.insert(0, str(HERE))
from localizer import quad_signals  # noqa: E402

_FIT = HERE.parent / "vendor" / "scrollphase_repair_3135" / "fit.py"
if not _FIT.exists():
    _FIT = HERE / "scrollphase_repair_3135" / "fit.py"
spec = importlib.util.spec_from_file_location("fit3135", _FIT)
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)

stub = types.ModuleType("tifffile")
stub.imread = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub"))
stub.imwrite = stub.imread
sys.modules.setdefault("tifffile", stub)
import stripe_repair_47f03ad as sr  # noqa: E402


def load(source):
    if source == "input":
        planes = []
        for n in ("x.tif", "y.tif", "z.tif"):
            with Image.open(JUNE / n) as im:
                planes.append(np.asarray(im, dtype=np.float32))
        return np.stack(planes, axis=-1)
    return np.stack([np.load(HERE / "june_fixed" / f"{n}.npy")
                     for n in "xyz"], axis=-1)


def valid_of(xyz):
    return np.isfinite(xyz).all(-1) & (xyz != -1.0).all(-1)


def main():
    out = {}

    # ---- (a) GT quad on the fixed output ----
    xf = load("fixed")
    crop = xf[1560:1660, 6930:7050]
    cv = valid_of(crop)
    sig = quad_signals(crop, cv)
    for qc in (6986, 6987):
        gr, gc = 1610 - 1560, qc - 6930
        out[f"fixed_quad_1610_{qc}"] = {
            k: float(sig[k][gr, gc]) for k in ("det_min", "intra_angle", "adj_angle")}
    print("fixed GT quads:", json.dumps(out, indent=2))
    del xf, crop, cv, sig

    # ---- (b) leave-out adjacent to the span ----
    xi = load("input")
    vi = valid_of(xi)
    meta = json.loads((JUNE / "meta.json").read_text())
    step = 1.0 / float(meta["scale"][0])
    WA, WB, CA, CB = 1602, 1620, 6970, 6986     # window rows/cols
    HR, HC = 1610, 6974                          # hole top-left (2 x 8)
    win = xi[WA:WB, CA:CB]
    winv = vi[WA:WB, CA:CB]
    assert winv.all(), "leave-out window is not fully traced"
    hole = np.zeros(win.shape[:2], bool)
    hole[HR - WA:HR - WA + 2, HC - CA:HC - CA + 8] = True
    truth = win.astype(np.float64)
    chart = truth.copy()
    chart[hole] = -1.0

    # linear bridge
    xo, yo, zo, _ = sr.repair_tifxyz_arrays(
        np.where(hole, -1.0, win[..., 0]).astype(np.float32),
        np.where(hole, -1.0, win[..., 1]).astype(np.float32),
        np.where(hole, -1.0, win[..., 2]).astype(np.float32),
        sr.RepairConfig(method="linear", expected_step=step))
    fills = {"linear": np.stack([xo, yo, zo], axis=-1).astype(np.float64)}

    # #3135 geometry stage, verbatim
    _, initial, _ = fit.geometry(chart, hole)
    fills["plate"] = initial

    # geometry + mesh profile transport
    prof = np.zeros_like(hole)
    for r in list(range(HR - WA - 3, HR - WA)) + list(range(HR - WA + 2, HR - WA + 5)):
        prof[r, HC - CA:HC - CA + 8] = True
    chart2 = truth.copy()
    chart2[hole | prof] = -1.0
    _, initial2, _ = fit.geometry(chart2, hole | prof)
    dev = truth - initial2
    fillp = initial.copy()
    mys, mxs = np.nonzero(hole)
    for r, c in zip(mys, mxs):
        col = np.nonzero(prof[:, c])[0]
        a_rows = [q for q in col if q < r][-3:]
        b_rows = [q for q in col if q > r][:3]
        da = dev[a_rows, c].mean(axis=0) if a_rows else None
        db = dev[b_rows, c].mean(axis=0) if b_rows else None
        ra = float(np.mean(a_rows)) if a_rows else None
        rb = float(np.mean(b_rows)) if b_rows else None
        if da is not None and db is not None:
            w = (r - ra) / (rb - ra)
            fillp[r, c] = initial[r, c] + (1 - w) * da + w * db
        elif da is not None:
            fillp[r, c] = initial[r, c] + da
        elif db is not None:
            fillp[r, c] = initial[r, c] + db
    fills["plate_profile"] = fillp

    n_true = fit.normal(truth, 2.5)
    results = {}
    for name, f in fills.items():
        full = truth.copy()
        full[hole] = f[hole]
        err = np.linalg.norm(f[hole] - truth[hole], axis=-1)
        nerr = np.abs(np.einsum("ij,ij->i", n_true[hole],
                                f[hole] - truth[hole]))
        fv = valid_of(full.astype(np.float32))
        sig = quad_signals(full.astype(np.float32), fv)
        qr = HR - WA
        qcs = slice(HC - CA, HC - CA + 7)
        results[name] = {
            "err3d_mean": float(err.mean()), "err3d_max": float(err.max()),
            "normal_err_mean": float(nerr.mean()),
            "normal_err_max": float(nerr.max()),
            "hole_quad_det_min": float(np.nanmin(sig["det_min"][qr, qcs])),
            "hole_quad_intra_max": float(np.nanmax(sig["intra_angle"][qr, qcs])),
            "hole_quad_adj_max": float(np.nanmax(sig["adj_angle"][qr, qcs])),
        }
    sig_t = quad_signals(truth.astype(np.float32), valid_of(truth.astype(np.float32)))
    results["truth"] = {
        "hole_quad_det_min": float(np.nanmin(sig_t["det_min"][HR - WA, HC - CA:HC - CA + 7])),
        "hole_quad_intra_max": float(np.nanmax(sig_t["intra_angle"][HR - WA, HC - CA:HC - CA + 7])),
        "hole_quad_adj_max": float(np.nanmax(sig_t["adj_angle"][HR - WA, HC - CA:HC - CA + 7])),
    }
    out["leaveout"] = {"window_rows": [WA, WB - 1], "window_cols": [CA, CB - 1],
                       "hole_rows": [HR, HR + 1], "hole_cols": [HC, HC + 7],
                       "results": results}
    print("leave-out:", json.dumps(results, indent=2))
    (HERE / "geometry_report.json").write_text(json.dumps(out, indent=2))
    print("wrote geometry_report.json")


if __name__ == "__main__":
    main()
