"""FoldFix stage 3 — leave-out head-to-head, Knights' harmonic refill
vs the shipped plate, on the EXACT stage-2 harness (geometry_eval.py):
same window (rows 1602-1619 x cols 6970-6985, fully traced), same hole
(2 x 8 at rows 1610-1611, cols 6974-6981), same metrics. Adds:
  - harmonic        (unknowns = hole)
  - harmonic_d1     (unknowns = dilate(hole, 1); scored on the hole)
  - plate_d1        (attempted; fit.geometry's own collar rule decides)
Linear and plate are re-measured in-session for comparability.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from localizer import quad_signals  # noqa: E402
from harmonic import harmonic_fill  # noqa: E402

JUNE = Path.home() / ("workspace/vesuvius-builds/foldfix-gate/june-mesh/"
                      "20260623143441-on-20260411134726-2.4um.tifxyz")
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


def valid_of(xyz):
    return np.isfinite(xyz).all(-1) & (xyz != -1.0).all(-1)


def main():
    planes = []
    for n in ("x.tif", "y.tif", "z.tif"):
        with Image.open(JUNE / n) as im:
            planes.append(np.asarray(im, dtype=np.float32))
    xi = np.stack(planes, axis=-1)
    vi = valid_of(xi)
    meta = json.loads((JUNE / "meta.json").read_text())
    step = 1.0 / float(meta["scale"][0])
    WA, WB, CA, CB = 1602, 1620, 6970, 6986
    HR, HC = 1610, 6974
    win = xi[WA:WB, CA:CB]
    winv = vi[WA:WB, CA:CB]
    assert winv.all(), "leave-out window is not fully traced"
    hole = np.zeros(win.shape[:2], bool)
    hole[HR - WA:HR - WA + 2, HC - CA:HC - CA + 8] = True
    hole_d1 = nd.binary_dilation(hole, structure=np.ones((3, 3), bool))
    truth = win.astype(np.float64)

    fills = {}
    notes = {}

    chart = truth.copy(); chart[hole] = -1.0
    xo, yo, zo, _ = sr.repair_tifxyz_arrays(
        np.where(hole, -1.0, win[..., 0]).astype(np.float32),
        np.where(hole, -1.0, win[..., 1]).astype(np.float32),
        np.where(hole, -1.0, win[..., 2]).astype(np.float32),
        sr.RepairConfig(method="linear", expected_step=step))
    fills["linear"] = np.stack([xo, yo, zo], axis=-1).astype(np.float64)

    _, initial, _ = fit.geometry(chart, hole)
    fills["plate"] = initial

    fills["harmonic"] = harmonic_fill(truth, hole)
    fills["harmonic_d1"] = harmonic_fill(truth, hole_d1)

    chart_d1 = truth.copy(); chart_d1[hole_d1] = -1.0
    try:
        _, initial_d1, _ = fit.geometry(chart_d1, hole_d1)
        fills["plate_d1"] = initial_d1
    except ValueError as e:
        notes["plate_d1"] = (f"infeasible under fit.geometry's own rules "
                             f"in this window: {e}")

    n_true = fit.normal(truth, 2.5)
    results = {}
    for name, f in fills.items():
        full = truth.copy()
        full[hole] = f[hole]
        err = np.linalg.norm(f[hole] - truth[hole], axis=-1)
        nerr = np.abs(np.einsum("ij,ij->i", n_true[hole], f[hole] - truth[hole]))
        fv = valid_of(full.astype(np.float32))
        sig = quad_signals(full.astype(np.float32), fv)
        qr, qcs = HR - WA, slice(HC - CA, HC - CA + 7)
        results[name] = {
            "err3d_mean": float(err.mean()), "err3d_max": float(err.max()),
            "normal_err_mean": float(nerr.mean()),
            "normal_err_max": float(nerr.max()),
            "hole_quad_det_min": float(np.nanmin(sig["det_min"][qr, qcs])),
            "hole_quad_intra_max": float(np.nanmax(sig["intra_angle"][qr, qcs])),
            "hole_quad_adj_max": float(np.nanmax(sig["adj_angle"][qr, qcs])),
        }
    out = {"window_rows": [WA, WB - 1], "window_cols": [CA, CB - 1],
           "hole_rows": [HR, HR + 1], "hole_cols": [HC, HC + 7],
           "results": results, "notes": notes}
    print(json.dumps(out, indent=2))
    (HERE / "leaveout2_report.json").write_text(json.dumps(out, indent=2))
    print("wrote leaveout2_report.json")


if __name__ == "__main__":
    main()
