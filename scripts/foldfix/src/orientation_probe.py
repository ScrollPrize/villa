"""Orientation probe v2 (memory-safe): which filled rows of each seed
component are reversed under an EXTERNAL frame?

For each filled component touched by seed quads, per quad row:
  - fill orientation: mean unit face normal of Hermite-output quads in the
    component's quad columns, dotted with a REFERENCE normal for that row
    (mean unit normal of input-valid quads in the two flanking column bands).
    dot < 0 = the fill is orientation-reversed there, even where locally
    smooth (the stage-1 localizer's frame follows the fill; this one does
    not).
  - max |hermite - linear| deviation over filled vertices of that vertex
    row (linear bridge regenerated per component on a padded crop with
    the 47f03ad code, method="linear", expected_step from meta).

All heavy arrays are float32 full planes (~88 MB each); normals are
computed only on narrow column windows in float64. Writes
orientation_probe.json (sign runs + full per-row table) and prints runs.
"""

from __future__ import annotations

import gc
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


def load_planes(source):
    planes = []
    if source == "input":
        for n in ("x.tif", "y.tif", "z.tif"):
            with Image.open(JUNE / n) as im:
                planes.append(np.asarray(im, dtype=np.float32))
    else:
        rep = HERE / "june_repaired_47f03ad"
        planes = [np.load(rep / f"{n}.npy") for n in "xyz"]
    return np.stack(planes, axis=-1)


def valid_of(xyz):
    return np.isfinite(xyz).all(-1) & (xyz != -1.0).all(-1)


def normals_on_window(xyz, valid, c_lo, c_hi):
    """Face normals (localizer convention) for quad cols [c_lo, c_hi).

    Returns (unit normals (H-1, c_hi-c_lo, 3) float64, complete mask).
    """
    w = xyz[:, c_lo:c_hi + 1].astype(np.float64)
    a = w[:-1, :-1]
    b = w[:-1, 1:]
    c = w[1:, 1:]
    d = w[1:, :-1]
    n = np.cross(c - a, d - b)
    comp = (valid[:-1, c_lo:c_hi] & valid[:-1, c_lo + 1:c_hi + 1]
            & valid[1:, c_lo + 1:c_hi + 1] & valid[1:, c_lo:c_hi])
    ln = np.linalg.norm(n, axis=-1)
    unit = np.zeros_like(n)
    ok = comp & (ln > 0)
    unit[ok] = n[ok] / ln[ok, None]
    return unit, ok


def linear_deviation(xi, comp, step):
    """Per-vertex-row max |hermite - linear| over the component's filled
    vertices, from a padded-crop linear regeneration."""
    stub = types.ModuleType("tifffile")
    stub.imread = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub"))
    stub.imwrite = stub.imread
    sys.modules.setdefault("tifffile", stub)
    import stripe_repair_47f03ad as sr
    r0, r1 = comp["rows"]
    c0, c1 = comp["cols"]
    ra, rb = max(0, r0 - 2), min(xi.shape[0], r1 + 3)
    ca, cb = max(0, c0 - 48), min(xi.shape[1], c1 + 49)
    crop = xi[ra:rb, ca:cb]
    xo, yo, zo, _ = sr.repair_tifxyz_arrays(
        crop[..., 0], crop[..., 1], crop[..., 2],
        sr.RepairConfig(method="linear", expected_step=step))
    lin = np.stack([xo, yo, zo], axis=-1)
    return lin, (ra, ca)


def main():
    xi = load_planes("input")
    vi = valid_of(xi)
    xh = load_planes("hermite")
    vh = valid_of(xh)
    filled = (~vi) & vh
    meta = json.loads((JUNE / "meta.json").read_text())
    step = 1.0 / float(meta["scale"][0])
    info = json.loads((HERE / "mask_explore.json").read_text())

    out = {}
    for comp in info["components"]:
        cid = comp["id"]
        r0, r1 = comp["rows"]
        c0, c1 = comp["cols"]
        c_lo = max(0, c0 - 22)
        c_hi = min(xi.shape[1] - 1, c1 + 22)
        un_i, ok_i = normals_on_window(xi, vi, c_lo, c_hi)
        un_h, ok_h = normals_on_window(xh, vh, c_lo, c_hi)
        # quad-col index offsets inside the window
        def qcols(a, b):
            return slice(a - c_lo, b - c_lo)
        flank = np.zeros(c_hi - c_lo, bool)
        flank[qcols(max(c_lo, c0 - 21), c0 - 1)] = True
        flank[qcols(c1 + 1, min(c_hi, c1 + 21))] = True
        fillq = np.zeros(c_hi - c_lo, bool)
        fillq[qcols(c0 - 1, c1)] = True

        lin, (ra, ca) = linear_deviation(xi, comp, step)
        dev_row = {}
        sub_filled = filled[r0:r1 + 1, c0:c1 + 1]
        sub_h = xh[r0:r1 + 1, c0:c1 + 1]
        sub_l = lin[r0 - ra:r1 + 1 - ra, c0 - ca:c1 + 1 - ca]
        with np.errstate(invalid="ignore"):
            dev = np.linalg.norm(sub_h - sub_l, axis=-1)
        for i in range(sub_filled.shape[0]):
            if sub_filled[i].any():
                dev_row[r0 + i] = float(np.nanmax(dev[i][sub_filled[i]]))

        table = []
        for qr in range(max(0, r0 - 1), min(xi.shape[0] - 1, r1 + 1)):
            ref_ok = ok_i[qr] & flank[None, :][0] if False else None
            m_ref = ok_i[qr] & flank
            m_fill = ok_h[qr] & fillq
            dot = None
            if m_ref.any() and m_fill.any():
                rn = un_i[qr][m_ref].mean(axis=0)
                fn = un_h[qr][m_fill].mean(axis=0)
                nl = np.linalg.norm(rn) * np.linalg.norm(fn)
                if nl > 0:
                    dot = float(rn @ fn / nl)
            table.append([qr, None if dot is None else round(dot, 4),
                          dev_row.get(qr), dev_row.get(qr + 1)])
        runs = []
        cur = None
        for qr, dot, _, _ in table:
            s = None if dot is None else (1 if dot > 0 else -1)
            if cur is None or cur[2] != s or qr != cur[1] + 1:
                if cur:
                    runs.append(cur)
                cur = [qr, qr, s]
            else:
                cur[1] = qr
        if cur:
            runs.append(cur)
        out[str(cid)] = {"rows": comp["rows"], "cols": comp["cols"],
                         "sign_runs": runs, "table": table}
        print(f"component {cid} rows {comp['rows']} cols {comp['cols']}")
        for run in runs:
            print(f"   quad rows {run[0]}-{run[1]}: dot sign {run[2]}")
        del un_i, ok_i, un_h, ok_h, lin
        gc.collect()
    (HERE / "orientation_probe.json").write_text(json.dumps(out, indent=2))
    print("wrote orientation_probe.json")


if __name__ == "__main__":
    main()
