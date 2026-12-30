"""FoldFix stage 3 — generic witness + rescan for an arbitrary fixed
output and mask, reusing stage 1/2 code paths (scan_june.scan_full,
the committed threshold). Used by every stage-3 variant so all numbers
come from the same measurement code."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from scan_june import scan_full  # noqa: E402

JUNE = Path.home() / ("workspace/vesuvius-builds/foldfix-gate/june-mesh/"
                      "20260623143441-on-20260411134726-2.4um.tifxyz")


def load_input():
    planes = []
    for n in ("x.tif", "y.tif", "z.tif"):
        with Image.open(JUNE / n) as im:
            planes.append(np.asarray(im, dtype=np.float32))
    return np.stack(planes, axis=-1)


def load_hermite():
    rep = HERE / "june_repaired_47f03ad"
    return np.stack([np.load(rep / f"{n}.npy") for n in "xyz"], axis=-1)


def valid_of(xyz):
    return np.isfinite(xyz).all(-1) & (xyz != -1.0).all(-1)


def witness(fixed, mask, hermite=None):
    """Plane-by-plane witness of `fixed` (list of 3 full-grid arrays or
    an (H, W, 3) array) against the June input and the Hermite output,
    relative to `mask`."""
    if isinstance(fixed, np.ndarray):
        fixed = [fixed[..., k] for k in range(3)]
    if hermite is None:
        hermite = load_hermite()
    valid_in = np.ones(mask.shape, bool)
    valid_h = np.ones(mask.shape, bool)
    valid_f = np.ones(mask.shape, bool)
    diff_in = np.zeros(mask.shape, bool)
    diff_h = np.zeros(mask.shape, bool)
    for k, n in enumerate("xyz"):
        with Image.open(JUNE / f"{n}.tif") as im:
            pi = np.asarray(im, dtype=np.float32)
        ph, pf = hermite[..., k], fixed[k]
        for acc, p in ((valid_in, pi), (valid_h, ph), (valid_f, pf)):
            acc &= np.isfinite(p) & (p != -1.0)
        diff_in |= pf != pi
        diff_h |= pf != ph
        del pi, ph, pf
    filled_h = (~valid_in) & valid_h
    filled_f = (~valid_in) & valid_f
    return {
        "input_valid_vertices": int(valid_in.sum()),
        "input_valid_moved_in_fixed": int((valid_in & diff_in).sum()),
        "input_valid_bit_identical": int((valid_in & ~diff_in).sum()),
        "changed_outside_mask_vs_hermite": int(((~mask) & diff_h).sum()),
        "mask_vertices": int(mask.sum()),
        "mask_vertices_changed_vs_hermite": int((mask & diff_h).sum()),
        "filled_vertices_hermite": int(filled_h.sum()),
        "filled_vertices_fixed": int(filled_f.sum()),
        "still_invalid_fixed": int((~valid_f).sum()),
        "mask_subset_of_filled": bool((mask <= filled_h).all()),
    }


def rescan(fixed_xyz, label="variant"):
    """Full rescan at the committed threshold + provenance split."""
    xi = load_input()
    vi = valid_of(xi)
    del xi
    vf = valid_of(fixed_xyz)
    filled_f = (~vi) & vf
    flags, vals, ncomp = scan_full(fixed_xyz, vf, label)
    touch = np.array([filled_f[r:r + 2, c:c + 2].any() for r, c in flags]) \
        if len(flags) else np.empty(0, bool)
    rep_flags = flags[touch] if len(flags) else flags
    rep_vals = vals[touch] if len(flags) else vals

    def in_box(fs, r0, r1, c0, c1):
        if not len(fs):
            return 0
        return int(((fs[:, 0] >= r0) & (fs[:, 0] <= r1)
                    & (fs[:, 1] >= c0) & (fs[:, 1] <= c1)).sum())

    gt = [f for f in rep_flags if f[0] in (1610, 1611) and 6986 <= f[1] <= 6993]
    out = {
        "complete_quads": ncomp,
        "flags_total": int(len(flags)),
        "flags_touching_filled": int(touch.sum()),
        "gt_span_repair_flags": len(gt),
        "gt_quad_flagged": bool(any((f == [1610, 6987]).all() for f in rep_flags)),
        "repair_flags_in_902_bbox": in_box(rep_flags, 1613, 1616, 5909, 5915),
        "repair_flags_in_933_bbox": in_box(rep_flags, 1603, 1604, 8062, 8069),
        "repair_flags_last_row_2374": in_box(rep_flags, 2374, 2374, 0, 9267),
        "repair_flag_quads": [[int(r), int(c)] for r, c in rep_flags],
        "repair_flag_values": [[float(v) for v in row] for row in rep_vals],
        "all_flag_quads": [[int(r), int(c)] for r, c in flags],
    }
    return out


def gt_quad_signals(fixed_xyz):
    sys.path.insert(0, str(HERE))
    from localizer import quad_signals
    crop = fixed_xyz[1560:1660, 6930:7050]
    cv = valid_of(crop)
    sig = quad_signals(crop, cv)
    out = {}
    for qc in (6986, 6987):
        gr, gc = 1610 - 1560, qc - 6930
        out[f"quad_1610_{qc}"] = {k: float(sig[k][gr, gc])
                                  for k in ("det_min", "intra_angle", "adj_angle")}
    return out
