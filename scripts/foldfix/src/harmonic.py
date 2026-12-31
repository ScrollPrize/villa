"""FoldFix stage 3 — harmonic refill (Knights' contract, PR #171) and a
shared region-refill engine supporting both refill methods and both
anchor rules, so the head-to-head runs on identical windows/masks.

Harmonic refill: discrete Laplace solve over the unknown set in grid
index space (4-neighbour stencil). Each unknown knot takes the mean of
its included neighbours; anchors enter as Dirichlet values; knots that
are neither unknown nor anchor are excluded from the stencil (Knights'
mask discipline). No overshoot (discrete maximum principle),
deterministic (direct sparse solve).

Anchor rules (STAGE3-RULES.md):
  A — unknowns = mask + knots invalid in the Hermite output inside the
      window; anchors = the window's remaining (Hermite-valid) knots.
      Window = refill.find_window (the stage-2 rule).
  B — unknowns = mask + knots not valid in the June INPUT inside the
      window (repair-filled knots become unwritten auxiliary
      unknowns); anchors = traced knots only. Under the plate, the
      window is refill.find_window with the input-valid array (the
      plate's own inset/dims rule decides feasibility). Under the
      harmonic method there is no inset constraint; the window is the
      mask bbox with the stage-2 minimum collar (4).

Only mask knots are written to the output, exactly as in stage 2.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def harmonic_fill(chart, unknown, anchor=None):
    """Solve the discrete Laplace equation on `unknown` knots.

    chart: (h, w, 3) float64 values (only anchor values are read).
    unknown: (h, w) bool. anchor: (h, w) bool or None (= ~unknown).
    Returns a float64 chart with unknowns replaced by the solution.
    """
    if anchor is None:
        anchor = ~unknown
    idx = -np.ones(unknown.shape, int)
    ys, xs = np.nonzero(unknown)
    idx[ys, xs] = np.arange(len(ys))
    n = len(ys)
    rows, cols, data = [], [], []
    rhs = np.zeros((n, 3))
    H, W = unknown.shape
    for k, (r, c) in enumerate(zip(ys, xs)):
        deg = 0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if not (0 <= rr < H and 0 <= cc < W):
                continue
            if unknown[rr, cc]:
                rows.append(k); cols.append(idx[rr, cc]); data.append(-1.0)
                deg += 1
            elif anchor[rr, cc]:
                rhs[k] += chart[rr, cc]
                deg += 1
        assert deg > 0, f"unknown knot ({r},{c}) has no included neighbour"
        rows.append(k); cols.append(k); data.append(float(deg))
    A = sp.csc_matrix((data, (rows, cols)), shape=(n, n))
    sol = spla.spsolve(A, rhs)
    assert np.isfinite(sol).all(), "harmonic solve produced non-finite values"
    out = chart.copy()
    out[ys, xs] = sol
    return out


def find_window_generic(mask, valid_ref, r0, r1, c0, c1):
    """refill.find_window with a caller-chosen reference validity:
    hole = mask | ~valid_ref inside the window."""
    Hh, Ww = mask.shape
    for collar in range(4, 41):
        wa, wb = max(0, r0 - collar), min(Hh, r1 + collar + 1)
        ca, cb = max(0, c0 - collar), min(Ww, c1 + collar + 1)
        if not (9 <= wb - wa <= 72 and 9 <= cb - ca <= 72):
            continue
        hole = mask[wa:wb, ca:cb] | ~valid_ref[wa:wb, ca:cb]
        ys, xs = np.nonzero(hole)
        if (ys.min() >= 4 and ys.max() <= (wb - wa) - 5
                and xs.min() >= 4 and xs.max() <= (cb - ca) - 5):
            return wa, wb, ca, cb, hole
    raise RuntimeError("no window satisfies the inset rule")


def refill_region(xyz_h, valid_h, valid_i, mask, region, method, anchors,
                  fit_module=None):
    """Refill one region. Returns ((wa, wb, ca, cb), mask_w, fill, info).
    fill is the full window chart (float64); only mask knots are meant
    to be written by the caller. Raises RuntimeError/ValueError when
    the method's own constraints make the region infeasible."""
    r0, r1 = region["mask_vertex_rows"]
    c0, c1 = region["mask_vertex_cols"]
    if method == "harmonic" and anchors == "B":
        Hh, Ww = mask.shape
        wa, wb = max(0, r0 - 4), min(Hh, r1 + 5)
        ca, cb = max(0, c0 - 4), min(Ww, c1 + 5)
        hole = mask[wa:wb, ca:cb] | ~valid_i[wa:wb, ca:cb]
    else:
        vref = valid_h if anchors == "A" else valid_i
        wa, wb, ca, cb, hole = find_window_generic(mask, vref, r0, r1, c0, c1)
    chart = xyz_h[wa:wb, ca:cb].astype(np.float64)
    mask_w = mask[wa:wb, ca:cb]
    aux = hole & ~mask_w
    if method == "plate":
        chart_in = chart.copy()
        chart_in[hole] = -1.0
        _, fill, _ = fit_module.geometry(chart_in, hole)
    elif method == "harmonic":
        fill = harmonic_fill(chart, hole)
    else:
        raise ValueError(method)
    delta = np.linalg.norm(fill[mask_w] - chart[mask_w], axis=-1)
    info = {
        "component": region.get("component"),
        "method": method, "anchors": anchors,
        "window_rows": [wa, wb - 1], "window_cols": [ca, cb - 1],
        "hole_knots": int(hole.sum()), "aux_hole_knots": int(aux.sum()),
        "mask_knots": int(mask_w.sum()),
        "fill_vs_hermite_max_vx": float(delta.max()),
        "fill_vs_hermite_mean_vx": float(delta.mean()),
    }
    return (wa, wb, ca, cb), mask_w, fill, info
