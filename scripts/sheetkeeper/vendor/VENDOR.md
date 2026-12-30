# Vendored real code

These files are byte-identical copies of the submitted tools' code, kept
verbatim so the wrappers call the real implementations. Provenance and
SHA-256 of each copy as vendored on 2026-12-29:

| File | Source | SHA-256 |
|---|---|---|
| `repair_fit.py` | PR #3135 Scrollphase Repair, `fit.py` (sa6ag9/villa branch `scrollphase-repair-1.0.0`, `scripts/scrollphase-repair/fit.py`); local custody copy `~/workspace/vesuvius-builds/foldfix/scrollphase_repair_3135/fit.py` | `d5c95b5f690dafbafe1d6e9308232d22068ea814db70ac2367aa4604ca6a49b7` |
| `stripe_repair.py` | PR #3120 stripe repair at commit `47f03ad` (the reconnection code whose June-mesh output the villa reviewer audited); local custody copy `~/workspace/vesuvius-builds/foldfix/stripe_repair_47f03ad.py` | `a1b2a5a5926bd4f5486cd05274eb079130202116dc83796e738fa8ed5eedbf68` |
| `mesh_geometry.py` | GrowPatch Retrace fold-criterion localizer (mesh-wide projected-Jacobian + quad-angle implementation of the Retrace geometry rule); local custody copy `~/workspace/vesuvius-builds/foldfix/localizer.py` | `a4c39c2ffec929039a02839eb96013c0579f9502b751cd5bbe35765d1791b005` |
| `geometry_ref.py` | PR #3137 GrowPatch Retrace geometry module (`inspect()` and frame/ray code), identical to the copy in sa6ag9/growpatch-retrace-witness; local custody copy `~/workspace/vesuvius-builds/foldfix/geometry_ref.py` | `1451cbe83ef02fd7950ad6e7bbfe4d0dcca3fac69310cd581250737560dd45dd` |
| `foldfix_refill.py` | FoldFix stage-2 refill driver (window rule `find_window`); local custody copy `~/workspace/vesuvius-builds/foldfix/refill.py` | `dc85efc52bc1add0564e6af2ee38d3a5365dcfcad0f0a42df588c23c9fc7eecc` |

Notes:

- `stripe_repair.py` imports `tifffile`, which is not installed in this
  environment. `wrappers/scrollphase.py` registers a small PIL-backed
  `tifffile` shim (imread/imwrite only) in `sys.modules` before importing
  it, exactly so the vendored file stays byte-identical. The wrapper calls
  `repair_tifxyz_arrays` on in-memory arrays; the shim is only exercised
  if the file-level API is used.
- `foldfix_refill.py` at import time loads its sibling
  `scrollphase_repair_3135/fit.py` by path from its original home, so the
  vendored copy is **not importable inside this package** and is kept for
  provenance only. `wrappers/repair.py` re-states its window rule
  (`find_window`: smallest symmetric collar 4..40 such that the hole set
  lies inside the window's 4-knot inset and both window dims are within
  [9, 72]) verbatim as an algorithm, cited to this file, and calls
  `repair_fit.geometry` directly — the same two pieces FoldFix stage 2
  ran.
