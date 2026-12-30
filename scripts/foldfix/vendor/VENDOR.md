# Vendored code

`scrollphase_repair_3135/fit.py` is vendored so that FoldFix
reproduces cold from this package alone — no second checkout.

- **What it is:** the geometry stage of Scrollphase Repair (villa PR
  #3135): `fit.geometry()` (clamped plate + bounded curvature
  extension) and `fit.normal()`. It is the only module of that
  submission FoldFix calls, and it is self-contained (imports:
  stdlib, NumPy, SciPy).
- **Source:** `sa6ag9/villa`, branch `scrollphase-repair-1.0.0`,
  path `scripts/scrollphase-repair/fit.py`. PR #3135 is our own
  earlier submission (Nick Savage / Savage AI Studios), MIT
  licensed, as is this package.
- **Integrity:** byte-identical to the branch version.
  SHA-256: `d5c95b5f690dafbafe1d6e9308232d22068ea814db70ac2367aa4604ca6a49b7`
- **Use:** the FoldFix scripts load this vendored copy first
  (`vendor/scrollphase_repair_3135/fit.py`) and fall back to a
  sibling `scrollphase_repair_3135/` checkout of the branch. Either
  way the bytes are the same file.
