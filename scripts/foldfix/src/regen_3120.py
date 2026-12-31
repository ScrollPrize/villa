"""Regenerate PR #3120's ORIGINAL repaired output (commit 47f03ad) on the
June input mesh, replicating the default CLI path the reviewer ran:

  repair_tifxyz_dir(in, out, RepairConfig()) with meta.json present, which
  sets expected_step = 1 / meta["scale"][0] = 1 / 0.05000000074505806,
  method="hermite", max_gap_width=12, repair_columns=False.

tifffile is not installed on this VM, so it is stubbed (the array-level API
never calls it) and the tifxyz planes are loaded with PIL instead.

Run: python3 regen_3120.py </dev/null
Outputs: june_repaired_47f03ad/{x,y,z}.npy + regen_stats.json
"""

from __future__ import annotations

import json
import sys
import types
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

# --- stub tifffile before importing the PR code (only used by its dir API) ---
stub = types.ModuleType("tifffile")
stub.imread = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub"))
stub.imwrite = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub"))
sys.modules["tifffile"] = stub

sys.path.insert(0, str(Path(__file__).parent))
import stripe_repair_47f03ad as sr  # noqa: E402

JUNE = Path.home() / ("workspace/vesuvius-builds/foldfix-gate/june-mesh/"
                      "20260623143441-on-20260411134726-2.4um.tifxyz")
OUT = Path(__file__).parent / "june_repaired_47f03ad"


def load(name):
    with Image.open(JUNE / name) as im:
        return np.asarray(im, dtype=np.float32)


def main():
    meta = json.loads((JUNE / "meta.json").read_text())
    step = 1.0 / float(meta["scale"][0])
    print("expected_step from meta scale:", step)

    x, y, z = load("x.tif"), load("y.tif"), load("z.tif")
    print("input:", x.shape, x.dtype)

    cfg = sr.RepairConfig(method="hermite", expected_step=step)
    xo, yo, zo, stats = sr.repair_tifxyz_arrays(x, y, z, cfg)
    print(json.dumps(asdict(stats), indent=2))

    # Fidelity check from the public record: previously valid vertices must
    # stay bit-identical.
    valid_in = sr.valid_mask_from_xyz(x, y, z, -1.0)
    identical = (xo[valid_in] == x[valid_in]).all() and \
                (yo[valid_in] == y[valid_in]).all() and \
                (zo[valid_in] == z[valid_in]).all()
    print("previously valid vertices:", int(valid_in.sum()),
          "bit-identical after repair:", bool(identical))

    OUT.mkdir(exist_ok=True)
    np.save(OUT / "x.npy", xo)
    np.save(OUT / "y.npy", yo)
    np.save(OUT / "z.npy", zo)
    rec = {"stats": asdict(stats), "expected_step": step,
           "previously_valid_vertices": int(valid_in.sum()),
           "previously_valid_bit_identical": bool(identical),
           "source_commit": "47f03ad60ae20030fb487fada033b59da41c1b04"}
    (OUT / "regen_stats.json").write_text(json.dumps(rec, indent=2))
    print("saved to", OUT)


if __name__ == "__main__":
    main()
