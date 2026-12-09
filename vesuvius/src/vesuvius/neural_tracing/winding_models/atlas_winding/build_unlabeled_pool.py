"""Extract a strictly disk-bounded pool of 160^3 uint8 CT crops from unlabeled ~8-9.6um scrolls.

Reads via vc_reader Catalog with cache_dir=None so ZERO extra zarr chunks are written to
/scratch/sean/volume_cache/. 720 x 160^3 uint8 = ~2.95 GB total on disk.
PHerc1667 is intentionally excluded to keep it as a pure zero-shot evaluation scroll.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from vc_reader import Catalog

BLOCK = 160
PER_VOLUME = 390
OUT_DIR = Path("/scratch/sean/winding_atlas/unlabeled_crops")

UNLABELED_VOLUMES = [
    ("PHerc0172", "20241024131838", 0),  # 7.91 um
    ("PHerc0332", "20231117143551", 0),  # 7.91 um
    ("PHerc0332", "20251211183505", 2),  # 9.60 um
    ("PHerc1299", "20260309130042", 2),  # 9.60 um
    ("PHercMAN5", "20260311104824", 2),  # 9.60 um
    ("PHercMANB", "20260323091048", 2),  # 9.60 um
    ("PHercParis3", "20260427095331", 2),  # 9.60 um
    ("PHercParis4", "20230205180739", 0),  # 7.91 um
    ("PHercParis4", "20260411134726", 2),  # 9.60 um
]


def extract_one_volume(spec: tuple[str, str, int]) -> list[dict]:
    scroll_id, vol_id, lvl = spec
    cat = Catalog.load()
    v = cat.scrolls[scroll_id].volumes[vol_id]
    reader = v.open(level=lvl, cache_dir=None, memory_cache=64 << 20)
    Z, Y, X = reader.shape
    rng = np.random.default_rng(abs(hash((scroll_id, vol_id, lvl))) % (2**32))

    saved = []
    # Restrict to interior 15%-85% of each axis where scroll papyrus lives
    z_lo, z_hi = int(Z * 0.15), max(int(Z * 0.85) - BLOCK, int(Z * 0.15) + 1)
    y_lo, y_hi = int(Y * 0.18), max(int(Y * 0.82) - BLOCK, int(Y * 0.18) + 1)
    x_lo, x_hi = int(X * 0.18), max(int(X * 0.82) - BLOCK, int(X * 0.18) + 1)

    t0 = time.time()
    attempts = 0
    while len(saved) < PER_VOLUME and attempts < PER_VOLUME * 12:
        attempts += 1
        z0 = int(rng.integers(z_lo, z_hi))
        y0 = int(rng.integers(y_lo, y_hi))
        x0 = int(rng.integers(x_lo, x_hi))
        fname = f"{scroll_id}_{vol_id}_l{lvl}_{len(saved):03d}.npy"
        fpath = OUT_DIR / fname
        if fpath.is_file():
            saved.append({"scroll": scroll_id, "vol": vol_id, "lvl": lvl, "path": str(fpath), "zyx": [z0, y0, x0]})
            continue
        try:
            blk = np.asarray(reader[z0 : z0 + BLOCK, y0 : y0 + BLOCK, x0 : x0 + BLOCK], dtype=np.uint8)
        except Exception:
            continue
        if blk.shape != (BLOCK, BLOCK, BLOCK):
            continue
        # Require substantial non-empty papyrus texture (not air or flat background)
        if (blk > 20).mean() < 0.35 or float(blk.std()) < 16.0:
            continue
        tmp = fpath.with_suffix(".tmp.npy")
        np.save(tmp, blk)
        tmp.rename(fpath)
        saved.append({"scroll": scroll_id, "vol": vol_id, "lvl": lvl, "path": str(fpath), "zyx": [z0, y0, x0]})

    print(
        f"[{scroll_id:12s} {vol_id} l{lvl}] extracted {len(saved)}/{PER_VOLUME} blocks "
        f"in {time.time()-t0:.1f}s ({attempts} tries)",
        flush=True,
    )
    return saved


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    all_items = []
    with ThreadPoolExecutor(max_workers=len(UNLABELED_VOLUMES)) as pool:
        for res in pool.map(extract_one_volume, UNLABELED_VOLUMES):
            all_items.extend(res)
    manifest = OUT_DIR / "manifest.json"
    manifest.write_text(json.dumps({"block_size": BLOCK, "items": all_items}, indent=2))
    total_gb = sum(Path(it["path"]).stat().st_size for it in all_items) / 1e9
    print(f"Done in {time.time()-t0:.1f}s: {len(all_items)} blocks, total disk = {total_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
