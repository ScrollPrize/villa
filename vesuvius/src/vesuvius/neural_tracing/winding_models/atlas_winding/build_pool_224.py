"""Extract a strictly disk-bounded pool (~48 GB) of 224^3 uint8 CT blocks for 192^3 winding training.

Covers the 7 unlabeled ~8-9.6 um scrolls (9 volumes) + all 27 native ESRF 8.64/9.36 um full scrolls.
Strictly enforces _split_window(..., side=192) == 'train' (1024^3 held-out val tiles + 256-vx guard band),
uses cache_dir=None so ZERO extra chunks are written to /scratch/sean/volume_cache/, and keeps
PHerc1667 100% excluded as a pure zero-shot evaluation scroll.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from vc_reader import Catalog
from vesuvius.neural_tracing.winding_models.atlas_winding.build_esrf_unlabeled_pool import ESRF_SCROLLS
from vesuvius.neural_tracing.winding_models.atlas_winding.build_unlabeled_pool import UNLABELED_VOLUMES
from vesuvius.neural_tracing.winding_models.atlas_winding.dataset import _split_window

BLOCK = 224
SIDE = 192
OUT_DIR = Path("/scratch/sean/winding_atlas/unlabeled_crops_224")
PER_UNLABELED_VOL = 140   # 9 vols * 140 = 1,260 blocks
PER_ESRF_SCROLL = 115     # 27 scrolls * 115 = 3,105 blocks -> ~4,365 blocks = ~49.0 GB


def _extract_job(spec: tuple[str, str, int, int, str]) -> list[dict]:
    scroll_id, vol_id, lvl, target_n, prefix = spec
    cat = Catalog.load()
    v = cat.scrolls[scroll_id].volumes[vol_id]
    reader = v.open(level=lvl, cache_dir=None, memory_cache=64 << 20)
    Z, Y, X = reader.shape
    rng = np.random.default_rng(abs(hash(("pool224", scroll_id, vol_id, lvl))) % (2**32))

    z_lo, z_hi = int(Z * 0.12), max(int(Z * 0.88) - BLOCK, int(Z * 0.12) + 1)
    y_lo, y_hi = int(Y * 0.15), max(int(Y * 0.85) - BLOCK, int(Y * 0.15) + 1)
    x_lo, x_hi = int(X * 0.15), max(int(X * 0.85) - BLOCK, int(X * 0.15) + 1)
    if z_hi <= z_lo + 1 or y_hi <= y_lo + 1 or x_hi <= x_lo + 1:
        return []

    saved = []
    t0 = time.time()
    attempts = 0
    while len(saved) < target_n and attempts < target_n * 12:
        attempts += 1
        z0 = int(rng.integers(z_lo, z_hi))
        y0 = int(rng.integers(y_lo, y_hi))
        x0 = int(rng.integers(x_lo, x_hi))
        # Strict spatial holdout check for both opposite 192^3 subcrops inside the 224^3 block
        if _split_window(scroll_id, (x0, y0, z0), side=SIDE) != "train":
            continue
        if _split_window(scroll_id, (x0 + BLOCK - SIDE, y0 + BLOCK - SIDE, z0 + BLOCK - SIDE), side=SIDE) != "train":
            continue

        fname = f"{prefix}_{scroll_id}_{vol_id}_l{lvl}_{len(saved):04d}.npy"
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
        if (blk > 20).mean() < 0.35 or float(blk.std()) < 16.0:
            continue
        tmp = fpath.with_suffix(".tmp.npy")
        np.save(tmp, blk)
        tmp.rename(fpath)
        saved.append({"scroll": scroll_id, "vol": vol_id, "lvl": lvl, "path": str(fpath), "zyx": [z0, y0, x0]})

    print(
        f"[{prefix:4s} {scroll_id:11s} l{lvl}] {len(saved):3d}/{target_n} blocks in {time.time()-t0:.1f}s ({attempts} tries)",
        flush=True,
    )
    return saved


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(s, v, l, PER_UNLABELED_VOL, "unlb") for s, v, l in UNLABELED_VOLUMES]
    jobs += [(s, v, 0, PER_ESRF_SCROLL, "esrf") for s, v in ESRF_SCROLLS]
    print(f"Extracting 224^3 pool across {len(jobs)} scroll volumes -> {OUT_DIR}", flush=True)
    t0 = time.time()
    all_items = []
    with ThreadPoolExecutor(max_workers=14) as pool:
        for res in pool.map(_extract_job, jobs):
            all_items.extend(res)
    manifest = OUT_DIR / "manifest.json"
    tmp = manifest.with_suffix(".tmp.json")
    tmp.write_text(json.dumps({"block_size": BLOCK, "side": SIDE, "items": all_items}, indent=2))
    tmp.rename(manifest)
    total_gb = sum(Path(it["path"]).stat().st_size for it in all_items) / 1e9
    print(f"Done in {time.time()-t0:.1f}s: {len(all_items)} blocks, total disk = {total_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
