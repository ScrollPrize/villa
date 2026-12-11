"""Expand /scratch/sean/winding_atlas/unlabeled_crops up to <= 12,000 total 160^3 uint8 blocks
using all 27 native 8.64/9.36 um ESRF full scrolls (excluding small fragments and PHerc1667).

Strictly enforces _split_window == 'train' (1024^3 held-out val tiles + 256-vx guard band)
so there is ZERO spatial leakage into validation, and reads with cache_dir=None so ZERO extra
zarr chunks are written to /scratch/sean/volume_cache/.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from vc_reader import Catalog
from vesuvius.neural_tracing.winding_models.atlas_winding.dataset import _split_window

BLOCK = 160
MAX_TOTAL_BLOCKS = 12000
OUT_DIR = Path("/scratch/sean/winding_atlas/unlabeled_crops")

# All 27 unique native ESRF 8.64/9.36 um full scrolls (type == 'scroll', >= 90 keV, 1 scan per scroll)
ESRF_SCROLLS = [
    ("PHerc0125", "20250821151825"),
    ("PHerc0139", "20250728140407"),
    ("PHerc0175A", "20250521115057"),
    ("PHerc0175B", "20250521125822"),
    ("PHerc0191", "20250821151635"),
    ("PHerc0211", "20250821151803"),
    ("PHerc0257", "20250821151750"),
    ("PHerc0268", "20251110183117"),
    ("PHerc0306B", "20250521133212"),
    ("PHerc0343", "20250521140437"),
    ("PHerc0358", "20250821151737"),
    ("PHerc0483A", "20250521140913"),
    ("PHerc0483B", "20251124083638"),
    ("PHerc0490A", "20250521151210"),
    ("PHerc0490B", "20250521151215"),
    ("PHerc0800", "20250521135224"),
    ("PHerc0813", "20250821151723"),
    ("PHerc0814", "20250804134230"),
    ("PHerc0826", "20250821151701"),
    ("PHerc0841", "20250821151531"),
    ("PHerc0846A", "20250728152254"),
    ("PHerc0846B", "20250804142305"),
    ("PHerc1203", "20250820131727"),
    ("PHerc1218", "20250521120456"),
    ("PHerc1447", "20250521151220"),
    ("PHerc1451", "20250521151225"),
    ("PHerc1545", "20250821151648"),
]


def extract_scroll(args: tuple[str, str, int]) -> list[dict]:
    scroll_id, vol_id, target_n = args
    cat = Catalog.load()
    v = cat.scrolls[scroll_id].volumes[vol_id]
    reader = v.open(level=0, cache_dir=None, memory_cache=64 << 20)
    Z, Y, X = reader.shape
    rng = np.random.default_rng(abs(hash(("esrf", scroll_id, vol_id))) % (2**32))

    z_lo, z_hi = int(Z * 0.12), max(int(Z * 0.88) - BLOCK, int(Z * 0.12) + 1)
    y_lo, y_hi = int(Y * 0.15), max(int(Y * 0.85) - BLOCK, int(Y * 0.15) + 1)
    x_lo, x_hi = int(X * 0.15), max(int(X * 0.85) - BLOCK, int(X * 0.15) + 1)

    saved = []
    t0 = time.time()
    attempts = 0
    while len(saved) < target_n and attempts < target_n * 12:
        attempts += 1
        z0 = int(rng.integers(z_lo, z_hi))
        y0 = int(rng.integers(y_lo, y_hi))
        x0 = int(rng.integers(x_lo, x_hi))
        # Strict spatial holdout check: never sample inside/near a held-out 1024^3 val tile!
        if _split_window(scroll_id, (x0, y0, z0)) != "train":
            continue
        if _split_window(scroll_id, (x0 + BLOCK - 128, y0 + BLOCK - 128, z0 + BLOCK - 128)) != "train":
            continue

        fname = f"esrf_{scroll_id}_{vol_id}_l0_{len(saved):04d}.npy"
        fpath = OUT_DIR / fname
        if fpath.is_file():
            saved.append({"scroll": scroll_id, "vol": vol_id, "lvl": 0, "path": str(fpath), "zyx": [z0, y0, x0]})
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
        saved.append({"scroll": scroll_id, "vol": vol_id, "lvl": 0, "path": str(fpath), "zyx": [z0, y0, x0]})

    print(
        f"[ESRF {scroll_id:11s}] extracted {len(saved):3d}/{target_n} blocks in {time.time()-t0:.1f}s ({attempts} tries)",
        flush=True,
    )
    return saved


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "manifest.json"
    existing_items = []
    if manifest_path.is_file():
        mf = json.loads(manifest_path.read_text())
        existing_items = [
            it for it in mf.get("items", [])
            if not Path(it["path"]).name.startswith("esrf_") and Path(it["path"]).is_file()
        ]
    remaining = max(0, MAX_TOTAL_BLOCKS - len(existing_items))
    per_scroll = remaining // len(ESRF_SCROLLS)
    print(
        f"Keeping {len(existing_items)} existing unlabeled blocks; extracting {per_scroll} per scroll "
        f"across {len(ESRF_SCROLLS)} native ESRF scrolls (target total={len(existing_items) + per_scroll * len(ESRF_SCROLLS)})",
        flush=True,
    )

    t0 = time.time()
    esrf_items = []
    jobs = [(s, v, per_scroll) for s, v in ESRF_SCROLLS]
    with ThreadPoolExecutor(max_workers=14) as pool:
        for res in pool.map(extract_scroll, jobs):
            esrf_items.extend(res)

    all_items = (existing_items + esrf_items)[:MAX_TOTAL_BLOCKS]
    tmp = manifest_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps({"block_size": BLOCK, "items": all_items}, indent=2))
    tmp.rename(manifest_path)
    total_gb = sum(Path(it["path"]).stat().st_size for it in all_items) / 1e9
    print(
        f"Done in {time.time()-t0:.1f}s: {len(all_items)} total blocks "
        f"({len(existing_items)} prior + {len(esrf_items)} ESRF), total disk = {total_gb:.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
