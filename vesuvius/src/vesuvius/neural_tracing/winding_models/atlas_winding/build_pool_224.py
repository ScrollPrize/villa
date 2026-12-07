"""Extract or incrementally expand a pool of 224^3 uint8 CT blocks for 192^3 winding training.

Covers the 7 unlabeled ~8-9.6 um scrolls (9 volumes) + all 27 native ESRF 8.64/9.36 um full scrolls.
Strictly enforces _split_window(..., side=192) == 'train' (1024^3 held-out val tiles + 256-vx guard band),
uses cache_dir=None so ZERO extra chunks are written to /scratch/sean/volume_cache/, and keeps
PHerc1667 100% excluded as a pure zero-shot evaluation scroll.

Supports safe incremental expansion: existing manifest items are preserved verbatim, new indices
continue after the highest existing index per volume, and new origins stay >= min_sep voxels away
from previously extracted crops in the same volume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from collections import defaultdict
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

_IDX_RE = re.compile(r"_(\d+)\.npy$")


def _stable_seed(*parts: object) -> int:
    h = hashlib.blake2b("|".join(str(p) for p in parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little")


def _next_index(items: list[dict], out_dir: Path, prefix: str, scroll_id: str, vol_id: str, lvl: int) -> int:
    hi = -1
    stem_prefix = f"{prefix}_{scroll_id}_{vol_id}_l{lvl}_"
    for it in items:
        m = _IDX_RE.search(Path(it["path"]).name)
        if m:
            hi = max(hi, int(m.group(1)))
    for p in out_dir.glob(f"{stem_prefix}*.npy"):
        if p.name.endswith(".tmp.npy"):
            continue
        m = _IDX_RE.search(p.name)
        if m:
            hi = max(hi, int(m.group(1)))
    return hi + 1


def _extract_job(
    spec: tuple[str, str, int, int, str, list[dict], Path, int, int],
    on_batch: callable | None = None,
) -> list[dict]:
    scroll_id, vol_id, lvl, target_total, prefix, existing, out_dir, min_sep, seed_salt = spec
    kept = [it for it in existing if Path(it["path"]).is_file()]
    need = max(0, target_total - len(kept))
    if need == 0:
        print(f"[{prefix:4s} {scroll_id:11s} l{lvl}] already at {len(kept)}/{target_total}", flush=True)
        return kept

    cat = Catalog.load()
    v = cat.scrolls[scroll_id].volumes[vol_id]
    reader = v.open(level=lvl, cache_dir=None, memory_cache=64 << 20)
    Z, Y, X = reader.shape
    rng = np.random.default_rng(_stable_seed("pool224", scroll_id, vol_id, lvl, seed_salt))

    z_lo, z_hi = int(Z * 0.12), max(int(Z * 0.88) - BLOCK, int(Z * 0.12) + 1)
    y_lo, y_hi = int(Y * 0.15), max(int(Y * 0.85) - BLOCK, int(Y * 0.15) + 1)
    x_lo, x_hi = int(X * 0.15), max(int(X * 0.85) - BLOCK, int(X * 0.15) + 1)
    if z_hi <= z_lo + 1 or y_hi <= y_lo + 1 or x_hi <= x_lo + 1:
        return kept

    existing_zyx = np.array([it["zyx"] for it in kept], dtype=np.int64) if kept else np.zeros((0, 3), dtype=np.int64)
    new_zyx_list: list[list[int]] = []
    min_sep_sq = int(min_sep) * int(min_sep)

    next_idx = _next_index(kept, out_dir, prefix, scroll_id, vol_id, lvl)
    added: list[dict] = []
    pending_notify: list[dict] = []
    t0 = time.time()
    attempts = 0
    max_attempts = max(need * 16, 400)
    while len(added) < need and attempts < max_attempts:
        attempts += 1
        z0 = int(rng.integers(z_lo, z_hi))
        y0 = int(rng.integers(y_lo, y_hi))
        x0 = int(rng.integers(x_lo, x_hi))
        # Strict spatial holdout check for both opposite 192^3 subcrops inside the 224^3 block
        if _split_window(scroll_id, (x0, y0, z0), side=SIDE) != "train":
            continue
        if _split_window(scroll_id, (x0 + BLOCK - SIDE, y0 + BLOCK - SIDE, z0 + BLOCK - SIDE), side=SIDE) != "train":
            continue

        if min_sep_sq > 0:
            if existing_zyx.shape[0] > 0:
                d2 = ((existing_zyx - np.array([z0, y0, x0], dtype=np.int64)) ** 2).sum(axis=1)
                if int(d2.min()) < min_sep_sq:
                    continue
            if new_zyx_list:
                arr = np.asarray(new_zyx_list, dtype=np.int64)
                d2 = ((arr - np.array([z0, y0, x0], dtype=np.int64)) ** 2).sum(axis=1)
                if int(d2.min()) < min_sep_sq:
                    continue

        fname = f"{prefix}_{scroll_id}_{vol_id}_l{lvl}_{next_idx:04d}.npy"
        fpath = out_dir / fname
        while fpath.is_file():
            next_idx += 1
            fname = f"{prefix}_{scroll_id}_{vol_id}_l{lvl}_{next_idx:04d}.npy"
            fpath = out_dir / fname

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
        item = {"scroll": scroll_id, "vol": vol_id, "lvl": lvl, "path": str(fpath), "zyx": [z0, y0, x0]}
        added.append(item)
        pending_notify.append(item)
        new_zyx_list.append([z0, y0, x0])
        next_idx += 1

        if on_batch is not None and len(pending_notify) >= 25:
            on_batch(pending_notify)
            pending_notify = []

    if on_batch is not None and pending_notify:
        on_batch(pending_notify)

    print(
        f"[{prefix:4s} {scroll_id:11s} l{lvl}] +{len(added):3d}/{need} "
        f"(total {len(kept) + len(added)}/{target_total}) in {time.time()-t0:.1f}s ({attempts} tries)",
        flush=True,
    )
    return kept + added


def _write_manifest(out_dir: Path, items: list[dict]) -> None:
    manifest = out_dir / "manifest.json"
    tmp = manifest.with_suffix(".tmp.json")
    tmp.write_text(json.dumps({"block_size": BLOCK, "side": SIDE, "items": items}, indent=2))
    tmp.rename(manifest)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or incrementally expand the 224^3 unlabeled CT crop pool.")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--per-unlabeled-vol", type=int, default=PER_UNLABELED_VOL)
    ap.add_argument("--per-esrf-scroll", type=int, default=PER_ESRF_SCROLL)
    ap.add_argument(
        "--add-total",
        type=int,
        default=0,
        help="If > 0, add approximately this many NEW blocks distributed across all 36 volumes on top of existing manifest.",
    )
    ap.add_argument("--min-sep", type=int, default=96, help="Min L2 voxel spacing between block origins in the same volume.")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed-salt", type=int, default=1)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    existing_items: list[dict] = []
    if manifest_path.is_file():
        mf = json.loads(manifest_path.read_text())
        existing_items = [it for it in mf.get("items", []) if Path(it["path"]).is_file()]

    by_key: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for it in existing_items:
        by_key[(it["scroll"], it["vol"], int(it["lvl"]))].append(it)

    vol_specs: list[tuple[str, str, int, str]] = [(s, v, l, "unlb") for s, v, l in UNLABELED_VOLUMES]
    vol_specs += [(s, v, 0, "esrf") for s, v in ESRF_SCROLLS]

    jobs = []
    if args.add_total > 0:
        base_add = args.add_total // len(vol_specs)
        rem = args.add_total % len(vol_specs)
        for idx, (s, v, l, pref) in enumerate(vol_specs):
            cur = by_key.get((s, v, l), [])
            add_i = base_add + (1 if idx < rem else 0)
            jobs.append((s, v, l, len(cur) + add_i, pref, cur, out_dir, args.min_sep, args.seed_salt))
    else:
        for s, v, l, pref in vol_specs:
            cur = by_key.get((s, v, l), [])
            tgt = args.per_unlabeled_vol if pref == "unlb" else args.per_esrf_scroll
            jobs.append((s, v, l, max(tgt, len(cur)), pref, cur, out_dir, args.min_sep, args.seed_salt))

    planned_add = sum(max(0, j[3] - len(j[5])) for j in jobs)
    print(
        f"Unlabeled 224^3 pool @ {out_dir}: keeping {len(existing_items)} existing blocks, "
        f"adding up to {planned_add} new blocks across {len(jobs)} scroll volumes (workers={args.workers}, min_sep={args.min_sep})",
        flush=True,
    )

    lock = threading.Lock()
    live_items = list(existing_items)
    last_flush = [len(live_items)]

    def _on_batch(batch_items: list[dict]) -> None:
        with lock:
            live_items.extend(batch_items)
            if len(live_items) - last_flush[0] >= 500:
                _write_manifest(out_dir, live_items)
                last_flush[0] = len(live_items)
                print(f"[MANIFEST] checkpointed {len(live_items)} blocks", flush=True)

    t0 = time.time()
    all_items: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_extract_job, j, _on_batch) for j in jobs]
        for f in futs:
            all_items.extend(f.result())

    # Preserve any manifest items belonging to volumes not in vol_specs (if ever added)
    known_keys = {(s, v, l) for s, v, l, _ in vol_specs}
    extra = [it for it in existing_items if (it["scroll"], it["vol"], int(it["lvl"])) not in known_keys]
    final_items = all_items + extra
    _write_manifest(out_dir, final_items)
    total_gb = sum(Path(it["path"]).stat().st_size for it in final_items) / 1e9
    print(
        f"Done in {time.time()-t0:.1f}s: {len(final_items)} blocks "
        f"(+{len(final_items) - len(existing_items)} new), total disk = {total_gb:.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
