"""Write a copy of a window index with a larger fixed validation set.

The existing `val_windows` stay first and in order (their crops do not change); the added windows come from the
held-out pools, balanced across scrolls and preferring windows with two or more certified wraps. Training windows
and the high-Z cutoffs are not touched.

    python -m vesuvius.neural_tracing.winding_models.atlas_surface.expand_val_windows INDEX OUT --count 500

`--by-labels` measures the labels in every held-out window instead. It drops added windows with almost no label, then
adds the leftover certified windows with the most to score (dense, curved, tightly packed, many wraps), up to
`--per-scroll` certified windows per scroll. Each window is tagged with `val_groups`, which validation scores separately.
"""
import argparse
import json
import time
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids import (
    MIN_SHEET_AREA_VX2,
    SIDE,
    extract_valid_quads_zyx,
    select_balanced_val_windows,
)


def window_key(window: dict) -> tuple:
    return int(window["scroll_idx"]), *(int(v) for v in window["low_xyz"])


def n_wraps(window: dict) -> int:
    """Distinct certified wraps in a window."""
    return len({int(k) for k in (window.get("wrap_ids") or {}).values() if int(k) >= 0})


@lru_cache(maxsize=48)
def _surface(path: str):
    from vc_reader import tifxyz

    surf = tifxyz.read(path)
    return np.asarray(surf.xyz, dtype=np.float32), np.asarray(surf.valid, dtype=bool)


def label_stats(window: dict, patches: list[dict]) -> dict:
    """Label `area` (in cube faces), largest within-patch `bend` (degrees) and median wrap `spacing` (voxels, or None)."""
    low = np.asarray(window["low_xyz"][::-1], np.float32)
    ids = window.get("wrap_ids") or {}
    area, bend, wraps = 0.0, 0.0, {}
    for i, patch in enumerate(patches):
        if any(hi < lo or b_lo > lo + SIDE for b_lo, hi, lo in zip(patch["bbox_min"], patch["bbox_max"], low[::-1])):
            continue
        quads = extract_valid_quads_zyx(*_surface(patch["path"]), low, low + SIDE)
        centre = quads["quads_zyx"].mean(1)
        inside = ((centre >= low) & (centre < low + SIDE)).all(1)
        weight = quads["areas"][inside]
        if weight.sum() < MIN_SHEET_AREA_VX2:
            continue
        area += float(weight.sum()) / SIDE**2
        normal = quads["normals_zyx"][inside]
        mean = (normal * weight[:, None]).sum(0)
        if weight.sum() > 0.15 * SIDE**2:  # the bend of a scrap is noise
            cos = np.clip(normal @ (mean / max(float(np.linalg.norm(mean)), 1e-6)), -1, 1)
            bend = max(bend, float(np.percentile(np.degrees(np.arccos(cos)), 90)))
        if int(ids.get(str(i), -1)) >= 0:
            wraps.setdefault(int(ids[str(i)]), []).append(centre[inside])
    gaps = [
        float(np.percentile(cKDTree(np.concatenate(wraps[k + 1])).query(np.concatenate(wraps[k]))[0], 25))
        for k in wraps if k + 1 in wraps
    ]
    return dict(area=area, bend=bend, spacing=float(np.median(gaps)) if gaps else None)


def label_groups(window: dict, stats: dict) -> list[str]:
    if n_wraps(window) < 2:
        return ["unnumbered"]
    tests = dict(dense=stats["area"] >= 3, curved=stats["bend"] >= 30, many_wraps=n_wraps(window) >= 4,
                 tight=stats["spacing"] is not None and stats["spacing"] < 11)
    return [name for name, hit in tests.items() if hit]


def select_by_labels(index: dict, stats: dict, *, per_scroll: int, min_area: float = 0.5, n_keep: int = 128,
                     exclude: frozenset = frozenset()) -> dict:
    """Return `index` with label-rich validation windows. `stats` maps `window_key` to `label_stats`.

    The first `n_keep` windows always stay, as do certified ones. `exclude` lists keys the loader cannot use.
    """
    current = index["val_windows"]
    kept = [w for i, w in enumerate(current)
            if i < n_keep or (window_key(w) not in exclude and (n_wraps(w) >= 2 or stats[window_key(w)]["area"] >= min_area))]
    used = {window_key(w) for w in current}
    count = Counter(int(w["scroll_idx"]) for w in kept if n_wraps(w) >= 2)
    spare = [dict(w, val_source=source) for name, source in (("val_highz_pool", "highz"), ("val_tile_pool", "tile"))
             for w in index[name] if n_wraps(w) >= 2 and window_key(w) not in used | exclude]

    def worth(w):
        s = stats[window_key(w)]
        return -len(label_groups(w, s)), -s["area"], window_key(w)

    for w in sorted(spare, key=worth):
        if count[int(w["scroll_idx"])] < per_scroll:
            count[int(w["scroll_idx"])] += 1
            kept.append(w)
    return {**index, "val_windows": [dict(w, val_groups=label_groups(w, stats[window_key(w)])) for w in kept]}


def _stats_job(job: tuple) -> tuple:
    return window_key(job[0]), label_stats(*job)


def measure_held_out(index: dict, workers: int = 32) -> dict:
    """`label_stats` of every held-out window, by `window_key`."""
    windows = {window_key(w): w for name in ("val_highz_pool", "val_tile_pool", "val_windows") for w in index[name]}
    jobs = [(w, index["scrolls"][key[0]]["patches"]) for key, w in sorted(windows.items())]
    out, start = {}, time.time()
    with get_context("fork").Pool(workers) as pool:
        for key, stats in pool.imap_unordered(_stats_job, jobs, chunksize=16):
            out[key] = stats
            if len(out) % 1000 == 0 or len(out) == len(jobs):
                spent = time.time() - start
                print(f"measured {len(out)}/{len(jobs)} windows, {spent:.0f}s, "
                      f"~{spent / len(out) * (len(jobs) - len(out)):.0f}s left", flush=True)
    return out


def expand_val_windows(index: dict, count: int, seed: int = 42) -> dict:
    current = index["val_windows"]
    if count < len(current):
        raise ValueError(f"count={count} is smaller than the current {len(current)} validation windows")
    used = {window_key(w) for w in current}
    pools = [[w for w in index[name] if window_key(w) not in used] for name in ("val_highz_pool", "val_tile_pool")]
    added = select_balanced_val_windows(*pools, max_val_windows=count - len(current), seed=seed)
    return {**index, "val_windows": current + added}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--by-labels", action="store_true")
    ap.add_argument("--per-scroll", type=int, default=150, help="certified windows per scroll with --by-labels")
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    index = json.loads(args.index.read_text())
    if args.by_labels:
        index = select_by_labels(index, measure_held_out(index), per_scroll=args.per_scroll)
    else:
        index = expand_val_windows(index, args.count)
    args.out.write_text(json.dumps(index))
    val = index["val_windows"]
    certified = sum(n_wraps(w) >= 2 for w in val)
    print(f"{len(val)} validation windows ({certified} with two or more certified wraps), "
          f"{dict(Counter(w['val_source'] for w in val))}")
    print("groups", dict(Counter(g for w in val for g in w.get("val_groups", ()))))
    print(dict(Counter(index["scrolls"][w["scroll_idx"]]["scroll"] for w in val).most_common()))


if __name__ == "__main__":
    main()
