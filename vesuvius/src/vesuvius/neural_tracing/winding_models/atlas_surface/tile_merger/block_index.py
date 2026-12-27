"""Build 3x3x3 (448^3 native) multi-tile block index with unified wrap IDs and strict holdouts.

Takes a standard Atlas window index (e.g. `window_index_wraps2c.json`) and produces:
  - Remapped local patch paths (optional `--path-map OLD=NEW ...`)
  - Non-leaking `train_blocks` (entire 448^3 span strictly clear of holdout boxes, z_cut, and val tiles)
  - Held-out `val_blocks` (centered on certified val windows)
  - Unified relative `wrap_ids` spanning all 192^3 windows overlapping each 448^3 block,
    solved via exact shared-patch bipartite graph consistency.
  - Deduplicated list of all stride-128 `192^3` tiles required by the selected blocks
    for offline Pass-1 tile extraction.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path

import numpy as np

from vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids import (
    compute_z_cut,
    split_window_tile,
)
from .ops import BLOCK_NATIVE_SIDE, TILE_NATIVE_SIDE, TILE_NATIVE_STRIDE


def remap_index_paths(index_data: dict, path_maps: list[tuple[str, str]]) -> dict:
    """Return a copy of `index_data` with patch paths rewritten by `path_maps`."""
    if not path_maps:
        return index_data
    out = dict(index_data)
    new_scrolls = []
    for s in index_data["scrolls"]:
        s_new = dict(s)
        patches = []
        for p in s["patches"]:
            p_new = dict(p)
            path_str = str(p_new["path"])
            for old, new in path_maps:
                if path_str.startswith(old):
                    path_str = new + path_str[len(old):]
                    break
            p_new["path"] = path_str
            patches.append(p_new)
        s_new["patches"] = patches
        new_scrolls.append(s_new)
    out["scrolls"] = new_scrolls
    return out


def unify_window_wrap_ids(windows: list[dict], *, anchor_window: dict | None = None) -> tuple[dict[str, int], dict]:
    """Unify per-window certified `wrap_ids` across overlapping windows via shared patches.

    Every window has `wrap_ids: {patch_idx_str: k}` where `k >= 0` is certified up to a
    per-window sign `s in {+1, -1}` and integer offset `c`. Two windows sharing >= 2 patches
    with distinct `k` determine an exact `(s, c)` transform when all shared patches agree.

    Returns `(unified_wrap_ids, stats)` for the largest consistent connected component
    (preferring the component containing `anchor_window` when supplied).
    """
    valid_wins: list[dict[int, int]] = []
    anchor_idx: int | None = None
    for w in windows:
        wmap = {int(p): int(k) for p, k in (w.get("wrap_ids") or {}).items() if int(k) >= 0}
        if len(set(wmap.values())) < 2:
            continue
        if anchor_window is not None and w is anchor_window:
            anchor_idx = len(valid_wins)
        valid_wins.append(wmap)

    if not valid_wins:
        return {}, {"n_windows": 0, "n_unified_windows": 0, "n_patches": 0, "n_distinct_wraps": 0, "conflicts": 0}

    # Build patch -> list of window indices for O(E) edge discovery
    patch_to_wins: dict[int, list[int]] = defaultdict(list)
    for wi, wmap in enumerate(valid_wins):
        for p in wmap:
            patch_to_wins[p].append(wi)

    pair_shared: dict[tuple[int, int], list[int]] = defaultdict(list)
    for p, wlist in patch_to_wins.items():
        if len(wlist) < 2:
            continue
        for i in range(len(wlist)):
            a = wlist[i]
            for j in range(i + 1, len(wlist)):
                b = wlist[j]
                pair_shared[(a, b)].append(p)

    # Exact edge relation: w_a[p] = s * w_b[p] + c for all shared p
    adj: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    for (a, b), shared in pair_shared.items():
        if len(shared) < 2:
            continue
        ka = [valid_wins[a][p] for p in shared]
        kb = [valid_wins[b][p] for p in shared]
        if len(set(ka)) < 2 or len(set(kb)) < 2:
            continue
        matched = None
        for s in (1, -1):
            cs = {va - s * vb for va, vb in zip(ka, kb)}
            if len(cs) == 1:
                matched = (s, next(iter(cs)))
                break
        if matched is None:
            continue
        s, c = matched
        weight = len(shared)
        adj[a].append((weight, b, s, c))
        adj[b].append((weight, a, s, -s * c))

    # BFS spanning forest prioritizing stronger shared-patch edges
    for u in adj:
        adj[u].sort(reverse=True)

    visited: dict[int, tuple[int, int, int]] = {}  # win_idx -> (comp_id, sign, offset)
    comp_wins: dict[int, list[int]] = defaultdict(list)
    conflicts = 0
    order = ([anchor_idx] if anchor_idx is not None else []) + [
        i for i in range(len(valid_wins)) if i != anchor_idx
    ]
    comp_id = 0
    for root in order:
        if root in visited:
            continue
        comp_id += 1
        visited[root] = (comp_id, 1, 0)
        comp_wins[comp_id].append(root)
        q = deque([root])
        while q:
            u = q.popleft()
            _, su, cu = visited[u]
            for _, v, s_uv, c_uv in adj[u]:
                # w_u = s_uv * w_v + c_uv -> su * w_u + cu = (su * s_uv) * w_v + (cu + su * c_uv)
                sv = su * s_uv
                cv = cu + su * c_uv
                if v not in visited:
                    visited[v] = (comp_id, sv, cv)
                    comp_wins[comp_id].append(v)
                    q.append(v)
                else:
                    _, old_s, old_c = visited[v]
                    if old_s != sv or old_c != cv:
                        conflicts += 1

    # Pick anchor's component if present, else the component covering the most patches
    def _comp_patches(cid: int) -> tuple[dict[int, int], int]:
        votes: dict[int, list[int]] = defaultdict(list)
        for wi in comp_wins[cid]:
            _, s, c = visited[wi]
            for p, k in valid_wins[wi].items():
                votes[p].append(s * k + c)
        resolved = {}
        patch_conflicts = 0
        for p, vals in votes.items():
            if len(set(vals)) == 1:
                resolved[p] = vals[0]
            else:
                patch_conflicts += 1
        return resolved, patch_conflicts

    if anchor_idx is not None:
        best_cid = visited[anchor_idx][0]
        best_map, p_conf = _comp_patches(best_cid)
    else:
        best_cid = -1
        best_map = {}
        p_conf = 0
        for cid in comp_wins:
            pmap, pc = _comp_patches(cid)
            if len(pmap) > len(best_map):
                best_cid, best_map, p_conf = cid, pmap, pc

    if best_map:
        k_min = min(best_map.values())
        unified = {str(p): int(k - k_min) for p, k in sorted(best_map.items())}
    else:
        unified = {}
    stats = {
        "n_windows": len(valid_wins),
        "n_unified_windows": len(comp_wins.get(best_cid, ())),
        "n_patches": len(unified),
        "n_distinct_wraps": len(set(unified.values())),
        "conflicts": int(conflicts + p_conf),
    }
    return unified, stats


def _block_touches_holdout(
    scroll: dict,
    block_low_zyx: np.ndarray,
    block_side: int = BLOCK_NATIVE_SIDE,
) -> bool:
    """Return True if the `block_side^3` box touches any holdout box, exceeds z_cut, or enters a val tile."""
    z0, y0, x0 = (int(v) for v in block_low_zyx)
    if z0 < 0 or y0 < 0 or x0 < 0:
        return True
    vol_shape = scroll.get("vol_shape_zyx")
    if vol_shape is not None:
        if z0 + block_side > int(vol_shape[0]) or y0 + block_side > int(vol_shape[1]) or x0 + block_side > int(vol_shape[2]):
            return True
    z_cut = scroll.get("z_cut")
    if z_cut is None and vol_shape is not None:
        z_cut = compute_z_cut(int(vol_shape[0]))
    if z_cut is not None and z0 + block_side > int(z_cut):
        return True

    hboxes = scroll.get("holdout_boxes")
    if hboxes is not None:
        arr = np.asarray(hboxes, dtype=np.int64).reshape(-1, 2, 3)  # (N, 2, xyz)
        b_lo_xyz = np.array([x0, y0, z0], dtype=np.int64)
        b_hi_xyz = b_lo_xyz + block_side
        if arr.shape[0] > 0 and bool(((b_lo_xyz < arr[:, 1]) & (b_hi_xyz > arr[:, 0])).all(axis=1).any()):
            return True
    else:
        # Check all 8 corners / tiles of the 448^3 block against hashed tile holdout
        for dz in (0, TILE_NATIVE_STRIDE, 2 * TILE_NATIVE_STRIDE):
            for dy in (0, TILE_NATIVE_STRIDE, 2 * TILE_NATIVE_STRIDE):
                for dx in (0, TILE_NATIVE_STRIDE, 2 * TILE_NATIVE_STRIDE):
                    if split_window_tile(scroll["scroll"], (x0 + dx, y0 + dy, z0 + dz), side=TILE_NATIVE_SIDE) != "train":
                        return True
    return False


def _snap_to_lattice(low_zyx: np.ndarray, stride: int = TILE_NATIVE_STRIDE) -> tuple[int, int, int]:
    """Snap a window origin to the nearest stride-128 lattice point so overlapping blocks share tiles."""
    return tuple(int(round(float(v) / stride)) * stride for v in low_zyx)


def build_block_index(
    index_data: dict,
    *,
    max_train_blocks: int = 800,
    max_val_blocks: int = 128,
    min_unified_wraps: int = 3,
    min_unified_windows: int = 2,
    min_block_spacing: int = 256,
    seed: int = 202633,
    scroll_cap_train: int = 80,
) -> dict:
    """Construct deduplicated `3x3x3` (`448^3`) train and val blocks with unified wrap IDs.

    Block centers are snapped to a stride-128 lattice so adjacent blocks reuse the exact
    same precomputed Pass-1 `192^3` tiles in the offline cache.
    """
    scrolls = index_data["scrolls"]
    rng = np.random.default_rng(seed)

    # Index all train/val windows per scroll for fast spatial lookup inside 448^3 boxes
    def _group_by_scroll(wins: list[dict]) -> dict[int, tuple[list[dict], np.ndarray]]:
        by_s: dict[int, list[dict]] = defaultdict(list)
        for w in wins:
            by_s[int(w["scroll_idx"])].append(w)
        out = {}
        for si, wl in by_s.items():
            pts = np.array([[int(w["low_xyz"][2]), int(w["low_xyz"][1]), int(w["low_xyz"][0])] for w in wl], dtype=np.int64)
            out[si] = (wl, pts)
        return out

    train_by_s = _group_by_scroll(index_data["train_windows"])
    val_by_s = _group_by_scroll(index_data["val_windows"])

    def _select_blocks(
        by_s: dict[int, tuple[list[dict], np.ndarray]],
        *,
        is_train: bool,
        max_blocks: int,
        per_scroll_cap: int,
    ) -> list[dict]:
        candidates_by_s: dict[int, list[dict]] = defaultdict(list)
        for si, (wl, pts) in by_s.items():
            sc = scrolls[si]
            vol_shape = sc.get("vol_shape_zyx")
            seen_centers: set[tuple[int, int, int]] = set()
            # Shuffle candidate anchors deterministically for diverse scroll coverage
            order = rng.permutation(len(wl))
            kept_pts: list[np.ndarray] = []
            for idx in order:
                w = wl[int(idx)]
                wids = w.get("wrap_ids") or {}
                if len({int(k) for k in wids.values() if int(k) >= 0}) < 2:
                    continue
                if not is_train and w.get("val_groups") and any(
                    g in set(index_data.get("side_val_groups", ())) for g in w["val_groups"]
                ):
                    continue
                center_zyx = np.array(_snap_to_lattice(pts[int(idx)], TILE_NATIVE_STRIDE), dtype=np.int64)
                ckey = (int(center_zyx[0]), int(center_zyx[1]), int(center_zyx[2]))
                if ckey in seen_centers:
                    continue
                block_low = center_zyx - TILE_NATIVE_STRIDE
                if is_train:
                    if _block_touches_holdout(sc, block_low, BLOCK_NATIVE_SIDE):
                        continue
                else:
                    if (block_low < 0).any():
                        continue
                    if vol_shape is not None and (block_low + BLOCK_NATIVE_SIDE > np.asarray(vol_shape, dtype=np.int64)).any():
                        continue
                if kept_pts and min_block_spacing > 0:
                    dists = np.max(np.abs(np.asarray(kept_pts) - center_zyx[None]), axis=1)
                    if int(dists.min()) < min_block_spacing:
                        continue

                # Gather all windows in this split overlapping the 448^3 block
                in_box = np.all(
                    (pts + TILE_NATIVE_SIDE > block_low[None]) & (pts < (block_low + BLOCK_NATIVE_SIDE)[None]),
                    axis=1,
                )
                near_idx = np.flatnonzero(in_box)
                if near_idx.size < min_unified_windows:
                    continue
                near_wins = [wl[int(j)] for j in near_idx]
                anchor_w = w if w in near_wins else None
                unified, ustats = unify_window_wrap_ids(near_wins, anchor_window=anchor_w)
                if ustats["n_distinct_wraps"] < min_unified_wraps or ustats["n_unified_windows"] < min_unified_windows:
                    continue

                seen_centers.add(ckey)
                kept_pts.append(center_zyx)
                ignored = sorted({
                    int(p) for nw in near_wins for p in (nw.get("ignored_patches") or ())
                })
                candidates_by_s[si].append({
                    "scroll_idx": int(si),
                    "scroll": str(sc["scroll"]),
                    "center_zyx": [int(v) for v in center_zyx],
                    "block_low_zyx": [int(v) for v in block_low],
                    "wrap_ids": unified,
                    "ignored_patches": ignored,
                    "n_unified_windows": int(ustats["n_unified_windows"]),
                    "n_distinct_wraps": int(ustats["n_distinct_wraps"]),
                    "n_patches": int(ustats["n_patches"]),
                    "wrap_conflicts": int(ustats["conflicts"]),
                })
                if len(candidates_by_s[si]) >= per_scroll_cap:
                    break

        # Round-robin across scrolls so small/medium scrolls are well represented
        selected: list[dict] = []
        s_order = sorted(candidates_by_s)
        pos = {si: 0 for si in s_order}
        while len(selected) < max_blocks:
            progressed = False
            for si in s_order:
                if pos[si] < len(candidates_by_s[si]):
                    selected.append(candidates_by_s[si][pos[si]])
                    pos[si] += 1
                    progressed = True
                    if len(selected) >= max_blocks:
                        break
            if not progressed:
                break
        return selected

    train_blocks = _select_blocks(
        train_by_s, is_train=True, max_blocks=max_train_blocks, per_scroll_cap=scroll_cap_train
    )
    val_blocks = _select_blocks(
        val_by_s, is_train=False, max_blocks=max_val_blocks, per_scroll_cap=max(8, max_val_blocks // 10)
    )

    # Enumerate unique stride-128 tiles required across all train & val blocks
    tile_set: set[tuple[int, int, int, int]] = set()
    for blk in train_blocks + val_blocks:
        si = int(blk["scroll_idx"])
        cz, cy, cx = blk["center_zyx"]
        for dz in (-TILE_NATIVE_STRIDE, 0, TILE_NATIVE_STRIDE):
            for dy in (-TILE_NATIVE_STRIDE, 0, TILE_NATIVE_STRIDE):
                for dx in (-TILE_NATIVE_STRIDE, 0, TILE_NATIVE_STRIDE):
                    tile_set.add((si, cz + dz, cy + dy, cx + dx))
    required_tiles = [
        {"scroll_idx": si, "low_zyx": [z, y, x]}
        for (si, z, y, x) in sorted(tile_set)
    ]

    return {
        "block_native_side": BLOCK_NATIVE_SIDE,
        "tile_native_side": TILE_NATIVE_SIDE,
        "tile_native_stride": TILE_NATIVE_STRIDE,
        "scrolls": scrolls,
        "train_blocks": train_blocks,
        "val_blocks": val_blocks,
        "required_tiles": required_tiles,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--path-map", action="append", default=[], help="OLD=NEW prefix rewrite for patch paths")
    ap.add_argument("--max-train-blocks", type=int, default=800)
    ap.add_argument("--max-val-blocks", type=int, default=128)
    ap.add_argument("--scroll-cap-train", type=int, default=60)
    ap.add_argument("--min-unified-wraps", type=int, default=3)
    ap.add_argument("--min-unified-windows", type=int, default=2)
    ap.add_argument("--min-block-spacing", type=int, default=256)
    ap.add_argument("--seed", type=int, default=202633)
    args = ap.parse_args()

    path_maps = []
    for item in args.path_map:
        if "=" not in item:
            raise ValueError(f"Expected OLD=NEW in --path-map, got {item!r}")
        old, new = item.split("=", 1)
        path_maps.append((old, new))

    raw = json.loads(args.index.read_bytes())
    raw = remap_index_paths(raw, path_maps)
    out = build_block_index(
        raw,
        max_train_blocks=args.max_train_blocks,
        max_val_blocks=args.max_val_blocks,
        min_unified_wraps=args.min_unified_wraps,
        min_unified_windows=args.min_unified_windows,
        min_block_spacing=args.min_block_spacing,
        seed=args.seed,
        scroll_cap_train=args.scroll_cap_train,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out))
    print(
        f"Wrote {args.out}: train_blocks={len(out['train_blocks'])} "
        f"val_blocks={len(out['val_blocks'])} unique_tiles={len(out['required_tiles'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
