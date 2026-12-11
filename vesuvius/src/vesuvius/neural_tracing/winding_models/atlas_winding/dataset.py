"""Dataset & fast spatial window index for AtlasWindingModel on the 28-scroll surface dataset.

Reuses vc_reader.tifxyz for surface geometry and vc_reader.reader.open_zarr with a shared
on-disk volume_cache (shared directly with the sheets tracer training on GPU 5).
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from vc_reader import tifxyz
from vc_reader.reader import MemoryCache, open_zarr

SIDE = 128
MARGIN = 8
SUB = 4
JUMP = 6.0
HALF = 3.0
SHELL = 4.5
LATERAL = 1.2
NEAR_NORMAL = 2.5
TILE = 1024
GUARD = 256


def _tile_held(scroll: str, tile_xyz: tuple[int, int, int]) -> bool:
    tag = "/".join((scroll, *map(str, tile_xyz))).encode()
    return int.from_bytes(hashlib.blake2s(tag, digest_size=4).digest(), "little") % 11 == 0


def _split_window(scroll: str, low_xyz: tuple[int, int, int], side: int = SIDE) -> str | None:
    if _tile_held(scroll, tuple(a // TILE for a in low_xyz)):
        # Also verify the opposite corner lies in held tiles or does not leak into train
        return "val"
    ranges = [range((a - GUARD) // TILE, (a + side + GUARD - 1) // TILE + 1) for a in low_xyz]
    return None if any(_tile_held(scroll, t) for t in product(*ranges)) else "train"


def load_scroll_sources(sheets_config_path: str | Path) -> list[dict]:
    """Load the 28 (scroll, patches_dir, volume_url) pairs from sheets config.json."""
    cfg = json.load(open(sheets_config_path))
    data = cfg["data"]
    dirs = data["patches_dir"]
    vols = data["patch_volumes"]
    assert len(dirs) == len(vols), f"Mismatch: {len(dirs)} dirs vs {len(vols)} volumes"
    sources = []
    for d, v in zip(dirs, vols):
        p = Path(d)
        scroll = p.parent.name
        sources.append({"scroll": scroll, "patches_dir": str(p), "volume": str(v)})
    return sources


def _scan_scroll_dir(source: dict) -> dict:
    """Scan all patch meta.json files in one scroll directory."""
    root = Path(source["patches_dir"])
    patches = []
    for entry in sorted(root.iterdir()):
        meta_path = entry / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text())
            bbox = meta.get("bbox")
            if not bbox or len(bbox) != 2:
                continue
            lo = [float(v) for v in bbox[0]]
            hi = [float(v) for v in bbox[1]]
            if any(not np.isfinite(v) for v in lo + hi):
                continue
            patches.append({
                "path": str(entry),
                "bbox_min": lo,
                "bbox_max": hi,
                "area": float(meta.get("area_vx2", 0.0)),
            })
        except Exception:
            continue
    return {
        "scroll": source["scroll"],
        "volume": source["volume"],
        "patches": patches,
    }


def build_or_load_window_index(
    sources: list[dict],
    index_path: str | Path,
    max_val_windows: int = 300,
    side: int = SIDE,
) -> dict:
    """Build (or load cached) 128^3 window index with strict 1024^3 spatial holdout."""
    index_path = Path(index_path)
    if index_path.is_file():
        return json.loads(index_path.read_text())

    with ThreadPoolExecutor(max_workers=16) as pool:
        scroll_data = list(pool.map(_scan_scroll_dir, sources))

    train_windows = []
    val_windows = []
    scroll_meta = []

    for s_idx, sdata in enumerate(scroll_data):
        scroll = sdata["scroll"]
        patches = sdata["patches"]
        scroll_meta.append({
            "scroll": scroll,
            "volume": sdata["volume"],
            "patches": patches,
        })
        cell_to_patches: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for p_idx, p in enumerate(patches):
            lo = p["bbox_min"]
            hi = p["bbox_max"]
            # Enumerate side^3 grid cells intersecting the patch bbox
            x0, x1 = int(lo[0] // side), int(hi[0] // side)
            y0, y1 = int(lo[1] // side), int(hi[1] // side)
            z0, z1 = int(lo[2] // side), int(hi[2] // side)
            if (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 512:
                continue
            for gx in range(x0, x1 + 1):
                for gy in range(y0, y1 + 1):
                    for gz in range(z0, z1 + 1):
                        cell_to_patches[(gx * side, gy * side, gz * side)].append(p_idx)

        for low_xyz, p_indices in cell_to_patches.items():
            part = _split_window(scroll, low_xyz, side=side)
            if part is None:
                continue
            win = {
                "scroll_idx": s_idx,
                "low_xyz": list(low_xyz),
                "n_patches": len(p_indices),
            }
            if part == "val":
                val_windows.append(win)
            else:
                train_windows.append(win)

    rng = random.Random(42)
    rng.shuffle(train_windows)
    # Prioritize multi-patch windows for validation so contrastive & wrap-drift metrics are rich
    val_multi = [w for w in val_windows if w["n_patches"] >= 2]
    val_single = [w for w in val_windows if w["n_patches"] == 1]
    rng.shuffle(val_multi)
    rng.shuffle(val_single)
    val_selected = val_multi[: int(0.85 * max_val_windows)] + val_single[: int(0.15 * max_val_windows)]
    val_selected = val_selected[:max_val_windows]

    payload = {
        "side": int(side),
        "scrolls": scroll_meta,
        "train_windows": train_windows,
        "val_windows": val_selected,
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = index_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload))
    tmp.rename(index_path)
    return payload


def _draw_surface_in_box(
    xyz: np.ndarray, valid: np.ndarray, lower_xyz: np.ndarray, upper_xyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Subdivide valid quads near [lower_xyz, upper_xyz) -> (points_xyz, normals_xyz)."""
    a, b, c, d = xyz[:-1, :-1], xyz[1:, :-1], xyz[:-1, 1:], xyz[1:, 1:]
    ok = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    for p, q in ((a, b), (b, d), (d, c), (c, a)):
        ok &= np.linalg.norm(p - q, axis=-1) < JUMP
    ok &= ((a >= lower_xyz - 2.0) & (a < upper_xyz + 2.0)).all(-1)
    if not ok.any():
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    normal = np.cross(b - a + d - c, c - a + d - b)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    t = (np.arange(SUB, dtype=np.float32) + 0.5) / SUB
    u, v = (w.ravel()[None, :, None] for w in np.meshgrid(t, t, indexing="ij"))
    points = (
        a[:, None] * (1.0 - u) * (1.0 - v)
        + b[:, None] * u * (1.0 - v)
        + c[:, None] * (1.0 - u) * v
        + d[:, None] * u * v
    ).reshape(-1, 3)
    return points, np.repeat(normal, SUB * SUB, axis=0)


def _merge_physical_sheets(drawn: list[tuple[np.ndarray, np.ndarray]]) -> list[int]:
    """Union-find merging overlapping patches (>= 30 points within 1.5 vx) into physical sheet IDs."""
    n = len(drawn)
    root = list(range(n))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    trees = [cKDTree(p) for p, _ in drawn]
    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = find(i), find(j)
            if ri != rj:
                small, big = (i, j) if len(drawn[i][0]) <= len(drawn[j][0]) else (j, i)
                close = np.isfinite(
                    trees[big].query(drawn[small][0][::4], distance_upper_bound=1.5)[0]
                ).sum()
                if close >= 30:
                    root[ri] = rj
    raw = [find(i) for i in range(n)]
    remap = {old: idx for idx, old in enumerate(sorted(set(raw)))}
    return [remap[r] for r in raw]


def _build_crop_targets(
    ct: np.ndarray,
    drawn: list[tuple[np.ndarray, np.ndarray]],
    max_sheets: int = 10,
    points_per_sheet: int = 64,
    rng: np.random.Generator | None = None,
    drawn_wrap_ids: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """Build atlas-mini-h band/code/normal targets + stratified sheet points & dominant normal axis."""
    side = int(ct.shape[0])
    size = side + 2 * MARGIN
    core = (slice(MARGIN, -MARGIN),) * 3
    ids = _merge_physical_sheets(drawn)
    # Also unify drawn fragments that share an identical certified wrap_id >= 0 (e.g. when crop-shift
    # jitter moves the overlap region of two same-sheet patches just outside the crop).
    if drawn_wrap_ids is not None and len(drawn_wrap_ids) == len(drawn):
        wid_to_first_sid: dict[int, int] = {}
        sid_remap: dict[int, int] = {}
        for k_i, wid_val in enumerate(drawn_wrap_ids):
            w_int = int(wid_val)
            if w_int >= 0:
                cur_sid = ids[k_i]
                if w_int in wid_to_first_sid:
                    sid_remap[cur_sid] = wid_to_first_sid[w_int]
                else:
                    wid_to_first_sid[w_int] = cur_sid
        if sid_remap:
            merged_raw = [sid_remap.get(s, s) for s in ids]
            compact = {old: idx for idx, old in enumerate(sorted(set(merged_raw)))}
            ids = [compact[s] for s in merged_raw]

    mask = np.zeros((size,) * 3, bool)
    owner = np.full((size,) * 3, -1, np.int16)
    seed = np.zeros((3, size, size, size), np.float32)
    voxels_zyx: dict[int, list[np.ndarray]] = {}
    all_normals = []

    for k, (points_xyz, normals_xyz) in enumerate(drawn):
        x, y, z = points_xyz.T
        sid = ids[k]
        mask[z, y, x] = True
        owner[z, y, x] = sid
        seed[:, z, y, x] = normals_xyz.T
        voxels_zyx.setdefault(sid, []).append(points_xyz[:, ::-1])
        all_normals.append(normals_xyz)

    voxels_core: dict[int, np.ndarray] = {}
    voxels_all: dict[int, np.ndarray] = {}
    for sid, chunks in voxels_zyx.items():
        uniq = np.unique(np.concatenate(chunks, axis=0), axis=0)
        voxels_all[sid] = uniq
        in_core = ((uniq >= MARGIN + 2) & (uniq < side + MARGIN - 2)).all(axis=1)
        if in_core.any():
            voxels_core[sid] = (uniq[in_core] - MARGIN).astype(np.float32)

    distance, index = nd.distance_transform_edt(~mask, return_indices=True)
    d1 = distance[core].astype(np.float32)
    index = index[(slice(None), *core)]
    nearest = seed[:, index[0], index[1], index[2]]
    nid = owner[index[0], index[1], index[2]]
    offset = np.indices((side,) * 3) + MARGIN - index
    along = offset[2] * nearest[0] + offset[1] * nearest[1] + offset[0] * nearest[2]
    known = (nearest ** 2).sum(0) > 0.25
    facing = np.where(known, d1 ** 2 - along ** 2 <= LATERAL ** 2, d1 <= 1.5)

    d2 = np.full((side,) * 3, np.inf, np.float32)
    region = d1 <= SHELL
    for sid in voxels_all:
        others = [v for t, v in voxels_all.items() if t != sid]
        where = region & (nid == sid)
        if others and where.any():
            d2[where] = cKDTree(np.concatenate(others)).query(
                np.argwhere(where) + MARGIN, distance_upper_bound=SHELL + HALF
            )[0]

    target = np.clip(np.minimum(1.0 - d1 / HALF, (d2 - d1) / HALF), 0.0, 1.0)
    # Purely geometric supervision from GT surfaces (no CT intensity heuristics):
    #   code=1: inside band (d1 <= HALF, supervising smooth 1 -> 0 profile around labeled sheets)
    #   code=2: separation zone between two labeled sheets (d2 - d1 < HALF)
    #   code=0: unlabeled outside HALF (never suppresses faint unlabeled neighboring wraps)
    in_band = (d1 <= HALF) & facing
    in_sep = region & facing & (d2 - d1 < HALF)
    code = np.zeros_like(ct, dtype=np.uint8)
    code[in_band] = 1
    code[in_sep] = 2
    normal = np.where(((d1 <= NEAR_NORMAL) & facing)[None], np.rint(127 * nearest), 0).astype(np.int8)

    # Dominant normal axis in (Z=0, Y=1, X=2) order; normals are (x, y, z) -> abs(nz, ny, nx)
    n_cat = np.concatenate(all_normals, axis=0)
    mean_abs_xyz = np.abs(n_cat).mean(axis=0)  # (nx, ny, nz)
    mean_abs_zyx = np.array([mean_abs_xyz[2], mean_abs_xyz[1], mean_abs_xyz[0]])
    dominant_axis = int(np.argmax(mean_abs_zyx))

    # Stratified sampling of points per merged physical sheet (keep largest sheets up to max_sheets)
    sid_wrap_vals: dict[int, set[int]] = {}
    if drawn_wrap_ids is not None and len(drawn_wrap_ids) == len(drawn):
        for k_i, wid_val in enumerate(drawn_wrap_ids):
            if int(wid_val) >= 0:
                sid_wrap_vals.setdefault(ids[k_i], set()).add(int(wid_val))
    sid_wrap_id: dict[int, int] = {
        s_i: (next(iter(vals)) if len(vals) == 1 else -1)
        for s_i, vals in sid_wrap_vals.items()
    }

    max_pts = max_sheets * points_per_sheet
    pts_zyx = np.zeros((max_pts, 3), dtype=np.float32)
    pts_sid = np.full((max_pts,), -1, dtype=np.int64)
    pts_wrap_id = np.full((max_pts,), -1, dtype=np.int64)
    pts_valid = np.zeros((max_pts,), dtype=bool)

    sorted_sids = sorted(voxels_core.keys(), key=lambda s: len(voxels_core[s]), reverse=True)[:max_sheets]
    cursor = 0
    for new_sid, sid in enumerate(sorted_sids):
        coords = voxels_core[sid]
        if len(coords) < 16:
            continue
        k = min(points_per_sheet, len(coords))
        if rng is not None:
            choice = rng.choice(len(coords), size=k, replace=False)
        else:
            choice = np.linspace(0, len(coords) - 1, k, dtype=np.int64)
        pts_zyx[cursor : cursor + k] = coords[choice]
        pts_sid[cursor : cursor + k] = new_sid
        pts_wrap_id[cursor : cursor + k] = sid_wrap_id.get(sid, -1)
        pts_valid[cursor : cursor + k] = True
        cursor += k

    return {
        "target_band": np.rint(255.0 * target).astype(np.uint8),
        "code": code,
        "target_normal": normal,
        "pts_zyx": pts_zyx,
        "pts_sid": pts_sid,
        "pts_wrap_id": pts_wrap_id,
        "pts_valid": pts_valid,
        "dominant_axis": np.int64(dominant_axis),
        "num_sheets": np.int64(len(sorted_sids)),
    }


def _apply_3d_aug(
    ct: np.ndarray,
    target_band: np.ndarray,
    code: np.ndarray,
    target_normal: np.ndarray,
    pts_zyx: np.ndarray,
    pts_valid: np.ndarray,
    dominant_axis: int,
    flips: tuple[bool, bool, bool],
    perm: tuple[int, int, int],
    ct_pair: np.ndarray | None = None,
    shift_zyx: tuple[int, int, int] = (0, 0, 0),
):
    """Apply exact 3D flip + axis permutation (octahedral O_h group) consistently to all fields."""
    # Flip spatial axes (0=Z, 1=Y, 2=X)
    flip_axes = [a for a, f in enumerate(flips) if f]
    if flip_axes:
        ct = np.flip(ct, axis=flip_axes)
        target_band = np.flip(target_band, axis=flip_axes)
        code = np.flip(code, axis=flip_axes)
        # target_normal is (3, Z, Y, X) in (x, y, z) channel order -> convert to (z, y, x)
        n_zyx = target_normal[[2, 1, 0]].copy()
        n_zyx = np.flip(n_zyx, axis=[a + 1 for a in flip_axes])
        for a in flip_axes:
            n_zyx[a] = -n_zyx[a]
        if ct_pair is not None:
            ct_pair = np.flip(ct_pair, axis=flip_axes)
    else:
        n_zyx = target_normal[[2, 1, 0]]

    side = int(ct.shape[0])
    pts = pts_zyx.copy()
    shift = list(shift_zyx)
    for a in flip_axes:
        pts[pts_valid, a] = (side - 1.0) - pts[pts_valid, a]
        shift[a] = -shift[a]

    # Permute spatial axes by perm = (p0, p1, p2)
    if perm != (0, 1, 2):
        ct = np.transpose(ct, perm)
        target_band = np.transpose(target_band, perm)
        code = np.transpose(code, perm)
        n_zyx = np.transpose(n_zyx, (0, perm[0] + 1, perm[1] + 1, perm[2] + 1))[list(perm)]
        pts = pts[:, list(perm)]
        shift = [shift[p] for p in perm]
        dominant_axis = perm.index(dominant_axis)
        if ct_pair is not None:
            ct_pair = np.transpose(ct_pair, perm)

    target_normal = np.ascontiguousarray(n_zyx[[2, 1, 0]])
    return (
        np.ascontiguousarray(ct),
        np.ascontiguousarray(target_band),
        np.ascontiguousarray(code),
        target_normal,
        np.ascontiguousarray(pts),
        dominant_axis,
        np.ascontiguousarray(ct_pair) if ct_pair is not None else None,
        tuple(shift),
    )


class AtlasWindingDataset(Dataset):
    """On-the-fly 128^3 crop dataset sharing /scratch/sean/volume_cache with GPU 5."""

    def __init__(
        self,
        index_data: dict,
        split: str,
        *,
        cache_dir: str = "/scratch/sean/volume_cache",
        worker_cache_mb: int = 256,
        multi_sheet_prob: float = 0.85,
        multiview_fraction: float = 0.25,
        jitter_vx: int = 20,
        epoch_length: int = 100_000,
        max_sheets: int = 10,
        points_per_sheet: int = 64,
        unlabeled_manifest: str | Path | None = None,
        unlabeled_fraction: float = 0.0,
        side: int | None = None,
    ):
        self.side = int(side if side is not None else index_data.get("side", SIDE))
        self.split = split
        self.cache_dir = cache_dir
        self.worker_cache_mb = worker_cache_mb
        self.multi_sheet_prob = multi_sheet_prob
        self.multiview_fraction = multiview_fraction if split == "train" else 0.0
        self.jitter_vx = jitter_vx if split == "train" else 0
        self.max_sheets = max_sheets
        self.points_per_sheet = points_per_sheet

        self.scrolls = index_data["scrolls"]
        # Prebuild numpy bbox arrays per scroll for microsecond AABB queries
        self.scroll_boxes = []
        for s in self.scrolls:
            ps = s["patches"]
            if ps:
                lo = np.array([p["bbox_min"] for p in ps], dtype=np.float32)
                hi = np.array([p["bbox_max"] for p in ps], dtype=np.float32)
            else:
                lo = np.zeros((0, 3), dtype=np.float32)
                hi = np.zeros((0, 3), dtype=np.float32)
            self.scroll_boxes.append((lo, hi))

        windows = index_data["train_windows" if split == "train" else "val_windows"]
        self.windows = windows
        self.multi_windows = [w for w in windows if w["n_patches"] >= 2]
        self.single_windows = [w for w in windows if w["n_patches"] == 1]
        self.epoch_length = epoch_length if split == "train" else len(windows)

        self.unlabeled_fraction = float(unlabeled_fraction) if split == "train" else 0.0
        self.unlabeled_paths: list[str] = []
        if self.unlabeled_fraction > 0.0 and unlabeled_manifest is not None:
            mp = Path(unlabeled_manifest)
            if mp.is_file():
                mf = json.loads(mp.read_text())
                self.unlabeled_paths = [it["path"] for it in mf.get("items", []) if Path(it["path"]).is_file()]

        # Lazily initialized per DataLoader worker process
        self._mem_cache = None
        self._volumes: dict[int, object] = {}
        self._surf_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return self.epoch_length

    def _get_volume(self, scroll_idx: int):
        if scroll_idx not in self._volumes:
            if self._mem_cache is None:
                self._mem_cache = MemoryCache(self.worker_cache_mb << 20)
            url = self.scrolls[scroll_idx]["volume"]
            self._volumes[scroll_idx] = open_zarr(
                url, level=0, cache_dir=self.cache_dir, memory_cache=self._mem_cache
            )
        return self._volumes[scroll_idx]

    def _get_surface(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        if path in self._surf_cache:
            self._surf_cache.move_to_end(path)
            return self._surf_cache[path]
        surf = tifxyz.read(path)
        item = (np.asarray(surf.xyz, dtype=np.float32), np.asarray(surf.valid, dtype=bool))
        self._surf_cache[path] = item
        if len(self._surf_cache) > 256:
            self._surf_cache.popitem(last=False)
        return item

    def _read_ct_box(self, vol, low_xyz: np.ndarray) -> np.ndarray | None:
        z_max, y_max, x_max = vol.shape
        x0, y0, z0 = int(low_xyz[0]), int(low_xyz[1]), int(low_xyz[2])
        s = self.side
        if x0 < 0 or y0 < 0 or z0 < 0 or x0 + s > x_max or y0 + s > y_max or z0 + s > z_max:
            return None
        ct = np.asarray(vol[z0 : z0 + s, y0 : y0 + s, x0 : x0 + s], dtype=np.uint8)
        if ct.shape != (s, s, s) or (ct == 0).mean() > 0.65:
            return None
        return ct

    def _sample_unlabeled_crop(self, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        path = self.unlabeled_paths[int(rng.integers(0, len(self.unlabeled_paths)))]
        blk = np.load(path, mmap_mode="r")  # (160, 160, 160) uint8
        bs = blk.shape[0]
        s = self.side
        max_off = max(bs - s, 0)
        z0 = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
        y0 = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
        x0 = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
        ct = np.array(blk[z0 : z0 + s, y0 : y0 + s, x0 : x0 + s], dtype=np.uint8)

        # Always construct a shifted overlapping pair from the same larger block!
        has_pair = False
        ct_pair = np.zeros_like(ct)
        shift_zyx = (0, 0, 0)
        if max_off >= 16:
            z1 = max_off - z0 if abs(max_off - 2 * z0) >= 12 else (max_off if z0 < max_off // 2 else 0)
            y1 = max_off - y0 if abs(max_off - 2 * y0) >= 12 else (max_off if y0 < max_off // 2 else 0)
            x1 = max_off - x0 if abs(max_off - 2 * x0) >= 12 else (max_off if x0 < max_off // 2 else 0)
            if (z1, y1, x1) != (z0, y0, x0):
                ct_pair = np.array(blk[z1 : z1 + s, y1 : y1 + s, x1 : x1 + s], dtype=np.uint8)
                shift_zyx = (z1 - z0, y1 - y0, x1 - x0)
                has_pair = True

        # Apply full 3D O_h augmentation consistently to ct, ct_pair, shift_zyx
        flips = tuple(bool(v) for v in rng.integers(0, 2, size=3))
        perm = tuple(int(v) for v in rng.permutation(3))
        flip_axes = [a for a, f in enumerate(flips) if f]
        shift = list(shift_zyx)
        if flip_axes:
            ct = np.flip(ct, axis=flip_axes)
            if has_pair:
                ct_pair = np.flip(ct_pair, axis=flip_axes)
            for a in flip_axes:
                shift[a] = -shift[a]
        if perm != (0, 1, 2):
            ct = np.transpose(ct, perm)
            if has_pair:
                ct_pair = np.transpose(ct_pair, perm)
            shift = [shift[p] for p in perm]

        max_pts = self.max_sheets * self.points_per_sheet
        return {
            "ct": torch.from_numpy(np.ascontiguousarray(ct)),
            "target_band": torch.zeros((s, s, s), dtype=torch.uint8),
            "code": torch.zeros((s, s, s), dtype=torch.uint8),  # all unlabeled (code=0)
            "target_normal": torch.zeros((3, s, s, s), dtype=torch.int8),
            "pts_zyx": torch.zeros((max_pts, 3), dtype=torch.float32),
            "pts_sid": torch.full((max_pts,), -1, dtype=torch.int64),
            "pts_wrap_id": torch.full((max_pts,), -1, dtype=torch.int64),
            "pts_valid": torch.zeros((max_pts,), dtype=torch.bool),
            "dominant_axis": torch.tensor(0, dtype=torch.long),
            "num_sheets": torch.tensor(0, dtype=torch.long),
            "ct_pair": torch.from_numpy(np.ascontiguousarray(ct_pair)),
            "shift_zyx": torch.tensor(tuple(shift), dtype=torch.long),
            "has_pair": torch.tensor(has_pair, dtype=torch.bool),
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng() if self.split == "train" else np.random.default_rng(10000 + idx)
        if self.unlabeled_paths and self.unlabeled_fraction > 0.0 and float(rng.random()) < self.unlabeled_fraction:
            return self._sample_unlabeled_crop(rng)

        for attempt in range(16):
            if self.split == "train":
                use_multi = bool(self.multi_windows) and (
                    not self.single_windows or float(rng.random()) < self.multi_sheet_prob
                )
                pool = self.multi_windows if use_multi else self.single_windows
                win = pool[int(rng.integers(0, len(pool)))]
            else:
                win = self.windows[(idx + attempt) % len(self.windows)]

            s_idx = int(win["scroll_idx"])
            low_xyz = np.array(win["low_xyz"], dtype=np.int64)
            if self.jitter_vx > 0:
                low_xyz = low_xyz + rng.integers(-self.jitter_vx, self.jitter_vx + 1, size=3)

            vol = self._get_volume(s_idx)
            ct = self._read_ct_box(vol, low_xyz)
            if ct is None:
                continue

            lower = (low_xyz - MARGIN).astype(np.float32)
            upper = (low_xyz + self.side + MARGIN).astype(np.float32)
            box_lo, box_hi = self.scroll_boxes[s_idx]
            near = np.flatnonzero(((box_lo < upper) & (box_hi + 1.0 > lower)).all(axis=1))
            if near.size == 0:
                continue

            patches = self.scrolls[s_idx]["patches"]
            win_wids = win.get("wrap_ids") or {}
            drawn = []
            drawn_wids = []
            for p_i in near:
                xyz, valid = self._get_surface(patches[int(p_i)]["path"])
                pts, nrms = _draw_surface_in_box(xyz, valid, lower, upper)
                if len(pts) == 0:
                    continue
                local = np.rint(pts - lower).astype(np.int64)
                keep = ((local >= 0) & (local < self.side + 2 * MARGIN)).all(axis=1)
                if int(keep.sum()) >= 50:
                    drawn.append((local[keep], nrms[keep]))
                    drawn_wids.append(int(win_wids.get(str(int(p_i)), -1)))

            if not drawn:
                continue

            built = _build_crop_targets(
                ct,
                drawn,
                max_sheets=self.max_sheets,
                points_per_sheet=self.points_per_sheet,
                rng=rng if self.split == "train" else None,
                drawn_wrap_ids=drawn_wids,
            )
            if int(built["pts_valid"].sum()) < 8:
                continue

            # Optional shifted overlapping 128^3 crop for cross-boundary consistency
            has_pair = False
            ct_pair = np.zeros_like(ct)
            shift_zyx = (0, 0, 0)
            if self.multiview_fraction > 0.0 and float(rng.random()) < self.multiview_fraction:
                signs = rng.choice([-1, 1], size=3)
                mags = rng.integers(16, 41, size=3)
                shift_xyz = signs * mags
                cand = self._read_ct_box(vol, low_xyz + shift_xyz)
                if cand is not None:
                    ct_pair = cand
                    has_pair = True
                    shift_zyx = (int(shift_xyz[2]), int(shift_xyz[1]), int(shift_xyz[0]))

            dom_axis = int(built["dominant_axis"])
            t_band = built["target_band"]
            t_code = built["code"]
            t_norm = built["target_normal"]
            pts_zyx = built["pts_zyx"]
            pts_valid = built["pts_valid"]

            if self.split == "train":
                flips = tuple(bool(v) for v in rng.integers(0, 2, size=3))
                perm = tuple(int(v) for v in rng.permutation(3))
                ct, t_band, t_code, t_norm, pts_zyx, dom_axis, ct_pair_aug, shift_zyx = _apply_3d_aug(
                    ct, t_band, t_code, t_norm, pts_zyx, pts_valid, dom_axis,
                    flips=flips, perm=perm, ct_pair=ct_pair if has_pair else None, shift_zyx=shift_zyx
                )
                if ct_pair_aug is not None:
                    ct_pair = ct_pair_aug

            return {
                "ct": torch.from_numpy(ct),
                "target_band": torch.from_numpy(t_band),
                "code": torch.from_numpy(t_code),
                "target_normal": torch.from_numpy(t_norm),
                "pts_zyx": torch.from_numpy(pts_zyx),
                "pts_sid": torch.from_numpy(built["pts_sid"]),
                "pts_wrap_id": torch.from_numpy(built["pts_wrap_id"]),
                "pts_valid": torch.from_numpy(pts_valid),
                "dominant_axis": torch.tensor(dom_axis, dtype=torch.long),
                "num_sheets": torch.tensor(int(built["num_sheets"]), dtype=torch.long),
                "ct_pair": torch.from_numpy(ct_pair),
                "shift_zyx": torch.tensor(shift_zyx, dtype=torch.long),
                "has_pair": torch.tensor(has_pair, dtype=torch.bool),
            }

        raise RuntimeError(f"Failed to sample a valid 128^3 crop after 16 attempts (split={self.split})")
