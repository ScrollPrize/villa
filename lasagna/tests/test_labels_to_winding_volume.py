"""Unit and bit-identity tests for lasagna/labels_to_winding_volume.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
import numpy as np
import pytest
import tifffile
zarr = pytest.importorskip("zarr")
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter


LASAGNA_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = LASAGNA_DIR / "labels_to_winding_volume.py"


def _load_winding_module(monkeypatch: pytest.MonkeyPatch, float_bits: str = "32"):
    """Load labels_to_winding_volume cleanly in both full CI and lightweight envs."""
    monkeypatch.setenv("LASAGNA_MAX_PRECISION_FLOAT", float_bits)

    # Provide minimal stand-ins ONLY when optional native deps are absent.
    try:
        import vc_reader  # noqa: F401
        import vc_reader.images  # noqa: F401
        import vc_reader.reader  # noqa: F401
    except ImportError:
        vc_pkg = types.ModuleType("vc_reader")
        images_mod = types.ModuleType("vc_reader.images")

        def _read(path: str) -> np.ndarray:
            return tifffile.imread(path)

        def _write_tiff(path: str, arr: np.ndarray) -> None:
            tifffile.imwrite(path, arr)

        class _TiffWriter:
            def __init__(self, path, shape, dtype, pages=1):
                self._path = str(path)
                self._pages: list[np.ndarray] = []

            def __enter__(self):
                return self

            def write_page(self, arr: np.ndarray, name: str | None = None):
                self._pages.append(np.asarray(arr, dtype=np.float32))

            def __exit__(self, exc_type, exc, tb):
                tifffile.imwrite(self._path, np.stack(self._pages, axis=0))

        images_mod.read = _read
        images_mod.write_tiff = _write_tiff
        images_mod.TiffWriter = _TiffWriter

        reader_mod = types.ModuleType("vc_reader.reader")

        class _ZarrWriter:
            @staticmethod
            def create(path, *, shape, chunks, dtype, overwrite=True):
                return zarr.create_array(
                    store=str(path),
                    shape=shape,
                    chunks=chunks,
                    dtype=dtype,
                    overwrite=overwrite,
                )

        reader_mod.ZarrWriter = _ZarrWriter
        vc_pkg.images = images_mod
        vc_pkg.reader = reader_mod
        monkeypatch.setitem(sys.modules, "vc_reader", vc_pkg)
        monkeypatch.setitem(sys.modules, "vc_reader.images", images_mod)
        monkeypatch.setitem(sys.modules, "vc_reader.reader", reader_mod)

    try:
        import torch  # noqa: F401
        monkeypatch.syspath_prepend(str(LASAGNA_DIR))
        if "dtypes" in sys.modules:
            monkeypatch.delitem(sys.modules, "dtypes", raising=False)
    except ImportError:
        dtypes_mod = types.ModuleType("dtypes")
        dtypes_mod.numpy_float_hi = getattr(np, "float" + float_bits)
        monkeypatch.setitem(sys.modules, "dtypes", dtypes_mod)

    spec = importlib.util.spec_from_file_location("_test_labels_to_winding", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reference_winding(
    vol_in: np.ndarray,
    *,
    step: int = 4,
    connectivity: int = 6,
    min_voxels: int = 0,
    no_skeleton: bool = False,
    float_hi=np.float32,
    cc_fn,
    downsample_fn,
) -> dict[str, object]:
    """Verbatim reference implementation matching pre-optimization main."""
    vol = vol_in.copy()
    if vol.ndim == 2:
        vol = vol[np.newaxis]
    non_bg = vol != 0
    for ax in range(3):
        other_axes = tuple(a for a in range(3) if a != ax)
        has_content = non_bg.any(axis=other_axes)
        lo = 0
        while lo < len(has_content) and not has_content[lo]:
            lo += 1
        hi = len(has_content) - 1
        while hi >= 0 and not has_content[hi]:
            hi -= 1
        slices_lo = [slice(None)] * 3
        slices_lo[ax] = slice(0, lo)
        vol[tuple(slices_lo)] = 2
        slices_hi = [slice(None)] * 3
        slices_hi[ax] = slice(hi + 1, vol.shape[ax])
        vol[tuple(slices_hi)] = 2

    fg = (vol == 1).astype(np.uint8)
    non_ignore = (vol != 2).astype(np.uint8)
    ni_labels, ni_count = cc_fn(non_ignore, connectivity)
    ni_sizes = np.bincount(ni_labels.ravel())
    ni_sizes[0] = 0
    ni_order = np.argsort(-ni_sizes)
    ni_order = ni_order[ni_sizes[ni_order] > 0]
    if ni_count > 1:
        largest = int(ni_order[0])
        discard_mask = (ni_labels > 0) & (ni_labels != largest)
        fg[discard_mask] = 0

    cc_labels, n_raw = cc_fn(fg, connectivity)
    if min_voxels > 0:
        counts = np.bincount(cc_labels.ravel())
        keep = np.where(counts >= min_voxels)[0]
        keep = keep[keep > 0]
        remap = np.zeros(n_raw + 1, dtype=np.int32)
        for new_id, old_id in enumerate(keep, start=1):
            remap[old_id] = new_id
        cc_labels = remap[cc_labels]
        N = int(len(keep))
    else:
        N = n_raw

    if N < 2:
        return {"rc": 1}

    shape = cc_labels.shape
    skel_vol = np.zeros(shape, dtype=np.uint8)
    for i in range(N):
        cc_id = i + 1
        mask = cc_labels == cc_id
        dt_i = distance_transform_edt(mask).astype(np.float32)
        dt_smooth = gaussian_filter(dt_i, sigma=1.0)
        ridge = (dt_i > 0) & (dt_smooth >= maximum_filter(dt_smooth, size=3) - 0.35)
        skel_vol[ridge] = cc_id

    zc = shape[0] // 2
    skel_dbg = skel_vol[zc, :, :].astype(np.float32)
    skel = cc_labels if no_skeleton else skel_vol

    dt_all = [distance_transform_edt(skel != (i + 1)).astype(np.float32) for i in range(N)]
    dist_1 = np.full(shape, np.inf, dtype=np.float32)
    idx_1 = np.zeros(shape, dtype=np.int32)
    avg_dist = np.zeros((N, N), dtype=float_hi)
    for i in range(N):
        dt_i = dt_all[i]
        for j in range(N):
            if i != j:
                mask_j = skel == (j + 1)
                if int(mask_j.sum()) > 0:
                    avg_dist[i, j] = float(dt_i[mask_j].mean())
        closer = dt_i < dist_1
        dist_1[closer] = dt_i[closer]
        idx_1[closer] = i

    total_avg = np.zeros(N, dtype=float_hi)
    for i in range(N):
        vals = [avg_dist[i, j] for j in range(N) if i != j]
        total_avg[i] = np.mean(vals) if vals else 0.0
    used = set()
    chain = []
    wind_1 = int(np.argmax(total_avg))
    chain.append(wind_1)
    used.add(wind_1)
    for _ in range(N - 1):
        last = chain[-1]
        best_j, best_d = -1, np.inf
        for j in range(N):
            if j not in used and avg_dist[last, j] < best_d:
                best_d, best_j = avg_dist[last, j], j
        if best_j < 0:
            break
        chain.append(best_j)
        used.add(best_j)

    winding_map_arr = np.zeros(N, dtype=np.float32)
    for wn, ci in enumerate(chain, start=1):
        winding_map_arr[ci] = float(wn)
    winding_map_dict = {int(ci): int(wn) for wn, ci in enumerate(chain, start=1)}

    prev_in_chain = np.full(N, -1, dtype=np.int32)
    next_in_chain = np.full(N, -1, dtype=np.int32)
    for k in range(N):
        if k > 0:
            prev_in_chain[chain[k]] = chain[k - 1]
        if k < N - 1:
            next_in_chain[chain[k]] = chain[k + 1]

    need_prev = prev_in_chain[idx_1]
    need_next = next_in_chain[idx_1]
    dist_prev = np.full(shape, np.inf, dtype=np.float32)
    dist_next = np.full(shape, np.inf, dtype=np.float32)
    dot_prev = np.zeros(shape, dtype=np.float32)

    for k in range(N):
        cc_idx = chain[k]
        is_nearest = idx_1 == cc_idx
        if not np.any(is_nearest):
            continue
        dt_near = dt_all[cc_idx]
        if k > 0:
            dt_prev_cc = dt_all[chain[k - 1]]
            dist_prev[is_nearest] = dt_prev_cc[is_nearest]
            for ax in range(3):
                dot_prev[is_nearest] += (
                    np.gradient(dt_near, axis=ax)[is_nearest]
                    * np.gradient(dt_prev_cc, axis=ax)[is_nearest]
                )
        if k < N - 1:
            dist_next[is_nearest] = dt_all[chain[k + 1]][is_nearest]

    dt_first, dt_last = dt_all[chain[0]], dt_all[chain[-1]]
    dot = np.zeros(shape, dtype=np.float32)
    for axis in range(3):
        dot += np.gradient(dt_first, axis=axis) * np.gradient(dt_last, axis=axis)
    is_above_center = dt_first > dt_last
    outside_mask = (dot > 0) & (skel == 0)

    w_near = winding_map_arr[idx_1]
    w_prev = winding_map_arr[np.clip(need_prev, 0, N - 1)]
    w_next = winding_map_arr[np.clip(need_next, 0, N - 1)]
    use_prev_side = dot_prev < 0
    use_prev_side[need_next < 0] = True

    xc = shape[2] // 2
    dbg = {
        "d_lo": np.where(use_prev_side, dist_prev, dist_1)[:, :, xc].copy(),
        "d_hi": np.where(use_prev_side, dist_1, dist_next)[:, :, xc].copy(),
        "w_hi": np.where(use_prev_side, w_near, w_next)[:, :, xc].copy(),
        "w_lo": np.where(use_prev_side, w_prev, w_near)[:, :, xc].copy(),
    }
    total_1 = np.maximum(dist_prev + dist_1, 1e-8)
    interp_1 = (w_prev * dist_1 + w_near * dist_prev) / total_1
    total_2 = np.maximum(dist_1 + dist_next, 1e-8)
    interp_2 = (w_near * dist_next + w_next * dist_1) / total_2
    winding_vol = np.where(use_prev_side, interp_1, interp_2)

    outside_above = outside_mask & is_above_center
    outside_below = outside_mask & ~is_above_center
    winding_vol[outside_above] = (w_near + dist_1 / 20.0)[outside_above]
    winding_vol[outside_below] = (w_near - dist_1 / 20.0)[outside_below]
    dbg["winding"] = winding_vol[:, :, xc].copy()

    winding_ds = downsample_fn(winding_vol, step).astype(np.float32)
    dbg_stack = np.stack([dbg[k].astype(np.float32) for k in sorted(dbg)], axis=0)
    return {
        "rc": 0,
        "winding_ds": winding_ds,
        "skel_dbg": skel_dbg,
        "dbg_stack": dbg_stack,
        "attrs": {
            "scaledown": step,
            "n_components": N,
            "winding_map": winding_map_dict,
            "winding_chain": [int(v) for v in chain],
            "min_winding": 1.0,
            "max_winding": float(N),
        },
    }


def _make_curved_sheets(
    shape: tuple[int, int, int],
    x_centers: list[int],
    thickness: int = 3,
    amplitude: float = 1.5,
) -> np.ndarray:
    vol = np.zeros(shape, dtype=np.uint8)
    z, y = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    for x0 in x_centers:
        xc = np.clip(
            np.rint(x0 + amplitude * np.sin(z / 5.0) + amplitude * np.cos(y / 6.0)).astype(int),
            0,
            shape[2] - 1,
        )
        for dx in range(thickness):
            vol[z, y, np.clip(xc + dx, 0, shape[2] - 1)] = 1
    return vol


def _assert_parity(
    mod,
    tmp_path: Path,
    vol: np.ndarray,
    *,
    step: int = 4,
    connectivity: int = 6,
    min_voxels: int = 0,
    no_skeleton: bool = False,
    workers: int = 2,
    float_hi=np.float32,
) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    inp = tmp_path / "labels.tif"
    out = tmp_path / "winding.zarr"
    tifffile.imwrite(str(inp), vol)
    argv = [
        "--input", str(inp),
        "--output", str(out),
        "--step", str(step),
        "--connectivity", str(connectivity),
        "--min-voxels", str(min_voxels),
        "--chunk-size", "16",
        "--workers", str(workers),
    ]
    if no_skeleton:
        argv.append("--no-skeleton")

    rc = mod.main(argv)
    ref = _reference_winding(
        vol,
        step=step,
        connectivity=connectivity,
        min_voxels=min_voxels,
        no_skeleton=no_skeleton,
        float_hi=float_hi,
        cc_fn=mod._connected_components,
        downsample_fn=mod._downsample_mean,
    )
    assert rc == ref["rc"]
    if rc != 0:
        return

    arr = zarr.open_array(str(out), mode="r")
    got_winding = np.asarray(arr[:])
    assert got_winding.dtype == np.float32
    assert np.array_equal(got_winding, ref["winding_ds"])

    skel_dbg = tifffile.imread(str(tmp_path / "winding_skel_dbg.tif"))
    assert np.array_equal(skel_dbg, ref["skel_dbg"])

    dbg_stack = tifffile.imread(str(tmp_path / "winding_dbg.tif"))
    assert np.array_equal(dbg_stack, ref["dbg_stack"])

    attrs = dict(arr.attrs)
    assert attrs["scaledown"] == ref["attrs"]["scaledown"]
    assert attrs["n_components"] == ref["attrs"]["n_components"]
    assert attrs["winding_chain"] == ref["attrs"]["winding_chain"]
    assert attrs["min_winding"] == ref["attrs"]["min_winding"]
    assert attrs["max_winding"] == ref["attrs"]["max_winding"]
    # JSON serialization in Zarr converts int keys to str.
    got_wmap = {int(k): int(v) for k, v in attrs["winding_map"].items()}
    assert got_wmap == ref["attrs"]["winding_map"]


def test_symmetric_parallel_planes_forced_equidistant_ties(tmp_path, monkeypatch):
    """Adversarial test: perfectly flat symmetric planes create thousands of exact equidistant
    tie voxels (dt_a == dt_b == dist_1), verifying exact ascending-index tie parity."""
    mod = _load_winding_module(monkeypatch)
    vol = np.zeros((24, 24, 37), dtype=np.uint8)
    # 4 flat planes at x = 4, 12, 20, 28 (exact midplanes at x = 8, 16, 24!)
    for x in (4, 12, 20, 28):
        vol[2:22, 2:22, x] = 1
    _assert_parity(mod, tmp_path, vol, step=1, workers=2)


def test_touching_all_six_borders_and_odd_shape(tmp_path, monkeypatch):
    """Components touching z=0, Z-1, y=0, Y-1, x=0, X-1 on an odd non-divisible shape."""
    mod = _load_winding_module(monkeypatch)
    vol = _make_curved_sheets((33, 47, 53), x_centers=[0, 14, 29, 50], thickness=3, amplitude=2.0)
    _assert_parity(mod, tmp_path / "s4", vol, step=4, connectivity=6, workers=2)
    _assert_parity(mod, tmp_path / "s1", vol, step=1, connectivity=26, workers=1)


def test_disconnected_ignore_regions_and_border_bg(tmp_path, monkeypatch):
    """Ignore barrier splits volume into two non-ignore regions; only largest survives."""
    mod = _load_winding_module(monkeypatch)
    vol = np.zeros((28, 32, 44), dtype=np.uint8)
    # Pure bg padding on all borders
    vol[2:26, 2:30, 10] = 2  # vertical ignore wall splitting left (small) vs right (large)
    vol[4:24, 4:28, 5:7] = 1   # discarded smaller region
    vol[4:24, 4:28, 16:18] = 1
    vol[4:24, 4:28, 26:28] = 1
    vol[4:24, 4:28, 35:37] = 1
    _assert_parity(mod, tmp_path, vol, step=2, workers=2)


def test_no_skeleton_and_dense_volume_parity(tmp_path, monkeypatch):
    """Verify --no-skeleton parity on both thin curved sheets and thick dense volumes."""
    mod = _load_winding_module(monkeypatch)
    vol_sparse = _make_curved_sheets((24, 28, 40), x_centers=[5, 17, 30], thickness=3)
    _assert_parity(mod, tmp_path / "sparse", vol_sparse, step=2, no_skeleton=True, workers=2)

    vol_dense = np.zeros((20, 20, 32), dtype=np.uint8)
    vol_dense[1:19, 1:19, 2:9] = 1
    vol_dense[1:19, 1:19, 13:20] = 1
    vol_dense[1:19, 1:19, 23:30] = 1
    _assert_parity(mod, tmp_path / "dense", vol_dense, step=2, no_skeleton=True, workers=2)


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("count, dtype", [(255, np.uint8), (256, np.uint16)])
def test_skeleton_preserves_component_ids(monkeypatch, workers, count, dtype):
    mod = _load_winding_module(monkeypatch)
    # Each isolated voxel is its own component and its own skeleton.
    labels = np.zeros((17, 17, 9), dtype=np.int32)
    labels[1::2, 1::2, 1::2].flat[:count] = np.arange(1, count + 1)

    skeleton, _ = mod._skeletonize_components(labels, count, workers)

    assert skeleton.dtype == dtype
    np.testing.assert_array_equal(skeleton, labels)


def test_min_voxels_and_too_few_components(tmp_path, monkeypatch):
    """Size filtering + clean return code 1 when fewer than 2 components remain."""
    mod = _load_winding_module(monkeypatch)
    vol = _make_curved_sheets((24, 24, 36), x_centers=[6, 18, 29], thickness=2)
    vol[10:12, 10:12, 12:14] = 1  # tiny noise speck (8 voxels)
    _assert_parity(mod, tmp_path / "keep", vol, step=2, min_voxels=50, workers=2)
    _assert_parity(mod, tmp_path / "fail", vol, step=2, min_voxels=100000, workers=2)


def test_float64_precision_env_parity(tmp_path, monkeypatch):
    """Exact parity with LASAGNA_MAX_PRECISION_FLOAT=64."""
    mod = _load_winding_module(monkeypatch, float_bits="64")
    vol = _make_curved_sheets((24, 26, 38), x_centers=[5, 16, 28], thickness=3)
    _assert_parity(mod, tmp_path, vol, step=2, workers=2, float_hi=np.float64)


def test_multiwrap_n12_parity(tmp_path, monkeypatch):
    """12 curved wraps exercising bounded-RAM Pass 1 streaming and Voronoi-cropped Pass 2."""
    mod = _load_winding_module(monkeypatch)
    vol = _make_curved_sheets((28, 28, 76), x_centers=list(range(3, 73, 6)), thickness=2, amplitude=1.0)
    _assert_parity(mod, tmp_path, vol, step=4, workers=4)


def test_boundary_tie_and_four_way_equidistant_corner(tmp_path, monkeypatch):
    """Force ties on volume border z=0, y=0, x=0 AND a 4-way equidistant center point."""
    mod = _load_winding_module(monkeypatch)
    vol = np.zeros((20, 25, 25), dtype=np.uint8)
    vol[:, 4:6, 12:14] = 1   # cc 1 (top)
    vol[:, 12:14, 4:6] = 1   # cc 2 (left)
    vol[:, 12:14, 20:22] = 1 # cc 3 (right)
    vol[:, 20:22, 12:14] = 1 # cc 4 (bottom) -> center (12, 12) equidistant to all 4
    _assert_parity(mod, tmp_path, vol, step=1, workers=2)


def test_concentric_cylindrical_wraps_parity(tmp_path, monkeypatch):
    """Nested concentric cylindrical shells (scroll-like geometry where bounding boxes
    overlap in XY), verifying Voronoi-cropped complement EDT matches full-volume 0-ULP."""
    mod = _load_winding_module(monkeypatch)
    shape = (24, 52, 52)
    vol = np.zeros(shape, dtype=np.uint8)
    yy, xx = np.meshgrid(np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    rr = np.hypot(yy - 25.5, xx - 25.5)
    for r0 in (5.5, 11.0, 16.5, 22.0):
        ring = np.abs(rr - r0) <= 1.1
        vol[1:23, ring] = 1
    _assert_parity(mod, tmp_path, vol, step=2, workers=4)


def test_two_components_minimal_chain_parity(tmp_path, monkeypatch):
    """Minimal N=2 case with zero interior chain components (only endpoints chain[0] and chain[1])."""
    mod = _load_winding_module(monkeypatch)
    vol = _make_curved_sheets((22, 24, 30), x_centers=[6, 20], thickness=3, amplitude=1.5)
    _assert_parity(mod, tmp_path / "w1", vol, step=2, workers=1)
    _assert_parity(mod, tmp_path / "w4", vol, step=2, workers=4)


def test_euclidean_dt_f32_exact_and_edge_cases(monkeypatch):
    """Verify _euclidean_dt_f32 matches scipy distance_transform_edt bit-for-bit across
    normal masks, all-True (empty target), single-voxel corner target, and int64 fallback."""
    mod = _load_winding_module(monkeypatch)
    rng = np.random.default_rng(12345)

    masks = [
        rng.random((23, 29, 31)) > 0.01,
        np.ones((10, 11, 12), dtype=bool),  # degenerate empty target (ft == -1)
        np.zeros((9, 10, 11), dtype=bool),  # all target (distance == 0)
    ]
    corner = np.ones((13, 15, 17), dtype=bool)
    corner[0, 0, 0] = False
    corner[-1, -1, -1] = False
    masks.append(corner)

    for m in masks:
        ref = distance_transform_edt(m).astype(np.float32)
        got = mod._euclidean_dt_f32(m, slab_z=5)
        assert np.array_equal(got, ref)

    # Also force the int64 fallback branch by lowering _INT32_MAX.
    monkeypatch.setattr(mod, "_INT32_MAX", 10)
    for m in masks:
        ref = distance_transform_edt(m).astype(np.float32)
        got = mod._euclidean_dt_f32(m, slab_z=5)
        assert np.array_equal(got, ref)

