"""Unit, parity, and end-to-end Zarr tests for vesuvius.scripts.extract_sparse_ome_zarr."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import tifffile
zarr = pytest.importorskip("zarr")


SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "src" / "vesuvius" / "scripts"
MODULE_PATH = SCRIPTS_DIR / "extract_sparse_ome_zarr.py"


def _create_zarr_array(path: Path, *, shape, chunks, dtype, fill_value=0):
    """Create a Zarr array compatible with both Zarr v2 (2.18.x) and Zarr v3 (3.x)."""
    if hasattr(zarr, "create_array"):
        return zarr.create_array(
            store=str(path),
            shape=shape,
            chunks=chunks,
            dtype=dtype,
            fill_value=fill_value,
            overwrite=True,
        )
    return zarr.open_array(
        str(path),
        mode="w",
        shape=shape,
        chunks=chunks,
        dtype=dtype,
        fill_value=fill_value,
    )


def _load_module(monkeypatch: pytest.MonkeyPatch):
    """Load extract_sparse_ome_zarr using real vc_reader when installed or a zarr-backed shim."""
    try:
        import vc_reader  # noqa: F401
        import vc_reader.reader  # noqa: F401
        import vc_reader.tifxyz  # noqa: F401
    except ImportError:
        vc_pkg = types.ModuleType("vc_reader")
        reader_mod = types.ModuleType("vc_reader.reader")
        tifxyz_mod = types.ModuleType("vc_reader.tifxyz")

        def _open_node(path: str, mode: str = "r"):
            return zarr.open_group(str(path), mode=mode)

        def _create_group(path, overwrite: bool = True, auth=None):
            return zarr.open_group(str(path), mode="w" if overwrite else "a")

        def _ome_multiscales(name: str = "volume", levels: int = 0, unit: str = "micrometer"):
            return {"name": name, "levels": levels, "unit": unit}

        class _ZarrWriter:
            @staticmethod
            def create_like(path, src_arr, *, shape, chunks, fill_value=0, auth=None):
                p = Path(path)
                p.parent.mkdir(parents=True, exist_ok=True)
                return _create_zarr_array(
                    p,
                    shape=shape,
                    chunks=chunks,
                    dtype=src_arr.dtype,
                    fill_value=fill_value,
                )

            @staticmethod
            def open(path: str, skip_empty: bool = True, auth=None):
                return zarr.open_array(str(path), mode="r+")

        class _Surface:
            def __init__(self, xyz: np.ndarray, valid: np.ndarray):
                self.xyz = xyz
                self.valid = valid

        def _tifxyz_read(path: Path):
            d = Path(path)
            x = tifffile.imread(d / "x.tif")
            y = tifffile.imread(d / "y.tif")
            z = tifffile.imread(d / "z.tif")
            xyz = np.stack([x, y, z], axis=-1).astype(np.float32)
            mask_p = d / "mask.tif"
            valid = (tifffile.imread(mask_p) > 0) if mask_p.is_file() else (z >= 0)
            return _Surface(xyz, valid)

        reader_mod.open_node = _open_node
        reader_mod.create_group = _create_group
        reader_mod.ome_multiscales = _ome_multiscales
        reader_mod.ZarrWriter = _ZarrWriter
        tifxyz_mod.read = _tifxyz_read
        vc_pkg.reader = reader_mod
        vc_pkg.tifxyz = tifxyz_mod

        monkeypatch.setitem(sys.modules, "vc_reader", vc_pkg)
        monkeypatch.setitem(sys.modules, "vc_reader.reader", reader_mod)
        monkeypatch.setitem(sys.modules, "vc_reader.tifxyz", tifxyz_mod)

    spec = importlib.util.spec_from_file_location("_test_extract_sparse_ome_zarr", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reference_compute_relevant_chunks(
    points: np.ndarray,
    chunk_size: tuple[int, int, int],
    volume_shape: tuple[int, int, int],
    margin_voxels: int = 64,
) -> set[tuple[int, int, int]]:
    """Verbatim reference matching pre-optimization main."""
    cz_size, cy_size, cx_size = chunk_size
    max_cz = (volume_shape[0] - 1) // cz_size
    max_cy = (volume_shape[1] - 1) // cy_size
    max_cx = (volume_shape[2] - 1) // cx_size
    if len(points) == 0:
        return set()
    px, py, pz = points[:, 0], points[:, 1], points[:, 2]
    m = margin_voxels
    cz_min = np.clip(np.floor((pz - m) / cz_size).astype(np.int32), 0, max_cz)
    cz_max = np.clip(np.floor((pz + m) / cz_size).astype(np.int32), 0, max_cz)
    cy_min = np.clip(np.floor((py - m) / cy_size).astype(np.int32), 0, max_cy)
    cy_max = np.clip(np.floor((py + m) / cy_size).astype(np.int32), 0, max_cy)
    cx_min = np.clip(np.floor((px - m) / cx_size).astype(np.int32), 0, max_cx)
    cx_max = np.clip(np.floor((px + m) / cx_size).astype(np.int32), 0, max_cx)
    out: set[tuple[int, int, int]] = set()
    for i in range(len(points)):
        for cz in range(int(cz_min[i]), int(cz_max[i]) + 1):
            for cy in range(int(cy_min[i]), int(cy_max[i]) + 1):
                for cx in range(int(cx_min[i]), int(cx_max[i]) + 1):
                    out.add((cz, cy, cx))
    return out


def test_compute_relevant_chunks_dense_and_sparse_fallback_parity(monkeypatch):
    """Exact set equality across dense occupancy grid, sparse box fallback, out-of-bounds
    points, negative coordinates, float32 precision, margin=0, and large margins."""
    mod = _load_module(monkeypatch)
    rng = np.random.default_rng(42)
    vol_shape = (513, 389, 417)
    chunk_size = (64, 64, 64)

    # Mix interior, exact chunk boundaries, negative out-of-bounds, and beyond-max points
    pts = rng.uniform(-50.0, 600.0, size=(15_000, 3)).astype(np.float32)
    boundary_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [64.0, 128.0, 192.0],
            [-200.0, -200.0, -200.0],
            [900.0, 900.0, 900.0],
            [416.9, 388.9, 512.9],
        ],
        dtype=np.float32,
    )
    pts = np.vstack([pts, boundary_pts])

    for margin in (-10, 0, 1, 32, 64, 150):
        ref = _reference_compute_relevant_chunks(pts, chunk_size, vol_shape, margin)
        got_dense = mod.compute_relevant_chunks(pts, chunk_size, vol_shape, margin)
        assert got_dense == ref

    # Force sparse fallback path by lowering _MAX_DENSE_GRID_CHUNKS
    monkeypatch.setattr(mod, "_MAX_DENSE_GRID_CHUNKS", 10)
    for margin in (0, 64, 150):
        ref = _reference_compute_relevant_chunks(pts, chunk_size, vol_shape, margin)
        got_sparse = mod.compute_relevant_chunks(pts, chunk_size, vol_shape, margin)
        assert got_sparse == ref

    # Exercise >= 1024 chunks-per-axis 24-byte void-view deduplication path
    big_pts = np.array([[0.0, 0.0, 0.0], [5000.0, 10.0, 20000.0], [5000.0, 10.0, 20000.0]], dtype=np.float32)
    ref_big = _reference_compute_relevant_chunks(big_pts, (8, 8, 8), (32768, 256, 32768), 20)
    got_big = mod.compute_relevant_chunks(big_pts, (8, 8, 8), (32768, 256, 32768), 20)
    assert got_big == ref_big


def test_compute_relevant_chunks_empty_and_batch_boundaries(monkeypatch):
    mod = _load_module(monkeypatch)
    empty = np.empty((0, 3), dtype=np.float32)
    assert mod.compute_relevant_chunks(empty, (64, 64, 64), (256, 256, 256), 64) == set()

    rng = np.random.default_rng(7)
    pts = rng.uniform(0, 255, size=(1037, 3)).astype(np.float64)
    monkeypatch.setattr(mod, "_POINT_BATCH_SIZE", 111)
    assert mod.compute_relevant_chunks(pts, (32, 32, 32), (256, 256, 256), 17) == (
        _reference_compute_relevant_chunks(pts, (32, 32, 32), (256, 256, 256), 17)
    )


def test_compute_chunks_for_level_parity(monkeypatch):
    mod = _load_module(monkeypatch)
    rng = np.random.default_rng(99)
    l0 = {(int(a), int(b), int(c)) for a, b, c in rng.integers(0, 200, size=(5000, 3))}
    for level in range(0, 6):
        factor = 2 ** level
        expected = {(cz // factor, cy // factor, cx // factor) for cz, cy, cx in l0}
        assert mod.compute_chunks_for_level(l0, level) == expected


def _build_synthetic_ome_zarr(root_path: Path, shape=(128, 128, 128), chunks=(32, 32, 32), levels=3):
    grp = zarr.open_group(str(root_path), mode="w")
    rng = np.random.default_rng(123)
    for lv in range(levels):
        sc = 2 ** lv
        sh = tuple((s + sc - 1) // sc for s in shape)
        ch = tuple(min(c, s) for c, s in zip(chunks, sh))
        arr = _create_zarr_array(
            root_path / str(lv),
            shape=sh,
            chunks=ch,
            dtype=np.uint8,
            fill_value=0,
        )
        # Populate only a subset of chunks so empty-chunk skipping is genuinely exercised.
        data = np.zeros(sh, dtype=np.uint8)
        data[: sh[0] // 2, : sh[1] // 2, : sh[2] // 2] = rng.integers(
            1, 250, size=(sh[0] // 2, sh[1] // 2, sh[2] // 2), dtype=np.uint8
        )
        arr[:] = data
    return grp


def test_copy_sparse_chunks_and_worker_e2e_parity(tmp_path, monkeypatch):
    """Verify single-worker cached copy, multi-worker cached pool, and legacy copy_chunk_worker
    produce identical sparse Zarr arrays and copied chunk counts."""
    mod = _load_module(monkeypatch)
    src = tmp_path / "src.zarr"
    _build_synthetic_ome_zarr(src, shape=(96, 96, 96), chunks=(32, 32, 32), levels=3)

    l0_chunks = {(0, 0, 0), (0, 1, 0), (1, 1, 1), (2, 2, 2)}  # includes empty (2,2,2)
    chunks_by_level = {
        0: l0_chunks,
        1: mod.compute_chunks_for_level(l0_chunks, 1),
        2: mod.compute_chunks_for_level(l0_chunks, 2),
    }

    # Test single-worker path (in-process handle reuse) and verify handle open count is O(levels), not O(chunks)
    open_calls = []
    orig_open_node = mod.open_node

    def _counting_open(path, *a, **kw):
        open_calls.append(str(path))
        return orig_open_node(path, *a, **kw)

    monkeypatch.setattr(mod, "open_node", _counting_open)

    dst_1w = tmp_path / "dst_1w.zarr"
    zarr.open_group(str(dst_1w), mode="w")
    src_grp = orig_open_node(str(src))
    for lv in range(3):
        sa = src_grp[str(lv)]
        mod.ZarrWriter.create_like(dst_1w / str(lv), sa, shape=sa.shape, chunks=sa.chunks, fill_value=0)

    counts_1w = mod.copy_sparse_chunks(str(src), str(dst_1w), chunks_by_level, num_workers=1)
    # Single-worker opens source ONCE for all levels & all chunks (not once per chunk).
    assert len(open_calls) == 1
    assert counts_1w[0] == 3  # (2,2,2) is all-zero and skipped

    # Verify copied data matches source exactly on copied chunks and is 0 elsewhere
    for lv in range(3):
        sa = np.asarray(zarr.open_array(str(src / str(lv)), mode="r")[:])
        da = np.asarray(zarr.open_array(str(dst_1w / str(lv)), mode="r")[:])
        ch = zarr.open_array(str(src / str(lv)), mode="r").chunks
        expected = np.zeros_like(sa)
        for cz, cy, cx in chunks_by_level[lv]:
            zs, ze = cz * ch[0], min((cz + 1) * ch[0], sa.shape[0])
            ys, ye = cy * ch[1], min((cy + 1) * ch[1], sa.shape[1])
            xs, xe = cx * ch[2], min((cx + 1) * ch[2], sa.shape[2])
            expected[zs:ze, ys:ye, xs:xe] = sa[zs:ze, ys:ye, xs:xe]
        assert np.array_equal(da, expected)

    # Verify cached worker helper reuses source/dest handles across chunks (1 open per level)
    cached_opens = []
    monkeypatch.setattr(
        mod,
        "open_node",
        lambda p, *a, **kw: (cached_opens.append(str(p)), orig_open_node(p, *a, **kw))[1],
    )
    dst_cw = tmp_path / "dst_cw.zarr"
    zarr.open_group(str(dst_cw), mode="w")
    for lv in range(2):
        sa = src_grp[str(lv)]
        mod.ZarrWriter.create_like(dst_cw / str(lv), sa, shape=sa.shape, chunks=sa.chunks, fill_value=0)
    mod._init_copy_worker(str(src), str(dst_cw))
    for cidx in sorted(l0_chunks):
        mod._copy_chunk_cached_worker((cidx, 0, src_grp["0"].chunks, src_grp["0"].shape))
    assert len(cached_opens) == 1

    # Verify legacy copy_chunk_worker backward-compatible API still works
    monkeypatch.setattr(mod, "open_node", orig_open_node)
    dst_leg = tmp_path / "dst_leg.zarr"
    zarr.open_group(str(dst_leg), mode="w")
    sa0 = src_grp["0"]
    mod.ZarrWriter.create_like(dst_leg / "0", sa0, shape=sa0.shape, chunks=sa0.chunks, fill_value=0)
    idx, ok = mod.copy_chunk_worker(((0, 0, 0), str(src), str(dst_leg), 0, sa0.chunks, sa0.shape))
    assert idx == (0, 0, 0) and ok is True
    idx_e, ok_e = mod.copy_chunk_worker(((2, 2, 2), str(src), str(dst_leg), 0, sa0.chunks, sa0.shape))
    assert idx_e == (2, 2, 2) and ok_e is False


def test_extract_sparse_ome_zarr_streaming_e2e(tmp_path, monkeypatch):
    """End-to-end test verifying streaming surface extraction writes exact sparse OME-Zarr + chunks.json."""
    mod = _load_module(monkeypatch)
    src = tmp_path / "src.zarr"
    _build_synthetic_ome_zarr(src, shape=(96, 96, 96), chunks=(32, 32, 32), levels=3)

    surf_root = tmp_path / "surfaces"
    for name, offset in (("surf_a", 10.0), ("surf_b", 40.0)):
        sd = surf_root / name
        sd.mkdir(parents=True)
        (sd / "meta.json").write_text(json.dumps({"scale": [1.0, 1.0], "uuid": name}))
        x = np.array([[offset, offset + 5.0, -1.0]], dtype=np.float32)
        y = np.array([[offset, offset + 5.0, -1.0]], dtype=np.float32)
        z = np.array([[offset, offset + 5.0, -1.0]], dtype=np.float32)
        mask = np.array([[255, 255, 0]], dtype=np.uint8)
        tifffile.imwrite(sd / "x.tif", x)
        tifffile.imwrite(sd / "y.tif", y)
        tifffile.imwrite(sd / "z.tif", z)
        tifffile.imwrite(sd / "mask.tif", mask)

    out_zarr = tmp_path / "out.zarr"
    mod.extract_sparse_ome_zarr(
        source_zarr=str(src),
        output_zarr=out_zarr,
        tifxyz_folder=surf_root,
        margin_voxels=16,
        num_levels=3,
        num_workers=1,
    )

    manifest = json.loads((out_zarr / "chunks.json").read_text())
    assert manifest["surfaces"] == ["surf_a", "surf_b"]
    # Verify chunks match non-streaming load_surface_points + reference
    pts_all, names = mod.load_surface_points(mod.discover_tifxyz_dirs(surf_root))
    assert names == ["surf_a", "surf_b"]
    ref_l0 = _reference_compute_relevant_chunks(pts_all, (32, 32, 32), (96, 96, 96), 16)
    got_l0 = {tuple(c) for c in manifest["chunks_by_level"]["0"]}
    assert got_l0 == ref_l0
    assert manifest["total_copied"] > 0


def test_copy_sparse_chunks_parallel_sharded_keeps_every_chunk(tmp_path):
    reader = pytest.importorskip("vc_reader.reader")
    # Pool workers must be able to import the module by name.
    from vesuvius.scripts import extract_sparse_ome_zarr as mod

    src, dst = tmp_path / "src.zarr", tmp_path / "dst.zarr"
    reader.create_group(src, version=3, overwrite=True, auth=None)
    reader.create_group(dst, version=3, overwrite=True, auth=None)
    data = np.random.default_rng(0).integers(1, 255, size=(96, 128, 128), dtype=np.uint8)
    reader.ZarrWriter.create(
        src / "0", shape=data.shape, chunks=(32, 32, 32), dtype=np.uint8, version=3, auth=None
    )[:] = data
    # Source chunks cross destination shards along z and nest inside them along y and x.
    reader.ZarrWriter.create(
        dst / "0", shape=data.shape, chunks=(16, 16, 16), dtype=np.uint8, version=3,
        shards=(48, 64, 64), fill_value=0, auth=None,
    )

    chunks = {(z, y, x) for z in range(3) for y in range(4) for x in range(4)}
    counts = mod.copy_sparse_chunks(str(src), str(dst), {0: chunks}, num_workers=4)
    assert counts[0] == len(chunks)
    assert np.array_equal(np.asarray(reader.open_node(str(dst / "0"))[...]), data)
