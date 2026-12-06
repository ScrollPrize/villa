"""Regression tests for labels_to_zarr using in-memory surfaces and fork-shared chunks."""

import importlib.util
import io
import json
import math
import multiprocessing as mp
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing.pool import ThreadPool
from contextlib import contextmanager, redirect_stdout
from datetime import datetime
from multiprocessing.sharedctypes import RawArray
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import ndimage


def _chunk_region(key, chunks, shape):
    return tuple(slice(i * c, min((i + 1) * c, n)) for i, c, n in zip(key, chunks, shape))


def _grid_shape(shape, chunks):
    return tuple((n + c - 1) // c for n, c in zip(shape, chunks))


def _shared_array(shape, dtype):
    buffer = RawArray("B", math.prod(shape) * np.dtype(dtype).itemsize)
    return np.frombuffer(buffer, dtype).reshape(shape)


class MemoryArray:
    """Like skip_empty=True: private reads, aligned writes, no stored all-fill chunks."""

    def __init__(self, shape, chunks, dtype, fill_value):
        self.shape, self.chunks = tuple(shape), tuple(chunks)
        self.dtype, self.fill = np.dtype(dtype), fill_value
        self.data = _shared_array(shape, dtype)
        self.data.fill(fill_value)
        self.stored = _shared_array(_grid_shape(shape, chunks), bool)

    def __getitem__(self, region):
        return self.data[region].copy()

    def __setitem__(self, region, value):
        key = tuple(s.start // c for s, c in zip(region, self.chunks))
        assert region == _chunk_region(key, self.chunks, self.shape)
        self.data[region] = value
        self.stored[key] = (self.data[region] != self.fill).any()

    def seed(self, data):
        for key in np.ndindex(self.stored.shape):
            region = _chunk_region(key, self.chunks, self.shape)
            self[region] = data[region]


class Surface:
    def __init__(self, xyz, valid):
        self.xyz, self.valid, self.full_shape = xyz, valid, valid.shape

    def resample_full(self, origin, shape, interpolation):
        assert interpolation == "bicubic"
        box = tuple(slice(s, s + n) for s, n in zip(origin, shape))
        return self.xyz[box], self.valid[box]


class DistanceTransform:
    def __init__(self, mode, implicit_background):
        assert mode == "outside" and implicit_background

    def __call__(self, channels):
        return np.stack([ndimage.distance_transform_edt(~mask) for mask in channels])


def _components(mask, connectivity, threads):
    assert connectivity == 4 and threads == 1
    return ndimage.label(mask)


def _remap(values, mapping, preserve_missing_labels, in_place):
    assert preserve_missing_labels and not in_place
    dtype = np.promote_types(values.dtype, np.min_scalar_type(max(mapping.values())))
    result = values.astype(dtype, copy=True)
    for src, dst in mapping.items():
        result[values == src] = dst
    return result


def _module(name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    return module


class MemoryStore:
    def __init__(self):
        self.arrays, self.images, self.surfaces, self.attrs = {}, {}, {}, {}

    def array(self, path, shape, chunks, dtype, fill_value):
        arr = self.arrays[str(path)] = MemoryArray(shape, chunks, dtype, fill_value)
        return arr

    def open_writer(self, path, *, skip_empty, auth):
        assert skip_empty is True and auth is None
        return self.arrays[str(path)]

    def object_store(self, path, auth):
        stored = self.arrays[str(path)].stored
        keys = [".".join(map(str, key)) for key in zip(*stored.nonzero())]
        return SimpleNamespace(keys=lambda: [".zarray", *keys])

    def create_group(self, path, overwrite, auth):
        assert overwrite is True and auth is None
        path.mkdir()
        self.attrs = {}

        def create_array(name, *, shape, chunks, dtype, fill_value, **compression):
            return self.array(path / name, shape, chunks, dtype, fill_value)

        return SimpleNamespace(attrs=self.attrs, create_array=create_array)

    def write_pyramid(self, path, levels, reduction, threads, overwrite):
        assert reduction == "nearest" and overwrite
        for level in range(1, levels + 1):
            src = self.arrays[str(path / str(level - 1))]
            data = src.data[::2, ::2, ::2]
            chunks = tuple(map(min, src.chunks, data.shape))
            self.array(path / str(level), data.shape, chunks, src.dtype, src.fill).seed(data)

    def modules(self):
        def read_image(path, *args):
            return self.images[str(path)].copy()

        vc = _module("vc_reader", __path__=[])
        vc.transforms = _module("vc_reader.transforms", DistanceTransform=DistanceTransform)
        vc.geometry = _module("vc_reader.geometry", label_components=_components)
        vc.images = _module("vc_reader.images", read=read_image)
        vc.tifxyz = _module("vc_reader.tifxyz", read=lambda p: self.surfaces[str(p)])
        vc.reader = _module(
            "vc_reader.reader", ZarrWriter=SimpleNamespace(open=self.open_writer),
            open_zarr=lambda p: self.arrays[str(p)], ObjectStore=self.object_store,
            create_group=self.create_group, ome_multiscales=dict, write_pyramid=self.write_pyramid,
        )
        return (vc, vc.transforms, vc.geometry, vc.images, vc.tifxyz, vc.reader,
                _module("cv2", IMREAD_UNCHANGED=-1, imread=read_image),
                _module("fastremap", remap=_remap),
                _module("tqdm", tqdm=lambda items, **kwargs: items))


@contextmanager
def _registered(*modules):
    """Restore just the borrowed names, including any pre-existing None entries."""
    missing = object()
    saved = {m.__name__: sys.modules.get(m.__name__, missing) for m in modules}
    try:
        sys.modules.update((m.__name__, m) for m in modules)
        yield
    finally:
        for name, previous in saved.items():
            if previous is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def load_script(store=None):
    here = Path(__file__).resolve()
    path = here.parents[2] / "src" / "vesuvius" / "scripts" / "labels_to_zarr.py"
    if not path.is_file():
        path = here.parent / "labels_to_zarr_opt.py"
    spec = importlib.util.spec_from_file_location("_villa_labels_to_zarr_under_test", path)
    script = importlib.util.module_from_spec(spec)
    if store is None:
        store = MemoryStore()
    # Dataclass annotation resolution needs the script name during execution.
    with _registered(script, *store.modules()):
        spec.loader.exec_module(script)
    return script


def _ref_group_points_by_chunk(points, chunks):
    """Lexicographic chunk order, original point order within each chunk."""
    rows = {}
    for i, coord in enumerate(zip(*points[:3])):
        key = tuple(int(v) // c for v, c in zip(coord, chunks))
        rows.setdefault(key, []).append(i)
    return {key: tuple(a[rows[key]] for a in points) for key in sorted(rows)}


def _ref_write_points(volume, points):
    """Scalar writes specify last-point-wins, even for repeated coordinates."""
    for z, y, x, value in zip(*points):
        if all(0 <= v < n for v, n in zip((z, y, x), volume.shape)):
            volume[z, y, x] = value


def _ref_expand_block(data, chunks, key, radius, pad_radius, label, pad, fill, halo):
    """Full, uncropped EDT; report changes in the halo but only commit the core."""
    core = _chunk_region(key, chunks, data.shape)
    ext = tuple(slice(max(0, s.start - halo), min(n, s.stop + halo))
                for s, n in zip(core, data.shape))
    block = data[ext]
    seeds = block == label
    if not seeds.any():
        return 0
    distance = ndimage.distance_transform_edt(~seeds)
    eligible = block == fill
    if pad is not None:
        eligible |= block == pad
    change = eligible & (distance > 0) & (distance <= (pad_radius if label == pad else radius))
    inner = tuple(slice(s.start - e.start, s.stop - e.start) for s, e in zip(core, ext))
    data[core][change[inner]] = label
    return int(change.any())


SHAPE, CHUNKS = (7, 9, 13), (4, 4, 4)
REMAP = {0: 4, 100: 800, 255: 501, 17: 300}
SOURCES = (("surface0", "labels.png"), ("surface1", "labels.tif"))


def _dataset(base, store, multi, workers, halo):
    folder = base / "surfaces"
    row, col = np.indices((15, 19))
    xyz = np.stack((col // 2 - .25, row // 2 + .5, (row // 5 + col // 4) % 6 + .75), -1)
    for i, (name, image) in enumerate(SOURCES):
        path = folder / name
        path.mkdir(parents=True)
        (path / "meta.json").write_text("{}")
        (path / image).touch()
        labels = np.zeros(row.shape, np.uint8)
        if not i or multi:
            labels[1+i:4+i, 2:6] = 255
        labels[5:8, 6+i:9+i] = 100
        labels[9+i:12+i, 11:15] = 255
        store.images[str(path / image)] = labels
        store.surfaces[str(path)] = Surface(xyz.astype(np.float32), (row + 2 * col + i) % 13 != 0)
        if multi:
            (path / "3d_ink_params.json").write_text(json.dumps({"labels": {"ink": "255", "bg": "100"}}))
    if multi:
        (base / "remap.json").write_text(json.dumps({
            "mappings": REMAP, "padded_labels": ["ink", "bg"], "expand_labels": [100, 255, 17],
        }))
    return dict(input_folder=str(folder), label_suffix="labels", label_value=None if multi else 255,
                output=str(base / "out"), shape=list(SHAPE), chunks=list(CHUNKS), tile_size=5,
                num_workers=workers, dtype="uint16", padding=4, padding_value=17, expand=2,
                padding_expansion=1, halo=halo, num_levels=2, batch_size=3,
                remap_json=str(base / "remap.json") if multi else None)


def _ref_tiles(folder, store, multi, forced):
    """Project the fixture's known rectangles in tile order, independent of the script."""
    for i, (name, image) in enumerate(SOURCES):
        path = Path(folder) / name
        surface, labels = store.surfaces[str(path)], store.images[str(path / image)]
        # Component boxes after four pixels of padding, in source-label/component order.
        boxes = [(5 + i, 15, 7, 19)]
        if multi or i == 0:
            boxes.insert(0, (0, 8 + i, 0, 10))
        if multi:
            boxes.insert(0, (1, 12, 2 + i, 13 + i))
        for top, bottom, left, right in boxes:
            for r in range(top, bottom, 5):
                for c in range(left, right, 5):
                    if forced is not None:
                        yield forced
                        continue
                    tile = np.s_[r:min(r + 5, bottom), c:min(c + 5, right)]
                    values, valid = labels[tile], surface.valid[tile]
                    if multi:
                        # Keep the entire tile only if a valid labeled pixel is present.
                        mask = values != 0
                        if not (mask & valid).any():
                            continue
                        rows, cols = np.nonzero(valid)
                        padded = ndimage.distance_transform_edt(~mask) <= 4
                        src = np.where(~mask & padded, 17, values)[rows, cols]
                        vals = np.array([REMAP[v] for v in src], dtype=np.uint16)
                    else:
                        # Padding points precede foreground, not raster order across both.
                        bg, fg = (np.nonzero(valid & m) for m in (values != 255, values == 255))
                        rows, cols = (np.concatenate(pair) for pair in zip(bg, fg))
                        vals = np.where(values[rows, cols] == 255, 255, 17)
                    zyx = np.floor(surface.xyz[tile][rows, cols, ::-1]).astype(np.int64)
                    inside = ((zyx >= 0) & (zyx < SHAPE)).all(axis=1)
                    yield (*zyx[inside].T, vals[inside])


def _ref_main_oracle(options, store, multi, forced=None):
    """Replay ordered scalar writes and full-block expansion, without any production helpers."""
    fill, pad = (4, 300) if multi else (0, 17)
    volume = np.full(SHAPE, fill, np.uint16)
    seen = {}
    points = tiles = 0
    for tile in _ref_tiles(options["input_folder"], store, multi, forced):
        if len(tile[-1]):
            tiles += 1
            points += len(tile[-1])
            _ref_write_points(volume, tile)
            for key, part in _ref_group_points_by_chunk(tile, CHUNKS).items():
                seen.setdefault(key, set()).update(part[-1].tolist())

    manifest = {"multi_label": True, "remap": REMAP} if multi else {"label_value": 255, "padding_value": pad}
    entries = []
    for key, values in seen.items():
        entry = {"chunk": key}
        if not multi:
            entry.update(has_fg=255 in values, has_padding=pad in values)
        entries.append(dict(entry, values=sorted(values)))
    manifest.update(chunk_size=CHUNKS, chunks=entries)
    totals = [f"Collected {points:,} points from {tiles} tiles across {len(seen)} chunks",
              f"Done. Wrote {points:,} points to level 0"]

    def phase(key):
        return tuple(i % 2 for i in key)

    def needs_pool(keys):
        return len(keys) > len(set(map(phase, keys)))

    grid = sorted(np.ndindex(_grid_shape(SHAPE, CHUNKS)), key=phase)
    phase_pools = int(needs_pool(seen))
    expanded = 0
    for label in ((800, 501, 300) if multi else (255,)):
        stored = [k for k in grid if (volume[_chunk_region(k, CHUNKS, SHAPE)] != fill).any()]
        # Radii 1 and 2 fit within one neighboring chunk on every axis.
        keys = stored
        if options["halo"]:
            keys = [k for k in grid if any(max(abs(a - b) for a, b in zip(k, s)) <= 1 for s in stored)]
        phase_pools += needs_pool(keys)
        count = sum(_ref_expand_block(volume, CHUNKS, k, 2, 1, label, pad, fill, options["halo"])
                    for k in keys)
        expanded += count
        suffix = f" for label {label}" if multi else ""
        totals.append(f"Expansion complete{suffix}. Added {count:,} voxels.")
    if multi:
        totals.append(f"Total expansion: {expanded:,} voxels added.")
    return volume, manifest, totals, phase_pools


class TestLabelsToZarr(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()
        self.script = load_script(self.store)

    def assert_volume(self, arr, expected, chunks, fill):
        self.assertEqual((arr.shape, arr.chunks, arr.dtype, arr.fill),
                         (expected.shape, chunks, expected.dtype, fill))
        np.testing.assert_array_equal(arr.data, expected)
        stored = {k for k in np.ndindex(_grid_shape(expected.shape, chunks))
                  if (expected[_chunk_region(k, chunks, expected.shape)] != fill).any()}
        self.assertEqual(set(zip(*arr.stored.nonzero())), stored)

    def test_t1_grouping(self):
        rng = np.random.default_rng(203)
        chunks = (5, 7, 11)
        coords = rng.integers(0, (21, 28, 39), size=(2048, 3), dtype=np.int32)
        wide = np.array([(0, 2, 770000), (5, 7, 3), (0, 0, 2), (0, 2, 770000)], np.int32)
        for xyz in (coords, wide, coords[:1], coords[:0]):
            vals = rng.integers(0, 256, len(xyz), dtype=np.uint8)
            points = (*xyz.T, vals)
            expected = _ref_group_points_by_chunk(points, chunks)
            legacy = {}
            self.script.accumulate_points_to_chunks(points, legacy, chunks)
            idx, bounds, lin, values, present = self.script._group_tile(points, chunks)
            self.assertEqual(list(expected), list(map(tuple, idx)))
            self.assertEqual(list(expected), list(legacy))
            self.assertEqual((bounds[0], bounds[-1], lin.dtype), (0, len(vals), np.uint32))
            for i, (key, part) in enumerate(expected.items()):
                local = tuple(a % c for a, c in zip(part[:3], chunks))
                sl = slice(bounds[i], bounds[i + 1])
                np.testing.assert_array_equal(lin[sl], np.ravel_multi_index(local, chunks))
                np.testing.assert_array_equal(values[sl], part[-1], strict=True)
                np.testing.assert_array_equal(np.flatnonzero(present[i]), np.unique(part[-1]))
                (actual,) = legacy[key]
                for a, b in zip(actual, part):
                    np.testing.assert_array_equal(a, b, strict=True)

    def test_t1_integer_limits(self):
        xyz = np.array([(0, 1, 0), (0, 0, 100000), (2**40, 2**39, 2**38), (0, 1, 0)])
        idx, bounds, lin, vals = self.script._group_points_by_chunk(*xyz.T, np.arange(4), (1, 1, 1))
        self.assertEqual(list(map(tuple, idx)), sorted(set(map(tuple, xyz))))
        self.assertEqual(bounds.tolist(), [0, 1, 3, 4])
        self.assertEqual(lin.tolist(), [0] * 4)
        self.assertEqual(vals.tolist(), [1, 0, 3, 2])
        for chunks, dtype in [((1, 65536, 65536), np.uint32), ((2, 65536, 65536), np.uint64)]:
            local = np.array(chunks)[:, None] - 1
            _, _, lin, _ = self.script._group_points_by_chunk(*local, vals[:1], chunks)
            self.assertEqual(lin.dtype, dtype)
            self.assertEqual(int(lin[0]), math.prod(chunks) - 1)
            np.testing.assert_array_equal(self.script._local_coords(lin, chunks), local)

    def test_t2_random_accumulate_consolidate_write(self):
        rng = np.random.default_rng(8173)
        script = self.script
        for threshold in (1, 64, 65536):
            for trial in range(8):
                with self.subTest(threshold=threshold, trial=trial):
                    chunks = tuple(map(int, rng.integers(3, 7, 3)))
                    shape = tuple(2 * c + 1 for c in chunks)
                    arr = self.store.array("out", shape, chunks, np.uint16, 4)
                    expected = np.full(shape, 4, np.uint16)
                    expected[0, 0, 0] = 812
                    arr.seed(expected)
                    tiles = []
                    for dtype, palette in [(np.uint8, [4, 7, 200]), (np.uint16, [4, 9, 777])]:
                        xyz = rng.integers(1, np.array(shape) - 1, size=(1700, 3))
                        tiles.append((*xyz.T, rng.choice(palette, len(xyz)).astype(dtype)))
                    end = (np.array(shape) - 1)[:, None]
                    tiles += [tiles[0], (*end, np.array([1234], np.uint16)), (*end, np.array([4], np.uint8))]
                    values, accs = {}, {}
                    with patch.object(script, "_COMPACT_THRESHOLD", threshold):
                        for tile in tiles:
                            _ref_write_points(expected, tile)
                            for key, part in _ref_group_points_by_chunk(tile, chunks).items():
                                values.setdefault(key, []).extend(part[-1].tolist())
                            script._accumulate_tile(script._group_tile(tile, chunks), accs, chunks)
                    self.assertEqual(list(accs), list(values))
                    for key, acc in accs.items():
                        if len(acc.parts) > 1:
                            script._compact(acc, chunks)
                        self.assertEqual(acc.seen_values(), sorted(set(values[key])))
                        raw = script.write_chunk_points_worker((key, "out", *acc.parts[0], acc.raw, chunks, shape))
                        self.assertEqual(raw, len(values[key]))
                    self.assertEqual(accs[(2, 2, 2)].seen_values(), [4, 1234])
                    self.assertFalse(arr.stored[2, 2, 2])
                    self.assert_volume(arr, expected, chunks, 4)

    def test_t2_dense_vs_reverse_unique_and_scratch_cleanup(self):
        rng = np.random.default_rng(53)
        lin = rng.integers(0, 512, 66000, dtype=np.uint32)
        vals = rng.integers(0, 65536, len(lin), dtype=np.uint16)
        last = dict(zip(lin, vals))
        keys = np.array(sorted(last), dtype=lin.dtype)
        expected = np.array([last[k] for k in keys], dtype=vals.dtype)
        script = self.script
        for chunks in ((8, 8, 8), (512, 512, 513)):
            acc = script._Acc()
            acc.parts = [(lin[:33000], vals[:33000]), (lin[33000:], vals[33000:])]
            script._compact(acc, chunks)
            np.testing.assert_array_equal(acc.parts[0][0], keys, strict=True)
            np.testing.assert_array_equal(acc.parts[0][1], expected, strict=True)
        self.assertEqual(script._dense.size, 512)
        acc.parts = [(lin[:10], vals[:10]), (np.array([512], np.uint32), vals[:1])]
        with self.assertRaises(IndexError):
            script._compact(acc, (8, 8, 8))
        self.assertFalse(script._hit.any())
        self.assertFalse(script._dense.any())
        tile = (*np.unravel_index(lin, (8, 8, 8)), vals)
        accs = {}
        script._accumulate_tile(script._group_tile(tile, (8, 8, 8)), accs, (8, 8, 8))
        acc = accs[(0, 0, 0)]
        self.assertEqual((acc.base, acc.pending, acc.raw), (512, 0, 66000))
        np.testing.assert_array_equal(acc.parts[0][1], expected, strict=True)

    def test_t2_legacy_write_apis(self):
        xyz = np.array([(-1, 0, 1), (4, 6, 8), (4, 6, 8), (3, 2, 8), (5, 7, 9)], np.int32)
        vals = np.array([1, 611, 2, 777, 5], np.uint16)
        shape, chunks = (5, 7, 9), (2, 4, 4)
        arr = self.store.array("out", shape, chunks, np.uint16, 0)
        expected = np.zeros(shape, np.uint16)
        for sel in (slice(None), slice(0)):
            points = (*xyz[sel].T, vals[sel])
            _ref_write_points(expected, points)
            self.script.write_points_to_zarr("out", *points, shape)
            self.assert_volume(arr, expected, chunks, 0)
        points = (*xyz[1:2].T, vals[1:2])
        _ref_write_points(expected, points)
        count = self.script.write_chunk_points_worker(((2, 1, 2), "out", *points, chunks, shape))
        self.assertEqual(count, 1)
        self.assertEqual(arr.data[4, 6, 8], 611)
        self.assert_volume(arr, expected, chunks, 0)

    def check_expand(self, data, chunks, key, radius, pad_radius, label, pad, fill, halo):
        expected = data.copy()
        flag = _ref_expand_block(expected, chunks, key, radius, pad_radius, label, pad, fill, halo)
        arr = self.store.array("out", data.shape, chunks, data.dtype, fill)
        arr.seed(data)
        result = self.script.expand_chunk_worker(
            (key, "out", radius, pad_radius, label, pad, fill, chunks, data.shape, halo))
        self.assertEqual(result, {"chunk_idx": key, "expanded_voxels": flag})
        self.assert_volume(arr, expected, chunks, fill)
        return flag

    def test_t3_expand_parity(self):
        rng = np.random.default_rng(802)
        chunks, shape = (4, 4, 4), (9, 7, 8)
        for halo in (0, 3, 4):
            for radius in (0, .99, 1, np.nextafter(math.sqrt(2), 0), math.sqrt(2), 2.25, 7):
                for label, pad in [(1, None), (1, 2), (0, 2), (2, 2)]:
                    with self.subTest(halo=halo, radius=radius, label=label, pad=pad):
                        data = rng.choice([0, 1, 2, 7], shape, p=[.35, .02, .13, .5]).astype(np.uint16)
                        self.check_expand(data, chunks, (1, 1, 0), radius, .8, label, pad, 0, halo)
            for scalar, label in [(0, 0), (0, 1), (1, 1), (7, 1)]:
                self.assertEqual(self.check_expand(np.full(shape, scalar), chunks, (2, 1, 1),
                                                   2, 1, label, None, 0, halo), 0)

    def test_t3_crop_guard_and_halo_only_flag(self):
        shape, chunks = (12, 12, 12), (4, 4, 4)
        data = np.full(shape, 7, np.uint8)
        data[2, 2, 2] = 1
        with patch.object(self.script, "distance_to_mask", side_effect=AssertionError("no eligible target")):
            self.assertEqual(self.check_expand(data, chunks, (0, 0, 0), 2, 0, 1, None, 0, 3), 0)
        data[1, 2, 2] = 0
        with patch.object(self.script, "distance_to_mask", wraps=self.script.distance_to_mask) as edt:
            flag = self.check_expand(data, chunks, (1, 1, 1), 1.01, 0, 1, None, 0, 3)
        self.assertEqual(edt.call_args.args[0].shape, (4, 4, 4))
        self.assertEqual(flag, 1)
        np.testing.assert_array_equal(self.store.arrays["out"].data, data)

    def test_t3_float32_distance_boundary(self):
        # Axial distance from a seed at zero, without allocating a 2**24-voxel EDT.
        r = 1 << 24
        axis = np.arange(r - 3, r + 12)
        for radius in (r - 2, r - .25, r, r + 2, r + 3.5):
            box, = self.script._expansion_box((slice(0, 1),), (int(axis[-1]) + 1,), radius)
            eligible = axis.astype(np.float32) <= radius
            np.testing.assert_array_equal(eligible & (axis < box.stop), eligible)

    def test_t3_ordered_passes_and_phases(self):
        shape, chunks = (1, 1, 12), (1, 1, 4)
        arr = self.store.array("out", shape, chunks, np.uint8, 0)
        seeds = np.zeros(shape, np.uint8)
        seeds[0, 0, [2, 6]] = [1, 2]
        arr.seed(seeds)
        with redirect_stdout(io.StringIO()):
            self.script.expand_labels_in_zarr("out", 1, 1, halo=4)
            self.assertEqual(arr.data.ravel().tolist(), [0, 1, 1, 1, 1, 0, 2, 0, 0, 0, 0, 0])
            self.script.expand_labels_in_zarr("out", 2, 2, halo=4)
            self.assertEqual(arr.data.ravel().tolist(), [0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0])

    def check_main(self, base, multi, workers, halo, forced=None):
        options = _dataset(base, self.store, multi, workers, halo)
        expected, manifest, totals, phase_pools = _ref_main_oracle(options, self.store, multi, forced)
        script = self.script
        argv = ["labels_to_zarr.py", options["input_folder"]]
        for key, val in options.items():
            if key != "input_folder" and val is not None:
                argv += ["--" + key.replace("_", "-"), *map(str, val if isinstance(val, list) else [val])]

        # Check the live cache inside each worker, not the fork parent's unused copy.
        get_pair = script._get_surface_and_label

        import threading
        pair_lock = threading.Lock()

        def checked_pair(surface, image):
            with pair_lock:
                cached = script._LABEL_CACHE.get(image)
                result = get_pair(surface, image)
                self.assertEqual(list(script._SURFACE_CACHE), [surface])
                self.assertEqual(list(script._LABEL_CACHE), [image])
                if cached is not None:
                    self.assertIs(result[1], cached)
                return result

        now = datetime(2000, 1, 2, 3, 4, 5)
        log = io.StringIO()
        def _thread_executor(max_workers=None, mp_context=None, initializer=None, initargs=()):
            # Avoid fork() inside a multi-threaded pytest process (deadlocks after torch/zarr threads).
            def _locked_init(*args):
                with pair_lock:
                    initializer(*args)
            return ThreadPoolExecutor(
                max_workers=max_workers,
                initializer=_locked_init if initializer is not None else None,
                initargs=initargs,
            )

        pool = ThreadPool if workers > 1 else mp.Pool
        with (_registered(script), patch.object(script, "Pool", wraps=pool) as pools,
              patch.object(script, "ProcessPoolExecutor", side_effect=_thread_executor) as executors,
              patch.object(script, "_get_surface_and_label", checked_pair),
              patch.object(script, "datetime") as clock, patch.object(sys, "argv", argv), redirect_stdout(log)):
            clock.now.return_value = now
            script.main()
        self.assertEqual(executors.call_count, int(workers > 1))  # one tile pool across all batches
        self.assertEqual(pools.call_count, phase_pools if workers > 1 else 0)
        if workers == 1 and forced is None:
            surface = Path(options["input_folder"]) / SOURCES[-1][0]
            self.assertEqual(list(script._SURFACE_CACHE), [str(surface)])
            self.assertEqual(list(script._LABEL_CACHE), [str(surface / SOURCES[-1][1])])

        output = Path(options["output"])
        metadata = {"created": now.isoformat(), "args": options,
                    "sources": [{"surface": s, "label_file": f} for s, f in SOURCES]}
        files = {str(p.relative_to(output)): p.read_bytes() for p in output.rglob("*") if p.is_file()}
        self.assertEqual(files, {name: json.dumps(doc, indent=2).encode()
                                 for name, doc in [("metadata.json", metadata), ("chunks_written.json", manifest)]})
        attrs = {"multiscales": [{"name": "labels", "levels": 1, "unit": "micrometer", "reduction": "nearest"}]}
        self.assertEqual(json.dumps(self.store.attrs), json.dumps(attrs))
        levels = {Path(p).name: a for p, a in self.store.arrays.items() if Path(p).parent == output}
        self.assertEqual(set(levels), {"0", "1"})
        for level, volume in [("0", expected), ("1", expected[::2, ::2, ::2])]:
            self.assert_volume(levels[level], volume, tuple(map(min, CHUNKS, volume.shape)), 4 if multi else 0)
        prefixes = ("Collected ", "Done. Wrote ", "Expansion complete", "Total expansion:")
        self.assertEqual([line for line in log.getvalue().splitlines() if line.startswith(prefixes)], totals)
        if forced is None:
            self.assertGreater(len(manifest["chunks"]), 1)
            self.assertTrue(levels["1"].stored.any())
            if multi:
                self.assertTrue(any(800 in entry["values"] for entry in manifest["chunks"]))
        else:
            self.assertIn("Found 0 initialized chunks", log.getvalue())
            self.assertFalse(levels["0"].stored.any())
            entry, = json.loads(files["chunks_written.json"])["chunks"]
            self.assertEqual(entry["values"], sorted(forced[-1].tolist()))
            if not multi:
                self.assertIs(entry["has_fg"], True)
                self.assertIs(entry["has_padding"], True)

    def test_t4_full_output_trees(self):
        for multi in (False, True):
            for workers in (1, 4):
                for halo in (0, 4):
                    with self.subTest(multi=multi, workers=workers, halo=halo), tempfile.TemporaryDirectory() as tmp:
                        self.check_main(Path(tmp), multi, workers, halo)

    def test_t4_overwritten_json_and_unstored_chunk(self):
        for multi in (False, True):
            vals = np.array([800, 300, 4], np.uint16) if multi else np.array([255, 17, 0], np.uint8)
            coords = np.zeros(3, np.int64)
            tile = (coords, coords, coords, vals)
            with (self.subTest(multi=multi), tempfile.TemporaryDirectory() as tmp,
                  patch.object(self.script, "collect_tile_points", return_value=tile)):
                self.check_main(Path(tmp), multi, 1, 0, forced=tile)



def _has_real_vc_reader() -> bool:
    try:
        import cv2  # noqa: F401
        import fastremap  # noqa: F401
        import tifffile  # noqa: F401
        import tqdm  # noqa: F401
        from vc_reader import geometry, images, reader, tifxyz, transforms  # noqa: F401
    except Exception:
        return False
    return True


def _real_script_path() -> Path:
    here = Path(__file__).resolve()
    path = here.parents[2] / "src" / "vesuvius" / "scripts" / "labels_to_zarr.py"
    if not path.is_file():
        path = here.parent / "labels_to_zarr_opt.py"
    return path


@unittest.skipUnless(_has_real_vc_reader(), "requires vc_reader and labels_to_zarr runtime dependencies")
class TestLabelsToZarrRealVcReader(unittest.TestCase):
    """End-to-end CLI tests exercising real vc_reader tifxyz, ZarrWriter, open_zarr, and EDT."""

    @staticmethod
    def _write_synthetic_surfaces(surfaces_dir: Path) -> list[tuple[Path, np.ndarray]]:
        import cv2
        import tifffile
        from vc_reader import tifxyz

        surfaces_dir.mkdir(parents=True, exist_ok=True)
        row, col = np.meshgrid(
            np.arange(24, dtype=np.float32),
            np.arange(24, dtype=np.float32),
            indexing="ij",
        )
        specs = [
            (
                "surface0",
                "labels.png",
                np.stack(
                    (col + 3.25, row + 3.25, 10.5 + 3.0 * np.sin(row / 6.0) * np.cos(col / 7.0)),
                    axis=-1,
                ).astype(np.float32),
                [(2, 9, 2, 10), (14, 21, 13, 21)],
            ),
            (
                "surface1",
                "labels.tif",
                np.stack(
                    (col + 4.5, row + 4.5, 20.5 + 2.5 * np.cos(row / 5.0)),
                    axis=-1,
                ).astype(np.float32),
                [(6, 17, 7, 18)],
            ),
        ]
        written = []
        for name, label_name, xyz, boxes in specs:
            sdir = surfaces_dir / name
            tifxyz.write(sdir, tifxyz.Surface(xyz, scale=(1.0, 1.0)), tile=16, overwrite=True)
            labels = np.zeros((24, 24), dtype=np.uint8)
            for r0, r1, c0, c1 in boxes:
                labels[r0:r1, c0:c1] = 255
            if label_name.endswith(".png"):
                assert cv2.imwrite(str(sdir / label_name), labels)
            else:
                tifffile.imwrite(sdir / label_name, labels)
            written.append((sdir, labels))
        return written

    @staticmethod
    def _tree_bytes(root: Path) -> dict[str, bytes]:
        return {
            str(p.relative_to(root)): p.read_bytes()
            for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != "metadata.json"
        }

    def test_real_vc_reader_cli_end_to_end_parity(self):
        from vc_reader import tifxyz
        from vc_reader.reader import open_zarr

        shape = (32, 32, 32)
        chunks = (16, 16, 16)
        script_path = _real_script_path()

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            surfaces_dir = base / "surfaces"
            written = self._write_synthetic_surfaces(surfaces_dir)

            # Independent plain-mode reference directly from real vc_reader.tifxyz bicubic resampling.
            expected_plain = np.zeros(shape, dtype=np.uint8)
            for sdir, labels in written:
                surf = tifxyz.read(sdir)
                xyz, valid = surf.resample_full((0, 0), surf.full_shape, interpolation="bicubic")
                fg = valid & (labels == 255)
                z = np.floor(xyz[..., 2][fg]).astype(np.int64)
                y = np.floor(xyz[..., 1][fg]).astype(np.int64)
                x = np.floor(xyz[..., 0][fg]).astype(np.int64)
                inside = (
                    (z >= 0) & (z < shape[0]) &
                    (y >= 0) & (y < shape[1]) &
                    (x >= 0) & (x < shape[2])
                )
                expected_plain[z[inside], y[inside], x[inside]] = 255

            modes = [
                ("plain", ["--padding", "0", "--expand", "0", "--padding-expansion", "0", "--halo", "0"]),
                ("padding_expand_halo", [
                    "--padding", "4", "--padding-value", "2",
                    "--expand", "2", "--padding-expansion", "1", "--halo", "4",
                ]),
            ]
            fg_counts = {}
            for mode_name, extra_args in modes:
                with self.subTest(mode=mode_name):
                    out1 = base / f"{mode_name}_w1.zarr"
                    out2 = base / f"{mode_name}_w2.zarr"
                    for workers, out in ((1, out1), (2, out2)):
                        cmd = [
                            sys.executable, str(script_path), str(surfaces_dir),
                            "--label-suffix", "labels",
                            "--label-value", "255",
                            "--output", str(out),
                            "--shape", *map(str, shape),
                            "--chunks", *map(str, chunks),
                            "--tile-size", "16",
                            "--batch-size", "2",
                            "--num-levels", "2",
                            "--num-workers", str(workers),
                            *extra_args,
                        ]
                        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
                        self.assertEqual(res.returncode, 0, msg=f"{mode_name} w={workers} failed:\n{res.stdout}\n{res.stderr}")

                    # All Zarr metadata, chunk files, and chunks_written.json must be byte-identical across worker counts.
                    tree1 = self._tree_bytes(out1)
                    tree2 = self._tree_bytes(out2)
                    self.assertGreater(len(tree1), 4)
                    self.assertEqual(tree1, tree2)

                    meta1 = json.loads((out1 / "metadata.json").read_text())
                    meta2 = json.loads((out2 / "metadata.json").read_text())
                    self.assertEqual(meta1["sources"], meta2["sources"])
                    for k in ("created",):
                        meta1.pop(k, None)
                        meta2.pop(k, None)
                    for m in (meta1, meta2):
                        m["args"].pop("output", None)
                        m["args"].pop("num_workers", None)
                    self.assertEqual(meta1, meta2)

                    lvl0 = np.asarray(open_zarr(out1 / "0")[:])
                    lvl1 = np.asarray(open_zarr(out1 / "1")[:])
                    self.assertEqual(lvl0.shape, shape)
                    self.assertEqual(lvl0.dtype, np.uint8)
                    np.testing.assert_array_equal(lvl1, lvl0[::2, ::2, ::2])

                    fg_counts[mode_name] = int((lvl0 == 255).sum())
                    self.assertGreater(fg_counts[mode_name], 0)
                    if mode_name == "plain":
                        np.testing.assert_array_equal(lvl0, expected_plain)
                    else:
                        self.assertGreater(int((lvl0 == 2).sum()), 0)
                        manifest = json.loads((out1 / "chunks_written.json").read_text())
                        self.assertTrue(any(c.get("has_fg") for c in manifest["chunks"]))
                        self.assertTrue(any(c.get("has_padding") for c in manifest["chunks"]))

            self.assertGreater(fg_counts["padding_expand_halo"], fg_counts["plain"])

if __name__ == "__main__":
    unittest.main()
