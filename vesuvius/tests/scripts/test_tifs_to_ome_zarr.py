"""TIFF -> OME-Zarr regression tests; run with unittest, pytest, or --bench.

Inputs are real TIFFs. The memory store models Zarr v2 chunk padding, sparse
keys and nearest pyramids. With numcodecs it uses Blosc/zstd; without it, it
uses valid Blosc stored (memcpy) frames. No native vc_reader is required.
"""

import ctypes
import ctypes.util
import gc
import importlib.util
import itertools
import json
import logging
import math
import os
import statistics
import struct
import sys
import tempfile
import threading
import time
import tracemalloc
import types
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image

try:
    from numcodecs import Blosc, blosc
except ImportError:
    Blosc = None


HERE = Path(__file__).resolve()
IN_REPO = HERE.parents[2] / "src/vesuvius/scripts/tifs_to_ome_zarr.py"
SCRIPT = IN_REPO if IN_REPO.is_file() else HERE.with_name("tifs_to_ome_zarr_opt.py")
BASELINE = None if SCRIPT == IN_REPO else HERE.with_name("tifs_to_ome_zarr.py")
DEFAULT_CHUNKS = (64, 256, 256)


def _libtiff():
    # On macOS the Pillow wheel may supply libtiff instead of the system.
    try:
        lib = ctypes.CDLL(ctypes.util.find_library("tiff") or Image.core.__file__)
        lib.TIFFOpen.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    except (OSError, AttributeError):
        return None  # tifffile.page.decode uses imagecodecs for LZW in this case.
    ptr = ctypes.c_void_p
    lib.TIFFOpen.restype = ptr
    lib.TIFFClose.argtypes = [ptr]
    lib.TIFFClose.restype = None
    for fn in (lib.TIFFReadEncodedStrip, lib.TIFFReadEncodedTile):
        fn.argtypes = [ptr, ctypes.c_uint32, ptr, ctypes.c_ssize_t]
        fn.restype = ctypes.c_ssize_t
    return lib


TIFF = _libtiff()


class ImageFile:
    """No persistent fd or decoded cache: read the window from disk on each call."""

    axes = ("y", "x")

    def __init__(self, path, stats, lock, decoded_cache_bytes=None):
        self.path, self.stats, self.lock = path, stats, lock
        self.cache_bytes = decoded_cache_bytes
        self.closed = False
        with tifffile.TiffFile(path) as tif:
            p = tif.pages[0]
            self.shape, self.dtype = p.shape, p.dtype
            self.tiled, self.compressed = p.is_tiled, p.compression != 1
            self.segment = (p.tilelength, p.tilewidth) if self.tiled else (p.rowsperstrip, p.imagewidth)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.closed = True

    def __getitem__(self, key):
        assert not self.closed and self.cache_bytes == 0
        return self.region(key, "level0")

    def region(self, key, phase):
        (y0, y1, _), (x0, x1, _) = (s.indices(n) for s, n in zip(key, self.shape))
        out = np.empty((y1 - y0, x1 - x0), self.dtype)
        count = 0
        sh, sw = self.segment
        with ExitStack() as stack:
            if self.compressed and TIFF:
                handle = TIFF.TIFFOpen(os.fsencode(self.path), b"r")
                if not handle:
                    raise OSError(self.path)
                stack.callback(TIFF.TIFFClose, handle)
                decode = TIFF.TIFFReadEncodedTile if self.tiled else TIFF.TIFFReadEncodedStrip
            else:
                tif = stack.enter_context(tifffile.TiffFile(self.path))
                page, fh = tif.pages[0], tif.filehandle
            for sy in range(y0 // sh * sh, y1, sh):
                for sx in range(x0 // sw * sw, x1, sw):
                    idx = sy // sh * math.ceil(self.shape[1] / sw) + sx // sw
                    ya, yb = max(y0, sy), min(y1, sy + sh)
                    xa, xb = max(x0, sx), min(x1, sx + sw)
                    dest = out[ya-y0:yb-y0, xa-x0:xb-x0]
                    if not self.compressed:
                        for row in range(ya, yb):
                            offset = ((row - sy) * sw + xa - sx) * self.dtype.itemsize
                            fh.seek(page.dataoffsets[idx] + offset)
                            fh.readinto(dest[row - ya])
                        continue
                    # Decode the *entire* intersecting strile, including pixels
                    # outside the window, just like ImageFile::region in C++.
                    if TIFF:
                        rows = sh if self.tiled else min(sh, self.shape[0] - sy)
                        block = np.empty((rows, sw), self.dtype)
                        if decode(handle, idx, block.ctypes.data, block.nbytes) != block.nbytes:
                            raise OSError(f"short decode: {self.path}, segment {idx}")
                    else:
                        fh.seek(page.dataoffsets[idx])
                        block = page.decode(fh.read(page.databytecounts[idx]), idx)[0].reshape(-1, sw)
                    count += 1
                    dest[:] = block[ya-sy:yb-sy, xa-sx:xb-sx]
        with self.lock:
            self.stats[phase] += count
        return out


def write_stack(folder, volume, layout):
    folder.mkdir()
    for z, plane in enumerate(volume):
        # No zero padding: lexical and natural z order differ for deep stacks.
        path = folder / f"slice{z}.tif"
        if layout == "lzw":
            Image.fromarray(plane).save(path, compression="tiff_lzw", tiffinfo={278: 1})
        elif layout == "tiled":
            tifffile.imwrite(path, plane, compression="deflate", tile=(512, 512))
        else:
            tifffile.imwrite(path, plane, compression=layout, rowsperstrip=16)
    with tifffile.TiffFile(folder / "slice0.tif") as tif:
        p = tif.pages[0]
        if layout == "lzw":
            assert p.compression == 5 and p.rowsperstrip == 1
        elif layout in ("deflate", "tiled"):
            assert p.compression in (8, 32946)
            if layout == "tiled":
                assert (p.tilelength, p.tilewidth) == (512, 512)
        else:
            assert p.compression == 1


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


@contextmanager
def codec_threads():
    # vc_reader passes 1 to blosc_compress_ctx. Parallel Blosc can encode
    # identical blocks in different orders even with a single converter worker.
    if Blosc is None:
        yield
        return
    previous = blosc.set_nthreads(1)
    try:
        yield
    finally:
        blosc.set_nthreads(previous)


def multiscales(*, name, levels, unit, reduction):
    assert reduction == "nearest"
    return {
        "version": "0.4", "name": name, "metadata": {"downsampling_method": reduction},
        "axes": [{"name": a, "type": "space", "unit": unit} for a in "zyx"],
        "datasets": [
            {"path": str(i), "coordinateTransformations": [
                {"type": "scale", "scale": [float(2**i)] * 3},
                {"type": "translation", "translation": [0.0] * 3},
            ]} for i in range(levels + 1)
        ],
    }


class MemoryArray:
    """Only whole-chunk writes are legal here, including clipped edge chunks."""

    def __init__(self, shape, chunks, dtype, cname, level, shuffle, skip_empty):
        self.shape, self.chunks, self.dtype = tuple(shape), tuple(chunks), np.dtype(dtype)
        self.options = dict(cname=cname, level=level, shuffle=shuffle, skip_empty=skip_empty)
        self.codec = Blosc(cname=cname, clevel=level, shuffle=shuffle) if Blosc else None
        self.files = {".zarray": json_bytes({
            "zarr_format": 2, "shape": shape, "chunks": chunks, "dtype": self.dtype.str,
            "compressor": dict(id="blosc", cname=cname, clevel=level, shuffle=shuffle, blocksize=0),
            "order": "C", "filters": None, "fill_value": 0, "dimension_separator": ".",
        })}
        self.lock = threading.Lock()
        self.seen = set()
        self.regions = []

    def __setitem__(self, key, data):
        bounds = [s.indices(n) for s, n in zip(key, self.shape)]
        starts, ends, steps = zip(*bounds)
        assert all(step == 1 for step in steps)
        assert all(a % c == 0 and (b == n or b % c == 0)
                   for a, b, c, n in zip(starts, ends, self.chunks, self.shape))
        assert data.shape == tuple(b - a for a, b in zip(starts, ends)) and data.dtype == self.dtype
        with self.lock:
            self.regions.append(tuple((a, b) for a, b, _ in bounds))
        for pos in itertools.product(*(range(a, b, c) for (a, b, _), c in zip(bounds, self.chunks))):
            source = tuple(slice(p-a, min(p+c, b)-a) for p, a, b, c in zip(pos, starts, ends, self.chunks))
            part = data[source]
            with self.lock:
                assert pos not in self.seen, f"chunk written twice at {pos}"
                self.seen.add(pos)
            if self.options["skip_empty"] and not part.any():
                continue
            padded = np.zeros(self.chunks, self.dtype)
            padded[tuple(slice(n) for n in part.shape)] = part
            if self.codec:
                payload = self.codec.encode(padded)
            else:
                n = padded.nbytes
                payload = struct.pack("<4B3I", 2, 1, 2, self.dtype.itemsize, n, n, n+16) + padded.tobytes()
            self.files[self.chunk_key(pos)] = payload

    def chunk_key(self, pos):
        return ".".join(str(p // c) for p, c in zip(pos, self.chunks))

    def dense(self):
        assert len(self.seen) == math.prod(math.ceil(n/c) for n, c in zip(self.shape, self.chunks))
        result = np.zeros(self.shape, self.dtype)
        for pos in self.seen:
            payload = self.files.get(self.chunk_key(pos))
            if payload is not None:
                raw = self.codec.decode(payload) if self.codec else memoryview(payload)[16:]
                block = np.frombuffer(raw, self.dtype).reshape(self.chunks)
                dest = result[tuple(slice(p, p+c) for p, c in zip(pos, self.chunks))]
                dest[:] = block[tuple(slice(n) for n in dest.shape)]
        return result


class MemoryGroup:
    def __init__(self):
        self.arrays, self.attrs = {}, {}

    def create_array(self, name, **kwargs):
        assert name not in self.arrays
        self.arrays[name] = MemoryArray(**kwargs)
        return self.arrays[name]

    def tree(self):
        files = {".zgroup": json_bytes({"zarr_format": 2}), ".zattrs": json_bytes(self.attrs)}
        for name, arr in self.arrays.items():
            files.update((f"{name}/{key}", val) for key, val in arr.files.items())
        return files


class Backend:
    def __init__(self):
        self.stats = Counter()
        self.group = MemoryGroup()
        self.pyramid_calls = []
        self.open = partial(ImageFile, stats=self.stats, lock=threading.Lock())

    def read(self, path, *, page):
        assert page == 0
        with self.open(path) as reader:
            return reader.region((slice(None), slice(None)), "scan")

    def create_group(self, path, *, overwrite, auth):
        assert overwrite is True and auth is None
        self.path = path
        return self.group

    def pyramid(self, path, levels, *, reduction, threads, overwrite):
        assert path == self.path and overwrite and reduction == "nearest"
        self.pyramid_calls.append((levels, threads))
        base = self.group.arrays["0"]
        volume = base.dense()  # Also checks every level-0 chunk is finished.
        for i in range(1, levels + 1):
            volume = volume[::2, ::2, ::2]
            chunks = tuple(map(min, base.chunks, volume.shape))
            arr = self.group.create_array(str(i), shape=volume.shape, chunks=chunks,
                                          dtype=base.dtype, **base.options)
            arr[:, :, :] = volume

    def load(self, script):
        package = types.ModuleType("vc_reader")
        images = package.images = types.ModuleType("vc_reader.images")
        images.open, images.read = self.open, self.read
        reader = package.reader = types.ModuleType("vc_reader.reader")
        reader.create_group = self.create_group
        reader.ome_multiscales = multiscales
        reader.write_pyramid = self.pyramid
        progress = types.ModuleType("tqdm")
        progress.tqdm = lambda iterable=None, **kw: (
            iterable if iterable is not None else nullcontext(types.SimpleNamespace(update=lambda n: None))
        )
        spec = importlib.util.spec_from_file_location("converter_under_test", script)
        module = importlib.util.module_from_spec(spec)
        # Restore even pre-existing native modules if importing the script fails.
        imports = {m.__name__: m for m in (package, images, reader, progress)}
        with patch.dict(sys.modules, imports), patch("logging.basicConfig"):
            spec.loader.exec_module(module)
        module.logger = logging.Logger("quiet-converter", level=logging.ERROR)
        return module


def reference(volume, chunks, levels, clevel):
    """Independent dense oracle; no TIFF window reads or production helpers."""
    if volume.dtype == np.uint16:
        lo, hi = float(volume.min()), float(volume.max())
        if lo == hi:
            volume = np.zeros(volume.shape, np.uint8)
        else:
            scaled = (volume.astype(np.float32) - lo) / (hi - lo) * 255.0
            volume = np.clip(scaled, 0, 255).astype(np.uint8)
    group = MemoryGroup()
    group.attrs["multiscales"] = [
        multiscales(name="volume", levels=levels - 1, unit="micrometer", reduction="nearest")
    ]
    for i in range(levels):
        plane = volume[::2**i, ::2**i, ::2**i]
        level_chunks = chunks if i == 0 else tuple(map(min, chunks, plane.shape))
        arr = group.create_array(str(i), shape=plane.shape, chunks=level_chunks, dtype=plane.dtype,
                                 cname="zstd", level=clevel, shuffle=2, skip_empty=True)
        arr[:, :, :] = plane
    return group


def equal_trees(left, right):
    a, b = left.tree(), right.tree()
    if a.keys() != b.keys():
        raise AssertionError(f"different output paths: {sorted(a.keys() ^ b.keys())}")
    for key in a:
        if a[key] != b[key]:
            raise AssertionError(f"different bytes at {key}")


def convert(script, folder, **kwargs):
    backend = Backend()
    module = backend.load(script)
    module.convert_tifs_to_ome_zarr(folder, folder.parent / "out.zarr", **kwargs)
    return backend


class TestTifsToOmeZarr(unittest.TestCase):
    def setUp(self):
        self.enterContext(codec_threads())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_acceptance_matrix(self):
        cases = [
            ("lzw", (1, 300, 517), np.uint8, DEFAULT_CHUNKS, 6),
            ("lzw", (63, 19, 37), np.uint16, (128, 128, 128), 1),
            (None, (64, 11, 23), np.uint8, DEFAULT_CHUNKS, 3),
            ("deflate", (65, 300, 517), np.uint16, DEFAULT_CHUNKS, 6),
            (None, (130, 9, 17), np.uint16, (128, 128, 128), 3),
            ("tiled", (2, 519, 517), np.uint8, (128, 128, 128), 6),
        ]
        for k, (layout, shape, dtype, chunks, levels) in enumerate(cases):
            vol = np.random.default_rng(k).integers(13, 239 if dtype == np.uint8 else 62173, shape, dtype)
            if shape[0] == 130:
                vol.fill(12345)  # constant nonzero input -> entirely absent output chunks
            elif shape[2] > chunks[2]:
                vol[:, :chunks[1], :chunks[2]] = 0
            folder = self.tmp / str(k)
            write_stack(folder, vol, layout)
            expected = reference(vol, chunks, levels, 5)
            for workers in (1, 8):
                with self.subTest(layout=layout, shape=shape, workers=workers):
                    opts = dict(num_levels=levels, num_workers=workers, compressor_level=5)
                    if chunks != DEFAULT_CHUNKS:
                        opts["chunk_shape"] = (128,) * 3
                    new = convert(SCRIPT, folder, **opts)
                    equal_trees(new.group, expected)
                    base = new.group.arrays["0"]
                    self.assertEqual(base.options, expected.arrays["0"].options)
                    self.assertEqual(len(base.seen), math.prod(math.ceil(n/c) for n, c in zip(shape, chunks)))
                    self.assertTrue(all(x == (0, shape[2]) and z1-z0 <= chunks[0] and y1-y0 <= chunks[1]
                                        for ((z0, z1), (y0, y1), x) in base.regions))
                    self.assertEqual(new.pyramid_calls, [(levels-1, workers)] if levels > 1 else [])
                    if layout == "tiled":
                        segments = math.ceil(shape[1] / chunks[1]) * math.ceil(shape[2] / 512)
                    elif layout:
                        segments = math.ceil(shape[1] / (1 if layout == "lzw" else 16))
                    else:
                        segments = 0
                    self.assertEqual(new.stats["level0"], shape[0] * segments)
                    if BASELINE:
                        equal_trees(new.group, convert(BASELINE, folder, **opts).group)

    def test_budget_splits_only_oversized_units(self):
        vol = np.arange(5*9*97, dtype=np.uint8).reshape(5, 9, 97)
        folder = self.tmp / "inputs"
        write_stack(folder, vol, "deflate")
        chunks = (4, 8, 16)
        opts = dict(chunk_shape=chunks, num_workers=4, num_levels=3)
        new = convert(SCRIPT, folder, memory_budget_bytes=4096, **opts)
        # The last z-slab and last y-band fit full-width, despite the first split.
        self.assertCountEqual(new.group.arrays["0"].regions, [
            ((0, 4), (0, 8), (0, 64)), ((0, 4), (0, 8), (64, 97)),
            ((0, 4), (8, 9), (0, 97)), ((4, 5), (0, 8), (0, 97)), ((4, 5), (8, 9), (0, 97)),
        ])
        self.assertEqual(new.stats["level0"], 14)  # one full-height strip per window
        equal_trees(new.group, reference(vol, chunks, 3, 3))
        if BASELINE:
            equal_trees(new.group, convert(BASELINE, folder, **opts).group)
        with self.assertRaisesRegex(ValueError, "memory_budget_bytes"):
            convert(SCRIPT, folder, memory_budget_bytes=1023, **opts)

    def test_bounded_submission(self):
        folder = self.tmp / "inputs"
        write_stack(folder, np.ones((6, 32, 65), np.uint8), None)
        # Budget fits exactly two full-width units, not the requested 8 workers.
        budget = 2 * (2 + 4) * 4 * 65
        outstanding = peak = 0

        class ObservedPool(ThreadPoolExecutor):
            def submit(self, *args, **kwargs):
                nonlocal outstanding, peak
                future = super().submit(*args, **kwargs)
                outstanding += 1
                peak = max(peak, outstanding)
                result = future.result

                def consume(*args, **kwargs):
                    nonlocal outstanding
                    outstanding -= 1
                    return result(*args, **kwargs)

                future.result = consume
                return future

        module = Backend().load(SCRIPT)
        with patch.object(module, "ThreadPoolExecutor", ObservedPool):
            module.convert_tifs_to_ome_zarr(folder, self.tmp/"out", 1, (2, 4, 16), 8, memory_budget_bytes=budget)
        self.assertEqual((peak, outstanding), (2, 0))

    def test_reject_mixed_inputs(self):
        for i, (shape, dtype, message) in enumerate([
            ((13, 19), np.uint8, "shape"), ((10, 17), np.uint8, "shape"), ((12, 17), np.uint16, "dtype"),
        ]):
            with self.subTest(shape=shape, dtype=dtype):
                folder = self.tmp / str(i)
                write_stack(folder, np.ones((1, 12, 17), np.uint8), None)
                tifffile.imwrite(folder/"slice1.tif", np.ones(shape, dtype))
                backend = Backend()
                module = backend.load(SCRIPT)
                with self.assertRaisesRegex(ValueError, "slice1.tif.*" + message):
                    module.convert_tifs_to_ome_zarr(folder, self.tmp/"out", num_workers=4)
                self.assertEqual(backend.pyramid_calls, [])

    def test_validate_returned_band(self):
        folder = self.tmp / "inputs"
        write_stack(folder, np.ones((1, 12, 17), np.uint8), None)
        for band, message in [(np.ones((1, 17), np.uint8), "shape"), (np.ones((12, 17), np.uint16), "dtype")]:
            with self.subTest(message=message), patch.object(ImageFile, "__getitem__", return_value=band):
                with self.assertRaisesRegex(ValueError, message):
                    convert(SCRIPT, folder)

    def test_cli_scalar_chunk_size(self):
        vol = np.ones((2, 3, 257), np.uint8)
        folder = self.tmp / "cli"
        write_stack(folder, vol, None)
        backend = Backend()
        module = backend.load(SCRIPT)
        argv = [str(SCRIPT), str(folder), str(self.tmp / "out"), "--chunk-size", "128",
                "--workers", "4", "--memory-budget-bytes", "2304"]
        with patch.object(sys, "argv", argv):
            module.main()
        equal_trees(backend.group, reference(vol, (128,) * 3, 6, 3))
        self.assertEqual(len(backend.group.arrays["0"].regions), 3)

    def test_loader_restores_modules(self):
        names = ("vc_reader", "vc_reader.images", "vc_reader.reader", "tqdm")
        previous = {name: types.ModuleType(name) for name in names}
        with patch.dict(sys.modules, previous):
            Backend().load(SCRIPT)
            for name, module in previous.items():
                self.assertIs(sys.modules[name], module)
            for name in names:
                del sys.modules[name]
            Backend().load(SCRIPT)
            self.assertTrue(all(name not in sys.modules for name in names))


def benchmark():
    if not BASELINE or not BASELINE.is_file():
        raise SystemExit("--bench needs the original and optimized scripts beside this test")
    print("TIFF decoder:", "libtiff" if TIFF else "tifffile/imagecodecs",
          "| memory store:", "Blosc/zstd" if Blosc else "Blosc stored frames")
    print("3 alternating-order runs; times are min/median/max; peaks are median tracemalloc MiB.")
    cases = [
        ("wide-lzw", "lzw", np.uint8, (4, 64, 8192), (2, 64, 256)),
        ("wide-deflate", "deflate", np.uint16, (4, 64, 8192), (2, 64, 256)),
        ("deep-deflate", "deflate", np.uint16, (130, 48, 256), (16, 48, 256)),
    ]
    with tempfile.TemporaryDirectory() as tmp, codec_threads():
        for name, layout, dtype, shape, chunks in cases:
            folder = Path(tmp) / name
            vol = np.random.default_rng(42).integers(0, 256 if dtype == np.uint8 else 4096, shape, dtype)
            write_stack(folder, vol, layout)
            expected = reference(vol, chunks, 1, 3)
            times = {"old": [], "new": []}
            peaks = {"old": [], "new": []}
            # An integral number of strips, bands and chunks: count independently.
            strips = shape[0] * shape[1] // (1 if layout == "lzw" else 16)
            counts = {"old": strips * math.ceil(shape[2] / chunks[2]), "new": strips}
            for i in range(3):
                trees = {}
                runs = [("old", BASELINE), ("new", SCRIPT)]
                for label, script in (runs if i % 2 == 0 else reversed(runs)):
                    backend = Backend()
                    module = backend.load(script)
                    gc.collect()
                    tracemalloc.start()
                    try:
                        start = time.perf_counter()
                        module.convert_tifs_to_ome_zarr(folder, folder.parent/"out", 1, chunks, 1)
                        times[label].append(time.perf_counter() - start)
                        peaks[label].append(tracemalloc.get_traced_memory()[1] / 1024**2)
                    finally:
                        tracemalloc.stop()
                    assert backend.stats["level0"] == counts[label]
                    assert backend.stats["scan"] == (strips if dtype == np.uint16 else 0)
                    trees[label] = backend.group
                equal_trees(trees["old"], trees["new"])
                equal_trees(trees["new"], expected)
            print(f"{layout} {np.dtype(dtype)} {shape}, chunks={chunks}, workers=1, levels=1:")
            for label, count in counts.items():
                secs = sorted(times[label])
                print(f"  {label}: {count} level-0 + {strips if dtype == np.uint16 else 0} scan decodes; "
                      f"{'/'.join(f'{s:.3f}' for s in secs)} s; {statistics.median(peaks[label]):.2f} MiB")
            print(f"  {statistics.median(times['old'])/statistics.median(times['new']):.2f}x median speedup; "
                  "all tree keys and bytes identical")


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        benchmark()
    else:
        unittest.main()
