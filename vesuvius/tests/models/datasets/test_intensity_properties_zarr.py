import io
import tracemalloc
import unittest
from contextlib import redirect_stdout

import numpy as np

from vesuvius.models.datasets import intensity_properties as props
from vesuvius.models.datasets import intensity_sampling as sampling


MODULES = (props, sampling)
MISSING = object()


def _legacy_sample_uniform(zarr_array, num_samples):
    """Scalar-indexing reference matching the previous uniform Zarr sampler."""
    shape = zarr_array.shape
    ndim = len(shape)
    values = []
    for start in range(0, num_samples, 1000):
        count = min(1000, num_samples - start)
        if ndim == 2:
            ys = np.random.randint(0, shape[0], size=count)
            xs = np.random.randint(0, shape[1], size=count)
            for y, x in zip(ys, xs):
                values.append(float(zarr_array[y, x]))
        elif ndim == 3:
            zs = np.random.randint(0, shape[0], size=count)
            ys = np.random.randint(0, shape[1], size=count)
            xs = np.random.randint(0, shape[2], size=count)
            for z, y, x in zip(zs, ys, xs):
                try:
                    values.append(float(zarr_array[z, y, x]))
                except (ValueError, IndexError):
                    continue
        else:
            raise ValueError(f"Unsupported array dimensionality: {ndim}")
    return values


def _legacy_sample_foreground_proposals(img_zarr, lbl_zarr, num_samples):
    """Scalar-indexing reference matching the previous foreground proposal loop."""
    shape = lbl_zarr.shape
    ndim = len(shape)
    rs = np.random.RandomState(1234)
    sampled = []
    max_trials = max(num_samples * 20, 20000)
    trials = 0
    while len(sampled) < num_samples and trials < max_trials:
        trials += 1
        try:
            if ndim == 2:
                y = rs.randint(0, shape[0])
                x = rs.randint(0, shape[1])
                if float(lbl_zarr[y, x]) > 0:
                    sampled.append(float(img_zarr[y, x]))
            elif ndim == 3:
                z = rs.randint(0, shape[0])
                y = rs.randint(0, shape[1])
                x = rs.randint(0, shape[2])
                if float(lbl_zarr[z, y, x]) > 0:
                    sampled.append(float(img_zarr[z, y, x]))
        except Exception:
            continue
    return sampled


class Reader:
    """Return fresh blocks like a decoder; record even forbidden read attempts."""

    def __init__(self, data, chunks=MISSING, forbid_full=False):
        self.data = data
        self.shape = data.shape
        if chunks is not MISSING:
            self.chunks = chunks
        self.forbid_full = forbid_full
        self.scalars = 0
        self.blocks = []
        self.forbidden = 0

    def __array__(self, *args, **kwargs):
        self.forbidden += 1
        raise AssertionError("materialized a reader")

    def __getitem__(self, key):
        if isinstance(key, tuple) and all(isinstance(i, (int, np.integer)) for i in key):
            self.scalars += 1
            return self.data[key]
        if (
            not isinstance(key, tuple)
            or len(key) != len(self.shape)
            or not all(
                isinstance(s, slice)
                and s.step is None
                and s.start is not None
                and s.stop is not None
                and 0 <= s.start < s.stop <= n
                for s, n in zip(key, self.shape)
            )
            or (
                self.forbid_full
                and all(s.start == 0 and s.stop == n for s, n in zip(key, self.shape))
            )
        ):
            self.forbidden += 1
            raise AssertionError(f"unbounded read: {key}")
        self.blocks.append(tuple((s.start, s.stop) for s in key))
        return self.data[key].copy()


class DamagedReader(Reader):
    """First tile fails to decode in bulk; some of its points remain readable."""

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if isinstance(key[0], slice):
            if all(s.start == 0 for s in key):
                raise IndexError("bad tile")
        elif all(i < c for i, c in zip(key, self.chunks)) and key[-1] == 0:
            raise ValueError("bad voxel")
        return value


def block_grid(shape, chunks):
    grid = tuple((n + c - 1) // c for n, c in zip(shape, chunks))
    return [
        tuple((i * c, min((i + 1) * c, n)) for i, c, n in zip(cell, chunks, shape))
        for cell in np.ndindex(grid)
    ]


class TestIntensityPropertiesZarrSampling(unittest.TestCase):
    def assertSameFloats(self, got, expected):
        self.assertIsInstance(got, list)
        self.assertTrue(all(type(x) is float for x in got))
        self.assertEqual(
            np.asarray(got, dtype="d").tobytes(),
            np.asarray(expected, dtype="d").tobytes(),
        )

    def test_uniform_bit_identity_rng_and_single_reads(self):
        for mod in MODULES:
            for shape, chunks in (((27, 31), [16, 16]), ((25, 25, 25), (16, 16, 16))):
                with self.subTest(module=mod.__name__, shape=shape):
                    data = np.arange(np.prod(shape), dtype="f4").reshape(shape) / 7
                    data.flat[::19], data.flat[1::19] = -0.0, np.nan
                    before, after = Reader(data, chunks), Reader(data, chunks)
                    np.random.seed(914)
                    expected = _legacy_sample_uniform(before, 6001)
                    next_draw = np.random.randint(2**31, size=8)
                    np.random.seed(914)
                    self.assertSameFloats(
                        mod.sample_from_zarr_with_progress(after, 6001, 0), expected
                    )
                    np.testing.assert_array_equal(
                        np.random.randint(2**31, size=8), next_draw
                    )
                    self.assertCountEqual(after.blocks, block_grid(shape, chunks))
                    self.assertEqual(after.scalars, 0)
                    self.assertGreater(before.scalars, 100 * len(after.blocks))

    def test_foreground_bit_identity(self):
        for shape, label_chunks, other in (
            ((17, 29), (7, 8), (5, 13)),
            ((9, 13, 23), (4, 6, 8), (5, 7, 11)),
            ((1, 13, 23), (1, 6, 8), (1, 7, 11)),
        ):
            for image_chunks in (label_chunks, other):
                with self.subTest(shape=shape, chunks=image_chunks):
                    ids = np.arange(np.prod(shape), dtype="u2").reshape(shape)
                    image = (
                        ids
                        if image_chunks == label_chunks
                        else ids.astype("f4") / 3 - 50
                    )
                    label = (ids % 5).astype("i2") - 2
                    img = Reader(image, image_chunks)
                    lbl = Reader(label, list(label_chunks))
                    expected = _legacy_sample_foreground_proposals(image, label, 1025)
                    self.assertSameFloats(
                        props._sample_foreground_from_zarr(img, lbl, 1025, 0), expected
                    )
                    self.assertEqual(len(expected), 1025)
                    self.assertEqual(img.scalars + lbl.scalars, 0)
                    self.assertTrue(set(img.blocks) <= set(block_grid(shape, image_chunks)))
                    self.assertTrue(set(lbl.blocks) <= set(block_grid(shape, label_chunks)))

    def test_dense_foreground_reads_only_once(self):
        data = np.arange(17 * 19 * 23, dtype="u2").reshape(17, 19, 23)
        label = np.ones_like(data)
        old_img, old_lbl = Reader(data, (13, 11, 12)), Reader(label, (16, 16, 16))
        img, lbl = Reader(data, old_img.chunks), Reader(label, old_lbl.chunks)
        expected = _legacy_sample_foreground_proposals(old_img, old_lbl, 2048)
        self.assertSameFloats(
            props._sample_foreground_from_zarr(img, lbl, 2048, 0), expected
        )
        self.assertCountEqual(img.blocks, block_grid(data.shape, img.chunks))
        self.assertCountEqual(lbl.blocks, block_grid(data.shape, lbl.chunks))
        self.assertEqual(img.scalars + lbl.scalars, 0)
        self.assertGreater(
            old_img.scalars + old_lbl.scalars, 100 * (len(img.blocks) + len(lbl.blocks))
        )

    def test_trial_cap_preserves_partial_proposal_stream(self):
        data = np.arange(32 * 129, dtype="u2").reshape(32, 129)
        label = np.zeros_like(data)
        label[:, 0] = 1
        expected = _legacy_sample_foreground_proposals(data, label, 500)
        self.assertTrue(100 <= len(expected) < 500)
        self.assertSameFloats(
            props._sample_foreground_from_zarr(
                Reader(data, (16, 32)), Reader(label, (9, 25)), 500, 0
            ),
            expected,
        )

    def test_large_second_proposal_batch_preserves_order(self):
        data = np.arange(64**2, dtype="f4").reshape(64, 64)
        label = data % 12 == 0
        lbl = Reader(label, (16, 16))
        expected = _legacy_sample_foreground_proposals(data, label, 7200)
        self.assertEqual(len(expected), 7200)
        self.assertSameFloats(
            props._sample_foreground_from_zarr(data, lbl, 7200, 0), expected
        )
        self.assertCountEqual(lbl.blocks, 2 * block_grid(label.shape, lbl.chunks))

    def test_smaller_image_preserves_in_bounds_proposals(self):
        data = np.arange(7 * 11, dtype="u2").reshape(7, 11)
        label = np.ones((17, 19), dtype="u1")
        expected = _legacy_sample_foreground_proposals(data, label, 64)
        self.assertEqual(len(expected), 64)
        self.assertSameFloats(
            props._sample_foreground_from_zarr(
                Reader(data, (3, 5)), Reader(label, (7, 6)), 64, 0
            ),
            expected,
        )

    def test_sparse_reservoir_io_memory_and_distribution(self):
        shape, chunks, k = (100, 200, 200), (25, 50, 50), 512
        sites = np.r_[np.arange(1500), np.linspace(2000000, 3999999, 500, dtype=int)]
        image = np.full(shape, -1, dtype="f4")
        label = np.zeros(shape, dtype="u1")
        image.flat[sites] = np.arange(len(sites))
        label.flat[sites] = 2
        img = Reader(image, (21, 45, 63), forbid_full=True)
        lbl = Reader(label, chunks, forbid_full=True)

        tracemalloc.start()
        try:
            sample = props._sample_foreground_from_zarr(img, lbl, k, 0)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, label.nbytes)
        self.assertEqual(img.forbidden + lbl.forbidden + img.scalars + lbl.scalars, 0)
        scan = block_grid(shape, chunks)

        def has_foreground(block):
            return label[tuple(slice(a, b) for a, b in block)].any()

        occupied = [b for b in scan if has_foreground(b)]
        empty = set(scan).difference(occupied)
        self.assertTrue(empty)
        self.assertCountEqual([b for b in lbl.blocks if b in empty], empty)
        self.assertGreater(lbl.blocks.count(occupied[0]), 2)
        self.assertCountEqual(img.blocks[-len(occupied) :], occupied)
        self.assertTrue(all(has_foreground(b) for b in img.blocks))

        truth = image.flat[sites]
        self.assertEqual(len(sample), k)
        self.assertEqual(len(set(sample)), k)
        self.assertTrue(all(type(x) is float for x in sample))
        self.assertTrue(np.isin(sample, truth).all())
        self.assertAlmostEqual(np.mean(sample), np.mean(truth), delta=0.05 * len(truth))
        q = [0.05, 0.25, 0.5, 0.75, 0.95]
        np.testing.assert_allclose(
            np.quantile(sample, q), np.quantile(truth, q), atol=0.06 * len(truth), rtol=0
        )

    def test_reservoir_does_not_accumulate_foreground(self):
        shape, chunks = (1024, 1024), (32, 128)
        img = Reader(np.broadcast_to(3.0, shape), chunks, forbid_full=True)
        lbl = Reader(np.broadcast_to(True, shape), chunks, forbid_full=True)
        tracemalloc.start()
        try:
            sample = props._sample_foreground_from_zarr(img, lbl, 32, 0)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(sample, [3.0] * 32)
        self.assertLess(peak, 1024**2)
        self.assertEqual(img.forbidden + lbl.forbidden, 0)
        self.assertGreaterEqual(len(img.blocks), len(block_grid(shape, chunks)))

    def test_empty_and_undersized_foreground(self):
        data = np.arange(71 * 73, dtype="u2").reshape(71, 73)
        label = np.zeros_like(data)
        img, lbl = Reader(data), Reader(label)
        self.assertEqual(props._fg_worker((7, img, lbl, 128)), (7, []))
        self.assertFalse(img.blocks)
        self.assertEqual(img.scalars + img.forbidden + lbl.forbidden, 0)
        label.flat[[1, -1]] = 1
        result = props._sample_foreground_from_zarr(img, lbl, 128, 7)
        self.assertEqual(len(result), 128)
        self.assertEqual(set(result), {1.0, float(data.size - 1)})

    def test_chunk_metadata_fallback(self):
        data = np.arange(71 * 73, dtype="u2").reshape(71, 73)
        for mod in MODULES:
            np.random.seed(31)
            expected = _legacy_sample_uniform(data, 300)
            for chunks in (MISSING, None, 64, (8,), (8, 0), [2.5, 8]):
                with self.subTest(module=mod.__name__, chunks=chunks):
                    reader = Reader(data, chunks, forbid_full=True)
                    np.random.seed(31)
                    vol, values = mod.sample_volume_task((4, reader, reader.shape, 300))
                    self.assertSameFloats(values, expected)
                    self.assertEqual(vol, 4)
                    self.assertTrue(reader.blocks)
                    self.assertEqual(reader.forbidden + reader.scalars, 0)

    def test_corruption_is_local_and_preserves_order(self):
        data = np.arange(8**3, dtype="f4").reshape(8, 8, 8)
        chunks = (4, 4, 4)
        for mod in MODULES:
            img = DamagedReader(data, chunks)
            with redirect_stdout(io.StringIO()):
                np.random.seed(5)
                expected = _legacy_sample_uniform(DamagedReader(data, chunks), 501)
                np.random.seed(5)
                got = mod.sample_from_zarr_with_progress(img, 501, 0)
            self.assertTrue(0 < len(expected) < 501)
            self.assertSameFloats(got, expected)
            self.assertCountEqual(img.blocks, block_grid(data.shape, chunks))
            self.assertEqual(
                img.scalars,
                501
                - len(expected)
                + sum(
                    all(i < 4 for i in np.unravel_index(int(v), data.shape))
                    for v in expected
                ),
            )
            with self.assertRaisesRegex(ValueError, "bad voxel"):
                mod.sample_from_zarr_with_progress(
                    DamagedReader(np.ones((2, 1)), (2, 1)), 3, 0
                )
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(
                ValueError, "any valid samples"
            ):
                mod.sample_from_zarr_with_progress(
                    DamagedReader(np.ones((2, 2, 1)), (2, 2, 1)), 3, 0
                )

        label = np.ones_like(data)
        expected = _legacy_sample_foreground_proposals(
            DamagedReader(data, chunks), DamagedReader(label, (3, 5, 4)), 300
        )
        self.assertSameFloats(
            props._sample_foreground_from_zarr(
                DamagedReader(data, chunks), DamagedReader(label, (3, 5, 4)), 300, 0
            ),
            expected,
        )

    def test_damaged_label_chunk_is_not_cached_after_scalar_misses(self):
        data = np.arange(64**2, dtype="f4").reshape(64, 64)
        label = np.zeros(data.shape, dtype="u1")
        label[0, 1:4] = 1
        chunks = (16, 16)
        lbl = DamagedReader(label, chunks)
        expected = _legacy_sample_foreground_proposals(
            data, DamagedReader(label, chunks), 128
        )
        self.assertTrue(0 < len(expected) < 100)
        self.assertSameFloats(
            props._sample_foreground_from_zarr(data, lbl, 128, 0), expected
        )
        self.assertGreater(lbl.blocks.count(((0, 16), (0, 16))), 2)

    def test_invalid_dimensions_and_zero_samples(self):
        for shape in ((5,), (1, 3, 5, 7)):
            reader = Reader(np.zeros(shape))
            for mod in MODULES:
                with self.assertRaisesRegex(ValueError, "Unsupported array dimensionality"):
                    mod.sample_from_zarr_with_progress(reader, 2, 0)
            with self.assertRaisesRegex(ValueError, "Unsupported label dimensionality"):
                props._sample_foreground_from_zarr(reader, reader, 2, 0)
        for mod in MODULES:
            with self.assertRaises(ValueError):
                mod.sample_from_zarr_with_progress(Reader(np.zeros((2, 3))), 0, 0)
        reader = Reader(np.ones((2, 3)))
        for count in (0, -1):
            self.assertEqual(props._stream_foreground(reader, reader, count), [])
        self.assertFalse(reader.blocks)

    def test_numpy_task_uses_a_view(self):
        class Array(np.ndarray):
            def flatten(self, *args, **kwargs):
                raise AssertionError("full array copy")

            def ravel(self, *args, **kwargs):
                result = super().ravel(*args, **kwargs)
                self.used_view = np.shares_memory(self, result)
                return result

        data = np.arange(64).reshape(8, 8)
        for mod in MODULES:
            for array in (data, data.T, data[:, ::2]):
                np.random.seed(8)
                flat = array.flatten()
                expected = flat[
                    np.random.choice(len(flat), size=15, replace=False)
                ].tolist()
                tracked = array.view(Array)
                np.random.seed(8)
                self.assertEqual(
                    mod.sample_volume_task((3, tracked, tracked.shape, 15)),
                    (3, expected),
                )
                if array.flags.c_contiguous:
                    self.assertTrue(tracked.used_view)


if __name__ == "__main__":
    unittest.main()
