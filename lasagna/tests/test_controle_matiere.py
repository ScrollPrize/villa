"""Small deterministic regressions for the CT check. Run beside rc6 on PYTHONPATH."""

import unittest

import numpy as np

from lasagna.ct_material_guard import _geometry_ok, _native_histogram, otsu_nonzero, secure_material


def sheet():
    vol = np.full((12, 12, 12), 80, dtype=np.uint8)
    vol[..., 6:] = 120
    y, z = np.mgrid[2:7, 2:7]
    xyz = np.stack((np.full_like(y, 6), y, z), axis=-1).astype(float)
    return vol, xyz, np.ones(xyz.shape[:2], dtype=np.int8)


class NativeHistogram(unittest.TestCase):
    def test_exact_bins_and_threshold_for_sparse_dense_and_strided_volumes(self):
        from unittest.mock import patch
        import sys

        rng = np.random.default_rng(40027)
        # One entire 128-cube is empty. Other blocks mix real zero intensities,
        # a constant plateau, and all 256 possible grey values.
        sparse = np.zeros((133, 132, 134), dtype=np.uint8)
        sparse[128:, 1:16, :64] = rng.integers(0, 256, (5, 15, 64), dtype=np.uint8)
        sparse[4:16, 128:, 128:] = 171
        sparse[12, 128:, :64] = np.arange(256, dtype=np.uint8).reshape(4, 64)
        dense = rng.integers(0, 256, (43, 37, 25), dtype=np.uint8)
        cases = (sparse, np.asfortranarray(dense), sparse[::-2, 3::2, ::-4],
                 dense.transpose(1, 2, 0), np.zeros((4, 3, 7), np.uint8),
                 np.full((4, 3, 7), 255, np.uint8))
        for volume in cases:
            expected = np.bincount(volume.ravel(), minlength=256)
            nz = expected.copy()
            nz[0] = 0
            p = nz / max(1, int(nz.sum()))
            w = np.cumsum(p)
            m = np.cumsum(p*np.arange(256))
            with np.errstate(invalid="ignore", divide="ignore"):
                score = (m[-1]*w - m)**2 / (w*(1-w))
            threshold = float(np.nanargmax(np.nan_to_num(score, nan=-1.0)))
            with self.subTest(shape=volume.shape, strides=volume.strides):
                np.testing.assert_array_equal(_native_histogram(volume), expected)
                self.assertEqual(otsu_nonzero(volume), threshold)
                with patch.dict(sys.modules, {"PIL": None}):
                    np.testing.assert_array_equal(_native_histogram(volume), expected)
                    self.assertEqual(otsu_nonzero(volume), threshold)


    def test_multiblock_uint8_counts_with_trailing_bytes_and_strided_views(self):
        rng = np.random.default_rng(2346)
        crop = np.zeros((194, 251, 267), np.uint8)
        crop[::3, 52:91, 7:253] = rng.integers(256, size=crop[::3, 52:91, 7:253].shape, dtype=np.uint8)
        for view in (crop, crop[:, ::-1, ::2]):
            expected = np.bincount(view.ravel(), minlength=256)
            for _ in range(2):
                np.testing.assert_array_equal(_native_histogram(view), expected)


    def test_exact_counts_on_pitched_native_bands_and_numpy_fallback(self):
        from unittest.mock import patch
        import sys
        from lasagna import ct_material_guard as material

        # 255 is present only outside the ROI. Accidentally using the compact
        # width as row pitch will read those canaries after the first row.
        rng = np.random.default_rng(6862)
        parent = np.full((53, 224, 256), 255, np.uint8)
        roi = parent[4:-3, 7:-9, 11:-6]
        roi[:] = rng.integers(0, 255, roi.shape, dtype=np.uint8)
        roi[:, 30:70, 16:80] = 0
        expected = np.bincount(roi.ravel(), minlength=256)
        self.assertEqual(expected[255], 0)
        seen = []

        def pitched_counter(band):
            # This also runs on Linux, where Accelerate is unavailable.
            self.assertTrue(np.shares_memory(band, roi))
            self.assertEqual(band.shape[1], roi.shape[-1])
            self.assertEqual(band.strides, roi.strides[1:])
            seen.append(band.shape[0])
            return np.bincount(band.ravel(), minlength=256)

        with patch.object(material, "_vimage_counter", return_value=pitched_counter):
            np.testing.assert_array_equal(material._native_histogram(roi), expected)
        self.assertEqual(sum(seen), roi.shape[0] * roi.shape[1])
        with patch.object(material, "_vimage_counter", return_value=None), patch.dict(sys.modules, {"PIL": None}):
            for view in (roi, roi[::-1, ::-1, ::-1], roi.transpose(1, 2, 0)):
                np.testing.assert_array_equal(material._native_histogram(view), expected)

    def test_actual_apple_planar8_counts_padding_and_unusual_strides(self):
        from lasagna import ct_material_guard as material

        counter = material._vimage_counter()
        if counter is None:
            self.skipTest("Apple Accelerate Planar8 is unavailable")
        rng = np.random.default_rng(41027)
        plane = np.full((257, 263), 255, np.uint8)
        view = plane[1:-2, 7:-3]
        view[:] = rng.integers(0, 255, view.shape, dtype=np.uint8)
        for image in (view, view[::-1], view[:, ::-1], view[4:5], view.T):
            expected = np.bincount(image.ravel(), minlength=256)
            np.testing.assert_array_equal(counter(image), expected)


class PhysicalEvidence(unittest.TestCase):
    def test_rounding_after_actual_export_and_short_relocation(self):
        vol, xyz, state = sheet()
        xyz[2, 2, 0] = 5.005
        xyz[2, 3, 0] = 5.007
        xyz[0, 0] = (0, 0, 0)
        state[0, 0] = 0
        out, new_state, diag = secure_material(xyz, state, vol, np.zeros(3), 79)
        self.assertEqual(otsu_nonzero(vol), 80)
        self.assertEqual(diag["dark_uint8_before"], 2)
        self.assertEqual(diag["dark_uint8_after"], 0)
        self.assertEqual(diag["reseated_by_radius_vox"]["0.125"], 2)
        np.testing.assert_array_equal(new_state, state)
        np.testing.assert_allclose(out[2, 2:4, 0], (5.130, 5.132), atol=1e-5)
        other = np.ones(state.shape, bool)
        other[2, 2:4] = False
        np.testing.assert_array_equal(out[other], xyz[other])
        self.assertEqual(xyz[2, 2, 0], 5.005)

    def test_exact_interpolated_path_cannot_cross_a_darker_gap(self):
        vol = np.full((9, 9, 10), 80, dtype=np.uint8)
        vol[..., 4] = 2
        vol[..., 5:] = 180
        p = np.array([[[3.0, 4.0, 4.0]]])
        xyz, state, d = secure_material(p, [[1]], vol, np.zeros(3), 100.0)
        self.assertEqual(d["withheld_material"], 1)
        np.testing.assert_array_equal(state, [[0]])
        np.testing.assert_array_equal(xyz, p)

    def test_exact_roi_and_scan_bounds(self):
        vol, xyz, state = sheet()
        xyz[0, 0, 0] = 12
        xyz[1, 1, 0] = 5.0
        # At 5.0 the point is inside the ROI. The brighter direction is outside.
        roi = ((0., 0., 0.), (5.001, 10., 10.))
        new_xyz, state_out, diag = secure_material(xyz, state, vol, np.zeros(3), 80, roi=roi)
        self.assertFalse(state_out.any())
        self.assertEqual(diag["invalid_support_or_roi"], 24)
        self.assertEqual(diag["withheld_material"], 1)
        np.testing.assert_array_equal(xyz, new_xyz)

    def test_padding_changes_neither_threshold_nor_evidence(self):
        origin = np.array([1000.0, 2310.0, 410.0])
        roi = origin + np.array([[8.25, 8.5, 8.25], [17.1, 17.1, 17.25]])
        vol1 = np.full((30, 30, 30), 10, np.uint8)
        vol1[:15] = 45
        vol2 = np.full_like(vol1, 220)
        vol2[:15] = 165
        for vol in (vol1, vol2):
            vol[9:18, 9:18, 9:13] = 80
            vol[9:18, 9:18, 13:18] = 120
        self.assertNotEqual(otsu_nonzero(vol1), otsu_nonzero(vol2))
        y, z = np.mgrid[10:15, 10:15]
        xyz = np.stack((np.full_like(y, 13), y, z), axis=-1).astype(float)
        xyz[2, 2, 0] = 12.005
        xyz += origin
        state = np.ones(y.shape, np.int8)
        result1 = secure_material(xyz, state, vol1, origin, 79, roi=roi)
        result2 = secure_material(xyz, state, vol2, origin, 79, roi=roi)
        np.testing.assert_array_equal(result1[0], result2[0])
        np.testing.assert_array_equal(result1[1], result2[1])
        self.assertEqual(result1[2], result2[2])
        self.assertEqual(result1[2]["paper_threshold_uint8"], 80.)
        self.assertEqual(result1[2]["reseated_by_radius_vox"]["0.125"], 1)

    def test_subvoxel_roi_contains_no_native_threshold_population(self):
        vol, _, _ = sheet()
        xyz = np.array([[[5.25, 4.0, 4.0]]])
        _, state, evidence = secure_material(
            xyz, [[1]], vol, np.zeros(3), 79, roi=((5.20, 3., 3.), (5.40, 5., 5.)))
        self.assertEqual(state[0, 0], 0)
        self.assertIsNone(evidence["paper_threshold_uint8"])
        self.assertEqual(evidence["invalid_support_or_roi"], 0)
        self.assertEqual(evidence["withheld_no_threshold"], 1)

    def test_existing_long_edge_cannot_lengthen(self):
        base = np.array([[[1., 1., 1.], [10., 1., 1.]]])
        proposals = np.array([[[0.9, 1., 1.], [1.4, 1., 1.]]])
        ok = _geometry_ok(base, base, np.ones((1, 2), bool), np.array([0]), np.array([0]), proposals)
        np.testing.assert_array_equal(ok, [[False, True]])

    def test_no_face_reversal_under_diagonal_neighbours(self):
        base = np.array([[[0., 0., 0.], [0., 1., 0.]], [[1., 0., 0.], [1., 1., 0.]]])
        proposals = np.array([[[0.70, 0.70, 0.], [0.15, 0.15, 0.]]])
        ok = _geometry_ok(base, base, np.ones((2, 2), bool), np.array([0]), np.array([0]), proposals)
        np.testing.assert_array_equal(ok, [[False, True]])

    def test_no_material_in_a_uniform_dark_scan(self):
        vol = np.zeros((3, 3, 3), dtype=np.uint8)
        xyz = np.ones((1, 1, 3))
        _, state, diag = secure_material(xyz, [[2]], vol, np.zeros(3), 0)
        self.assertEqual(0, diag["final_delivered"])
        np.testing.assert_array_equal(state, [[0]])


if __name__ == "__main__":
    unittest.main()
