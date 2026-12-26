"""Regression tests for both paths in the patched TIFXYZ mapper."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from vesuvius.tifxyz_label_transfer.core import Surface, SurfaceMapper


class TestStreamProjection(unittest.TestCase):
    def test_same_coordinates(self):
        rng = np.random.default_rng(17)
        y, x = np.indices((17, 21), dtype=float)
        z = 12 + np.sin(x)
        x[:, 2] = x[:, 1]
        z[:, 2] = z[:, 1]  # zero-length edges
        valid = rng.random(x.shape) > 0.1
        source = Surface(x, y, z, valid=valid)
        points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        query = np.vstack((points, points + rng.normal(size=points.shape), [200, 200, 200]))
        affine = np.eye(4)
        affine[:3, 3] = [0.25, -0.125, 0.375]
        for index in ("grid", "kdtree"):
            for k in (1, 8, 32, 33):
                mapper = SurfaceMapper(source, affine=affine, nearest_vertices=k,
                                       vertex_index=index, index_max_distance=1.5)
                for sample in (query, query[:0]):
                    with self.subTest(index=index, k=k, n=len(sample)):
                        with patch.dict(os.environ, VESUVIUS_STREAM_PROJECTION="0"):
                            expected = mapper.locate(sample, 1.5, 1)
                        with patch.dict(os.environ, VESUVIUS_STREAM_PROJECTION="1"):
                            actual = mapper.locate(sample, 1.5, 1)
                        for a, b in zip(actual, expected):
                            np.testing.assert_array_equal(a, b)

    def test_threads_and_ties(self):
        y, x = np.indices((21, 23), dtype=float)
        x = np.abs(x - 11)
        surface = Surface(x, y, np.full_like(x, 2.0))
        mapper = SurfaceMapper(surface)
        with patch.dict(os.environ, VESUVIUS_STREAM_PROJECTION="0"):
            ref = mapper.build_target_uv_map(surface, 1.0, workers=1)
        with patch.dict(os.environ, VESUVIUS_STREAM_PROJECTION="1"):
            test = mapper.build_target_uv_map(surface, 1.0, query_batch_size=47, workers=2)
        for a, b in zip(ref, test):
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
