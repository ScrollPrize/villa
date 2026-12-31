"""Selection invariants independent of the fitting engine."""
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fiber_direction_samples import _cell_argmax


def reference(presence, origin, cell, threshold, begin, end):
    """Scalar oracle: one best voxel per global cell, stable C-order ties."""
    best = {}
    for index, value in enumerate(presence.flat):
        coords = tuple(np.unravel_index(index, presence.shape) + origin)
        if value < threshold or not all(b <= x < e for b, x, e in zip(begin, coords, end)):
            continue
        key = tuple(x // cell for x in coords)
        rank = (-int(value), index)
        if key not in best or rank < best[key][0]:
            best[key] = (rank, coords)
    ordered = [best[key] for key in sorted(best)]
    return (np.array([rank[1] for rank, _ in ordered], dtype=np.int64),
            np.array([coords for _, coords in ordered], dtype=np.int64).reshape(-1, 3))


class SparseCellArgmaxTest(unittest.TestCase):
    def test_selection_matches_scalar_oracle(self):
        rng = np.random.default_rng(7)
        base = rng.choice([0, 159, 160, 160, 180, 255], size=(7, 6, 5)).astype(np.uint8)
        origin = np.array([13, 4, 19], dtype=np.int64)
        cases = (base, base[::-1, ::2, :], np.zeros_like(base),
                 np.full_like(base, 160), base[:0])
        for a, cell, threshold, clipping in itertools.product(
                cases, (1, 2, 3), (0, 160, 255, 256), (False, True)):
            with self.subTest(shape=a.shape, cell=cell, threshold=threshold, clipping=clipping):
                begin = origin + ([1, 1, 0] if clipping else [0, 0, 0])
                end = origin + np.array(a.shape) - ([0, 1, 1] if clipping else [0, 0, 0])
                expected = reference(a, origin, cell, threshold, begin, end)
                actual = _cell_argmax(a, origin, cell, threshold, begin, end)
                for x, y in zip(actual, expected):
                    np.testing.assert_array_equal(x, y)
                    self.assertEqual(x.dtype, y.dtype)

    def test_no_candidate_inside_roi(self):
        a = np.full((4, 4, 4), 255, dtype=np.uint8)
        result = _cell_argmax(a, np.zeros(3, dtype=np.int64), 2, 160,
                              np.full(3, 10), np.full(3, 14))
        self.assertEqual(result[0].shape, (0,))
        self.assertEqual(result[1].shape, (0, 3))


if __name__ == "__main__":
    unittest.main()
