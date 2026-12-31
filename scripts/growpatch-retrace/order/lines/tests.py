"""Synthetic tests of paired survey geometry, routing into scoring and decisions."""

import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import trial as t, grade as g, audit


class LineTests(unittest.TestCase):
    def setUp(self):
        self.line = np.column_stack(
            (
                np.linspace(1000, 2400, 1401),
                np.full(1401, 1575.0),
                np.full(1401, 3000.0),
            )
        )
        self.arc = np.arange(1401, dtype=float)

    def test_fixed_positions(self):
        for line in t.NAMES:
            for h in (0, 1):
                i = t.place(line, h, 10000)
                self.assertTrue(1500 + 5000 * h <= i < 3500 + 5000 * h)
        self.assertEqual(len(t.DISTANCES), 50)
        self.assertEqual(sorted(set(abs(t.DISTANCES))), list(range(16, 65, 2)))

    def test_registration(self):
        i, p, f, o = t.survey(1, 0, self.line, self.arc)
        self.assertTrue(((p[::-1] - o >= 64) & (p[::-1] - o <= 192)).all())
        np.testing.assert_allclose(f, [[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        np.testing.assert_allclose(p, self.line[i])

    def test_both_point_formats_and_scale(self):
        b = json.dumps(
            dict(
                line_points=[
                    (4 * q).tolist() if i % 2 else dict(position=(4 * q).tolist())
                    for i, q in enumerate(self.line)
                ]
            )
        ).encode()
        line, arc = t.decode(b)
        np.testing.assert_array_equal(line, self.line)
        np.testing.assert_array_equal(arc, self.arc)

    def test_arc_length_and_fractional_query(self):
        pt = t.at(self.line, self.arc, [36.25, 51.75])
        np.testing.assert_allclose(pt[:, 0], [1036.25, 1051.75])
        z, x = np.mgrid[0:129, 0:129]
        arr = np.stack((x, z, z + 2 * x), axis=-1).astype("f")
        out = t.interpolate(arr, np.array([[7.5, 10.25], [128, 128]]))
        np.testing.assert_allclose(out, [[7.5, 10.25, 25.25], [128, 128, 384]])
        arr[11, 8] = -1
        np.testing.assert_equal(
            t.interpolate(arr, np.array([[7.0, 10.0]])), [[-1.0] * 3]
        )

    def test_distances_and_remote(self):
        target = np.zeros((5, 3))
        preds = np.array(
            [
                [-1.0, -1.0, -1.0],
                [3.0, 0.0, 0.0],
                [7.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [21.0, 0.0, 0.0],
            ]
        )
        codes, out = g.status(preds, target, np.array([[13.0, 0.0, 0.0]]))
        self.assertEqual(out, dict(missing=1, near=1, middle=1, far=2, remote=1))
        self.assertEqual(codes.tolist(), [0, 1, 2, 3, 3])

    def test_chord_only(self):
        i, p, f, o = t.survey(35, 0, self.line, self.arc)
        altered = self.line.copy()
        altered[i + 20 :] += [0, 16, 0]
        at = np.r_[0.0, np.linalg.norm(np.diff(altered, axis=0), axis=1).cumsum()]
        _, p2, f2, o2 = t.survey(35, 0, altered, at)
        for left, right in zip((p, f, o), (p2, f2, o2)):
            np.testing.assert_array_equal(left, right)

    def test_source_order_and_counts(self):
        with tempfile.TemporaryDirectory() as td:
            raw = json.dumps(dict(line_points=(4 * self.line).tolist())).encode()
            rawct = np.zeros((256, 256, 256), np.uint8)
            with (
                patch.object(t, "get", return_value=raw),
                patch.object(t, "volume", return_value=(rawct, {})),
                patch.object(t, "compare", side_effect=t.geometry.Unsupported("mock")),
            ):
                rows = t.one(Path(td), 35, "fake", False)
            parsed, vals = t.load_pair(Path(td), 35)
            self.assertEqual(parsed, rows)
            pairs, changes = g.assess(self.line, self.arc, rows, vals)
            self.assertTrue(
                all(
                    x["near"] == 50 if x["method"] == "plane" else x["missing"] == 50
                    for x in pairs
                )
            )
            self.assertEqual(sum(x["missing_to_missing"] for x in changes), 100)

    def test_failure_when_rate_worsens(self):
        old = (10, 30, 10, 0, 0)
        self.assertFalse(audit.gate(old, (10, 0, 5, 35, 0)))
        self.assertFalse(audit.gate(old, old))
        self.assertTrue(audit.gate(old, (10, 30, 9, 1, 0)))
        self.assertFalse(audit.gate(old, (9, 40, 1, 0, 0)))


if __name__ == "__main__":
    unittest.main()
