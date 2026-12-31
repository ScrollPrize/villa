"""Topology-prior tests.

The acceptance set is Knights' fixture suite (harness/TOPOLOGY_FIXTURES.md,
PR #173): every named fixture is run through SheetKeeper's own
TopologyPrior.check_path and must produce his expected verdict, violation
indices, and boundary indices. Plus SheetIndex scoring/fitting tests.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # for _fixtures; `sheetkeeper` itself resolves via the checkout layout (see tests/run_all.py)

import numpy as np

from sheetkeeper.core.topology import SheetIndex, TopologyPrior
from sheetkeeper.harness.sheetkeeper_harness.topology import all_fixtures


class TestKnightsFixtures(unittest.TestCase):
    def test_all_knights_fixtures(self):
        for fx in all_fixtures():
            with self.subTest(fixture=fx["name"]):
                chk = TopologyPrior.check_path(fx["positions"], fx["windings"])
                expected_accepted = fx["expected_accepted"]
                self.assertEqual(chk["accepted"], expected_accepted, fx["name"])
                if expected_accepted:
                    self.assertEqual(chk["verdict"], "accept", fx["name"])
                else:
                    self.assertEqual(chk["verdict"], "reject", fx["name"])
                viol_idx = [v["index"] for v in chk["violations"]]
                self.assertEqual(viol_idx, fx["expected_violation_indices"], fx["name"])
                if "expected_boundary_indices" in fx:
                    bnd_idx = [b["index"] for b in chk["boundary_steps"]]
                    self.assertEqual(bnd_idx, fx["expected_boundary_indices"], fx["name"])

    def test_sharp_turn_labelled_not_rejected(self):
        fx = [f for f in all_fixtures() if f["name"] == "synthetic_legitimate_sharp_turn"][0]
        chk = TopologyPrior.check_path(fx["positions"], fx["windings"])
        self.assertTrue(chk["accepted"])
        self.assertGreaterEqual(len(chk["sharp_turns"]), 1)
        self.assertGreaterEqual(chk["sharp_turns"][0]["turning_angle_degrees"], 120.0)


class TestCheckPathSemantics(unittest.TestCase):
    def test_vacuous_paths(self):
        for pts, ws in ([], []), ([(1.0, 2.0, 3.0)], [0]):
            chk = TopologyPrior.check_path(pts, ws)
            self.assertEqual(chk["verdict"], "insufficient_evidence")
            self.assertTrue(chk["insufficient_evidence"])
            self.assertTrue(chk["accepted"])  # vacuous acceptance, flagged (Knights)

    def test_two_point_boundary_and_jump(self):
        chk = TopologyPrior.check_path([(0.0, 0.0), (1.0, 0.0)], [0, 1])
        self.assertEqual(chk["verdict"], "accept")
        self.assertEqual([b["index"] for b in chk["boundary_steps"]], [1])
        chk = TopologyPrior.check_path([(0.0, 0.0), (1.0, 0.0)], [0, 2])
        self.assertEqual(chk["verdict"], "reject")

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):  # bool winding
            TopologyPrior.check_path([(0.0, 0.0), (1.0, 0.0)], [0, True])
        with self.assertRaises(ValueError):  # float winding
            TopologyPrior.check_path([(0.0, 0.0), (1.0, 0.0)], [0, 1.0])
        with self.assertRaises(ValueError):  # non-finite position
            TopologyPrior.check_path([(0.0, 0.0), (float("nan"), 0.0)], [0, 1])
        with self.assertRaises(ValueError):  # length mismatch
            TopologyPrior.check_path([(0.0, 0.0)], [0, 1])
        with self.assertRaises(ValueError):  # missing windings
            TopologyPrior.check_path([(0.0, 0.0), (1.0, 0.0)], None)


class TestSheetIndex(unittest.TestCase):
    def test_score_bands(self):
        # field-based index: 1x30 grid, points at x = 100*c, winding
        # field 0 on cols 0-9, 1 on cols 10-19, 2 on cols 20-29
        import numpy as np
        field = np.array([[0.0] * 10 + [1.0] * 10 + [2.0] * 10])
        valid = np.ones((1, 30), bool)
        points = np.array([[100.0 * c, 0.0, 0.0] for c in range(30)])
        idx = SheetIndex(winding_field=field, valid=valid, points=points,
                         field_at_points=field[valid], seed=(0.0, 0.0, 0.0))
        self.assertEqual(idx.score((40.0, 0.0, 0.0), 0), 1.0)
        self.assertEqual(idx.score((40.0, 0.0, 0.0), 1), 0.5)
        self.assertEqual(idx.score((40.0, 0.0, 0.0), 3), 0.0)
        self.assertEqual(idx.score((1040.0, 0.0, 0.0), 1), 1.0)
        self.assertEqual(idx.score((1040.0, 0.0, 0.0), 2), 0.5)
        self.assertEqual(idx.score((2040.0, 0.0, 0.0), 0), 0.0)

    def test_fit_from_single_sheet_mesh(self):
        from _fixtures import make_sheet
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            path, xyz, valid = make_sheet(Path(td) / "sheet_2.4um", H=25, W=30)
            prior = TopologyPrior()
            idx = prior.fit_or_load(path, tuple(float(v) for v in xyz[0, 0]))
            self.assertEqual(idx.n_vertices, 25 * 30)
            # a single sheet has layer index 0 everywhere — a property of the data
            self.assertEqual(idx.winding_histogram, {0: 25 * 30})
            self.assertTrue(all(round(float(w)) == 0 for w in idx.field_at_points))
            self.assertEqual(idx.expected_winding_at(tuple(float(v) for v in xyz[10, 10])), 0)


if __name__ == "__main__":
    unittest.main()
