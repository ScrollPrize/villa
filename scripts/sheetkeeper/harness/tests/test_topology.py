"""Tests for the topology-prior falsification fixtures (all SYNTHETIC)."""

import unittest

from sheetkeeper_harness.topology import (
    all_fixtures,
    check_winding_path,
    evaluate_fixtures,
    fixture_boundary_step,
    fixture_sharp_turn,
    fixture_winding_jump,
)


class TestWindingRule(unittest.TestCase):
    def test_planted_winding_jump_plus2_rejected(self):
        fx = fixture_winding_jump()
        check = check_winding_path(fx["windings"], fx["positions"])
        self.assertFalse(check.accepted)
        self.assertEqual([v["index"] for v in check.violations], [3])
        self.assertEqual(check.violations[0]["delta"], 2)
        self.assertEqual(check.max_abs_delta, 2)

    def test_negative_jump_rejected(self):
        check = check_winding_path([3, 3, 0, 0])
        self.assertFalse(check.accepted)
        self.assertEqual(check.violations[0]["delta"], -3)

    def test_legitimate_sharp_turn_accepted(self):
        fx = fixture_sharp_turn()
        check = check_winding_path(fx["windings"], fx["positions"])
        self.assertTrue(check.accepted)
        self.assertEqual(check.violations, ())
        # The 180-degree reversal is labelled sharp but does not reject.
        self.assertEqual(len(check.sharp_turns), 1)
        self.assertAlmostEqual(check.sharp_turns[0]["turning_angle_degrees"], 180.0)

    def test_boundary_step_exactly_one_accepted_and_recorded(self):
        fx = fixture_boundary_step()
        check = check_winding_path(fx["windings"], fx["positions"])
        self.assertTrue(check.accepted)
        self.assertEqual(check.violations, ())
        self.assertEqual([s["index"] for s in check.boundary_steps], [2, 4])
        self.assertEqual(check.max_abs_delta, 1)

    def test_two_point_boundary_and_violation(self):
        self.assertTrue(check_winding_path([0, 1]).accepted)
        self.assertTrue(check_winding_path([1, 0]).accepted)
        self.assertFalse(check_winding_path([0, 2]).accepted)
        self.assertFalse(check_winding_path([2, 0]).accepted)

    def test_constant_winding_accepted_no_boundary(self):
        check = check_winding_path([4, 4, 4])
        self.assertTrue(check.accepted)
        self.assertEqual(check.boundary_steps, ())
        self.assertEqual(check.max_abs_delta, 0)

    def test_empty_and_singleton_vacuous_but_flagged(self):
        for windings in ([], [7]):
            check = check_winding_path(windings)
            self.assertTrue(check.accepted)
            self.assertTrue(check.insufficient_evidence)
            self.assertEqual(check.n_steps, 0)
            self.assertIsNone(check.max_abs_delta)

    def test_non_integer_winding_rejected_as_invalid_input(self):
        for bad in ([0, 1.5], [0, "1"], [0, True], [0, None]):
            with self.assertRaises(ValueError):
                check_winding_path(bad)

    def test_position_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            check_winding_path([0, 0, 0], [[0.0, 0.0]])

    def test_non_finite_position_raises(self):
        with self.assertRaises(ValueError):
            check_winding_path([0, 0], [[0.0, 0.0], [float("inf"), 0.0]])


class TestFixtureSuite(unittest.TestCase):
    def test_all_builtin_fixtures_match_expected_verdicts(self):
        summary = evaluate_fixtures(all_fixtures())
        self.assertTrue(summary["all_synthetic"])
        self.assertEqual(summary["n_fixtures"], 5)
        self.assertEqual(summary["true_reject"], 2)
        self.assertEqual(summary["missed_violation"], 0)
        self.assertEqual(summary["true_accept"], 3)
        self.assertEqual(summary["false_reject"], 0)
        self.assertEqual(summary["detection_rate_on_planted_violations"], 1.0)
        self.assertEqual(summary["false_reject_rate_on_legitimate_paths"], 0.0)
        for result in summary["results"]:
            self.assertTrue(result["correct"], result["name"])
            self.assertTrue(result["synthetic"])

    def test_rate_with_zero_denominator_is_none_not_zero(self):
        only_legitimate = [fx for fx in all_fixtures() if fx["expected_accepted"]]
        summary = evaluate_fixtures(only_legitimate)
        self.assertIsNone(summary["detection_rate_on_planted_violations"])
        self.assertEqual(summary["false_reject_rate_on_legitimate_paths"], 0.0)


if __name__ == "__main__":
    unittest.main()
