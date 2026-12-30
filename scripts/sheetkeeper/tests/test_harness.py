"""Measurement-adapter tests: the null rules and headline semantics are
Knights' harness (vendored, PR #173); these tests pin the adapter to them."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from sheetkeeper.core import measurement as M


def audit_for(records):
    return M.build_audit(records, run_id="test", data_provenance="synthetic unit test")


class TestNullRules(unittest.TestCase):
    def test_zero_verified_area_rate_is_null(self):
        a = audit_for([M.cube_record("c1", M.ARM_SHEETKEEPER, 5, 0.0)])
        agg = a["aggregates_by_arm"][M.ARM_SHEETKEEPER]
        self.assertIsNone(agg["area_weighted_interventions_per_cm2"])
        self.assertEqual(agg["total_interventions"], 5)  # interventions still counted
        self.assertEqual(a["per_cube"][0]["rate_status"],
                         "undefined_zero_verified_area_with_interventions")

    def test_zero_interventions_positive_area_is_genuine_zero(self):
        a = audit_for([M.cube_record("c1", M.ARM_SHEETKEEPER, 0, 2.0)])
        agg = a["aggregates_by_arm"][M.ARM_SHEETKEEPER]
        self.assertEqual(agg["area_weighted_interventions_per_cm2"], 0.0)

    def test_area_weighted_headline(self):
        recs = [M.cube_record("a", M.ARM_SHEETKEEPER, 10, 10.0),
                M.cube_record("b", M.ARM_SHEETKEEPER, 0, 30.0)]
        agg = audit_for(recs)["aggregates_by_arm"][M.ARM_SHEETKEEPER]
        self.assertAlmostEqual(agg["area_weighted_interventions_per_cm2"], 10 / 40)
        self.assertAlmostEqual(agg["mean_per_cube_interventions_per_cm2"], 0.5)

    def test_cube_set_mismatch_warns_and_blocks_reduction(self):
        recs = [M.cube_record("a", M.ARM_SHEETKEEPER, 1, 10.0),
                M.cube_record("b", M.ARM_BASELINE_B, 4, 10.0)]
        a = audit_for(recs)
        self.assertFalse(a["cube_set_check"]["cube_sets_identical_across_canonical_arms"])
        self.assertTrue(any("NOT" in w and "like-for-like" in w for w in a["warnings"]))

    def test_reduction_defined_on_like_for_like(self):
        recs = [M.cube_record("a", M.ARM_SHEETKEEPER, 1, 10.0),
                M.cube_record("a", M.ARM_BASELINE_B, 4, 10.0)]
        a = audit_for(recs)
        cmp_ = a["comparisons_area_weighted"][f"sheetkeeper_vs_{M.ARM_BASELINE_B}"]
        self.assertAlmostEqual(cmp_["reduction_fraction"], 0.75)

    def test_unknown_record_field_fails_loudly(self):
        with self.assertRaises(ValueError):
            M.cube_record("c1", M.ARM_SHEETKEEPER, 1, 1.0, bogus_field=3)

    def test_partition_check_enforced_only_when_declared(self):
        bad = M.cube_record("c1", M.ARM_SHEETKEEPER, 0, 1.0, frozen_count=1,
                            reconnected_count=1, still_human_count=1,
                            total_regions=99, partition_declared=True)
        with self.assertRaises(ValueError):
            audit_for([bad])
        ok = M.cube_record("c1", M.ARM_SHEETKEEPER, 0, 1.0, frozen_count=1,
                           reconnected_count=1, still_human_count=1,
                           total_regions=99, partition_declared=False)
        audit_for([ok])  # undeclared: no raise


class TestAuditSchemaValidators(unittest.TestCase):
    def test_decision_entry_bias_must_be_false(self):
        good = {"cube_id": "c", "region_id": "r", "presented_rank": 1,
                "agreement_score_min": 0.5, "area_cm2": 1.0,
                "human_decision": "accept", "bias_applied": False,
                "bias_version": None, "protocol_version": M.PROTOCOL_VERSION,
                "config_hash": "x"}
        self.assertEqual(M.validate_decision_log_entry(good), [])
        bad = dict(good, bias_applied=True)
        self.assertTrue(M.validate_decision_log_entry(bad))


if __name__ == "__main__":
    unittest.main()
