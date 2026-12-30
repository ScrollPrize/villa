"""Tests for the measurement harness. All numbers below are SYNTHETIC and
hand-computable; they test arithmetic and honest edge-case handling, not
any real cube result."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from sheetkeeper_harness.harness import (
    ARM_BASELINE_A,
    ARM_BASELINE_B,
    ARM_SHEETKEEPER,
    CubeRecord,
    ProtocolConfig,
    aggregate_arm,
    audit_to_json,
    build_audit,
    compare_rates,
    load_records_json,
    main,
    render_text,
)

ROOT = Path(__file__).resolve().parent.parent


def synthetic_records():
    """2 invented cubes x 3 arms.

    Baseline A: 10/5=2.0, 4/2=2.0  -> area-weighted 14/7=2.0, mean 2.0
    Baseline B: 6/5=1.2, 3/3=1.0   -> area-weighted 9/8=1.125, mean 1.1
    SheetKeeper: 2/4=0.5, 1/2=0.5  -> area-weighted 3/6=0.5, mean 0.5
    SK vs A reduction: (2.0-0.5)/2.0 = 75%
    SK vs B reduction: (1.125-0.5)/1.125 = 55.555...%
    B vs A reduction:  (2.0-1.125)/2.0 = 43.75%
    """
    return [
        CubeRecord("synthetic-cube-01", ARM_BASELINE_A, 10, 5.0),
        CubeRecord("synthetic-cube-02", ARM_BASELINE_A, 4, 2.0),
        CubeRecord("synthetic-cube-01", ARM_BASELINE_B, 6, 5.0),
        CubeRecord("synthetic-cube-02", ARM_BASELINE_B, 3, 3.0),
        CubeRecord("synthetic-cube-01", ARM_SHEETKEEPER, 2, 4.0,
                   frozen_count=6, reconnected_count=2, still_human_count=1),
        CubeRecord("synthetic-cube-02", ARM_SHEETKEEPER, 1, 2.0,
                   frozen_count=3, reconnected_count=1, still_human_count=0),
    ]


class TestPerCubeRate(unittest.TestCase):
    def test_rate_defined(self):
        self.assertEqual(CubeRecord("c1", ARM_SHEETKEEPER, 2, 4.0).rate, 0.5)

    def test_zero_interventions_positive_area_is_genuine_zero(self):
        r = CubeRecord("c1", ARM_SHEETKEEPER, 0, 4.0)
        self.assertEqual(r.rate, 0.0)
        self.assertEqual(r.rate_status, "defined_zero_interventions")

    def test_zero_area_with_interventions_is_undefined_not_inf(self):
        r = CubeRecord("c1", ARM_SHEETKEEPER, 3, 0.0)
        self.assertIsNone(r.rate)
        self.assertEqual(r.rate_status, "undefined_zero_verified_area_with_interventions")

    def test_zero_area_zero_interventions_is_undefined_not_zero(self):
        r = CubeRecord("c1", ARM_SHEETKEEPER, 0, 0.0)
        self.assertIsNone(r.rate)
        self.assertEqual(r.rate_status, "undefined_no_verified_area_no_interventions")


class TestValidation(unittest.TestCase):
    def test_negative_interventions_rejected(self):
        with self.assertRaises(ValueError):
            CubeRecord("c1", ARM_SHEETKEEPER, -1, 1.0)

    def test_negative_area_rejected(self):
        with self.assertRaises(ValueError):
            CubeRecord("c1", ARM_SHEETKEEPER, 1, -0.5)

    def test_nan_and_inf_area_rejected(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                CubeRecord("c1", ARM_SHEETKEEPER, 1, bad)

    def test_bool_is_not_an_int_count(self):
        with self.assertRaises(ValueError):
            CubeRecord("c1", ARM_SHEETKEEPER, True, 1.0)

    def test_float_interventions_rejected(self):
        with self.assertRaises(ValueError):
            CubeRecord("c1", ARM_SHEETKEEPER, 1.5, 1.0)

    def test_empty_cube_id_rejected(self):
        with self.assertRaises(ValueError):
            CubeRecord("  ", ARM_SHEETKEEPER, 1, 1.0)

    def test_unknown_field_in_mapping_rejected_loudly(self):
        with self.assertRaises(ValueError):
            CubeRecord.from_mapping({
                "cube_id": "c1", "arm": ARM_SHEETKEEPER, "interventions": 1,
                "verified_correct_area_cm2": 1.0, "interventons": 2,  # typo
            })

    def test_missing_required_field_rejected(self):
        with self.assertRaises(ValueError):
            CubeRecord.from_mapping({"cube_id": "c1", "arm": ARM_SHEETKEEPER})

    def test_duplicate_arm_cube_rejected(self):
        recs = [CubeRecord("c1", ARM_SHEETKEEPER, 1, 1.0),
                CubeRecord("c1", ARM_SHEETKEEPER, 2, 1.0)]
        with self.assertRaises(ValueError):
            build_audit(recs)

    def test_declared_partition_mismatch_rejected(self):
        recs = [CubeRecord("c1", ARM_SHEETKEEPER, 1, 1.0, frozen_count=1,
                           reconnected_count=1, still_human_count=1,
                           total_regions=99, partition_declared=True)]
        with self.assertRaises(ValueError):
            build_audit(recs)

    def test_declared_partition_match_accepted(self):
        recs = [CubeRecord("c1", ARM_SHEETKEEPER, 1, 1.0, frozen_count=1,
                           reconnected_count=1, still_human_count=1,
                           total_regions=3, partition_declared=True)]
        audit = build_audit(recs, data_provenance="synthetic test")
        self.assertEqual(audit["aggregates_by_arm"][ARM_SHEETKEEPER]["total_frozen_count"], 1)

    def test_empty_records_rejected(self):
        with self.assertRaises(ValueError):
            build_audit([])

    def test_protocol_config_threshold_bounds(self):
        ProtocolConfig(agreement_threshold=1.0)
        for bad in (0.0, -0.1, 1.01, math.nan):
            with self.assertRaises(ValueError):
                ProtocolConfig(agreement_threshold=bad)

    def test_protocol_config_headline_is_area_weighted(self):
        with self.assertRaises(ValueError):
            ProtocolConfig(headline_aggregate="mean_of_rates")

    def test_protocol_config_min_region_at_least_one(self):
        with self.assertRaises(ValueError):
            ProtocolConfig(min_region_elements=0)


class TestAggregate(unittest.TestCase):
    def test_area_weighted_and_mean_synthetic(self):
        audit = build_audit(synthetic_records(), data_provenance="synthetic test")
        aggs = audit["aggregates_by_arm"]
        self.assertEqual(aggs[ARM_BASELINE_A]["area_weighted_interventions_per_cm2"], 2.0)
        self.assertEqual(aggs[ARM_BASELINE_A]["mean_per_cube_interventions_per_cm2"], 2.0)
        self.assertAlmostEqual(
            aggs[ARM_BASELINE_B]["area_weighted_interventions_per_cm2"], 1.125)
        self.assertAlmostEqual(
            aggs[ARM_BASELINE_B]["mean_per_cube_interventions_per_cm2"], 1.1)
        self.assertEqual(aggs[ARM_SHEETKEEPER]["area_weighted_interventions_per_cm2"], 0.5)
        self.assertEqual(aggs[ARM_SHEETKEEPER]["mean_per_cube_interventions_per_cm2"], 0.5)
        self.assertEqual(aggs[ARM_SHEETKEEPER]["total_interventions"], 3)
        self.assertEqual(aggs[ARM_SHEETKEEPER]["total_verified_correct_area_cm2"], 6.0)
        self.assertEqual(aggs[ARM_SHEETKEEPER]["total_frozen_count"], 9)
        self.assertEqual(aggs[ARM_SHEETKEEPER]["total_reconnected_count"], 3)
        self.assertEqual(aggs[ARM_SHEETKEEPER]["total_still_human_count"], 1)

    def test_area_weighted_differs_from_mean_when_areas_differ(self):
        # 1 intervention on 100 cm2 (0.01) + 10 on 1 cm2 (10.0):
        # area-weighted = 11/101 ~= 0.1089; mean-of-rates = 5.005.
        recs = [CubeRecord("big", ARM_SHEETKEEPER, 1, 100.0),
                CubeRecord("small", ARM_SHEETKEEPER, 10, 1.0)]
        agg = aggregate_arm(recs)
        self.assertAlmostEqual(agg["area_weighted_interventions_per_cm2"], 11 / 101)
        self.assertAlmostEqual(agg["mean_per_cube_interventions_per_cm2"], 5.005)

    def test_zero_area_cube_counts_in_aggregate_but_not_mean(self):
        recs = [CubeRecord("ok", ARM_SHEETKEEPER, 2, 4.0),
                CubeRecord("zero-area", ARM_SHEETKEEPER, 5, 0.0)]
        agg = aggregate_arm(recs)
        # Interventions from the zero-area cube stay in the numerator.
        self.assertEqual(agg["area_weighted_interventions_per_cm2"], 7 / 4)
        self.assertEqual(agg["mean_per_cube_interventions_per_cm2"], 0.5)
        self.assertEqual(agg["n_cubes_rate_undefined"], 1)
        self.assertEqual(agg["undefined_rate_cube_ids"], ["zero-area"])

    def test_all_zero_area_arm_rate_undefined(self):
        agg = aggregate_arm([CubeRecord("c1", ARM_SHEETKEEPER, 2, 0.0),
                             CubeRecord("c2", ARM_SHEETKEEPER, 0, 0.0)])
        self.assertIsNone(agg["area_weighted_interventions_per_cm2"])
        self.assertIsNone(agg["mean_per_cube_interventions_per_cm2"])
        self.assertIsNone(agg["median_per_cube_interventions_per_cm2"])

    def test_mixed_arms_rejected_by_aggregate_arm(self):
        with self.assertRaises(ValueError):
            aggregate_arm([CubeRecord("c1", ARM_SHEETKEEPER, 1, 1.0),
                           CubeRecord("c1", ARM_BASELINE_A, 1, 1.0)])


class TestCompareRates(unittest.TestCase):
    def test_reduction_synthetic(self):
        c = compare_rates(0.5, 2.0)
        self.assertEqual(c["status"], "defined")
        self.assertEqual(c["reduction_fraction"], 0.75)
        self.assertEqual(c["reduction_percent"], 75.0)
        self.assertEqual(c["ratio_treatment_over_baseline"], 0.25)
        self.assertEqual(c["absolute_difference_baseline_minus_treatment"], 1.5)

    def test_negative_reduction_not_clipped(self):
        c = compare_rates(3.0, 2.0)
        self.assertEqual(c["reduction_percent"], -50.0)

    def test_zero_baseline_reduction_undefined(self):
        c = compare_rates(0.0, 0.0)
        self.assertEqual(c["status"], "undefined_zero_baseline_rate")
        self.assertIsNone(c["reduction_percent"])
        self.assertEqual(c["absolute_difference_baseline_minus_treatment"], 0.0)

    def test_undefined_rate_reduction_undefined(self):
        for treatment, baseline in ((None, 2.0), (0.5, None), (None, None)):
            c = compare_rates(treatment, baseline)
            self.assertEqual(c["status"], "undefined_rate")
            self.assertIsNone(c["reduction_percent"])
            self.assertIsNone(c["absolute_difference_baseline_minus_treatment"])


class TestAuditEmission(unittest.TestCase):
    def test_three_arm_comparisons_synthetic(self):
        audit = build_audit(synthetic_records(), data_provenance="synthetic test")
        comp = audit["comparisons_area_weighted"]
        self.assertAlmostEqual(
            comp[f"sheetkeeper_vs_{ARM_BASELINE_A}"]["reduction_percent"], 75.0)
        self.assertAlmostEqual(
            comp[f"sheetkeeper_vs_{ARM_BASELINE_B}"]["reduction_percent"],
            100.0 * (1.125 - 0.5) / 1.125)
        self.assertAlmostEqual(
            comp[f"{ARM_BASELINE_B}_vs_{ARM_BASELINE_A}"]["reduction_percent"], 43.75)
        self.assertTrue(
            audit["cube_set_check"]["cube_sets_identical_across_canonical_arms"])
        self.assertEqual(audit["warnings"], [])

    def test_scope_states_bias_not_applied(self):
        audit = build_audit(synthetic_records(), data_provenance="synthetic test")
        self.assertFalse(audit["scope"]["bias_applied"])
        self.assertIn("v0.2", audit["scope"]["bias_note"])

    def test_mismatched_cube_sets_warn(self):
        recs = [CubeRecord("c1", ARM_SHEETKEEPER, 1, 1.0),
                CubeRecord("c2", ARM_BASELINE_A, 2, 1.0)]
        audit = build_audit(recs, data_provenance="synthetic test")
        self.assertFalse(
            audit["cube_set_check"]["cube_sets_identical_across_canonical_arms"])
        self.assertTrue(any("NOT" in w and "like-for-like" in w
                            for w in audit["warnings"]))

    def test_missing_arm_warns_and_no_comparison_invented(self):
        audit = build_audit([CubeRecord("c1", ARM_SHEETKEEPER, 1, 2.0)],
                            data_provenance="synthetic test")
        self.assertEqual(audit["comparisons_area_weighted"], {})
        self.assertTrue(any("absent" in w for w in audit["warnings"]))

    def test_noncanonical_arm_kept_but_warned(self):
        recs = synthetic_records() + [CubeRecord("synthetic-cube-01", "mystery", 1, 1.0)]
        audit = build_audit(recs, data_provenance="synthetic test")
        self.assertIn("mystery", audit["aggregates_by_arm"])
        self.assertTrue(any("non-canonical" in w for w in audit["warnings"]))

    def test_json_round_trip_and_no_nan(self):
        recs = synthetic_records() + [CubeRecord("synthetic-cube-03", ARM_SHEETKEEPER, 1, 0.0)]
        audit = build_audit(recs, data_provenance="synthetic test")
        text = audit_to_json(audit)
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)
        parsed = json.loads(text)
        zero = [r for r in parsed["per_cube"] if r["cube_id"] == "synthetic-cube-03"][0]
        self.assertIsNone(zero["interventions_per_cm2"])

    def test_text_rendering_contains_headline_and_undefined(self):
        recs = synthetic_records() + [CubeRecord("synthetic-cube-03", ARM_SHEETKEEPER, 1, 0.0)]
        audit = build_audit(recs, data_provenance="synthetic test")
        text = render_text(audit)
        self.assertIn("area_weighted_per_cm2=", text)
        self.assertIn("undefined", text)
        self.assertIn("bias_applied=false", text)
        self.assertIn("sheetkeeper_vs_baseline_a_manual", text)

    def test_load_records_json_shapes(self):
        records, meta = load_records_json(json.dumps([
            {"cube_id": "c1", "arm": ARM_SHEETKEEPER, "interventions": 1,
             "verified_correct_area_cm2": 2.0}]))
        self.assertEqual(len(records), 1)
        self.assertEqual(meta, {})
        records, meta = load_records_json(json.dumps({
            "run_id": "r1", "records": [
                {"cube_id": "c1", "arm": ARM_SHEETKEEPER, "interventions": 1,
                 "verified_correct_area_cm2": 2.0}]}))
        self.assertEqual(meta["run_id"], "r1")
        with self.assertRaises(ValueError):
            load_records_json(json.dumps({"no_records": []}))

    def test_synthetic_example_file_matches_hand_computation(self):
        path = ROOT / "examples" / "synthetic_records.json"
        records, meta = load_records_json(path.read_text(encoding="utf-8"))
        self.assertIn("SYNTHETIC", meta["data_provenance"])
        audit = build_audit(records, data_provenance=meta["data_provenance"])
        comp = audit["comparisons_area_weighted"]
        self.assertAlmostEqual(
            comp[f"sheetkeeper_vs_{ARM_BASELINE_A}"]["reduction_percent"], 75.0)
        self.assertAlmostEqual(
            comp[f"sheetkeeper_vs_{ARM_BASELINE_B}"]["reduction_percent"],
            100.0 * 0.625 / 1.125)

    def test_cli_writes_json_and_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = ROOT / "examples" / "synthetic_records.json"
            json_out = Path(tmp) / "audit.json"
            text_out = Path(tmp) / "audit.txt"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = main([str(src), "--json-out", str(json_out),
                           "--text-out", str(text_out)])
            self.assertEqual(rc, 0)
            audit = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(audit["run_id"], "synthetic-example-001")
            self.assertIn("SYNTHETIC", audit["data_provenance"])
            self.assertIn("SheetKeeper measurement audit",
                          text_out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
