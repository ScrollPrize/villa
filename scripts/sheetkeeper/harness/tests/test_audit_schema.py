"""Tests for the proposal / audit / decision-log schema contract."""

import copy
import unittest

from sheetkeeper_harness.audit_schema import (
    validate_audit_record,
    validate_decision_log_entry,
    validate_proposal,
)
from sheetkeeper_harness.harness import ARM_SHEETKEEPER


def valid_proposal():
    return {
        "cube_id": "synthetic-cube-01",
        "arm": ARM_SHEETKEEPER,
        "region_id": "region-abc",
        "element_count": 12,
        "element_ids_hash": "sha256:example",
        "area_cm2": 0.25,
        "agreement_score_min": 0.667,
        "agreement_score_mean": 0.8,
        "agreement_threshold": 0.9,
        "ensemble_votes": {"tool-a": "sheet-1", "tool-b": "sheet-1", "tool-c": "sheet-2"},
        "winding_min": 1,
        "winding_max": 2,
        "topology_verdict": "accepted",
        "decision": "present_to_human",
        "rank_score_area_unlocked_cm2": 0.25,
        "protocol_version": "intervention-protocol/0.1",
        "config_hash": "sha256:config-example",
    }


def valid_audit():
    return {
        "cube_id": "synthetic-cube-01",
        "arm": ARM_SHEETKEEPER,
        "interventions": 2,
        "intervention_region_ids": ["region-abc", "region-abc"],  # re-presentation
        "verified_correct_area_cm2": 4.0,
        "label_source": "synthetic labels for schema test",
        "area_scale_source": "synthetic scale for schema test",
        "n_elements_verified_correct": 100,
        "n_elements_incorrect": 3,
        "n_elements_unverified": 5,
        "frozen_count": 6,
        "reconnected_count": 2,
        "still_human_count": 1,
        "total_regions": 9,
        "agreement_threshold": 0.9,
        "protocol_version": "intervention-protocol/0.1",
        "config_hash": "sha256:config-example",
        "run_id": "synthetic-run",
        "code_version": "example",
        "input_hashes": {"cube": "sha256:example"},
    }


def valid_decision():
    return {
        "cube_id": "synthetic-cube-01",
        "region_id": "region-abc",
        "presented_rank": 1,
        "agreement_score_min": 0.667,
        "area_cm2": 0.25,
        "human_decision": "accept",
        "bias_applied": False,
        "bias_version": None,
        "protocol_version": "intervention-protocol/0.1",
        "config_hash": "sha256:config-example",
    }


class TestProposalSchema(unittest.TestCase):
    def test_valid_proposal_passes(self):
        self.assertEqual(validate_proposal(valid_proposal()), [])

    def test_missing_field_fails(self):
        p = valid_proposal()
        del p["agreement_threshold"]
        errors = validate_proposal(p)
        self.assertTrue(any("agreement_threshold" in e for e in errors))

    def test_topology_rejected_region_may_not_auto_accept(self):
        p = valid_proposal()
        p["topology_verdict"] = "rejected_winding_violation"
        p["decision"] = "auto_accept"
        errors = validate_proposal(p)
        self.assertTrue(any("auto_accept" in e for e in errors))

    def test_agreement_out_of_range_fails(self):
        p = valid_proposal()
        p["agreement_score_min"] = 1.5
        self.assertTrue(validate_proposal(p))

    def test_noncanonical_arm_fails_for_headline(self):
        p = valid_proposal()
        p["arm"] = "mystery"
        self.assertTrue(any("canonical" in e for e in validate_proposal(p)))


class TestAuditSchema(unittest.TestCase):
    def test_valid_audit_passes_including_representation(self):
        self.assertEqual(validate_audit_record(valid_audit()), [])

    def test_intervention_ids_must_match_count(self):
        a = valid_audit()
        a["interventions"] = 3  # only 2 ids listed
        errors = validate_audit_record(a)
        self.assertTrue(any("intervention_region_ids" in e for e in errors))

    def test_terminal_partition_must_sum_to_total(self):
        a = valid_audit()
        a["still_human_count"] = 2
        errors = validate_audit_record(a)
        self.assertTrue(any("total_regions" in e for e in errors))

    def test_missing_provenance_fails(self):
        a = valid_audit()
        a["label_source"] = ""
        self.assertTrue(any("label_source" in e for e in validate_audit_record(a)))


class TestDecisionLogSchema(unittest.TestCase):
    def test_valid_v01_decision_passes(self):
        self.assertEqual(validate_decision_log_entry(valid_decision()), [])

    def test_bias_applied_true_is_v01_schema_violation(self):
        d = valid_decision()
        d["bias_applied"] = True
        errors = validate_decision_log_entry(d)
        self.assertTrue(any("bias" in e and "v0.2" in e for e in errors))

    def test_bias_version_must_be_null_in_v01(self):
        d = valid_decision()
        d["bias_version"] = "bias-1"
        self.assertTrue(validate_decision_log_entry(d))

    def test_unknown_human_decision_fails(self):
        d = copy.deepcopy(valid_decision())
        d["human_decision"] = "shrug"
        self.assertTrue(validate_decision_log_entry(d))


if __name__ == "__main__":
    unittest.main()
