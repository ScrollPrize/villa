#!/usr/bin/env python3
"""Phase A regression tests for the F-06 refuse-before-launch gate (blocker 3).

The shipped executor_v2_amended.py samples resources at pre_renderer, only
journals the result, and launches via subprocess.Popen with no `passed` check;
the staged-source comparison fires only AFTER the render
(SOURCE_TREE_DRIFTED_DURING_RENDER). These tests pin the repaired behaviour of
the prelaunch gate itself:

- a failed resource sample refuses the launch (Fail with a named code);
- a staged-source hash mismatch refuses the launch;
- every refusal is written to the write-ahead refusal journal BEFORE the
  failure is raised, so the refusal is recoverable/auditable;
- a passing sample with a matching source hash lets the launch proceed.

The full cmd_render path cannot be exercised locally (it needs the pinned
AppDir / host bindings of the executing host), so launch-site wiring is
verified by code inspection: the gate call sits between the pre_renderer
sample and the Popen in cmd_render.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("executor_v2_amended", HERE / "executor_v2_amended.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

GOOD_SAMPLE = {"phase": "pre_renderer", "passed": True, "mem_available_bytes": 30_000_000_000,
               "minimum_mem_available_bytes": 4_294_967_296, "load_1m": 3.5, "maximum_load_1m": 9.0,
               "disk_free_bytes": 500_000_000_000, "minimum_disk_free_bytes": 1_755_365_376,
               "v8_matching_processes": [], "v8_open_handles": []}
BAD_SAMPLE = dict(GOOD_SAMPLE, passed=False, mem_available_bytes=100_000_000)


class PrelaunchGate(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.state_root = Path(self._tmp.name) / "state"
        self._old = ex.STATE_ROOT
        ex.STATE_ROOT = self.state_root

    def tearDown(self):
        ex.STATE_ROOT = self._old
        self._tmp.cleanup()

    def _journal_rows(self):
        p = self.state_root / "run1" / "refusal_journal.jsonl"
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text().splitlines() if line]

    def test_failed_resource_sample_refuses_and_journals(self):
        with self.assertRaises(ex.Fail) as cm:
            ex.prelaunch_gate({}, BAD_SAMPLE, "a" * 64, "a" * 64)
        self.assertEqual(cm.exception.code, "RESOURCE_GATE_FAILED_PRE_RENDERER")
        rows = self._journal_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["decision"], "REFUSED_BEFORE_LAUNCH")
        self.assertEqual(rows[0]["code"], "RESOURCE_GATE_FAILED_PRE_RENDERER")
        self.assertIn("recovery", rows[0])

    def test_source_mismatch_refuses_and_journals(self):
        with self.assertRaises(ex.Fail) as cm:
            ex.prelaunch_gate({}, GOOD_SAMPLE, "a" * 64, "b" * 64)
        self.assertEqual(cm.exception.code, "SOURCE_TREE_DRIFTED_BEFORE_RENDER")
        rows = self._journal_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["expected_source_tree_sha256"], "a" * 64)
        self.assertEqual(rows[0]["actual_source_tree_sha256"], "b" * 64)

    def test_passing_sample_and_matching_source_proceeds(self):
        self.assertTrue(ex.prelaunch_gate({}, GOOD_SAMPLE, "a" * 64, "a" * 64))
        self.assertEqual(self._journal_rows(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
