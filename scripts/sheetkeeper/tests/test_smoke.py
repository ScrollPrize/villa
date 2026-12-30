"""End-to-end smoke test on a tiny synthetic tifxyz (real format):
a smooth sheet with a 3-wide stripe gap the pipeline must bridge."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _fixtures import make_sheet

from sheetkeeper.core.orchestrator import SheetKeeper


class TestSmoke(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            path, xyz, valid = make_sheet(Path(td) / "sheet_2.4um", H=30, W=40,
                                          gap_cols=(18, 21))
            out = Path(td) / "proposal"
            sk = SheetKeeper(path, decisions_path=Path(td) / "decisions.jsonl")
            seed = tuple(float(v) for v in xyz[15, 5])
            result = sk.run(seed, reviewed_center=seed, out_dir=out)
            self.assertIn("intervention_count", result)
            self.assertGreaterEqual(result["intervention_count"], 0)
            self.assertIsNotNone(result["pre_accepted_area_cm2"])
            self.assertGreater(result["pre_accepted_area_cm2"], 0)
            self.assertFalse(result["bias_applied"])
            self.assertIsNone(result["bias_version"])
            self.assertIsNone(result["harness"]["verified_area_cm2"])
            self.assertIsNone(result["harness"]["interventions_per_cm2"])
            self.assertTrue((out / "proposal.json").exists())
            self.assertTrue((out / "audit.txt").exists())
            # the gap was bridged by the real stripe repair in at least the
            # no-prior hypotheses: grown input had 30*3 invalid vertices there
            grown_invalid = int((result["agreement"]["vertices_valid_any"]))
            self.assertGreater(grown_invalid, int(valid.sum()))
            # decision log carries the bias stamps
            sk.record_decision({"region_id": "smoke"}, "accept")
            rec = json.loads((Path(td) / "decisions.jsonl").read_text().strip())
            self.assertFalse(rec["bias_applied"])
            self.assertIsNone(rec["bias_version"])


if __name__ == "__main__":
    unittest.main()
