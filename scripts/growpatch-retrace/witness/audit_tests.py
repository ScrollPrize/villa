"""Negative and boundary controls for the published recount, standard library only."""

from pathlib import Path
import tempfile
import unittest
from . import audit as a


class Decisions(unittest.TestCase):
    @staticmethod
    def rows():
        for b, m, other, k in a.contrasts():
            yield dict(unit="cube", budget=b, method=m, control=other, metric=k,
                       delta=-2 if b == "growth" and k == "other" else 2,
                       leave_one_low=1)

    def verdict(self, **edits):
        rows = list(self.rows())
        for row in rows:
            tag = "_".join(row[k] for k in ("budget", "method", "control", "metric"))
            row.update(edits.get(tag, {}))
        return a.decision(rows)

    def test_positive(self):
        self.assertTrue(all(self.verdict().values()))

    def test_match_tie_one_measure(self):
        self.assertTrue(self.verdict(panel_return_matched_hits={"delta": 0})["panel_pass"])

    def test_match_tie_both_fails(self):
        self.assertFalse(self.verdict(panel_return_matched_hits={"delta": 0},
                                     panel_return_matched_other={"delta": 0})["panel_pass"])

    def test_controls_require_two_strict_improvements(self):
        for m in a.METHODS[2:]:
            for metric in ("other", "hits"):
                key = f"panel_return_{m}_{metric}"
                with self.subTest(key=key):
                    verdict = self.verdict(**{key: {"delta": 0}})
                    self.assertFalse(verdict["panel_pass"])
                    self.assertTrue(verdict["proposal_pass"])

    def test_omission_tie_fails(self):
        self.assertFalse(self.verdict(
            panel_return_warning_hits={"leave_one_low": 0})["panel_pass"])

    def test_growth_tie_and_loss(self):
        for m in ("ct", "order"):
            key = f"growth_return_{m}_"
            self.assertTrue(self.verdict(**{key+"strict": {"delta": 0}})["proposal_pass"])
            self.assertFalse(self.verdict(**{key+"strict": {"delta": -1}})["proposal_pass"])
            self.assertFalse(self.verdict(**{key+"other": {"delta": 0}})["proposal_pass"])


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.keys, cls.scores, cls.fixed = a.study()
        cls.forecasts = a.old.read(a.EVIDENCE / "forecast.csv.gz")
        cls.measures = a.old.read(a.EVIDENCE / "scores.csv.gz")

    def reject(self, changes):
        rows = [r | (changes if i == 0 else {}) for i, r in enumerate(self.measures)]
        with self.assertRaises(ValueError):
            a.verify_panels(rows, self.keys, self.scores, self.fixed)

    def test_lost_forecast(self):
        with self.assertRaisesRegex(ValueError, "repeated forecast"):
            a.verify_forecasts(self.forecasts[1:], self.bank, self.keys)

    def test_illegal_choice(self):
        rows = [r | {"pick": "band"} if r["digest"] else r for r in self.forecasts]
        with self.assertRaisesRegex(ValueError, "invalid prediction"):
            a.verify_forecasts(rows, self.bank, self.keys)

    def test_null_seed_cannot_gain_a_digest(self):
        rows = [r if r["digest"] else r | {"digest": "1"*64} for r in self.forecasts]
        with self.assertRaisesRegex(ValueError, "unseeded"):
            a.verify_forecasts(rows, self.bank, self.keys)

    def test_installed_operator_drift(self):
        sample = a.old.read(a.EVIDENCE / "installed.csv")
        sample[0]["digest"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "installed method differs"):
            a.installed_checks(sample, self.forecasts)

    def test_duplicate_measure(self):
        with self.assertRaisesRegex(ValueError, "panel roster"):
            a.verify_panels(self.measures + self.measures[:1], self.keys, self.scores, self.fixed)

    def test_switched_old_control(self):
        rows = [r.copy() for r in self.measures]
        for r in rows:
            k = a.key(r)
            if (r["budget"] == "equal" and r["method"] == "quality" and
                int(r["other"]) > 0 and int(r["strict"]) < a.landings(self.scores, k, "ct")["strict"]):
                r["other"] = str(int(r["other"]) - 1)
                r["strict"] = str(int(r["strict"]) + 1)
                break
        else:
            self.fail("no positive control")
        with self.assertRaisesRegex(ValueError, "control drift"):
            a.verify_panels(rows, self.keys, self.scores, self.fixed)

    def test_oversized_window(self):
        self.reject({"seen": "82", "strict": "82", "other": "0", "detached": "0", "unknown": "0"})

    def test_negative_cell_count(self):
        self.reject({"other": "-1"})

    def test_window_excess_schema(self):
        self.reject({"extra": "0"})

    def test_no_empty_or_repeated_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r"
            f.write_text("")
            with self.assertRaisesRegex(ValueError, "empty manifest"):
                a.verify_digest(a.HERE, f)
            first = (a.HERE / "METHOD.sha256").read_text().splitlines()[0]
            f.write_text((first+"\n") * 2)
            with self.assertRaisesRegex(ValueError, "duplicate path"):
                a.verify_digest(a.HERE, f)


if __name__ == "__main__":
    unittest.main()
