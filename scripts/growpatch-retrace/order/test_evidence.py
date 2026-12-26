"""Arithmetic and replay-order checks for the study, separate from wheel tests."""

import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from . import experiment as e, tally as t


def row(i=1):
    return dict(case="case", corner=i)


def write(path, rows):
    path.write_bytes(gzip.compress(t.table(rows), mtime=0))


def fixture(path):
    statuses = [
        dict(**row(i), status="assigned" if i == 1 else "unassigned")
        for i in range(1, 9)
    ]
    predictions = [
        dict(
            **row(i),
            survey="a" * 64,
            profiles="b" * 64,
            flags="c" * 64,
            failure="",
            **{m: "d" * 64 for m in t.METHODS},
        )
        for i in range(1, 9)
    ]
    scores = []
    for name in t.METHODS:
        for r, j in t.ROUTES:
            scores.append(
                dict(
                    **row(),
                    method=name,
                    radius=r,
                    triangles=j,
                    absent=0,
                    total=3096 if r == 64 else 7100,
                    accepted=3000,
                    right=2940,
                    spatial=2930,
                    attached=2938,
                    strict=2930 if name == "order" else 2920,
                    other=20,
                    unknown=40,
                    ambiguous=0,
                )
            )
    flags = dict(**row(), reviewed=10, **{k: 0 for k in t.COUNTS[1:]})
    flags.update(order_other=10, quality_unknown=10, outer_strict=10)
    for name, items in (
        ("forecasts", predictions),
        ("starts", statuses),
        ("scores", scores),
        ("review", [flags]),
    ):
        write(path / (name + ".csv.gz"), items)


class Audit(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.bank = {"case": dict(group="external", origin_xyz=[12, 0, 0])}
        fixture(self.root)

    def change(self, name, key, val):
        path = self.root / (name + ".csv.gz")
        data = t.read(path)
        data[0][key] = val
        write(path, data)

    def test_separate_flag_counts(self):
        assigned, per, scores, flags, stats = t.audit(self.root, self.bank)
        self.assertEqual(stats, dict(assigned=1, unassigned=7))
        cubes, report, review, v = t.summaries(self.bank, assigned, per, scores, flags)
        self.assertEqual(cubes[0]["order_strict"], 0)
        self.assertEqual(cubes[0]["growth_order_strict"], 2930)
        with patch.object(t, "DRAWS", 100):
            d = t.compare_cubes(cubes, self.bank)
        self.assertTrue(all(r["delta"] == r["high"] == r["low"] for r in d))
        self.assertEqual(d[0]["delta"], 10)
        self.assertEqual(d[6]["delta"], 10)
        self.assertEqual(d[9]["delta"], -10)
        self.assertTrue(t.no_more(v["all", "order", 64, 0], v["all", "ct", 64, 0]))

    def test_inconsistent_total(self):
        self.change("scores", "accepted", 3001)
        with self.assertRaisesRegex(ValueError, "coverage"):
            t.audit(self.root, self.bank)

    def test_bad_mask_identity(self):
        self.change("scores", "strict", 2940)
        with self.assertRaisesRegex(ValueError, "identity"):
            t.audit(self.root, self.bank)

    def test_bad_budget(self):
        self.change("review", "order_other", 9)
        with self.assertRaisesRegex(ValueError, "unequal"):
            t.audit(self.root, self.bank)

    def test_incomplete_attempts(self):
        self.change("forecasts", "corner", 8)
        with self.assertRaisesRegex(ValueError, "roster"):
            t.audit(self.root, self.bank)
        with self.assertRaisesRegex(ValueError, "roster"):
            e.load_lock(self.root / "forecasts.csv.gz", self.bank)

    def test_forecast_before_grading(self):
        def blocked(name, kind, r):
            raise AssertionError("source must be mocked")

        seen = []

        def source(get, name, key, *rest):
            seen.append(key)
            if key != "ct":
                raise AssertionError("premature ID access")

        with (
            patch.object(e, "array", source),
            patch.object(e, "attempt", return_value=({}, (None, None, None))),
        ):
            with self.assertRaisesRegex(ValueError, "forecast mismatch"):
                e.worker(
                    "case", dict(origin_xyz=[0] * 3, ct={}), blocked, [dict(bad=1)]
                )
            self.assertEqual(seen, ["ct"])
            e.worker("case", dict(origin_xyz=[0] * 3, ct={}), blocked, None)
            self.assertEqual(seen, ["ct", "ct"])

    def test_review_budget_and_ties(self):
        from types import SimpleNamespace

        a = np.ones((129, 129))
        x = SimpleNamespace(agreement=a, spread=a, support=a, valid=(a == 1))
        mark = np.zeros_like(a, bool)
        mark[64, 74] = True
        code = np.zeros((65, 65), int)
        code[32, 42] = 4
        code[32, 64] = 3
        code[20, 30] = 6
        with patch.object(e, "flags", return_value=mark):
            d = e.review(x, None, code)
        self.assertEqual(d["reviewed"], 1)
        self.assertEqual(d["order_other"], 1)
        self.assertEqual(d["quality_strict"], 1)
        self.assertEqual(d["outer_unknown"], 1)

    def test_real_grader_classes_and_budget(self):
        from types import SimpleNamespace

        # A real 129-by-129 chart in a shallow artificial slab. An entire
        # quadrant is unassigned, a second carries a different ID.
        ii, jj = np.indices((129, 129))
        points = np.stack((jj * 2, ii * 2, np.full_like(ii, 2)), 2).astype("<f4")
        target = np.full((5, 257, 257), 7, dtype=np.uint8)
        target[:, 129:, :] = 0
        target[:, 129:, 129:] = 9
        meta = np.ones((129, 129), float)
        base = SimpleNamespace(
            valid=meta.astype(bool),
            agreement=meta,
            spread=meta,
            support=meta,
            axes=np.eye(3),
            xyz=points,
        )
        tally, code = e.n.grade(
            points,
            np.array([128, 128, 2]),
            np.eye(3),
            np.zeros(3),
            target,
            7,
            target == 7,
            64,
        )
        results = e.review(base, None, code)
        self.assertEqual(results["reviewed"], 3096)
        self.assertGreater(tally["other"], 0)
        self.assertGreater(tally["unknown"], 0)
        self.assertGreater(tally["strict"], 0)
        for key in ("unknown", "other", "strict"):
            for role in t.RULES:
                self.assertEqual(tally[key], results[role + "_" + key])
        code[56, 32] = 2
        with self.assertRaises(ValueError):
            e.review(base, None, code)

    def test_compare_exact_ratios(self):
        ct = dict(right=9999999999999, other=1, accepted=10000000000000)
        self.assertFalse(t.no_more(dict(ct, accepted=ct["accepted"] + 1), ct))
        self.assertFalse(t.no_more(dict(ct, other=2), ct))


if __name__ == "__main__":
    unittest.main()
