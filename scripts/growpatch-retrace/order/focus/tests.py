"""Controlled examples for ordering, paths, and matched inspection."""

import unittest
from types import SimpleNamespace
import numpy as np
from . import paths as p, replay as r, audit
from .. import tally as t


class TestPaths(unittest.TestCase):
    def test_break_equal_geometric_quality_by_low_support(self):
        shape = (129, 129)
        a = SimpleNamespace(
            agreement=np.ones(shape, "u1"),
            spread=np.zeros(shape, "f"),
            support=np.ones(shape, "f"),
        )
        ids = np.array([9, 8, 3, 4, 6])
        a.support[32, [41, 40, 35, 36, 38]] = [0.3, 0.1, 0.3, 0.8, 1.0]
        a.agreement[32, 38] = 0
        a.spread[32, 36] = 3.0
        lo, hi = r.controls(a, ids)
        self.assertEqual(lo.tolist(), [6, 4, 8, 3, 9])
        self.assertEqual(hi.tolist(), [6, 4, 3, 9, 8])

    def test_rank_matches_python_sort_on_ties(self):
        rng = np.random.default_rng(20261223)
        for n in (0, 1, 3, 32, 450, 1000):
            x, y, z = rng.integers(4, size=(3, 65, 65))
            idx = rng.choice(x.size, size=n, replace=False)
            actual = p.rank(idx, x, -y, z)
            self.assertEqual(
                actual.tolist(),
                sorted(
                    idx.tolist(), key=lambda i: (x.flat[i], -y.flat[i], z.flat[i], i)
                ),
            )

    def test_axis_and_origin(self):
        z, y, x = np.indices((50, 42, 51))
        origin = np.array([4000, 110, 12002])
        points = np.array([[12.25, 24, 25], [22, 17.5, 20]]) + origin
        g = p.gradients(x + 3 * y + 7 * z, origin, [0, 1, 0], points)
        np.testing.assert_allclose(g, np.broadcast_to([2.0, 6.0, 14.0], (2, 9, 3)))
        with self.assertRaises(ValueError):
            p.gradients(x, origin, [0, 2, 0], points)

    def test_projected_energy(self):
        vec = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]], float)
        g = np.broadcast_to([1.0, 0.0, 0.0], (4, 3, 3))
        np.testing.assert_allclose(p.costs(vec, g, -g), [1.0, 0.0, np.sqrt(0.5), 1.0])
        np.testing.assert_allclose(p.costs(vec, 0 * g, 0 * g), np.ones(4))

    def test_avoids_one_bad_edge(self):
        dist, local = p.minimum(4, 0, [0, 0, 1], [2, 1, 2], [0.6, 0.4, 0.35])
        np.testing.assert_allclose(dist, [0, 0.4, 0.4, np.inf])
        self.assertAlmostEqual(local[2], 0.475)
        self.assertEqual(local[3], 1.0)
        with self.assertRaises(ValueError):
            p.minimum(2, 0, [0], [1], [np.nan])

    def test_graph_matches_exhaustive_connectivity(self):
        rng = np.random.default_rng(77)
        for n in range(2, 14):
            for _ in range(5):
                i, j = np.nonzero(np.triu(rng.random((n, n)) < 0.31, 1))
                c = rng.integers(9, size=len(i)) / 8
                got, _ = p.minimum(n, 0, i, j, c)
                want = np.full(n, np.inf)
                want[0] = 0
                for level in np.unique(c):
                    seen = {0}
                    for _ in range(n - 1):
                        for a, b in zip(i[c <= level], j[c <= level], strict=True):
                            if a in seen or b in seen:
                                seen.update((a, b))
                    for v in seen:
                        want[v] = min(want[v], level)
                np.testing.assert_array_equal(got, want)

    def test_crossing_and_flat_same_density_scan(self):
        # Pure Z gradient. A coherent but displaced right half requires crossing the step.
        scan = np.broadcast_to(np.arange(48, dtype="u1")[:, None, None], (48, 138, 138))
        xyz = np.stack((p.X + 68, p.Y + 68, np.full((65, 65), 21)), axis=-1).astype(
            float
        )
        d, l = p.measure(scan, [0] * 3, [0, 0, 1], xyz)
        self.assertEqual(np.nanmax(d), 0)
        xyz[:, 45:, 2] += 4
        b, k = p.measure(scan, [0] * 3, [0, 0, 1], xyz)
        self.assertAlmostEqual(b[32, 59], 4 / np.sqrt(20))
        self.assertEqual(b[32, 43], 0)
        self.assertGreater(k[32, 45], 0)
        self.assertEqual(k[32, 59], 0)
        xyz[32, 32] = -1
        with self.assertRaises(ValueError):
            p.measure(scan, [0] * 3, [0, 0, 1], xyz)

    def test_section_votes(self):
        self.assertEqual(p.choose([65 * 5 + 8, 12, 20, 65 * 5 + 3]), (5, 8))
        self.assertEqual(p.choose([65 * 5 + 8, 12, 20, 65 * 5 + 3], 3), (0, 12))
        self.assertEqual(p.choose([]), (-1, -1))
        for bad in ([1, 1], [4225], [-1]):
            with self.assertRaises(ValueError):
                p.choose(bad)

    def test_eligibility_and_no_edits(self):
        xyz = np.full((129, 129, 3), -1, dtype="f")
        xyz[p.EXT] = np.stack((p.X + 68, p.Y + 68, np.full((65, 65), 21)), axis=-1)
        clone = xyz.copy()
        mask = np.ones((129, 129), bool)
        scan = np.ones((46, 138, 138), dtype="u1")
        args = (scan, [0] * 3, [0, 0, 1], xyz, mask)
        self.assertIsNone(p.propose_row(*args))
        mask[64, 75] = False
        self.assertEqual(p.propose_row(*args), (64, 75))
        np.testing.assert_array_equal(xyz, clone)
        with self.assertRaises(ValueError):
            p.propose_row(*args[:-1], mask[:-1])

    def test_class_reconciliation_and_limits(self):
        ids = np.array([32 * 65 + 47, 32 * 65 + 48, 31 * 65 + 50])
        code = np.zeros((65, 65), int)
        code.flat[ids] = [2, 1, 4]
        prev = dict.fromkeys(t.COUNTS, 0)
        prev.update(reviewed=1, order_other=1, quality_other=1, outer_strict=1)
        ct = dict(accepted=3, right=1, strict=1, other=1, unknown=1)
        rank = {m: ids[1:] for m in r.METHODS}
        x = (ids[:1], ids[:1], ids[1:2], ids[2:], ids[1:], rank)
        fixed, action = r.grade({}, x, code, prev, ct)
        self.assertEqual(fixed["quality_unknown"], 1)
        self.assertEqual(action["path_section_seen"], 1)
        self.assertEqual(action["quality_points_other"], 0)
        audit.verify(prev, fixed, action, ct)
        for key in ("path_section_seen", "outer_points_seen", "reordered", "available"):
            with self.assertRaises(ValueError):
                audit.verify(prev, fixed, {**action, key: 0}, ct)
        with self.assertRaises(ValueError):
            audit.verify(prev, {**fixed, "order_other": 0}, action, ct)
        with self.assertRaises(ValueError):
            r.grade({}, x, code, prev, {**ct, "other": 0})

    def test_full_inventory_has_nested_lookup_keys(self):
        a, _, s, b, _ = t.audit(t.DATA, r.exp.population())
        self.assertEqual(len(a), 462)
        self.assertEqual(len(b), 462)
        self.assertTrue(all(s[k, "ct", 64, 0]["accepted"] > 0 for k in a))


class TestPolicy(unittest.TestCase):
    def fixture(self):
        keys = [("one", 1), ("one", 2), ("two", 1), ("two", 2)]
        old = {
            k: {"reviewed": int(k[0] == "two"), "order_other": int(k[0] == "two")}
            for k in keys
        }
        base = {(k, "ct", 64, 0): {"other": 18} for k in keys}
        rows = {}
        for i, k in enumerate(keys):
            item = {"available": 64}
            for name in audit.METHODS:
                for unit in audit.PARTS:
                    q = name + "_" + unit + "_"
                    v = 4 if name == "path" else 2 * int(i % 2 == 0)
                    item.update(
                        {
                            q + "other": v,
                            q + "strict": 32 - v,
                            q + "unknown": 0,
                            q + "detached": 0,
                            q + "seen": 32,
                        }
                    )
            rows[k] = item
        return ({"one": None, "two": None}, keys, base, old, rows)

    def score(self, x):
        from unittest.mock import patch

        with patch.object(t, "DRAWS", 30):
            return audit.inspect(*x)

    def test_counts_one_start_and_excludes_prior_finds(self):
        x = self.fixture()
        rows, errors, ok = self.score(x)
        self.assertTrue(ok)
        stats = next(
            r
            for r in rows
            if (r["group"], r["unit"], r["review"]) == ("all", "section", "path")
        )
        self.assertEqual((stats["other"], stats["exposed"], stats["added"]), (16, 4, 2))
        self.assertEqual(len(errors), 36)

    def test_refuse_tie_in_quiet_subset_even_if_overall_gain(self):
        x = self.fixture()
        x[-1]["one", 2]["path_section_other"] = 0
        self.assertFalse(self.score(x)[2])

    def test_refuse_many_small_gains_that_cost_more_sites(self):
        x = self.fixture()
        x[-1]["one", 1]["quality_section_other"] = 15
        self.assertFalse(self.score(x)[2])

    def test_refuse_points_only_win(self):
        x = self.fixture()
        for item in x[-1].values():
            item["outer_section_other"] = 7
        self.assertFalse(self.score(x)[2])

    def test_support_cap_and_false_support_change(self):
        x = self.fixture()
        item = x[-1]["one", 1]
        before = dict.fromkeys(t.COUNTS, 0)
        ct = dict(right=45, other=19, strict=45, unknown=0, accepted=64)
        a = {**item, "reordered": 0}
        audit.verify(before, before, a, ct)
        for delta in [
            {"quality_section_other": 25, "quality_section_strict": 7},
            {"path_points_seen": 33, "path_points_other": 5},
            {
                "outer_section_seen": 0,
                "outer_section_strict": 0,
                "outer_section_other": 0,
            },
        ]:
            with self.assertRaises(ValueError):
                audit.verify(before, before, {**a, **delta}, ct)


if __name__ == "__main__":
    unittest.main()
