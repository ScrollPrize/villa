import copy
import json
import unittest
from functools import lru_cache

import numpy as np

from scrollphase.multicut import Problem, audit, greedy, solve


@lru_cache
def all_partitions(n):
    rows = []

    def search(prefix, upper):
        if len(prefix) == n:
            rows.append(prefix)
            return
        for i in range(upper + 1):
            search(prefix + [i], max(upper, i + 1))

    search([], 0)
    return np.array(rows, dtype="i4")


def brute(p):
    rows = all_partitions(p.n)
    valid = np.ones(len(rows), bool)
    for i, a in enumerate(p.colors):
        for j in range(i):
            if p.colors[j] == a:
                valid &= rows[:, i] != rows[:, j]
    q = rows[valid]
    loss = np.zeros(len(q), dtype="i8")
    for a, b, w in p.links:
        loss += w * (q[:, a] != q[:, b])
    best = int(loss.min())
    opt = q[loss == best]
    return (
        best,
        {i for i, (a, b, w) in enumerate(p.links) if (opt[:, a] == opt[:, b]).all()},
        len(rows),
        len(q),
        len(opt),
    )


def trial(n=100, seed=805252):
    rng = np.random.default_rng(seed)
    x = dict(
        seed=seed,
        cases=n,
        examined=0,
        valid=0,
        exact=0,
        limited_gap=0,
        beats_greedy=0,
        joins=0,
        forced=0,
        certified=0,
        trees=0,
        max_tree=0,
    )
    for t in range(n):
        v = int(rng.integers(1, 9))
        colors = rng.integers(-1, 1 + v // 2, v)
        density = rng.uniform(0.15, 0.95)
        links = [
            (i, j, int(rng.integers(1, 11)))
            for i in range(v)
            for j in range(i)
            if rng.random() < density
        ]
        p = Problem(colors, links)
        best, forced, alln, valid, nopt = brute(p)
        x["examined"] += alln
        x["valid"] += valid
        for limit in [1, 8192]:
            q = solve(p, limit=limit)
            if not (
                q["branches"] <= limit
                and q["lower"] <= best <= q["upper"] <= p.loss(greedy(p))
            ):
                raise ValueError(("bound", t, q))
            if (
                q["gap"] != audit(p, json.loads(json.dumps(q)))
                or not set(q["mandatory"]) <= forced
            ):
                raise ValueError(("certificate", t, q))
            if limit == 1:
                x["limited_gap"] += int(q["gap"] > 0)
            else:
                if not q["exact"] or q["upper"] != best:
                    raise ValueError(("optimality", t, q))
                x["exact"] += 1
                x["beats_greedy"] += int(best < p.loss(greedy(p)))
                x["joins"] += len(p.links)
                x["forced"] += len(forced)
                x["certified"] += len(q["mandatory"])
                x["trees"] += q["branches"]
                x["max_tree"] = max(x["max_tree"], q["branches"])
    return x


class Multi(unittest.TestCase):
    def test_small(self):
        self.assertEqual(trial(160)["exact"], 160)

    def test_zero(self):
        for colors in [[], [2], [2, 2]]:
            p = Problem(colors, [])
            q = solve(p)
            self.assertEqual(q["group"], list(range(len(colors))))
            self.assertEqual(audit(p, q), 0)

    def test_bad(self):
        for links in [[(1, 1, 4)], [(0, 1, -1)], [(0, 1, 3), (1, 0, 4)], [(0, 2, 3)]]:
            with self.assertRaises(ValueError):
                Problem([1, 2], links)
        p = Problem([0, 1, 2, 0], [(0, 1, 10), (1, 2, 9), (2, 3, 11)])
        q = solve(p)
        self.assertEqual(q["upper"], 9)
        self.assertEqual(q["mandatory"], [0, 2])
        for k, v in [
            ("exact", 1),
            ("lower", 5),
            ("group", [0] * 4),
            ("strong", [0, 1, 2, 3]),
            ("mandatory", [0, 1, 2]),
        ]:
            with self.assertRaises(ValueError):
                audit(p, dict(q, **{k: v}))
        for paths in [
            [[10, [0, 1, 2]]],
            [[9, [1, 0, 2]]],
            [[9, [1, 2]]],
            [[9, [0, 1, 2]], [2, [0, 1, 2]]],
            [[9, [0, -1, 2]]],
        ]:
            bad = copy.deepcopy(q)
            bad["tree"]["pack"] = paths
            with self.assertRaises(ValueError):
                audit(p, bad)
