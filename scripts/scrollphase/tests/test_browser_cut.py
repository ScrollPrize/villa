"""Check the offline preview against enumeration, native solves and conflicts."""

from __future__ import annotations

import itertools
import json
import shutil
import subprocess
import unittest

import numpy as np

from scrollphase.browser_cut import SOLVER
from scrollphase.levels import Edge, Layers
from scrollphase.prices import solve
from scrollphase.repairs import repair


def compare_js(suite):
    code = (
        SOLVER
        + """
    const cases=JSON.parse(require('fs').readFileSync(0,'utf8'));
    const out=cases.map(([g,a])=>{
      try {return previewCut(g,a);}
      catch(e){return {error:e.message};}
    });
    process.stdout.write(JSON.stringify(out));
    """
    )
    return json.loads(
        subprocess.run(
            ["node", "-e", code],
            text=True,
            capture_output=True,
            check=True,
            input=json.dumps(suite),
        ).stdout
    )


def browser_random(n=200, seed=2098):
    rng = np.random.default_rng(seed)
    tally = dict(
        graphs=n, feasible=0, infeasible=0, enumerated=0, tied=0, secondary=0, seed=seed
    )
    cases = []
    wants = []
    for it in range(n):
        l = int(rng.integers(1, 7))
        lo = rng.integers(-4, 4, l)
        hi = lo + rng.integers(0, 5, l)
        i, j = rng.integers(0, l, (2, int(rng.integers(1, l * 5))))
        idx = i != j
        i, j = i[idx], j[idx]
        w = rng.integers(0, 15, len(i))
        m = rng.integers(-6, 7, len(i))
        g = Layers(lo, hi, [Edge(i, j, w, m)])
        orig = solve(g, rng.integers(lo, hi + 1))[0]
        weight = rng.integers(0, 200, l)
        if it % 20 == 0:
            weight[:] = 0
        goal = rng.integers(lo, hi + 1)
        eq = []
        for _ in range(int(rng.integers(0, l + 3))):
            a = int(rng.integers(l))
            b = int(rng.integers(l + 1))
            b = None if b == l else b
            delta = goal[a] - (0 if b is None else goal[b])
            eq.append((a, b, int(delta)))
        if rng.random() < 0.35:
            eq.append((int(rng.integers(l)), None, int(rng.integers(-5, 7))))
        potential = np.array(
            list(
                itertools.product(*(range(int(a), int(b) + 1) for a, b in zip(lo, hi)))
            ),
            dtype="i4",
        )
        tally["enumerated"] += len(potential)
        for a, b, d in eq:
            potential = potential[
                potential[:, a] - (0 if b is None else potential[:, b]) == d
            ]
        cases.append(
            [
                dict(
                    lo=lo.tolist(),
                    hi=hi.tolist(),
                    rank=orig.tolist(),
                    weight=weight.tolist(),
                    links=np.stack([i, j, w, m], 1).tolist(),
                ),
                eq,
            ]
        )
        if not len(potential):
            wants.append(None)
            tally["infeasible"] += 1
            continue
        cost = np.abs(potential[:, j] - potential[:, i] - m) @ w
        winners = potential[cost == cost.min()]
        changed = (winners != orig).astype("i8") @ weight
        kept = winners[changed == changed.min()]
        least = kept.min(0)
        if not np.any(np.all(kept == least, axis=1)):
            raise AssertionError("lattice")
        wants.append(
            dict(
                rank=least.tolist(),
                energy=int(cost.min()),
                nodes=int(np.count_nonzero(least != orig)),
                moved=int(changed.min()),
            )
        )
        if eq:
            ans = repair(g, orig, eq, weight)
            np.testing.assert_array_equal(ans.rank, least)
        tally["feasible"] += 1
        tally["tied"] += int(len(winners) > 1)
        tally["secondary"] += int(len(kept) < len(winners))
    out = compare_js(cases)
    if len(out) != n:
        raise AssertionError("expected a decision on every graph")
    for case, want, pred in zip(cases, wants, out):
        if (want is None and "error" not in pred) or (
            want is not None and want != pred
        ):
            raise AssertionError((case, want, pred))
    return tally


@unittest.skipUnless(
    shutil.which("node"), "The independent browser parity test needs Node.js"
)
class TestBrowser(unittest.TestCase):
    def test_exact(self):
        ans = browser_random()
        self.assertGreater(ans["tied"], 3)
        self.assertGreater(ans["infeasible"], 3)

    def test_unsatisfiable_cycle(self):
        g = dict(
            lo=[-3] * 3,
            hi=[3] * 3,
            rank=[0] * 3,
            weight=[2, 3, 8],
            links=[[0, 1, 30, 0], [1, 2, 500, 0]],
        )
        out = compare_js([[g, [[1, 0, 1], [2, 1, 1], [0, 2, 1]]], [g, [[1, 0, -1]]]])
        self.assertIn("error", out[0])
        self.assertEqual(out[1], dict(rank=[1, 0, 0], nodes=1, energy=30, moved=2))


if __name__ == "__main__":
    unittest.main()
