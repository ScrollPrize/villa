"""Compare the returned minimum against exhaustive enumeration of height assignments."""

import unittest
from itertools import combinations, product

import numpy as np
from scrollphase.phase import Coupling, Phase, count, grid, heights


def check(ncases=400):
    rng = np.random.default_rng(712201)
    total = 0
    steps = 0
    for i in range(ncases):
        d = int(rng.integers(3, 9))
        k = int(rng.integers(1, min(4, d)))
        gap = int(rng.integers(1, (d - 1) // max(k - 1, 1) + 1))
        options = np.array(
            [
                x
                for x in combinations(range(d), k)
                if k == 1 or np.min(np.diff(x)) >= gap
            ]
        )
        n = min(
            int(rng.integers(2, 6)),
            max(2, int(np.log(40000) / np.log(max(2, len(options))))),
        )
        full = np.asarray(list(product(options, repeat=n)))
        cnt = count(full, d)
        start = cnt[rng.integers(len(full))]
        r = cnt[rng.integers(len(full))]
        c = rng.integers(-100, 100, (n, d))
        st = rng.integers(0, 15, r.shape)
        edges = list(grid(start.shape, [int(rng.integers(0, 27))]))
        ix = np.arange(start.size).reshape(start.shape)
        if i % 3:
            edges.append(
                Coupling(
                    ix[:-1, :-1], ix[1:, 1:], rng.integers(0, 35, ix[:-1, :-1].size)
                )
            )
        fixed = rng.random(start.shape) < 0.08
        phase = Phase(
            c,
            k,
            gap,
            edges,
            target=r,
            stiffness=st,
            lo=np.where(fixed, start, 0),
            hi=np.where(fixed, start, k),
        )
        solution, rec = phase.solve(start)
        # Independent energy via selected heights, not the telescoped form.
        energy = np.take_along_axis(
            np.broadcast_to(c, (len(full), n, d)), full, axis=2
        ).sum((1, 2))
        energy += np.sum((cnt - r) ** 2 * st, axis=(1, 2))
        f = cnt.reshape(len(full), -1)
        for e in edges:
            energy += (abs(f[:, e.src] - f[:, e.dst]) * e.weight).sum(-1)
        valid = (cnt[:, fixed] == start[fixed]).all(1)
        answer = int(energy[valid].min())
        if not rec["certified"] or answer != rec["value"]:
            raise AssertionError((i, n, d, k, gap, answer, rec))
        assert np.array_equal(count(heights(solution, k), d), solution)
        answers = full[valid & (energy == answer)]
        low, high = phase.ranges(solution)
        np.testing.assert_array_equal(low, answers.min(axis=0))
        np.testing.assert_array_equal(high, answers.max(axis=0))
        total += len(full)
        steps += len(rec["path"])
    print(
        "PASS",
        ncases,
        "small graphs",
        total,
        "assignments,",
        steps,
        "accepted cuts",
        flush=True,
    )


class ExactTests(unittest.TestCase):
    def test_exhaustive(self):
        check()

    def test_hard_spacing(self):
        c = np.zeros((3, 9), dtype=int)
        c[:, 3] = -100
        c[:, 4] = -99
        c[:, 7] = -80
        p = Phase(c, 2, 4)
        start = count([[1, 7], [0, 8], [2, 7]], 9)
        result, info = p.solve(start)
        self.assertTrue(info["certified"])
        np.testing.assert_array_equal(heights(result, 2), [[3, 7]] * 3)

    def test_illegal_start_and_inputs(self):
        p = Phase([[0, 1, 2, 3, 4]], 2, 2)
        with self.assertRaises(ValueError):
            p.solve(count([[1, 2]], 5))
        with self.assertRaises(ValueError):
            Phase([[0.0, 0.3, 1.0]], 1, 2)
        with self.assertRaises(ValueError):
            Phase([[0, 1, 2]], 2, 3)
        with self.assertRaises(ValueError):
            count([[2, 2]], 5)
        with self.assertRaises(ValueError):
            Coupling([0], [1], -1)

    def test_broad_tie(self):
        p = Phase(np.zeros((2, 17), int), 4, 3)
        solution = count([[0, 4, 9, 12], [0, 6, 9, 13]], 17)
        low, high = p.ranges(solution)
        np.testing.assert_array_equal(low, [[0, 3, 6, 9]] * 2)
        np.testing.assert_array_equal(high, [[7, 10, 13, 16]] * 2)

    def test_reject_nonoptimal(self):
        p = Phase([[3, 1, 2]], 1, 1)
        with self.assertRaises(ValueError):
            p.ranges(count([[0]], 3))

    def test_budget_does_not_certify(self):
        p = Phase([[3, 1, 2]], 1, 1)
        _, info = p.solve(count([[0]], 3), limit=0)
        self.assertFalse(info["certified"])


if __name__ == "__main__":
    unittest.main()
