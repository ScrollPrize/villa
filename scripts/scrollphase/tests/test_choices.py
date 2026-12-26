"""Compare the entire family of optimal meshes with brute force, including pins."""

import tempfile
import unittest
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scrollphase import Coupling, Phase, count, grid
from scrollphase.choices import Choices


class ChoiceTests(unittest.TestCase):
    def test_all_minimizers(self):
        rng = np.random.default_rng(1203324)
        total = nsol = events = ties = 0
        for i in range(300):
            d = int(rng.integers(3, 8))
            gap = int(rng.integers(1, 3))
            k = int(rng.integers(1, min(3, (d - 1) // gap + 1) + 1))
            possible = np.array(
                [
                    x
                    for x in combinations(range(d), k)
                    if k == 1 or np.diff(x).min() >= gap
                ]
            )
            n = 2 + (i % 3 == 1 and len(possible) <= 12)
            full = np.asarray(list(product(possible, repeat=n)))
            f = count(full, d)
            seed = f[rng.integers(len(f))]
            costs = rng.integers(0, (i % 4) + 1, (n, d))
            weights = [int(rng.integers(3)) if i % 4 else 0]
            edges = list(grid(seed.shape, weights))
            if i % 3 == 0:
                edges.append(Coupling([0, 1, 0], [d - 1, d, 1], [1, 1, i % 2]))
            fixed = rng.random(seed.shape) < 0.08
            target = f[rng.integers(len(f))]
            stiff = np.where(rng.random(seed.shape) < 0.15, 1, 0)
            model = Phase(
                costs,
                k,
                gap,
                edges,
                target,
                stiff,
                lo=np.where(fixed, seed, 0),
                hi=np.where(fixed, seed, k),
            )
            sol, rec = model.solve(seed)
            self.assertTrue(rec["certified"])
            h = Choices.compile(model, sol)
            h.validate()
            energy = np.take_along_axis(
                np.broadcast_to(costs, (len(full), n, d)), full, axis=-1
            ).sum((1, 2))
            energy += ((f - target) ** 2 * stiff).sum((1, 2))
            z = f.reshape(len(f), -1)
            for e in edges:
                energy += (e.weight * abs(z[:, e.src] - z[:, e.dst])).sum(1)
            valid = (f[:, fixed] == seed[fixed]).all(1)
            best = full[valid & (energy == energy[valid].min())]
            total += len(full)
            nsol += len(best)
            events += h.slot.size
            ties += int(len(best) > 1)
            all_h = full.reshape(len(full), -1)
            selected = all_h[:, h.slot] <= h.threshold[None, :]
            within = ((full >= h.low) & (full <= h.high)).all((1, 2))
            groups = np.zeros((len(full), h.size), bool)
            groups[:, h.group] = selected
            obey = (groups[:, h.group] == selected).all(1) & (
                ~groups[:, h.src] | groups[:, h.dst]
            ).all(1)
            np.testing.assert_array_equal(full[within & obey], best)
            np.testing.assert_array_equal(h.resolve(), [best.min(0), best.max(0)])
            r0, j0 = int(rng.integers(n)), int(rng.integers(k))
            a = int(best[rng.integers(len(best)), r0, j0])
            answers = [(r0, j0, a, a)]
            chosen = best[best[:, r0, j0] == a]
            np.testing.assert_array_equal(
                h.resolve(answers), [chosen.min(0), chosen.max(0)]
            )
            cost = rng.integers(-5, 5, (n, d))
            value = np.take_along_axis(
                np.broadcast_to(cost, (len(chosen), n, d)), chosen, axis=-1
            ).sum((1, 2))
            found = chosen[value == value.min()]
            np.testing.assert_array_equal(
                h.resolve(answers, cost), [found.min(0), found.max(0)]
            )
        print(
            "PASS",
            total,
            "configurations",
            nsol,
            "global minimizers",
            events,
            "events",
            ties,
            "graphs with ties",
        )

    def test_edit_follows_the_connected_surface(self):
        d = 12
        model = Phase(np.zeros((5, d), int), 2, 4, grid((5, d - 1), [5]))
        x = count([[1, 10]] * 5, d)
        options = Choices.compile(model, x)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "choices.npz"
            options.save(path)
            q = Choices.load(path)
        lo, hi = q.resolve([(0, 0, 4, 4)])
        np.testing.assert_array_equal(lo, [[4, 8]] * 5)
        np.testing.assert_array_equal(hi, [[4, 11]] * 5)
        with self.assertRaises(ValueError):
            q.resolve([(0, 0, 4, 4), (4, 1, 7, 7)])
        with self.assertRaises(ValueError):
            q.resolve([(0, 0, 4, 4), (4, 0, 2, 2)])
        with self.assertRaises(ValueError):
            q.resolve([(0, 0, 9, 9)])
