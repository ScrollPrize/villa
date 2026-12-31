import random
import unittest

from scrollphase.relay import canonical, collisions, project


def slow(tiles, measured, classes, edges, mode):
    n = len(tiles)
    m = len(measured)
    out = canonical(measured)
    for c in sorted(set(classes)):
        keep = {i for i, k in enumerate(classes) if k == c}
        sets = {i: {j for j in keep if measured[i] == measured[j]} for i in keep}
        sets.update({i: {i} for i in range(m, n)})
        for a, b, w in sorted(
            ((min(i, j), max(i, j), w) for i, j, w in edges),
            key=lambda t: (-t[2], t[0], t[1]),
        ):
            if a not in sets or b not in sets or sets[a] == sets[b]:
                continue

            def colors(i):
                return {
                    tiles[j]
                    for j in sets[i]
                    if mode == "all" or mode == "measured" and j < m
                }

            if colors(a) & colors(b):
                continue
            v = sets[a] | sets[b]
            for j in v:
                sets[j] = v
        for i in keep:
            out[i] = min(sets[i])
    return out


class TestRelay(unittest.TestCase):
    def test_exclusions(self):
        tiles = [0, 0, 1, 2, 2]
        base = [0, 1, 2]
        g = [0] * 3
        links = [(0, 3, 8), (2, 3, 10), (1, 4, 7), (2, 4, 9)]
        loose = project(tiles, base, g, links, paths=True)
        self.assertEqual(loose["ids"], [0, 0, 0])
        self.assertEqual(loose["collisions"], 1)
        self.assertEqual(len(loose["reports"][0]["used"]), 4)
        self.assertEqual(project(tiles, base, g, links, guard="all")["ids"], [0, 1, 0])
        self.assertEqual(
            project(tiles, base, g, links, guard="measured")["ids"], [0, 1, 0]
        )

    def test_only_same_component_paths(self):
        self.assertEqual(
            project(
                [1, 2, 3, 4, 4],
                [0, 1, 2],
                [0, 0, 1],
                [(0, 3, 1), (2, 3, 2), (2, 4, 2), (1, 4, 3)],
            )["ids"],
            [0, 1, 2],
        )
        p = project(
            [1, 1, 2, 3], [0, 0, 5], [0] * 3, [(1, 3, 1), (3, 2, 2)], guard="all"
        )
        self.assertEqual((p["ids"], p["initial"], p["collisions"]), ([0] * 3, 1, 1))

    def test_random(self):
        r = random.Random(101341)
        for _ in range(350):
            m = r.randrange(1, 12)
            n = r.randrange(m + 1, 20)
            tiles = [r.randrange(5) for i in range(m)] + [
                r.randrange(5, 12) for i in range(m, n)
            ]
            cls = [k % 2 for k in tiles[:m]]
            base = [r.randrange(5) * 2 + c for c in cls]
            edges = [
                (i, j, r.randrange(1, 8))
                for j in range(m, n)
                for i in range(j)
                if tiles[i] != tiles[j] and r.random() < 0.38
            ]
            r.shuffle(edges)
            for mode in ["none", "measured", "all"]:
                q = project(tiles, base, cls, edges, guard=mode, paths=True)
                self.assertEqual(q["ids"], slow(tiles, base, cls, edges, mode))
                flip = [(j, i, s) for i, j, s in edges[::-1]]
                self.assertEqual(
                    q, project(tiles, base, cls, flip, guard=mode, paths=True)
                )
                self.assertEqual(q["collisions"], collisions(q["ids"], tiles[:m]))

    def test_malformed(self):
        for e in [
            [(0, 2, 0)],
            [(0, 1, 2)],
            [(2, 1, 2), (1, 2, 1)],
            [(2, 0, float("nan"))],
            [(3, 1, 1)],
            [(2, 2, 1)],
        ]:
            with self.assertRaises(ValueError):
                project([0, 1, 2], [0, 1], [0, 0], e)
        with self.assertRaises(ValueError):
            project([0, 1, 2], [0, 0], [0, 1], [])
        with self.assertRaises(ValueError):
            project([0, 1, 0], [0, 1], [0, 0], [])
