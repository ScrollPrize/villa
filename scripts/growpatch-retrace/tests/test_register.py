import unittest
from itertools import permutations, product
import gzip
import numpy as np

from growpatch_retrace.geometry import Unsupported
from growpatch_retrace.orient import align, points
from growpatch_retrace.register import registered, regions, parser


class RegistrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = np.random.default_rng(921).integers(0, 256, (32,) * 3, dtype="u1")
        cls.p1 = points([9, 9, 9], 6)
        cls.p2 = points([23, 23, 23], 6)
        cls.cube = np.tile(cls.a[:16, :16, :16], (16, 16, 16))
        cls.origin = np.array([4560, 2408, 0])

    def probes(self, a):
        return [(p, a[tuple(p)]) for p in (self.p1, self.p2)]

    def dump(self, a, origin=None):
        if origin is None:
            origin = self.origin
        fmt = (
            "NRRD0005\ntype: uint8\ndimension: 3\nsizes: 256 256 256\nspace origin: (%d,%d,%d)\nencoding: gzip\n\n"
            % tuple(origin)
        )
        return fmt.encode() + gzip.compress(
            a.tobytes(order="F"), compresslevel=1, mtime=0
        )

    def read(self, p):
        return self.cube[tuple(p - self.origin[::-1, None])]

    def test_all_maps(self):
        for order in permutations(range(3)):
            for flips in product((True, False), repeat=3):
                v = np.flip(
                    self.a.transpose(order),
                    axis=tuple(i for i, b in enumerate(flips) if b),
                )
                result = align(v, *self.probes(self.a))
                np.testing.assert_array_equal(result.apply(v), self.a)

    def test_linear_intensity(self):
        b = self.a.astype("u2") * 206 + 331
        result = align(self.a, *self.probes(b))
        self.assertGreater(min(result.best), 0.999999)

    def test_contradictory_blocks(self):
        with self.assertRaisesRegex(Unsupported, "disagree"):
            align(self.a, self.probes(self.a)[0], self.probes(self.a.T)[1])

    def test_ambiguous_ct(self):
        a = np.indices(self.a.shape).sum(0).astype("u1")
        with self.assertRaisesRegex(Unsupported, "weak or ambiguous"):
            align(a, *self.probes(a))
        with self.assertRaisesRegex(Unsupported, "constant"):
            align(a, *self.probes(a * 0))

    def test_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            align(self.a, *[self.probes(self.a)[0]] * 2)

    def test_repeated_points(self):
        pos = np.repeat(self.p1[:, :1], 1200, axis=1)
        with self.assertRaises(ValueError):
            align(self.a, (pos, np.arange(1200)), self.probes(self.a)[1])

    def test_outside(self):
        p = self.p2 + 32
        with self.assertRaisesRegex(ValueError, "bounds"):
            align(self.a, (p, np.arange(p.shape[1])), self.probes(self.a)[1])

    def test_spacing(self):
        for v in range(128):
            base = np.array([v, 127 - v, (3 * v) % 128])
            a, b = regions(base, False)
            self.assertGreaterEqual(min(a.min(), b.min()), 0)
            self.assertLess(max(a.max(), b.max()), 256)
            self.assertTrue(np.any(a.max(1) < b.min(1)) or np.any(b.max(1) < a.min(1)))

    def test_header_does_not_decide(self):
        for origin in [self.origin, self.origin[::-1]]:
            b, r = registered(self.dump(self.cube.T, origin), self.origin, self.read)
            np.testing.assert_array_equal(b, self.cube)
            self.assertEqual(r["layout_from_zyx"]["order"], [2, 1, 0])

    def test_wider(self):
        b, r = registered(
            self.dump(self.cube[::-1, ::-1, :]), self.origin, self.read, wide=True
        )
        np.testing.assert_array_equal(b, self.cube)
        self.assertEqual(r["mode"], "wide")
        self.assertEqual(r["layout_from_zyx"]["flips"], [True, True, False])

    def test_invalid_header(self):
        with self.assertRaisesRegex(ValueError, "both origin"):
            registered(self.dump(self.cube), self.origin + 2, self.read)

    def test_require_origin(self):
        args = parser().parse_args(
            [
                "check",
                "sample.nrrd",
                "--origin",
                "4560",
                "2408",
                "0",
                "--reference",
                "reference",
            ]
        )
        self.assertEqual(args.origin, self.origin.tolist())
