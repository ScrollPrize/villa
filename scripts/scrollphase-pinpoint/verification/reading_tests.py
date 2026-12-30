"""Small failure checks for the rank, call and pairing calculations."""

import unittest
import numpy as np
import reading


class Recount(unittest.TestCase):
    def setUp(self):
        # Twenty negatives permit one false call. The next equal-score group
        # contains a positive and a negative, so the entire group must be refused.
        self.values = np.array([3, 2, 1, 1] + [0] * 18, dtype="f4")
        self.target = np.array([1, 0, 1, 0] + [0] * 18, bool)
        self.expected = dict(
            ink=2, background=20, hits=1, false=1, recall=0.5, ap=0.75, threshold=2.0
        )
        self.bits = reading.pack(self.values, self.target)

    def test_complete_ties(self):
        reading.rank_check(self.expected, self.bits, True)
        self.target[[2, 3]] = self.target[[3, 2]]
        reading.rank_check(self.expected, reading.pack(self.values, self.target), True)

    def test_split_tie_and_underspending(self):
        for hits, fp in [(2, 1), (1, 0), (2, 2)]:
            with self.assertRaises(ValueError):
                reading.rank_check(
                    dict(self.expected, hits=hits, false=fp, recall=hits / 2),
                    self.bits,
                    True,
                )

    def test_average_precision(self):
        with self.assertRaises(ValueError):
            reading.rank_check(dict(self.expected, ap=0.75001), self.bits, True)

    def test_empty_and_negative_only(self):
        for n in (0, 4):
            row = dict(ink=0, background=n, hits=0, false=n, ap="")
            packed = reading.pack(np.arange(n), np.zeros(n, bool))
            reading.rank_check(row, packed, False)

    def test_bad_padding(self):
        self.bits[1, -1] |= 1
        with self.assertRaises(ValueError):
            reading.rank_check(self.expected, self.bits, True)

    def test_overlap(self):
        a = "dev-w058-01"
        target = np.zeros((256, 256), bool)
        target[0, :3] = True
        valid = np.zeros_like(target)
        valid[0, :6] = True
        calls = {}
        for role in reading.ORDER:
            t = np.zeros_like(target)
            if role == "pin":
                t[0, [0, 1, 3, 7]] = True
            if role == "repair":
                t[0, [0, 2, 4, 5]] = True
            calls[a + "__" + role] = np.packbits(t, axis=1)
        code = reading.codes(calls, a)
        joined = {
            a: np.stack(
                [
                    np.bincount(code[q], minlength=64)
                    for q in (target & valid, ~target & valid, ~valid)
                ]
            )
        }
        result = reading.movement("pin", "repair", joined, [a])
        self.assertEqual(
            result, dict(gained_hits=1, lost_hits=1, added_false=1, removed_false=2)
        )

    def test_fixed_point_omissions(self):
        d = {
            (a, m): dict(hits=int(m == "pin") * k + 5, false=1)
            for a, k in zip("abc", (7, 1, -3))
            for m in ("pin", "repair")
        }
        row = reading.summarize("pin", "repair", d, list("abc"))
        self.assertEqual((row["delta"], row["drop_min"], row["drop_max"]), (5, -2, 8))


if __name__ == "__main__":
    unittest.main()
