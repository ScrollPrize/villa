#!/usr/bin/env python3
"""Phase A regression tests for the F3/F5 diagnostic corrections (blocker 4).

F3: coverage must come from a separate coverage channel (a producer-written
mask), never from intensity. A covered pixel whose measured intensity is 0 is
covered; an uncovered pixel is missing regardless of its stored value.
F5: Spearman correlation must be Pearson correlation on midranks (average
ranks for tied values), matching scipy.stats.spearmanr to <=1e-12.

These tests fail against the shipped pixel_instruments.py:
- shipped F3 derives "coverage" from nonzero intensity and has no mask input;
- shipped F5 uses ordinal ranks (argsort of argsort), which assigns distinct
  ranks to tied values.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pixel_instruments as pi


def _mesh_dir(td: str) -> Path:
    md = Path(td) / "mesh.tifxyz"
    md.mkdir()
    (md / "meta.json").write_text(json.dumps({"grid_rows": 10, "grid_cols": 10, "cells": 81}))
    (md / "x.tif").write_bytes(b"synthetic")
    (md / "y.tif").write_bytes(b"synthetic")
    (md / "z.tif").write_bytes(b"synthetic")
    return md


class F3CoverageChannel(unittest.TestCase):
    def test_all_covered_all_zero_intensity_is_full_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            md = _mesh_dir(td)
            render = np.zeros((3, 20, 20), dtype=np.uint8)
            mask = np.ones((20, 20), dtype=bool)
            out = pi.f3_coverage_audit(render, md, coverage_mask=mask)
            self.assertEqual(out["coverage_fraction"], 1.0)
            self.assertEqual(out["coverage_missing_pixels"], 0)
            self.assertEqual(out["coverage_covered_pixels"], 400)
            # the separate intensity channel still reports the zeros as zeros
            self.assertEqual(out["render_zero_intensity_pixels"], 400)

    def test_half_covered_with_zeros_and_uncovered_garbage(self):
        with tempfile.TemporaryDirectory() as td:
            md = _mesh_dir(td)
            render = np.zeros((3, 20, 20), dtype=np.uint8)
            render[:, :, 10:] = 77  # garbage values sitting in uncovered pixels
            mask = np.zeros((20, 20), dtype=bool)
            mask[:, :10] = True  # covered half measures exactly 0 everywhere
            out = pi.f3_coverage_audit(render, md, coverage_mask=mask)
            self.assertEqual(out["coverage_fraction"], 0.5)
            self.assertEqual(out["coverage_missing_pixels"], 200)
            self.assertEqual(out["coverage_covered_pixels"], 200)

    def test_coverage_does_not_move_when_uncovered_values_change(self):
        with tempfile.TemporaryDirectory() as td:
            md = _mesh_dir(td)
            mask = np.zeros((20, 20), dtype=bool)
            mask[:, :10] = True
            a = np.zeros((3, 20, 20), dtype=np.uint8)
            b = a.copy(); b[:, :, 10:] = 255
            fa = pi.f3_coverage_audit(a, md, coverage_mask=mask)["coverage_fraction"]
            fb = pi.f3_coverage_audit(b, md, coverage_mask=mask)["coverage_fraction"]
            self.assertEqual(fa, fb)

    def test_no_mask_means_coverage_unavailable_not_zero_intensity(self):
        with tempfile.TemporaryDirectory() as td:
            md = _mesh_dir(td)
            render = np.zeros((3, 20, 20), dtype=np.uint8)
            out = pi.f3_coverage_audit(render, md)
            self.assertEqual(out["coverage_status"], "UNAVAILABLE_NO_COVERAGE_MASK")
            self.assertIsNone(out["coverage_fraction"])
            self.assertEqual(out["render_zero_intensity_pixels"], 400)
            self.assertNotIn("render_zero_coverage_pixels", out)


class F5MidrankSpearman(unittest.TestCase):
    def test_matches_scipy_on_tie_heavy_fixture(self):
        from scipy.stats import spearmanr
        rng = np.random.default_rng(1203)
        src = rng.integers(0, 6, size=(4, 30, 30)).astype(np.float64)  # tie-heavy
        render = np.clip(src * 1.7 + rng.integers(0, 3, size=src.shape), 0, 255)
        got = pi.f5_rail_mass_and_monotone(render, src)["spearman_render_vs_source"]
        want = float(spearmanr(render.ravel(), src.ravel()).statistic)
        self.assertLessEqual(abs(got - want), 1e-12)

    def test_matches_scipy_on_no_tie_fixture(self):
        from scipy.stats import spearmanr
        rng = np.random.default_rng(7)
        src = rng.random((2, 50, 50)) * 200.0
        render = src ** 1.3
        got = pi.f5_rail_mass_and_monotone(render, src)["spearman_render_vs_source"]
        want = float(spearmanr(render.ravel(), src.ravel()).statistic)
        self.assertLessEqual(abs(got - want), 1e-12)

    def test_differs_from_ordinal_rank_bug_on_ties(self):
        # The shipped bug: ordinal ranks via argsort(argsort(x)). On the
        # tie-heavy fixture above the ordinal result is measurably wrong, so
        # the corrected value must differ from it (the test can detect the bug).
        rng = np.random.default_rng(1203)
        src = rng.integers(0, 6, size=(4, 30, 30)).astype(np.float64)
        render = np.clip(src * 1.7 + rng.integers(0, 3, size=src.shape), 0, 255)
        av, sv = render.ravel(), src.ravel()
        ar = np.argsort(np.argsort(av)); sr = np.argsort(np.argsort(sv))
        ordinal = float(np.corrcoef(ar, sr)[0, 1])
        got = pi.f5_rail_mass_and_monotone(render, src)["spearman_render_vs_source"]
        self.assertGreater(abs(got - ordinal), 1e-6)

    def test_all_tied_variable_is_nan_like_reference(self):
        from scipy.stats import spearmanr
        src = np.full((2, 10, 10), 42.0)
        render = np.arange(200, dtype=np.float64).reshape(2, 10, 10)
        got = pi.f5_rail_mass_and_monotone(render, src)["spearman_render_vs_source"]
        want = float(spearmanr(render.ravel(), src.ravel()).statistic)
        self.assertTrue(np.isnan(got) and np.isnan(want))


if __name__ == "__main__":
    unittest.main(verbosity=2)
