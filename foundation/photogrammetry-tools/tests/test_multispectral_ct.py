"""
Synthetic checks for the multispectral-to-CT alignment helpers (multispectral/ct).

Run with:  python -m unittest discover -s tests   (from foundation/photogrammetry-tools), in an
environment with the multispectral requirements; skipped where OpenCV is missing.
"""

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "multispectral", "ct"))
try:
    import cv2
    import ct_channels
except ImportError:
    cv2 = None
try:
    import check_mesh_relief
except ImportError:      # register_ir's dependencies (trimesh, embreex) are not installed
    check_mesh_relief = None


@unittest.skipIf(cv2 is None, "needs OpenCV")
class ShadeTest(unittest.TestCase):
    PX = 0.035  # mm per sample

    def test_slope_facing_the_light_is_brighter(self):
        x = np.arange(200, dtype=np.float32) * self.PX
        h = np.tile(np.where(x < x.mean(), x, 2 * x.mean() - x) * 0.3, (50, 1)).astype(np.float32)  # a ridge along y
        from_right = ct_channels.shade(h, self.PX, 0, 40)
        from_left = ct_channels.shade(h, self.PX, 180, 40)
        right_flank, left_flank = from_right[25, 150], from_right[25, 50]
        self.assertGreater(right_flank, left_flank)
        self.assertAlmostEqual(float(from_left[25, 50]), float(right_flank), places=4)
        # a light along y does not tell the two flanks apart
        along = ct_channels.shade(h, self.PX, 90, 40)
        self.assertAlmostEqual(float(along[25, 50]), float(along[25, 150]), places=4)

    def test_step_casts_a_shadow_away_from_the_light(self):
        h = np.zeros((40, 300), np.float32)
        h[:, 150:] = 0.5                                   # a 0.5 mm step up towards +x
        s = ct_channels.shade(h, self.PX, 0, 40)           # lit from +x
        reach = 0.5 / np.tan(np.radians(40)) / self.PX     # shadow length in samples
        self.assertLess(s[20, 150 - int(0.5 * reach)], 0.05)
        self.assertGreater(s[20, 150 - int(1.5 * reach)], 0.5)
        self.assertGreater(s[20, 200], 0.5)


@unittest.skipIf(check_mesh_relief is None, "needs the multispectral requirements")
class MeshReliefTest(unittest.TestCase):
    def test_recovers_a_known_shift(self):
        rng = np.random.default_rng(0)
        relief = cv2.GaussianBlur(rng.normal(size=(420, 520)).astype(np.float32), (0, 0), 4) * 2  # mm
        ct = 1500 + relief
        dx, dy = 3, -2                                     # the mesh shows the same relief 3 px right, 2 px up
        mesh = 1500 + np.roll(relief, (dy, dx), (0, 1)) * 0.7
        mask = np.ones(ct.shape, bool)
        res = check_mesh_relief.offsets(mesh, mask, ct, mask)
        self.assertGreater(len(res), 20)
        self.assertLess(abs(np.median(res[:, 2]) - dx), 0.2)
        self.assertLess(abs(np.median(res[:, 3]) - dy), 0.2)
        self.assertGreater(np.median(res[:, 4]), 0.9)


if __name__ == "__main__":
    unittest.main()
