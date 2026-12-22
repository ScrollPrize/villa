"""Fixed-boundary same-band recovery at the coordinates exported to the two mesh judges."""

import unittest

import numpy as np

from lasagna.mesh_integrity import (
    EDGE_LIMIT,
    _Mesh,
    _coupled_repair,
    _crown_repair,
    _positive_motion,
    guard_export_geometry,
    segment_min_ct,
)


def fixture():
    # Five consecutive lengths: 6, 8, 10, 8, 6. The fixed interval [12,38]
    # is longer than 3*8, so the two central faulty endpoints cannot solve the
    # defect alone. The outer interval [6,44] is shorter than 5*8.
    x = np.array([6, 12, 20, 30, 38, 44], dtype=float)
    y = np.array([8, 12, 16], dtype=float)
    xx, yy = np.meshgrid(x, y)
    origin = np.array([40000., 18000., 9000.])
    xyz = np.stack((xx, yy, np.full_like(xx, 20)), axis=-1) + origin
    vol = np.full((40, 32, 56), 30, np.uint8)
    vol[20] = 170
    return xyz, vol, origin


def run_patch(xyz, vol, org, max_shift=4., roi=None, check_previous=False):
    xyz = xyz.astype(np.float32).astype(float)
    q = xyz.reshape(-1, 3).copy()
    previous = q.copy()
    live = np.ones(q.shape[0], bool)
    mesh = _Mesh(live.reshape(xyz.shape[:2]), previous, previous, previous, live, False)
    primitive = np.arange(len(mesh.vertices))
    broken = np.r_[mesh.defects(q, primitive), False]
    if check_previous:
        _coupled_repair(mesh, q, previous, broken, vol, org, 70., 80., roi, max_shift)
    before = q.copy()
    ev = _crown_repair(mesh, q, previous, live, broken, previous, previous,
                       vol, org, 70., 80., roi, max_shift, 12)
    return q.reshape(xyz.shape), before.reshape(xyz.shape), mesh.counts(q, live), ev


class CrownRepair(unittest.TestCase):
    def test_two_sound_shoulders_are_needed_and_both_outside_rails_stay_fixed(self):
        xyz, vol, org = fixture()
        self.assertGreater(xyz[1, 4, 0]-xyz[1, 1, 0], 3*EDGE_LIMIT)
        self.assertLess(xyz[1, 5, 0]-xyz[1, 0, 0], 5*EDGE_LIMIT)
        output, previous, remaining, ev = run_patch(xyz, vol, org, check_previous=True)
        np.testing.assert_array_equal(previous, xyz)
        self.assertEqual(ev["patches"], 1)
        self.assertEqual(ev["healthy_shoulders_moved"], 2)
        self.assertEqual(ev["repaired_edges"], 1)
        self.assertEqual(ev["repaired_faces"], 0)
        self.assertEqual(remaining, (2, 0))  # Two separate defects in the immutable top/bottom rails.
        np.testing.assert_array_equal(output[[0, 2]], xyz[[0, 2]])
        np.testing.assert_array_equal(output[1, [0, 5]], xyz[1, [0, 5]])
        np.testing.assert_array_equal(output[:, :, 2], xyz[:, :, 2])
        np.testing.assert_array_equal(output, output.astype(np.float32).astype(float))
        self.assertLessEqual(np.linalg.norm(np.diff(output[1], axis=0), axis=1).max(), EDGE_LIMIT)
        self.assertLessEqual(np.linalg.norm(output-xyz, axis=2).max(), 4.)

    def test_native_axis_permutation_and_grid_transpose_preserve_the_constructive_case(self):
        xyz, vol, org = fixture()
        perm = [2, 0, 1]
        # New XYZ = old ZXY, so arrays (new Z,Y,X) = (old Y,X,Z).
        expected, _, _, _ = run_patch(xyz, vol, org)
        out, _, _, ev = run_patch(xyz.transpose(1, 0, 2)[:, :, perm], vol.transpose(1, 2, 0), org[perm])
        self.assertEqual(ev["patches"], 1)
        np.testing.assert_array_equal(out, expected.transpose(1, 0, 2)[:, :, perm])

    def test_dark_pore_and_a_second_turn_touching_between_guide_sites_both_veto_the_whole_motion(self):
        for kind in ("pore", "touch", "missing_air"):
            with self.subTest(kind=kind):
                xyz, vol, org = fixture()
                if kind == "pore":
                    vol[20, 11, 25] = 30
                elif kind == "touch":
                    vol[25] = 170
                    vol[21:25, 11, 25] = 170
                else:
                    vol[21, 11, 25] = 0
                # These hard cases cannot be detected on the old central rail alone.
                self.assertGreater(segment_min_ct(xyz[1, :-1], xyz[1, 1:], vol, org).min(), 80.)
                out, _, remaining, ev = run_patch(xyz, vol, org)
                np.testing.assert_array_equal(out, xyz)
                self.assertEqual(ev["rejected_by_scan"], 1)
                self.assertEqual(ev["patches"], 0)
                self.assertEqual(remaining, (3, 0))

    def test_radii_and_native_roi_are_enforced_and_the_public_guard_records_the_pass(self):
        xyz, vol, org = fixture()
        for kw in (dict(max_shift=.75), dict(roi=(org+[0., 0., 20.], org+[56., 32., 40.]))):
            out, _, _, ev = run_patch(xyz, vol, org, **kw)
            np.testing.assert_array_equal(out, xyz)
            self.assertEqual(ev["patches"], 0)
        states = np.ones(xyz.shape[:2], np.uint8)
        _, _, report = guard_export_geometry(
            xyz, states, xyz, xyz, vol, org, 70., 80., preserve_existing=True,
            absolute_overlay=True, fallback_xyz=xyz, fallback_state=states,
            hole_domain=np.ones_like(states, bool), measured_band_reach=12)
        self.assertEqual(report["crown_repair"]["patches"], 1)
        self.assertEqual(report["edge_violations_after"], 0)
        self.assertEqual(report["face_violations_after"], 0)
        self.assertEqual(report["dark_after"], 0)

    def test_a_larger_caller_radius_cannot_expand_the_four_voxel_tangent_budget(self):
        xyz, vol, org = fixture()
        xyz[:, :, 0] = org[0] + np.array([6., 8., 11., 31., 34., 42.])
        out, _, remaining, ev = run_patch(xyz, vol, org, max_shift=50.)
        np.testing.assert_array_equal(out, xyz)
        self.assertEqual(ev["patches"], 0)
        self.assertEqual(remaining, (3, 0))

    def test_even_a_temporary_triangle_inversion_is_a_refusal(self):
        # A signed area (t-1/2)^2-1/16 is positive at t=0 and 1 but
        # inverted during the proposed movement.
        n = np.array([[[0., 0., 1.]]])
        good = _positive_motion(n*(3./16), -n, n, n)
        self.assertFalse(good[0, 0])


if __name__ == "__main__":
    unittest.main()
