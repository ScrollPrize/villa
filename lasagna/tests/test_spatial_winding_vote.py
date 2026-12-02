import unittest

import numpy as np

from lasagna import spatial_winding_vote as vote


class ReciprocalWindingVote(unittest.TestCase):
    def setUp(self):
        self.volume = np.full((100, 36, 36), 12, dtype=np.uint8)
        for z in (12, 40, 68):
            self.volume[z-2:z+3] = 180
        self.x, self.y = np.meshgrid(np.arange(4., 33., 7), np.arange(4., 33., 7))
        self.normal = np.zeros((*self.x.shape, 3), dtype=float)
        self.normal[..., 2] = 1.
        self.domain = np.ones(self.x.shape, dtype=bool)
        self.params = {"march_max_vox": 80., "air_min_run_vox": 14., "anchor_snap_vox": 6.}

    def trace(self, heights, volume=None):
        volume = self.volume if volume is None else volume
        height = np.broadcast_to(heights, self.x.shape)
        a = np.stack((self.x, self.y, np.full_like(self.x, 12.)), axis=-1)
        b = a + height[..., None] * self.normal
        u = self.normal.reshape(-1, 3)
        f = vote.path_orders(a.reshape(-1, 3), u, height.ravel(), volume, np.zeros(3),
                             80., self.params).reshape(height.shape)
        r = vote.path_orders(b.reshape(-1, 3), -u, height.ravel(), volume, np.zeros(3),
                             80., self.params).reshape(height.shape)
        return f, r, vote.spatial_verdict(f, r, self.domain)

    def test_known_adjacent_winding_on_separate_native_rays(self):
        f, r, result = self.trace(28.)
        self.assertTrue(np.all((f == vote.ONE) & (r == vote.ONE)))
        self.assertEqual(result["one_separator_both"], self.domain.size)
        self.assertFalse(result["refused"])

    def test_spatially_coherent_second_winding_is_refused(self):
        heights = np.full(self.x.shape, 28.)
        heights[:, 2:] = 56.
        f, r, result = self.trace(heights)
        self.assertTrue(np.all((f[:, 2:] == vote.MULTIPLE) & (r[:, 2:] == vote.MULTIPLE)))
        self.assertTrue(result["regimes"]["extra_separator"]["spanning"])
        self.assertTrue(result["refused"])

    def test_identical_vote_counts_do_not_equate_compact_patches_and_scatter(self):
        a = np.ones((8, 8), dtype=np.int8)
        b = a.copy()
        a[:, :2] = vote.MULTIPLE
        b[::2, ::2] = vote.MULTIPLE
        mask = np.ones_like(a, dtype=bool)
        self.assertEqual(np.count_nonzero(a == vote.MULTIPLE), np.count_nonzero(b == vote.MULTIPLE))
        self.assertTrue(vote.spatial_verdict(a, a, mask)["refused"])
        self.assertFalse(vote.spatial_verdict(b, b, mask)["refused"])

    def test_compact_packet_and_missing_data_cannot_vote(self):
        volume = self.volume.copy()
        volume[10:43] = 180
        f, r, result = self.trace(28., volume)
        self.assertTrue(np.all(f == vote.UNKNOWN))
        self.assertTrue(np.all(r == vote.UNKNOWN))
        self.assertFalse(result["refused"])
        volume = self.volume.copy()
        volume[30] = 0
        _, _, result = self.trace(56., volume)
        self.assertEqual(result["paired_orders"], 0)
        self.assertFalse(result["refused"])

    def test_roi_exit_and_missing_trilinear_corner_are_unknown(self):
        x = np.array([[1.5, 1., 12.]])
        u = np.array([[0., 0., 1.]])
        roi = (np.zeros(3), np.array([36., 36., 32.]))
        o = vote.path_orders(x, u, np.array([28.]), self.volume, np.zeros(3), 80., self.params, roi)
        self.assertEqual(o[0], vote.UNKNOWN)
        volume = self.volume.copy()
        volume[21, 1, 2] = 0
        profile = vote._native_profiles(x, u, volume, np.zeros(3), np.arange(29.), None)[0]
        self.assertTrue(np.isnan(profile[9]))
        # A corner with zero interpolation weight does not remove a native centre.
        x[0, 0] = 1.
        profile = vote._native_profiles(x, u, volume, np.zeros(3), np.arange(29.), None)[0]
        self.assertEqual(profile[9], 12.)

    def test_one_direction_without_a_second_supported_path_cannot_veto(self):
        multi = np.full(self.domain.shape, vote.MULTIPLE, dtype=np.int8)
        unknown = np.full_like(multi, vote.UNKNOWN)
        result = vote.spatial_verdict(multi, unknown, self.domain)
        self.assertFalse(result["refused"])
        self.assertEqual(result["paired_orders"], 0)

    def test_transposing_the_surface_preserves_the_veto(self):
        far = np.ones(self.domain.shape, dtype=np.int8)
        far[:, 1:3] = vote.MULTIPLE
        good = np.ones_like(far)
        a = vote.spatial_verdict(far, good, self.domain)
        b = vote.spatial_verdict(far.T, good.T, self.domain.T)
        self.assertEqual(a, b)

    def test_one_witness_wide_bridge_cannot_make_a_spanning_patch(self):
        orders = np.ones((11, 11), dtype=np.int8)
        orders[4:7, 4:7] = vote.MULTIPLE
        orders[5, :] = vote.MULTIPLE
        output = vote.spatial_verdict(orders, orders, np.ones_like(orders, dtype=bool))
        self.assertFalse(output["refused"])
        self.assertEqual(output["regimes"]["extra_separator"]["largest_patch"], 9)

    def test_cells_collapsed_or_folded_in_world_space_cannot_form_a_patch(self):
        y, x = np.mgrid[:3, :3]
        grid = np.stack((10. * x, 10. * y, np.zeros_like(x)), axis=-1)
        regular = vote._independent_cells(grid, 4.)
        self.assertTrue(regular.all())
        rotated = grid[..., [2, 0, 1]] + (320., -15., 2.)
        np.testing.assert_array_equal(regular, vote._independent_cells(rotated, 4.))
        flat = grid.copy()
        flat[..., 1] = .05 * y
        cells = vote._independent_cells(flat, 4.)
        self.assertFalse(cells.any())
        wrong = np.full((3, 3), vote.MULTIPLE, dtype=np.int8)
        result = vote.spatial_verdict(wrong, wrong, np.ones_like(wrong, dtype=bool), cells)
        self.assertEqual(result["paired_orders"], 9)
        self.assertEqual(result["independent_cells"], 0)
        self.assertFalse(result["refused"])
        folded = grid[:2, :2].copy()
        folded[1, 1] = folded[0, 0]
        self.assertFalse(vote._independent_cells(folded, 4.)[0, 0])

    def test_one_bright_native_sample_cannot_certify_paper_between_dark_runs(self):
        for thickness, expected in ((1, vote.UNKNOWN), (2, vote.MULTIPLE)):
            profile = np.r_[np.full(5, 180.), np.full(20, 12.), np.full(thickness, 180.),
                            np.full(20, 12.), np.full(5, 180.)]
            self.assertEqual(vote._gap_order(profile, len(profile) - 2, 80., 14., 6.), expected)
            self.assertEqual(vote._gap_order(profile[::-1], len(profile) - 2, 80., 14., 6.), expected)

    def test_reverse_ray_finds_paper_hidden_from_forward_path(self):
        volume = np.full((100, 20, 90), 12, dtype=np.uint8)
        volume[10:15] = 180
        volume[66:71] = 180
        volume[38:43, :, 28:] = 180
        start = np.array([[14., 8., 12.]])
        fit = np.array([[14., 8., 68.]])
        # The forward normal misses the middle sheet. The non-collinear
        # reverse ray intersects it at x=35, seeing two resolved separators.
        f = vote.path_orders(start, np.array([[0., 0., 1.]]), np.array([56.]),
                             volume, np.zeros(3), 80., self.params)
        r = vote.path_orders(fit, np.array([[.6, 0., -.8]]), np.array([70.]),
                             volume, np.zeros(3), 80., self.params)
        self.assertEqual((f[0], r[0]), (vote.ONE, vote.MULTIPLE))

    def test_only_a_native_coincident_surface_witnesses_no_move(self):
        middle = np.array([[12., 12., 40.]])
        axis = np.array([[0., 0., 1.]])
        for direction in (axis, -axis):
            answer = vote.path_orders(middle, direction, np.zeros(1), self.volume,
                                      np.zeros(3), 80., self.params)
            self.assertEqual(answer[0], vote.COINCIDENT)

    def test_both_paths_use_their_own_anchor_and_orientation(self):
        start = np.stack((self.x, self.y, np.full_like(self.x, 12.)), axis=-1)
        fit = start.copy()
        fit[..., 2] = 68.
        params = {**self.params, "proj_radius_vox": 4., "dense_step_vox": 7.}
        calls = []
        def intersect_analytic_plane(origin, axis, selected, target, support, radius):
            calls.append(int(selected.sum()))
            height = np.full(selected.shape, np.nan)
            height[selected] = (target[0, 0, 2] - origin[selected, 2]) / axis[selected, 2]
            return height, None
        result = vote.assess(start, fit, self.normal, -self.normal, self.domain, self.domain,
                             self.domain, np.full(self.domain.shape, 56.), self.volume, np.zeros(3),
                             80., params, intersect_analytic_plane)
        self.assertEqual(calls, [4])
        self.assertEqual(result["paired_orders"], 4)
        self.assertTrue(result["refused"])

    def test_public_default_gate_refuses_a_resolved_skip_without_a_field(self):
        prior = {"verdict": 1, "accepted": True, "evidence": {"gap_vote_counts": [0, 25, 0]},
                 "refusal_reason": None}
        start = np.stack((self.x, self.y, np.full_like(self.x, 12.)), axis=-1)
        fit = start.copy()
        fit[..., 2] = 68.
        params = {**self.params, "proj_radius_vox": 4., "dense_step_vox": 7.}
        def height_to_plane(source, axis, selected, target, support, radius):
            heights = np.full(selected.shape, np.nan)
            heights[selected] = (target[0, 0, 2] - source[selected, 2]) / axis[selected, 2]
            return heights, None
        vote.check_default_vote(prior, False, start, fit, self.normal, self.normal,
                                self.domain, self.domain, self.domain, np.full(self.domain.shape, 56.),
                                self.volume, np.zeros(3), 80., params, height_to_plane)
        self.assertFalse(prior["accepted"])
        self.assertEqual(prior["verdict"], -1)
        self.assertIn("extra separator", prior["refusal_reason"])
        self.assertEqual(prior["evidence"]["gap_vote_counts"], [0, 25, 0])

    def test_complete_mode_and_prior_refusals_are_untouched(self):
        for full_mode, accepted in ((True, True), (True, False), (False, False)):
            prior = {"accepted": accepted, "verdict": 1 if accepted else 0,
                     "evidence": {"prior": 1}, "refusal_reason": None if accepted else "original"}
            unchanged = {**prior, "evidence": dict(prior["evidence"])}
            vote.check_default_vote(prior, full_mode, start=None, fitted=None, start_axis=None,
                                    fit_axis=None, start_mask=None, fit_mask=None, domain=None, fit_height=None,
                                    volume=None, origin=None, threshold=None, params=None, project=None)
            self.assertEqual(prior, unchanged)

    def test_nonzero_corner_outside_requested_roi_cannot_supply_an_air_witness(self):
        x = np.array([[1.5, 1., 12.]])
        u = np.array([[0., 0., 1.]])
        roi = (np.zeros(3), np.array([2., 36., 100.]))
        profile = vote._native_profiles(x, u, self.volume, np.zeros(3), np.array([0., 1.]), roi)
        self.assertTrue(np.isnan(profile).all())


class PublicOffsetSurfaceIntegration(unittest.TestCase):
    """Exercises the real engine as soon as the signed l1b05 base is available."""

    def setUp(self):
        from importlib.util import find_spec
        if find_spec("lasagna.offset_ct_snap") is None:
            self.skipTest("The signed l1b05 engine has not been restored in this workspace")
        from lasagna import offset_ct_snap as engine
        self.engine = engine

    @staticmethod
    def phantom(with_shelf):
        height, width = 176, 276
        z = np.arange(260, dtype=np.float32)
        native = np.full(len(z), 14., dtype=np.float32)
        for ridge in (80., 156., 194.):
            native += 170. * np.exp(-.5 * ((z - ridge) / 2.) ** 2)
        volume = np.broadcast_to(native.round().astype(np.uint8)[:, None, None],
                                 (len(z), height, width)).copy()
        if with_shelf:
            shelf = np.rint(170. * np.exp(-.5 * ((z - 118.) / 2.) ** 2)).astype(np.uint8)
            volume[:, :, 105:181] += shelf[:, None, None]
        x, y = np.meshgrid(np.arange(20., 261., 4.), np.arange(20., 153., 4.))
        start = np.stack((x, y, np.full_like(x, 80.)), axis=-1)
        fit = start.copy()
        fit[..., 2] = 156.
        return start, fit, volume

    def run_engine(self, with_shelf, complete):
        start, fit, vol = self.phantom(with_shelf)
        sign = 1 if np.median(self.engine.step_normal(start, 1.)[..., 2]) > 0 else -1
        return self.engine.snap_offset_surface(start, fit, vol, np.zeros(3), sign,
                                               allow_march_fallback=complete)

    def test_real_entry_adjacent_sheet_and_full_mode_export_identical_coordinates(self):
        default = self.run_engine(False, False)
        complete = self.run_engine(False, True)
        self.assertTrue(default["accepted"])
        self.assertTrue(complete["accepted"])
        self.assertGreater(default["evidence"]["reciprocal_winding"]["one_separator_both"], 0)
        self.assertNotIn("reciprocal_winding", complete["evidence"])
        for name in ("xyz", "state", "domain"):
            np.testing.assert_array_equal(default[name], complete[name])

    def test_real_entry_spanning_second_separator_abstains_with_original_vote_preserved(self):
        default = self.run_engine(True, False)
        complete = self.run_engine(True, True)
        counts = default["evidence"]["gap_vote_counts"]
        self.assertGreater(counts[1], max(counts[0], counts[2]))
        self.assertTrue(default["evidence"]["reciprocal_winding"]["refused"])
        self.assertFalse(default["accepted"])
        self.assertEqual(default["verdict"], -1)
        self.assertFalse(np.any(default["state"]))
        self.assertTrue(complete["accepted"])
        self.assertNotIn("reciprocal_winding", complete["evidence"])
