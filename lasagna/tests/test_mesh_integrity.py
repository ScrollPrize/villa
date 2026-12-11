"""Continuous CT interpolation and pre-export grid safety regressions."""

import itertools
import unittest

import numpy as np
from numpy.polynomial import Polynomial

from lasagna.mesh_integrity import guard_export_geometry, segment_min_ct


def test_sequence_origin_with_two_bands_and_roi():
    r, c = np.indices((9, 9))
    fit = np.stack((4 + 2*c, 4 + 2*r, np.full_like(r, 20)), axis=-1).astype(float)
    state = np.zeros(r.shape, np.uint8)
    state[:, :4] = 1
    proposed = fit.copy()
    proposed[state == 0] = -1.
    volume = np.full((48, 48, 48), 30, dtype=np.uint8)
    volume[[20, 26]] = 170
    for origin in ([0., 0., 0.], (0., 0., 0.)):
        xyz, mask, evidence = guard_export_geometry(
            proposed, state, fit, fit, volume, origin, 80., 80.,
            roi=([1., 1., 1.], [47., 47., 47.]), preserve_existing=True,
            absolute_overlay=True, fallback_xyz=proposed, fallback_state=state,
            hole_domain=np.ones_like(state, bool), measured_band_reach=12)
        assert mask[4, 4] == 3 and xyz[4, 4, 2] == 20.
        assert evidence["measured_bands"]["ruled_out_by_air_cut"] > 0


def test_bright_segment_rejects_an_unknown_native_contributor():
    from lasagna.mesh_integrity import _segment_has_native_support

    volume = np.full((32, 21, 21), 170, dtype=np.uint8)
    a = np.array([4., 8., 20.25])
    b = np.array([10., 8., 20.25])
    org = np.zeros(3)
    assert _segment_has_native_support(a, b, volume, org, None)
    volume[21, 8, 7] = 0
    assert segment_min_ct(a[None], b[None], volume, org)[0] >= 127.5
    assert not _segment_has_native_support(a, b, volume, org, None)
    assert not _segment_has_native_support(b, a, volume, org, None)
    # A zero off the segment's interpolation stencil is compatible with the edge.
    assert _segment_has_native_support(a+[0.,1.,0.], b+[0.,1.,0.], volume, org, None)


def test_reopened_dangling_edge_requires_observed_native_support():
    row, column = np.indices((9, 9))
    fit = np.stack((8 + 6*column, 8 + 6*row, np.full(row.shape, 20.25)), axis=-1)
    state = np.zeros(row.shape, dtype=np.uint8)
    for site in [(6, 5), (5, 6), (3, 5), (4, 4), (7, 4), (5, 3), (6, 3)]:
        state[site] = 1
    centre, west = (5, 5), (5, 4)
    allowed = np.zeros(row.shape, dtype=bool)
    allowed[centre] = allowed[west] = True
    old = np.where(state[..., None] > 0, fit, -1.)
    volume = np.full((48, 72, 72), 30, dtype=np.uint8)
    volume[20:22] = 170

    def run():
        return check(old, state, fit, fit, volume, fallback_xyz=old, fallback_state=state,
                     preserve_existing=True, absolute_overlay=True, hole_domain=allowed,
                     measured_band_reach=12)

    clean, clean_state, _ = run()
    assert clean_state[west] and clean_state[centre]
    np.testing.assert_array_equal(clean[[5, 5], [4, 5]], fit[[5, 5], [4, 5]])
    x, y = (clean[west][:2] + clean[centre][:2]) / 2
    voxel = np.array([x, y, 21])
    volume[21, int(y), int(x)] = 0
    found, final, _ = run()
    if final[west] and final[centre]:
        # A native voxel contributes exactly inside its open unit cube.
        lo, hi = 0., 1.
        for start, stop, k in zip(found[west], found[centre], voxel):
            if start == stop:
                if abs(start-k) >= 1:
                    return
            else:
                first, last = sorted(((k-1-start)/(stop-start), (k+1-start)/(stop-start)))
                lo, hi = max(lo, first), min(hi, last)
        assert lo >= hi, "a reopened cardinal edge interpolates an unknown voxel"


def exact_reference(a, b, volume):
    """Independent trilinear polynomial from each voxel's eight corner intensities."""
    limit = np.array(volume.shape[::-1]) - 1
    if not ((a >= 0) & (b >= 0) & (a <= limit) & (b <= limit)).all():
        return -np.inf
    delta = b - a
    cuts = {0., 1.}
    for axis, step in enumerate(delta):
        if step:
            for plane in range(int(np.ceil(min(a[axis], b[axis]))),
                               int(np.floor(max(a[axis], b[axis])))+1):
                t = (plane - a[axis])/step
                if 0 < t < 1:
                    cuts.add(t)
    bounds = sorted(cuts)
    best = np.inf
    for lo, hi in zip(bounds, bounds[1:]):
        cell = np.minimum(np.floor(a + .5*(lo+hi)*delta).astype(int), limit-1)
        weights = [Polynomial([x, dx]) for x, dx in zip(a + lo*delta - cell, (hi-lo)*delta)]
        poly = Polynomial([0.])
        for corner in itertools.product(range(2), repeat=3):
            weight = Polynomial([1.])
            for bit, w in zip(corner, weights):
                weight *= w if bit else 1-w
            ix, iy, iz = cell + corner
            poly += weight * volume[iz, iy, ix]
        t = [0., 1.]
        t.extend(float(r.real) for r in poly.deriv().roots()
                 if np.isreal(r) and 0 < r.real < 1)
        best = min(best, min(poly(np.array(t))))
    return best


class Interpolation(unittest.TestCase):
    def test_cube_with_interior_minimum_and_simultaneous_crossings(self):
        cube = np.zeros((2, 2, 2), np.uint8)
        cube[0, 0, 0] = cube[1, 1, 1] = 150
        origin = np.array([33000, 50000, 32000])
        a = origin + np.zeros((1, 3))
        np.testing.assert_allclose(segment_min_ct(a, a+1, cube, origin), [37.5], atol=1e-12)
        rng = np.random.default_rng(291)
        vol = rng.integers(0, 256, (7, 8, 9), dtype=np.uint8)
        a = np.vstack((rng.uniform(0, 3, (14, 3)), [0, 0, 0], [5, 2, 2], [8, 7, 6], [-1, 0, 0]))
        b = np.vstack((rng.uniform(2, 6, (14, 3)), [6, 6, 6], [5, 2, 2], [8, 3, 1], [8, 7, 6]))
        want = [exact_reference(x, y, vol) for x, y in zip(a, b)]
        np.testing.assert_allclose(segment_min_ct(a, b, vol, np.zeros(3)), want, rtol=0, atol=5e-10)
        np.testing.assert_allclose(segment_min_ct(b, a, vol, np.zeros(3)), want, rtol=0, atol=5e-10)

    def test_input_contract(self):
        vol = np.zeros((2, 2, 2), np.uint8)
        result = segment_min_ct(np.array([[np.nan, 0, 0], [2, 0, 0]]), np.ones((2, 3)), vol, np.zeros(3))
        self.assertTrue(np.isneginf(result).all())
        self.assertEqual(segment_min_ct(np.empty((0, 3)), np.empty((0, 3)), vol, np.zeros(3)).shape, (0,))


def grid(size=5, level=10):
    i, j = np.indices((size, size))
    return np.stack((2*j+3, 2*i+3, np.full_like(i, level)), axis=-1).astype(float)


def check(q, state, start, fit, vol, **kwargs):
    return guard_export_geometry(q, state, start, fit, vol, np.zeros(3), 70, 80, **kwargs)


class Geometry(unittest.TestCase):
    def test_repair_keeps_vertices_with_same_continuous_material(self):
        fit = grid()
        q = fit.copy()
        q[2, 2, 2] += 9.
        original = q.copy()
        state = np.ones(q.shape[:2], np.uint8)
        vol = np.full((30, 30, 30), 160, np.uint8)
        out, final, trace = check(np.asfortranarray(q), np.asfortranarray(state), fit, fit, vol,
                                  fallback_xyz=fit, fallback_state=state)
        self.assertEqual(trace["input_edge_violations"], 4)
        self.assertGreater(trace["geometry_moves"], 0)
        self.assertEqual(trace["withheld_geometry"], 0)
        np.testing.assert_array_equal(state, final)
        np.testing.assert_array_equal(q, original)
        for axis in (0, 1):
            self.assertLessEqual(np.linalg.norm(np.diff(out, axis=axis), axis=-1).max(), 8.)

    def test_separate_bright_sheets_do_not_authorize_motion_through_air(self):
        fit = grid()
        q = fit.copy()
        q[2, 2, 2] += 10.
        state = np.ones(q.shape[:2], np.uint8)
        volume = np.zeros((30, 30, 30), np.uint8)
        volume[[10, 20]] = 160
        _, final, diag = check(np.asfortranarray(q), np.asfortranarray(state), fit, fit, volume,
                               fallback_xyz=fit, fallback_state=state)
        self.assertEqual(diag["withheld_geometry"], 1)
        self.assertEqual(diag["geometry_moves"], 0)
        self.assertEqual(diag["final_delivered"], 24)
        self.assertEqual(final[2, 2], 0)

    def test_start_and_fit_have_independent_face_normals(self):
        fit = grid(2)
        start = fit[::-1].copy()
        state = np.ones((2, 2), np.uint8)
        volume = np.full((15, 15, 15), 160, np.uint8)
        for candidate in (start, fit):
            _, out, trace = check(candidate, state, start, fit, volume, max_shift=0.)
            self.assertEqual(trace["input_face_violations"], 2)
            self.assertEqual(trace["withheld_geometry"], 1)
            self.assertEqual(np.count_nonzero(out), 3)

    def test_two_bounded_moves_share_an_edge_correction(self):
        q = np.array([[[3., 4., 4.], [18., 4., 4.]]])
        state = np.ones((1, 2), np.uint8)
        vol = np.full((27, 27, 27), 150, np.uint8)
        out, kept, diag = check(q, state, q, q, vol)
        # At least seven voxels of total shortening: no single move within
        # the four-voxel displacement bound could have kept both endpoints.
        self.assertEqual(diag["coupled_repaired_edges"], 1)
        self.assertEqual(diag["withheld_geometry"], 0)
        np.testing.assert_array_equal(kept, state)
        self.assertLessEqual(np.linalg.norm(out[0, 1]-out[0, 0]), 8.)
        self.assertTrue((np.linalg.norm(out-q, axis=-1) <= 4.).all())

    def test_shortening_a_bright_to_bright_edge_cannot_bridge_air(self):
        q = np.array([[[3., 4., 4.], [18., 4., 4.]]])
        state = np.ones((1, 2), np.uint8)
        vol = np.full((27, 27, 27), 150, np.uint8)
        vol[:, :, 10] = 0
        _, kept, diag = check(q, state, q, q, vol)
        self.assertEqual(diag["coupled_repaired_edges"], 0)
        self.assertEqual(diag["coupled_material_vetoes"], 1)
        self.assertEqual(np.count_nonzero(kept), 1)

    def test_fold_needing_a_group_move_preserves_all_three_corners(self):
        q = np.array([[[6., 8., 8.], [9., 12., 8.]],
                      [[13., 8., 8.], [14., 14., 8.]]])
        fit = q.copy()
        fit[..., 1] = 20. - fit[..., 1]
        state = np.array([[1, 1], [1, 0]], np.uint8)
        vol = np.full((25, 25, 25), 150, np.uint8)
        # The shortest altitude of the reversed triangle is four voxels.
        # No one corner can unfold it alone under the 3.5-voxel bound.
        out, kept, diag = check(q, state, fit, fit, vol, max_shift=3.5)
        self.assertEqual(diag["coupled_repaired_faces"], 1)
        np.testing.assert_array_equal(kept, state)
        normal = np.cross(out[1, 0]-out[0, 0], out[0, 1]-out[0, 0])
        reference = np.cross(fit[1, 0]-fit[0, 0], fit[0, 1]-fit[0, 0])
        self.assertGreater(normal @ reference, 0.)
        edges = [out[1, 0]-out[0, 0], out[0, 1]-out[1, 0], out[0, 0]-out[0, 1]]
        altitude = np.linalg.norm(normal) / np.linalg.norm(edges, axis=1).max()
        self.assertGreaterEqual(altitude, 1.)
        self.assertGreater(np.linalg.norm(normal), .5*np.linalg.norm(reference))
        self.assertTrue((np.linalg.norm(out-q, axis=-1) <= 3.5).all())
        # This tighter radius can only produce a sub-voxel sliver. A change
        # of sign at floating-point precision is not a usable restoration.
        _, limited, trace = check(q, state, fit, fit, vol, max_shift=2.01)
        self.assertEqual(trace["coupled_repaired_faces"], 0)
        self.assertEqual(trace["coupled_subvoxel_face_vetoes"], 1)
        self.assertLess(np.count_nonzero(limited), np.count_nonzero(state))

    def test_readmit_only_redundant_abstention_on_connected_material(self):
        i, j = np.indices((3, 4))
        fit = np.stack((2*j+3, 2*i+3, np.full_like(i, 10)), axis=-1).astype(float)
        high = np.array([[0, 0, 1, 0], [1, 1, 1, 1], [0, 1, 0, 1]])
        q = fit.copy()
        q[..., 2] += 10*high
        state = np.full(i.shape, 3, np.uint8)
        vol = np.full((30, 30, 30), 150, np.uint8)
        out, kept, trace = check(q, state, fit, fit, vol, max_shift=0.)
        np.testing.assert_array_equal(out, q)
        self.assertEqual(trace["withheld_before_readmission"], 6)
        self.assertEqual(trace["readmitted_geometry"], 1)
        self.assertEqual(trace["readmitted_without_primitive"], 0)
        self.assertEqual(trace["withheld_geometry"], 5)
        self.assertEqual(kept[0, 2], 3)
        self.assertEqual(kept[2, 2], 0)
        for axis in (0, 1):
            adjacent = (kept.swapaxes(0, axis)[1:] > 0) & (kept.swapaxes(0, axis)[:-1] > 0)
            step = np.linalg.norm(np.diff(out.swapaxes(0, axis), axis=0), axis=-1)
            self.assertFalse(np.any(adjacent & (step > 8.)))

        # Both endpoints still pass the native CT check, but the only
        # re-exposed link from (0,2) to (1,2) would now cross a dark voxel.
        vol[20, 4, 7] = 0
        _, uncertain, second = check(q, state, fit, fit, vol, max_shift=0.)
        self.assertEqual(uncertain[0, 2], 0)
        self.assertEqual(second["readmitted_geometry"], 0)

    def test_inherited_long_edge_may_shorten_but_never_grow_by_a_float32_step(self):
        state = np.ones((1, 2), np.uint8)
        # Large absolute coordinates exercise the actual serialization grid.
        org = np.full(3, 32000.)
        before = org + np.array([[[2., 3., 3.], [12., 3., 3.]]])
        scan = np.full((24, 24, 24), 150, np.uint8)
        moved = before.copy()
        for end, expected in ((11.5, 2), (12., 2),
                              (float(np.nextafter(np.float32(32012.), np.float32(np.inf))) - org[0], 1)):
            moved[0, 1, 0] = org[0] + end
            _, kept, _ = guard_export_geometry(
                moved, state, before, before, scan, org, 70, 80, max_shift=0.,
                fallback_xyz=before, fallback_state=state, preserve_existing=True)
            self.assertEqual(np.count_nonzero(kept), expected)

    def test_unmeasurable_previous_face_cannot_justify_a_reopened_inversion(self):
        start = grid(2)
        candidate = start[::-1].copy()
        # IND6 excludes this sub-floating-area previous triangle before counting
        # folds. Its tiny negative sign cannot authorize a full-size inversion.
        previous = candidate.copy()
        previous[..., :2] = .01 + 1e-8 * previous[..., :2]
        states = np.ones((2, 2), np.uint8)
        volume = np.full((20, 20, 20), 150, np.uint8)
        _, kept, trace = check(candidate, states, start, candidate, volume,
                               preserve_existing=True, fallback_xyz=previous,
                               fallback_state=states, max_shift=0.)
        self.assertEqual(trace["input_face_violations"], 2)
        self.assertEqual(np.count_nonzero(kept), 3)
        self.assertEqual(trace["face_violations_after"], 0)

    def test_field_stage_cannot_redefine_the_precorrection_reference(self):
        from unittest.mock import patch
        from lasagna import offset_ct_snap as engine

        # The input branch delivers a ten-voxel edge; a mutable downstream
        # placement attempts to lengthen it by one voxel at the same index.
        fit = grid(3)
        fit[:, 1:, 0] += 8.
        state = np.ones(fit.shape[:2], dtype=np.uint8)
        vol = np.full((28, 28, 28), 150, np.uint8)
        vol[0] = 30

        def branch(start_xyz, fit_xyz, volume, org, sign, *, params, **kwargs):
            params["_input_domain"] = state > 0
            params["_grids"] = (start_xyz, fit_xyz)
            return dict(accepted=True, verdict=1, xyz=fit_xyz.copy(), state=state.copy(),
                        evidence={}, grid_step=2., median_fit_normal_move_vox=10.,
                        paper_threshold=50., fallback_marched=False, refusal_reason=None)

        def field(start, fit_grid, n0, n1, previous, old_state, *args, **kwargs):
            previous[:, 1:, 0] += 1.
            return previous, old_state, {}

        with patch.object(engine, "_snap_offset_surface_impl", side_effect=branch), \
             patch.object(engine.oriented_winding_flow, "place", side_effect=field), \
             patch.object(engine, "guard_export_geometry", wraps=guard_export_geometry) as final_guard:
            out = engine.snap_offset_surface(fit, fit, vol, np.zeros(3), 1,
                winding_field=object(), smooth_within_paper=True, allow_march_fallback=True)
        np.testing.assert_array_equal(final_guard.call_args.kwargs["fallback_xyz"], fit)
        self.assertTrue(final_guard.call_args.kwargs["preserve_existing"])
        self.assertEqual(out["evidence"]["mesh_integrity"]["policy"], "absolute over internal reference")
        published, live = out["xyz"], out["state"] > 0
        self.assertGreaterEqual(np.count_nonzero(live), int(np.ceil(.55 * state.size)))
        for axis in (0, 1):
            lengths = np.linalg.norm(np.diff(published, axis=axis), axis=-1)
            limits = np.full_like(lengths, 8.)
            both = (np.take(live, range(live.shape[axis]-1), axis=axis)
                    & np.take(live, range(1, live.shape[axis]), axis=axis))
            self.assertFalse(np.any(both & (lengths > limits)))

    def test_projection_and_footpoints_keep_serial_neighbours_on_2d_ties(self):
        from unittest.mock import patch
        from lasagna import offset_ct_snap as engine

        n = 65  # 4,225 queries exercise the multicore path.
        rows, cols = np.indices((n, n))
        start = np.stack((cols % 9, rows % 9, np.full_like(rows, 4)), axis=-1).astype(float)
        normals = np.zeros_like(start)
        normals[..., 2] = 1.
        target = start.copy()
        target[..., 0] += 0.5
        target[..., 2] += (rows + 2*cols) % 7
        all_sites = np.ones((n, n), bool)
        limited_sites = (rows < 3) & (cols < 3)

        def scientific_outputs():
            heights, projected = engine.project_on_rays(
                start, normals, all_sites, target, limited_sites, r_max=1.5)
            return (heights, projected, *engine.footpoints(
                start, normals, all_sites, rows * n + cols, target))

        def serial(tree, queries, **options):
            return tree.query(queries, workers=1, **options)

        with patch.object(engine, "query_tree", side_effect=serial):
            expected = scientific_outputs()
        actual = scientific_outputs()
        self.assertTrue(np.isnan(expected[0]).any())
        self.assertTrue(np.isfinite(expected[0]).any())
        for multicore, single in zip(actual, expected):
            np.testing.assert_array_equal(multicore, single)

    def test_isolated_missing_sites_reopen_including_a_shared_diagonal(self):
        fit = grid(7)
        volume = np.zeros((24, 24, 24), np.uint8)
        volume[10] = 170
        previous = np.ones((7, 7), np.uint8)
        previous[3, 3] = previous[2, 4] = 0
        absent = previous == 0
        xyz = fit.copy()
        xyz[absent] = -1.
        out, live, diag = check(xyz, previous, fit, fit, volume,
                                preserve_existing=True, absolute_overlay=True,
                                fallback_xyz=xyz, fallback_state=previous,
                                hole_domain=np.ones_like(previous, bool))
        np.testing.assert_array_equal(out[absent], fit[absent])
        np.testing.assert_array_equal(live[absent], [3, 3])
        evidence = diag["isolated_holes"]
        self.assertEqual(evidence["restored_without_prior"], 2)
        self.assertEqual(evidence["restored_geometry"], 0)
        self.assertEqual(diag["dark_after"], 0)

    def test_isolated_recovery_respects_vetoes_borders_and_original_anchors(self):
        fit = grid(7)
        vol = np.full((24, 24, 24), 170, np.uint8)
        state = np.ones((7, 7), np.uint8)
        state[0, 2] = state[2, 1] = state[2, 2] = state[4, 4] = 0
        domain = np.ones_like(state, bool)
        domain[4, 4] = False
        _, after, trace = check(fit, state, fit, fit, vol, hole_domain=domain)
        np.testing.assert_array_equal(after, state)
        self.assertEqual(trace["isolated_holes"]["enclosed_without_prior"], 0)

    def test_two_independent_directions_must_agree_and_the_diagonal_must_be_solid(self):
        fit = grid(7)
        mask = np.ones((7, 7), np.uint8)
        mask[3, 3] = 0
        allowed = np.ones_like(mask, bool)
        q = fit.copy()
        q[[2, 4], 3, 2] += 3.
        volume = np.full((26, 26, 26), 170, np.uint8)
        _, after, record = check(q, mask, fit, fit, volume, hole_domain=allowed)
        self.assertFalse(after[3, 3])
        self.assertEqual(record["isolated_holes"]["agreeing_predictions"], 0)
        volume[:] = 0
        volume[10] = 170
        # Halfway along the NE diagonal from (9,9,10) to (11,7,10).
        volume[10, 8, 10] = 0
        _, after, record = check(fit, mask, fit, fit, volume, hole_domain=allowed)
        self.assertFalse(after[3, 3])
        self.assertEqual(record["isolated_holes"]["agreeing_predictions"], 1)

    def test_two_viable_bands_or_a_native_material_veto_leave_the_site_open(self):
        fit = grid(7)
        state = np.ones((7, 7), np.uint8)
        state[3, 3] = 0
        vol = np.full((26, 26, 26), 170, np.uint8)
        vol[10, 9, 9] = 0
        allowed = np.ones_like(state, bool)
        _, after, rec = check(fit, state, fit, fit, vol, hole_domain=allowed)
        self.assertFalse(after[3, 3])
        self.assertEqual(rec["isolated_holes"]["ambiguous_bands"], 1)
        state[3, 3] = 1
        _, after, rec = check(fit, state, fit, fit, vol, hole_domain=allowed)
        self.assertFalse(after[3, 3])
        self.assertEqual(rec["isolated_holes"]["enclosed_without_prior"], 0)

    def test_a_geometric_hole_keeps_its_state_only_via_continuous_native_paper(self):
        from lasagna.mesh_integrity import _bridge_holes

        shape = (7, 7)
        fit = grid(7).reshape(-1, 3)
        centre = 3*7+3
        old_state = np.ones(49, np.uint8)
        old_state[centre] = 4
        for interrupted in (False, True):
            vol = np.zeros((25, 25, 25), np.uint8)
            vol[10:13] = 170
            if interrupted:
                vol[11] = 0
            original = fit.copy()
            original[centre, 2] = 12.
            q, state = original.copy(), old_state.copy()
            state[centre] = 0
            permitted = np.ones(shape, bool)
            d = _bridge_holes(q, state, state > 0, original, old_state, old_state > 0,
                              old_state > 0, permitted, fit, fit, shape, vol,
                              np.zeros(3), 70., 80., None, 4.)
            self.assertEqual(state[centre], 0 if interrupted else 4)
            self.assertEqual(d["restored_geometry"], 0 if interrupted else 1)
            self.assertEqual(d["restored_without_prior"], 0)

    def test_wrapper_propagates_the_per_vertex_winding_veto(self):
        from unittest.mock import patch
        from lasagna import offset_ct_snap as engine

        fit = grid(5)
        state = np.ones((5, 5), np.uint8)
        state[2, 2] = 0
        vol = np.zeros((22, 22, 22), np.uint8)
        vol[0] = 30
        vol[10] = 170

        def branch(start_xyz, fit_xyz, volume, org, sign, *, params, **kwargs):
            domain = np.ones(state.shape, bool)
            params["_input_domain"] = domain
            params["_hole_domain"] = domain.copy()
            params["_grids"] = (start_xyz, fit_xyz)
            return dict(accepted=True, verdict=1, xyz=fit_xyz.copy(), state=state.copy(),
                        evidence={}, grid_step=2., median_fit_normal_move_vox=10.,
                        paper_threshold=50., fallback_marched=False, refusal_reason=None)

        for veto in (True, False):
            def field(start, fit_grid, n0, n1, previous, old_state, *args, hole_veto, **kwargs):
                hole_veto[2, 2] = veto
                return previous, old_state, {}

            with patch.object(engine, "_snap_offset_surface_impl", side_effect=branch), \
                 patch.object(engine.oriented_winding_flow, "place", side_effect=field):
                out = engine.snap_offset_surface(fit, fit, vol, np.zeros(3), 1,
                                                 winding_field=object())
            self.assertEqual(out["state"][2, 2], 0 if veto else 3)
            rec = out["evidence"]["mesh_integrity"]["isolated_holes"]
            self.assertEqual(rec["restored_without_prior"], 0 if veto else 1)

    def _small_gap_fixture(self):
        fit = grid(8)
        fit[..., :2] = 3. + 2.*(fit[..., :2] - 3.)
        vol = np.full((32, 38, 38), 30, np.uint8)
        vol[10] = 170
        state = np.ones((8, 8), np.uint8)
        state[3:5, 3:5] = 0
        q = fit.copy()
        q[state == 0] = -1
        return fit, vol, state, q

    def test_complete_two_by_two_lacuna_recovers_only_the_four_missing_points(self):
        fit, vol, state, q = self._small_gap_fixture()
        q[0, 0, 2] += .125
        original = q.copy()
        out, kept, diag = check(q, state, fit, fit, vol, hole_domain=np.ones_like(state, bool))
        self.assertEqual(diag["small_lacunae"]["candidate_ceiling"], 4)
        self.assertEqual(diag["small_lacunae"]["without_prior"], 4)
        np.testing.assert_array_equal(out[state > 0], original[state > 0])
        np.testing.assert_array_equal(out[state == 0], fit[state == 0])
        np.testing.assert_array_equal(kept[3:5, 3:5], np.full((2, 2), 3))

    def test_lacuna_with_a_touching_turn_or_a_single_dark_interior_voxel_abstains(self):
        fit, vol, state, q = self._small_gap_fixture()
        vol[13] = 170
        cx, cy, z = fit[3, 3].astype(int)
        vol[11:13, cy+1, cx+1] = 170
        args = dict(hole_domain=np.ones_like(state, bool))
        _, kept, diag = check(q, state, fit, fit, vol, **args)
        np.testing.assert_array_equal(kept, state)
        self.assertEqual(diag["small_lacunae"]["candidate_ceiling"], 4)
        self.assertEqual(diag["small_lacunae"]["certified_components"], 0)
        vol[11:13, cy+1, cx+1] = 30
        # This pore lies strictly inside the triangle, one full voxel from
        # both axis edges and below the diagonal x+y=4. The three sides pass.
        vol[z, cy+1, cx+1] = 30
        tri = fit[[3, 4, 3], [3, 3, 4]]
        self.assertTrue((segment_min_ct(tri, np.roll(tri, -1, axis=0), vol, np.zeros(3)) > 80).all())
        _, kept, diag = check(q, state, fit, fit, vol, **args)
        np.testing.assert_array_equal(kept, state)
        self.assertEqual(diag["small_lacunae"]["agreeing_vertices"], 4)

    def test_lacuna_air_witnesses_require_native_signal_and_complete_roi(self):
        fit, vol, state, q = self._small_gap_fixture()
        dom = np.ones_like(state, bool)
        for missing_native_air, roi in ((True, None), (False, ([1., 1., 8.], [37., 37., 31.]))):
            vol[:] = 0 if missing_native_air else 30
            vol[10] = 170
            _, kept, diag = check(q, state, fit, fit, vol, hole_domain=dom, roi=roi)
            np.testing.assert_array_equal(kept, state)
            self.assertEqual(diag["small_lacunae"]["certified_components"], 0)
        vol[:] = 30
        vol[10] = 170
        dom[3, 3] = False
        _, kept, diag = check(q, state, fit, fit, vol, hole_domain=dom)
        np.testing.assert_array_equal(kept, state)
        self.assertEqual(diag["small_lacunae"]["candidate_ceiling"], 0)

    def test_separate_account_for_withdrawn_proposal_beyond_proven_air(self):
        from lasagna.mesh_integrity import _bridge_small_lacunae

        fit, vol, state_grid, _ = self._small_gap_fixture()
        vol[13] = 170
        shape = state_grid.shape
        flat = fit.reshape(-1, 3)
        missing = np.flatnonzero(state_grid.ravel() == 0)
        original = flat.copy()
        original[missing[0], 2] = 13.
        states = state_grid.ravel().copy()
        before = states.copy()
        before[missing[0]] = 4
        live = states > 0
        pos = flat.copy()
        report = _bridge_small_lacunae(
            pos, states, live, state_grid > 0, original, before, before > 0, before > 0,
            np.ones(shape, bool), flat, flat, shape, vol, np.zeros(3), 70., 80., None, 4.)
        self.assertEqual(report["independently_replaced"], 1)
        self.assertEqual(report["without_prior"], 3)
        self.assertEqual(report["same_material_geometry"], 0)
        np.testing.assert_array_equal(states[missing], [3, 3, 3, 3])
        np.testing.assert_array_equal(pos[missing], flat[missing])

    def _front_fixture(self, step=2):
        i, j = np.indices((9, 9))
        fit = np.stack((4+step*j, 4+step*i, np.full_like(i, 20)), axis=-1).astype(float)
        state = np.zeros(i.shape, np.uint8)
        state[:, :4] = 1
        old = fit.copy()
        old[state == 0] = -1.
        volume = np.full((48, 48, 48), 30, np.uint8)
        volume[20] = 170
        return fit, old, state, volume

    def _follow_front(self, fit, old, state, vol, *, allowed=None, reach=12, roi=None):
        if allowed is None:
            allowed = np.ones_like(state, bool)
        return check(old, state, fit, fit, vol, preserve_existing=True, absolute_overlay=True,
                     fallback_xyz=old, fallback_state=state, hole_domain=allowed,
                     measured_band_reach=reach, roi=roi)

    def test_preexisting_ct_front_recovers_one_row_and_excludes_another_winding(self):
        fit, old, state, vol = self._front_fixture()
        vol[26] = 170  # Inside the eight-voxel edge spheres, but separated by measured air.
        result, live, ev = self._follow_front(fit, old, state, vol)
        self.assertTrue((live[1:-1, 4] == 3).all())
        self.assertFalse(live[:, 5:].any())
        np.testing.assert_array_equal(result[state > 0], old[state > 0])
        np.testing.assert_array_equal(result[1:-1, 4, 2], np.full(7, 20.))
        self.assertGreater(ev["measured_bands"]["ruled_out_by_air_cut"], 0)
        self.assertEqual(ev["edge_violations_after"], 0)
        self.assertEqual(ev["dark_after"], 0)

    def test_permuting_the_native_scan_axes_keeps_the_same_certified_front(self):
        fit, old, state, vol = self._front_fixture()
        expected, live, _ = self._follow_front(fit, old, state, vol)
        perm = [2, 0, 1]
        changed, observed, _ = self._follow_front(fit[..., perm], old[..., perm], state, vol.transpose(1, 2, 0))
        np.testing.assert_array_equal(observed, live)
        np.testing.assert_array_equal(changed[observed > 0], expected[live > 0][:, perm])

    def test_ray_reach_must_observe_air_on_both_sides_of_a_thick_lamina(self):
        fit, old, state, vol = self._front_fixture()
        vol[17:24] = 170
        _, short, a = self._follow_front(fit, old, state, vol, reach=3)
        _, long, b = self._follow_front(fit, old, state, vol, reach=12)
        self.assertFalse(short[:, 4].any())
        self.assertTrue(long[4, 4])
        self.assertGreater(a["measured_bands"]["uncertified_anchor_or_ray"], 0)
        self.assertEqual(b["measured_bands"]["profile_reach_vox"], 12)

    def test_wrong_turn_and_contact_do_not_continue_a_missing_front(self):
        fit, old, state, vol = self._front_fixture()
        x, _, z = fit[4, 4].astype(int)
        vol[26] = 170
        allowed = np.zeros_like(state, bool)
        allowed[4, 4] = True
        vol[z, :, x:] = 30   # Only the wrong sheet survives under the query.
        _, observed, _ = self._follow_front(fit, old, state, vol, allowed=allowed)
        self.assertFalse(observed[4, 4])
        vol[z:27, :, x:] = 170  # The two sheets now touch; the intervening air curtain ends.
        _, observed, _ = self._follow_front(fit, old, state, vol, allowed=allowed)
        self.assertFalse(observed[4, 4])

    def test_a_dark_triangle_interior_and_a_missing_roi_witness_veto_extension(self):
        fit, old, state, vol = self._front_fixture(step=4)
        x, y, z = fit[4, 4].astype(int)
        allowed = np.zeros_like(state, bool)
        allowed[4, 4] = True
        vol[z, y+1, x-3] = 30
        # The pore is between the new vertex and the two fixed western sites.
        tri = fit[[4, 4, 5], [4, 3, 3]]
        self.assertTrue((segment_min_ct(tri, np.roll(tri, -1, axis=0), vol, np.zeros(3)) > 80).all())
        _, observed, _ = self._follow_front(fit, old, state, vol, allowed=allowed)
        self.assertFalse(observed[4, 4])
        vol[z, y+1, x-3] = 170
        _, observed, _ = self._follow_front(
            fit, old, state, vol, allowed=allowed, roi=([1., 1., 20.], [47., 47., 46.]))
        self.assertFalse(observed[4, 4])

    def test_no_virtual_neighbour_or_flipped_face_at_an_actual_grid_edge(self):
        from lasagna.mesh_integrity import _masked_fan, _real_ring

        fit = grid(5).reshape(-1, 3)
        sites = np.array([2])
        rings, inside = _real_ring(sites, (5, 5))
        self.assertEqual(inside.tolist(), [[True, True, False, False, True, True]])
        original, _, _ = _masked_fan(fit[sites], sites, rings, inside, fit, fit, fit)
        folded = fit[sites].copy()
        folded[:, 1] += 5.
        crossed, _, _ = _masked_fan(folded, sites, rings, inside, fit, fit, fit)
        self.assertTrue(original[0])
        self.assertFalse(crossed[0])

    def test_historical_long_edge_allowed_only_at_its_original_index(self):
        q = np.array([[[2., 3., 4.], [4., 3., 4.], [14., 3., 4.]]])
        live = np.ones((1, 3), np.uint8)
        volume = np.full((20, 20, 20), 150, np.uint8)
        for previous, expected in ((live, 3), (np.array([[1, 1, 0]]), 2)):
            _, state, diag = check(q, live, q, q, volume, preserve_existing=True,
                                   fallback_xyz=q, fallback_state=previous, max_shift=0.)
            self.assertEqual(diag["final_delivered"], expected)
            self.assertEqual(np.count_nonzero(state), expected)

    def test_float32_native_threshold_and_roi_on_reopened_vertices(self):
        scale = 40000.
        origin = np.full(3, scale)
        q = np.array([[[9.9999, 5., 5.], [4., 5., 5.], [7., 5., 5.], [8., 5., 5.]]]) + origin
        volume = np.full((15, 15, 15), 180, np.uint8)
        volume[:, :, 4] = 60
        state = np.array([[1, 4, 2, 0]], np.uint8)
        roi = (origin, origin + [10., 15., 15.])
        _, final, trace = guard_export_geometry(q, state, q, q, volume, origin, 50, 80, roi=roi)
        np.testing.assert_array_equal(final, [[0, 0, 2, 0]])
        self.assertEqual(trace["dark_after"], 0)
        self.assertEqual(trace["withheld_support_or_material"], 2)


if __name__ == "__main__":
    unittest.main()
