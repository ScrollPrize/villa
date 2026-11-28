from __future__ import annotations

import math
import unittest

import numpy as np
from vc_reader.resident import (
    grid_vertex_query,
    jacobi_fill_uv,
    locate_surface_triangles,
    prepare_surface_quads,
)

from vesuvius.tifxyz_label_transfer.core import (
    GridVertexIndex,
    Surface,
    SurfaceMapper,
    _closest_points_on_triangles,
    _fill_uv_field,
)


def _reference_locate_from_neighbors(
    mapper: SurfaceMapper,
    query: np.ndarray,
    neighbor_indices: np.ndarray,
    max_distance: float,
):
    """Pure-NumPy reference matching the pre-native SurfaceMapper.locate."""
    count = query.shape[0]
    source_height, source_width = mapper.source.shape
    assert mapper.source.valid is not None
    best_distance_sq = np.full(count, np.inf, dtype=np.float64)
    best_row = np.full(count, np.nan, dtype=np.float64)
    best_col = np.full(count, np.nan, dtype=np.float64)

    neighbor_exists = neighbor_indices < mapper.valid_flat.size
    safe_neighbors = np.where(neighbor_exists, neighbor_indices, 0)
    flat = mapper.valid_flat[safe_neighbors]
    vertex_rows = (flat // source_width).astype(np.int64)
    vertex_cols = (flat % source_width).astype(np.int64)
    offset_rows = np.array([-1, -1, 0, 0], dtype=np.int64)
    offset_cols = np.array([-1, 0, -1, 0], dtype=np.int64)
    cell_rows = vertex_rows[:, :, None] + offset_rows[None, None, :]
    cell_cols = vertex_cols[:, :, None] + offset_cols[None, None, :]
    cell_exists = (
        neighbor_exists[:, :, None]
        & (cell_rows >= 0)
        & (cell_cols >= 0)
        & (cell_rows < source_height - 1)
        & (cell_cols < source_width - 1)
    )
    cell_ids = np.where(
        cell_exists, cell_rows * (source_width - 1) + cell_cols, -1
    ).reshape(count, -1)
    cell_ids.sort(axis=1)
    keep = cell_ids >= 0
    keep[:, 1:] &= cell_ids[:, 1:] != cell_ids[:, :-1]

    pair_query, pair_slot = np.nonzero(keep)
    if pair_query.size:
        pair_cell = cell_ids[pair_query, pair_slot]
        cell_row = pair_cell // (source_width - 1)
        cell_col = pair_cell % (source_width - 1)
        quad_valid = (
            mapper.source.valid[cell_row, cell_col]
            & mapper.source.valid[cell_row, cell_col + 1]
            & mapper.source.valid[cell_row + 1, cell_col]
            & mapper.source.valid[cell_row + 1, cell_col + 1]
        )
        pair_query = pair_query[quad_valid]
        cell_row = cell_row[quad_valid]
        cell_col = cell_col[quad_valid]
    if pair_query.size:
        pair_points = query[pair_query]
        p00 = mapper._points_at(cell_row, cell_col)
        p10 = mapper._points_at(cell_row, cell_col + 1)
        p01 = mapper._points_at(cell_row + 1, cell_col)
        p11 = mapper._points_at(cell_row + 1, cell_col + 1)

        first_distance, first_bary = _closest_points_on_triangles(
            pair_points, p00, p10, p01
        )
        second_distance, second_bary = _closest_points_on_triangles(
            pair_points, p10, p11, p01
        )
        use_second = second_distance < first_distance
        pair_distance = np.where(use_second, second_distance, first_distance)
        pair_row = cell_row + np.where(
            use_second,
            second_bary[:, 1] + second_bary[:, 2],
            first_bary[:, 2],
        )
        pair_col = cell_col + np.where(
            use_second,
            second_bary[:, 0] + second_bary[:, 1],
            first_bary[:, 1],
        )

        order = np.lexsort((pair_distance, pair_query))
        sorted_queries = pair_query[order]
        first_of_query = np.flatnonzero(
            np.r_[True, sorted_queries[1:] != sorted_queries[:-1]]
        )
        selected = order[first_of_query]
        chosen = pair_query[selected]
        best_distance_sq[chosen] = pair_distance[selected]
        best_row[chosen] = pair_row[selected]
        best_col[chosen] = pair_col[selected]

    accepted = best_distance_sq <= max_distance * max_distance
    distances = np.sqrt(best_distance_sq)
    distances[~accepted] = np.inf
    return best_row, best_col, accepted, distances


def _reference_jacobi(field: np.ndarray, fill_mask: np.ndarray, iterations: int) -> np.ndarray:
    out = np.asarray(field, dtype=np.float64).copy()
    for _ in range(iterations):
        padded = np.pad(out, 1, mode="edge")
        neighbours = 0.25 * (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
        )
        out[fill_mask] = neighbours[fill_mask]
    return out


class NativeLocateParityTests(unittest.TestCase):
    def test_voronoi_locate_matches_reference_across_all_regions_and_threads(self) -> None:
        rng = np.random.default_rng(42)
        h, w = 32, 40
        rows, cols = np.meshgrid(
            np.arange(h, dtype=np.float64),
            np.arange(w, dtype=np.float64),
            indexing="ij",
        )
        valid = rng.random((h, w)) > 0.08
        source = Surface(
            x=cols * 2.1 + 0.35 * np.sin(rows / 2.0),
            y=rows * 1.9 + 0.30 * np.cos(cols / 2.5),
            z=20.0 + 1.8 * np.sin((rows + cols) / 4.0) + 0.1 * rng.normal(size=(h, w)),
            valid=valid,
        )
        mapper = SurfaceMapper(source, nearest_vertices=8, vertex_index="kdtree")
        assert mapper.tree is not None

        # Sample points covering vertices, edges, interiors, and outside-bbox.
        base_pts = np.column_stack(
            (source.x[source.valid], source.y[source.valid], source.z[source.valid])
        )
        perturbed = base_pts[rng.choice(len(base_pts), 2500, replace=True)] + rng.uniform(
            -3.0, 3.0, size=(2500, 3)
        )
        exact_verts = base_pts[:200]
        far_pts = np.array(
            [[1e5, 1e5, 1e5], [-1e4, 0.0, 0.0]],
            dtype=np.float64,
        )
        queries = np.vstack([perturbed, exact_verts, far_pts])

        for max_dist in (1.5, 4.0, math.inf):
            _, neigh = mapper.tree.query(queries, k=8, workers=1)
            ref_r, ref_c, ref_acc, ref_d = _reference_locate_from_neighbors(
                mapper, queries, neigh, max_dist
            )
            r1, c1, acc1, d1 = mapper.locate(queries, max_distance=max_dist, query_workers=1)
            r4, c4, acc4, d4 = mapper.locate(queries, max_distance=max_dist, query_workers=4)

            # Thread-count determinism: bit-identical across workers.
            np.testing.assert_array_equal(acc1, acc4)
            np.testing.assert_array_equal(r1, r4)
            np.testing.assert_array_equal(c1, c4)
            np.testing.assert_array_equal(d1, d4)

            # Exact parity with pure-NumPy reference on all finite/accepted queries.
            np.testing.assert_array_equal(acc1, ref_acc)
            both = acc1 & np.isfinite(ref_d)
            self.assertGreater(int(both.sum()), 0)
            np.testing.assert_allclose(r1[both], ref_r[both], atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(c1[both], ref_c[both], atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(d1[both], ref_d[both], atol=1e-12, rtol=1e-12)
            self.assertTrue(np.all(np.isinf(d1[~acc1])))

        # Non-finite queries are cleanly rejected without raising.
        nonfinite = np.array(
            [[np.nan, 1.0, 2.0], [1.0, np.inf, 2.0], [1.0, 2.0, -np.inf]],
            dtype=np.float64,
        )
        for max_dist in (4.0, math.inf):
            r_nf, c_nf, acc_nf, d_nf = mapper.locate(nonfinite, max_distance=max_dist)
            self.assertFalse(np.any(acc_nf))
            self.assertTrue(np.all(np.isnan(r_nf)))
            self.assertTrue(np.all(np.isnan(c_nf)))
            self.assertTrue(np.all(np.isinf(d_nf)))

    def test_degenerate_collinear_and_collapsed_triangles_match_reference(self) -> None:
        # Degenerate zero-area quad (collinear vertices) alongside a normal quad.
        x = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
        y = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        z = np.full((3, 3), 5.0)
        source = Surface(x=x, y=y, z=z)
        # Use all 9 vertices so tie-breaking on coincident vertices does not
        # depend on cKDTree's distance_upper_bound pruning order.
        mapper = SurfaceMapper(source, nearest_vertices=9, vertex_index="kdtree")
        assert mapper.tree is not None

        queries = np.array(
            [
                [0.5, 0.0, 5.2],
                [1.5, -0.3, 5.0],
                [0.25, 0.5, 5.1],
                [2.5, 0.0, 5.0],
            ],
            dtype=np.float64,
        )
        _, neigh = mapper.tree.query(queries, k=9, workers=1)
        ref_r, ref_c, ref_acc, ref_d = _reference_locate_from_neighbors(
            mapper, queries, neigh, max_distance=5.0
        )
        r, c, acc, d = mapper.locate(queries, max_distance=5.0, query_workers=1)
        np.testing.assert_array_equal(acc, ref_acc)
        np.testing.assert_allclose(d[acc], ref_d[acc], atol=1e-12)
        # Non-degenerate query [2] has unique (row, col) = (1.5, 0.25).
        self.assertAlmostEqual(r[2], 1.5, places=12)
        self.assertAlmostEqual(c[2], 0.25, places=12)
        # Column coordinate is uniquely determined on all four queries.
        np.testing.assert_allclose(c[acc], ref_c[acc], atol=1e-12)

    def test_surface_without_valid_quads_handles_finite_and_infinite_distance(self) -> None:
        # Checkerboard validity: valid vertices exist, but zero valid 2x2 quads.
        rows, cols = np.meshgrid(np.arange(6.0), np.arange(6.0), indexing="ij")
        valid = ((rows.astype(int) + cols.astype(int)) % 2) == 0
        source = Surface(x=cols, y=rows, z=np.full((6, 6), 10.0), valid=valid)
        mapper = SurfaceMapper(source, vertex_index="kdtree")

        queries = np.array([[1.0, 1.0, 10.0], [2.0, 2.0, 10.0]])
        r_fin, c_fin, acc_fin, d_fin = mapper.locate(queries, max_distance=2.0)
        self.assertFalse(np.any(acc_fin))
        self.assertTrue(np.all(np.isnan(r_fin)))
        self.assertTrue(np.all(np.isnan(c_fin)))
        self.assertTrue(np.all(np.isinf(d_fin)))

        r_inf, c_inf, acc_inf, d_inf = mapper.locate(queries, max_distance=math.inf)
        self.assertTrue(np.all(acc_inf))
        self.assertTrue(np.all(np.isinf(d_inf)))

    def test_grid_vertex_index_large_k_and_workers_determinism(self) -> None:
        rng = np.random.default_rng(123)
        points = rng.uniform(0.0, 10.0, size=(2000, 3))
        queries = rng.uniform(-1.0, 11.0, size=(1500, 3))
        index = GridVertexIndex(points, cell_size=3.5)

        for k in (1, 8, 40):
            d1, i1 = index.query(queries, k=k, workers=1)
            d4, i4 = index.query(queries, k=k, workers=4)
            np.testing.assert_array_equal(d1, d4)
            np.testing.assert_array_equal(i1, i4)
            # Distances must be monotonically non-decreasing per row.
            if k > 1:
                self.assertTrue(np.all(d1[:, :-1] <= d1[:, 1:]))

    def test_jacobi_fill_uv_is_bit_identical_to_numpy_reference(self) -> None:
        rng = np.random.default_rng(99)
        for shape in ((1, 1), (12, 1), (1, 12), (48, 64), (120, 800)):
            base = rng.normal(loc=50.0, scale=20.0, size=shape).astype(np.float64)
            mask = rng.random(shape) > 0.3
            # Include all-fill rows and all-fixed rows explicitly.
            if shape[0] >= 6:
                mask[2, :] = True
                mask[4, :] = False
            for iters in (0, 1, 7, 64):
                expected = _reference_jacobi(base, mask, iters)
                actual_1 = jacobi_fill_uv(base.copy(), mask, iters, workers=1)
                actual_4 = jacobi_fill_uv(base.copy(), mask, iters, workers=4)
                np.testing.assert_array_equal(actual_1, expected)
                np.testing.assert_array_equal(actual_4, expected)

    def test_prepare_surface_quads_matches_numpy(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 25, 31
        tx = rng.uniform(0, 100, (h, w))
        ty = rng.uniform(0, 100, (h, w))
        tz = rng.uniform(0, 100, (h, w))
        valid = rng.random((h, w)) > 0.15
        qv, count, max_edge = prepare_surface_quads(tx, ty, tz, valid)
        expected_qv = (
            valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
        )
        np.testing.assert_array_equal(qv.astype(bool), expected_qv)
        self.assertEqual(count, int(expected_qv.sum()))
        vr, vc = np.nonzero(expected_qv)
        expected_max = max(
            float(
                np.max(
                    np.sqrt(
                        (tx[r1, c1] - tx[r0, c0]) ** 2
                        + (ty[r1, c1] - ty[r0, c0]) ** 2
                        + (tz[r1, c1] - tz[r0, c0]) ** 2
                    )
                )
            )
            for (r0, c0, r1, c1) in (
                (vr, vc, vr, vc + 1),
                (vr, vc, vr + 1, vc),
                (vr + 1, vc, vr + 1, vc + 1),
                (vr, vc + 1, vr + 1, vc + 1),
                (vr, vc + 1, vr + 1, vc),
            )
        )
        self.assertAlmostEqual(max_edge, expected_max, places=12)

    def test_run_single_reuses_preflight_surface_mapper(self) -> None:
        from pathlib import Path
        import tempfile
        from unittest import mock

        from vesuvius.tifxyz_label_transfer import transfer

        rows, cols = np.meshgrid(
            np.arange(8, dtype=np.float32),
            np.arange(8, dtype=np.float32),
            indexing="ij",
        )
        surface = Surface(x=cols, y=rows, z=np.full((8, 8), 10.0, dtype=np.float32))
        label = np.arange(64, dtype=np.uint8).reshape(8, 8)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = transfer.build_parser().parse_args(
                [
                    "single",
                    "--source-tifxyz", str(root / "src.tifxyz"),
                    "--target-tifxyz", str(root / "tgt.tifxyz"),
                    "--label", str(root / "label.tif"),
                    "--output", str(root / "out.tif"),
                    "--tile-size", "16",
                    "--overwrite",
                ]
            )
            init_count = 0
            orig_init = SurfaceMapper.__init__

            def counting_init(self_mapper, *a, **kw):
                nonlocal init_count
                init_count += 1
                return orig_init(self_mapper, *a, **kw)

            with (
                mock.patch.object(transfer, "load_surface", side_effect=[surface, surface]),
                mock.patch.object(transfer, "read_image", return_value=label),
                mock.patch.object(SurfaceMapper, "__init__", counting_init),
            ):
                report = transfer.run_single(args)

            self.assertEqual(init_count, 1)
            self.assertEqual(report["mapping"]["mapped_pixels"], 64)

    def test_max_distance_nan_negative_and_zero_quad_nonfinite_queries(self) -> None:
        rows, cols = np.meshgrid(
            np.arange(4, dtype=np.float32),
            np.arange(4, dtype=np.float32),
            indexing="ij",
        )
        surface = Surface(x=cols, y=rows, z=np.full((4, 4), 5.0, dtype=np.float32))
        queries = np.array([[1.2, 1.3, 5.1], [np.nan, 0.0, 5.0]], dtype=np.float64)

        for vidx in ("kdtree", "grid"):
            mapper = SurfaceMapper(surface, vertex_index=vidx, index_max_distance=2.0)
            for bad_md in (float("nan"), float("-inf"), -1.0):
                r, c, acc, dist = mapper.locate(queries, max_distance=bad_md)
                self.assertFalse(np.any(acc))
                self.assertTrue(np.all(np.isinf(dist)))
                self.assertTrue(np.all(np.isnan(r)))
                self.assertTrue(np.all(np.isnan(c)))

        # Checkerboard surface has zero valid quads: non-finite queries must stay rejected even at max_distance=+inf
        checker_valid = np.zeros((4, 4), dtype=bool)
        checker_valid[::2, ::2] = True
        no_quad_surface = Surface(
            x=cols, y=rows, z=np.full((4, 4), 5.0, dtype=np.float32), valid=checker_valid
        )
        mapper_nq = SurfaceMapper(no_quad_surface, vertex_index="kdtree")
        _, _, acc_inf, _ = mapper_nq.locate(queries, max_distance=math.inf)
        self.assertEqual(list(acc_inf), [True, False])
        for bad_md in (float("nan"), float("-inf"), -1.0, 1.0):
            _, _, acc_bad, _ = mapper_nq.locate(queries, max_distance=bad_md)
            self.assertFalse(np.any(acc_bad))

    def test_skinny_rotated_surface_matches_reference(self) -> None:
        rng = np.random.default_rng(77)
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0:
            q_mat[:, 0] *= -1.0
        for eps in (1e-10, 1e-9, 1e-8, 1e-7):
            # Construct exact float64 skinny surface via scaling affine on unit-y grid
            # (use z=1.0 because TIFXYZ marks z<=0 vertices invalid in Surface.__post_init__)
            unit_base = np.array(
                [[[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]], [[0.5, 1.0, 1.0], [1.5, 1.0, 1.0]]],
                dtype=np.float32,
            )
            surf = Surface(
                x=unit_base[..., 0], y=unit_base[..., 1], z=unit_base[..., 2],
                valid=np.ones((2, 2), dtype=bool),
            )
            affine = np.eye(4, dtype=np.float64)
            affine[:3, :3] = q_mat @ np.diag([1.0, eps, 1.0])
            affine[:3, 3] = [10.0, -5.0, 3.0]
            mapper = SurfaceMapper(surf, affine=affine, vertex_index="kdtree")
            t = rng.uniform(-0.1, 1.6, size=200)
            local_q = np.column_stack([t, rng.uniform(-1e-6, 1e-6, size=200), 1.0 + rng.uniform(-1e-6, 1e-6, size=200)])
            queries = local_q @ q_mat.T + np.array([10.0, -5.0, 3.0])
            _, _, acc, dists = mapper.locate(queries, max_distance=5.0, query_workers=1)
            self.assertTrue(np.all(acc))
            _, neigh = mapper.tree.query(queries, k=4)
            _, _, ref_acc, ref_dists = _reference_locate_from_neighbors(mapper, queries, neigh, max_distance=5.0)
            np.testing.assert_array_equal(acc, ref_acc)
            np.testing.assert_allclose(dists, ref_dists, atol=1e-12, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
