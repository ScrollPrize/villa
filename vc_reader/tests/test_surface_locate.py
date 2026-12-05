"""Unit tests for vc_reader.resident surface-location and Jacobi UV primitives."""
from __future__ import annotations

import numpy as np
import pytest

from vc_reader.resident import (
    grid_vertex_query,
    jacobi_fill_uv,
    locate_surface_triangles,
    prepare_surface_quads,
)


def test_prepare_surface_quads_exact():
    rows, cols = np.meshgrid(np.arange(5.0), np.arange(6.0), indexing="ij")
    z = np.full_like(rows, 3.0)
    valid = np.ones((5, 6), dtype=bool)
    valid[2, 3] = False
    qv, count, max_edge = prepare_surface_quads(cols, rows, z, valid)
    assert qv.shape == (4, 5)
    assert count == 16  # 20 total minus 4 quads touching (2, 3)
    assert max_edge == pytest.approx(np.sqrt(2.0), abs=1e-12)


def test_grid_vertex_query_exact_and_bounded():
    rng = np.random.default_rng(0)
    pts = rng.uniform(0.0, 20.0, size=(300, 3))
    cell_size = 5.0
    origin = pts.min(axis=0)
    cells = np.floor((pts - origin) / cell_size).astype(np.int64)
    grid_shape = tuple(int(v) for v in cells.max(axis=0) + 1)
    cell_ids = np.ravel_multi_index((cells[:, 0], cells[:, 1], cells[:, 2]), grid_shape)
    order = np.argsort(cell_ids, kind="stable")
    sorted_ids = cell_ids[order]
    sorted_pts = pts[order]
    changes = np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1
    starts = np.r_[0, changes]
    unique_ids = sorted_ids[starts]
    offsets = np.r_[starts, len(sorted_ids)]

    queries = np.vstack([pts[:20] + 0.1, [[1000.0, 0.0, 0.0]], [[np.nan, 0.0, 0.0]]])
    d, idx = grid_vertex_query(
        sorted_pts, unique_ids, offsets, order, origin, cell_size, grid_shape, queries, 4
    )
    assert np.all(np.isinf(d[-2:]))
    assert np.all(idx[-2:] == len(pts))
    # Brute-force check for first 20 queries (all neighbours within cell_size=5).
    for q in range(20):
        brute = np.linalg.norm(pts - queries[q], axis=1)
        expected = np.sort(brute)[:4]
        np.testing.assert_allclose(d[q], expected, atol=1e-12)


def test_locate_surface_triangles_plane_and_bounds():
    rows, cols = np.meshgrid(np.arange(4.0), np.arange(5.0), indexing="ij")
    z = np.full_like(rows, 10.0)
    valid = np.ones((4, 5), dtype=bool)
    qv, _, _ = prepare_surface_quads(cols, rows, z, valid)
    valid_flat = np.arange(20, dtype=np.int64)
    queries = np.array([[1.25, 2.75, 10.5], [1.25, 2.75, 15.0]], dtype=np.float64)
    neighbors = np.array([[11, 12, 16, 17], [11, 12, 16, 17]], dtype=np.int64)
    r, c, acc, d = locate_surface_triangles(
        queries, neighbors, valid_flat, cols, rows, z, qv, max_distance=1.0
    )
    assert list(acc) == [True, False]
    assert r[0] == pytest.approx(2.75, abs=1e-12)
    assert c[0] == pytest.approx(1.25, abs=1e-12)
    assert d[0] == pytest.approx(0.5, abs=1e-12)
    assert np.isinf(d[1])


def test_jacobi_fill_uv_exact_bit_parity():
    rng = np.random.default_rng(17)
    field = rng.normal(size=(30, 40)).astype(np.float64)
    mask = rng.random((30, 40)) > 0.4
    expected = field.copy()
    for _ in range(15):
        padded = np.pad(expected, 1, mode="edge")
        expected[mask] = (
            0.25 * (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:])
        )[mask]
    actual = jacobi_fill_uv(field.copy(), mask, 15, workers=2)
    np.testing.assert_array_equal(actual, expected)


def test_grid_vertex_query_rejects_invalid_cell_offsets():
    pts = np.zeros((4, 3), dtype=np.float64)
    uids = np.array([0], dtype=np.int64)
    order = np.arange(4, dtype=np.int64)
    q = np.zeros((1, 3), dtype=np.float64)
    for bad_offsets in (
        np.array([0, 10**8], dtype=np.int64),
        np.array([-1, 1], dtype=np.int64),
        np.array([3, 1], dtype=np.int64),
        np.array([5, 5], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            grid_vertex_query(pts, uids, bad_offsets, order, (0.0, 0.0, 0.0), 1.0, (2, 2, 2), q, 2)


def test_native_bindings_reject_0d_arrays():
    from vc_reader import _reader
    from vc_reader.resident import _array_view

    s0 = _array_view(np.array(0, dtype=np.int64))
    f0 = _array_view(np.array(0.0, dtype=np.float64))
    pts = _array_view(np.zeros((2, 3), dtype=np.float64))
    uids = _array_view(np.array([0], dtype=np.int64))
    offs = _array_view(np.array([0, 2], dtype=np.int64))
    order = _array_view(np.arange(2, dtype=np.int64))
    q = _array_view(np.zeros((1, 3), dtype=np.float64))
    out_d = _array_view(np.empty((1, 1), dtype=np.float64))
    out_i = _array_view(np.empty((1, 1), dtype=np.int64))
    with pytest.raises(ValueError):
        _reader._grid_vertex_query(
            pts, s0, offs, order, (0.0, 0.0, 0.0), 1.0, (2, 2, 2), q, 1, float("inf"), 1, out_d, out_i
        )

    grid2 = _array_view(np.zeros((2, 2), dtype=np.float64))
    qv = _array_view(np.ones((1, 1), dtype=np.uint8))
    neigh = _array_view(np.zeros((1, 1), dtype=np.int64))
    out_r = _array_view(np.empty(1, dtype=np.float64))
    out_c = _array_view(np.empty(1, dtype=np.float64))
    out_a = _array_view(np.empty(1, dtype=np.bool_))
    out_dist = _array_view(np.empty(1, dtype=np.float64))
    with pytest.raises(ValueError):
        _reader._locate_surface_triangles(
            q, neigh, s0, grid2, grid2, grid2, qv, 1.0, 1, out_r, out_c, out_a, out_dist
        )
    with pytest.raises(ValueError):
        _reader._prepare_surface_quads(f0, grid2, grid2, _array_view(np.ones((2, 2), dtype=np.bool_)), qv)


def _exact_triangle_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    best = float("inf")
    for s, e in ((a, b), (b, c), (c, a)):
        edge = e - s
        l2 = float(np.dot(edge, edge))
        t = 0.0 if l2 <= 1e-20 else float(np.clip(np.dot(p - s, edge) / l2, 0.0, 1.0))
        d = float(np.linalg.norm(p - (s + t * edge)))
        best = min(best, d)
    ab = b - a
    ac = c - a
    ap = p - a
    d00, d01, d11 = float(np.dot(ab, ab)), float(np.dot(ab, ac)), float(np.dot(ac, ac))
    d20, d21 = float(np.dot(ap, ab)), float(np.dot(ap, ac))
    denom = d00 * d11 - d01 * d01
    if abs(denom) > 1e-20:
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        u = 1.0 - v - w
        if u >= 0.0 and v >= 0.0 and w >= 0.0:
            best = min(best, float(np.linalg.norm(p - (a + v * ab + w * ac))))
    return best


def test_locate_skinny_rotated_triangles_no_cancellation():
    rng = np.random.default_rng(12345)
    # Random 3D rotation matrix via QR decomposition
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0

    for eps in (0.0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-7):
        base = np.array(
            [
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                [[0.5, eps, 0.0], [1.5, eps, 0.0]],
            ],
            dtype=np.float64,
        )
        rot = base @ q_mat.T + np.array([17.3, -42.1, 8.9])
        tx, ty, tz = rot[..., 0].copy(), rot[..., 1].copy(), rot[..., 2].copy()
        valid = np.ones((2, 2), dtype=bool)
        qv, count, _ = prepare_surface_quads(tx, ty, tz, valid)
        assert count == 1
        valid_flat = np.arange(4, dtype=np.int64)

        # Sample queries near the skinny quad along its edge and off-plane
        t_param = rng.uniform(-0.1, 1.6, size=300)
        off_y = rng.uniform(-1e-6, 1e-6, size=300)
        off_z = rng.uniform(-1e-6, 1e-6, size=300)
        local_q = np.column_stack([t_param, off_y, off_z])
        queries = local_q @ q_mat.T + np.array([17.3, -42.1, 8.9])
        neighbors = np.broadcast_to(np.array([[0, 1, 2, 3]], dtype=np.int64), (300, 4)).copy()

        _, _, acc, dists = locate_surface_triangles(
            queries, neighbors, valid_flat, tx, ty, tz, qv, max_distance=10.0, workers=1
        )
        assert np.all(acc)
        p00, p10, p01, p11 = rot[0, 0], rot[0, 1], rot[1, 0], rot[1, 1]
        for i in range(300):
            expected = min(
                _exact_triangle_distance(queries[i], p00, p10, p01),
                _exact_triangle_distance(queries[i], p10, p11, p01),
            )
            assert abs(dists[i] - expected) < 1e-12, f"eps={eps}, i={i}: got {dists[i]}, expected {expected}"


def test_max_distance_nan_negative_and_neginf_reject_all():
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    uids = np.array([0], dtype=np.int64)
    offs = np.array([0, 4], dtype=np.int64)
    order = np.arange(4, dtype=np.int64)
    q = np.array([[0.25, 0.25, 0.0], [0.25, 0.25, 0.2]], dtype=np.float64)

    for bad_md in (float("nan"), float("-inf"), -1.0, -1e-9):
        d, idx = grid_vertex_query(
            pts, uids, offs, order, (0.0, 0.0, 0.0), 5.0, (1, 1, 1), q, 2, max_distance=bad_md
        )
        assert np.all(np.isinf(d))
        assert np.all(idx == 4)

    tx = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    ty = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    tz = np.zeros((2, 2), dtype=np.float64)
    qv = np.ones((1, 1), dtype=np.uint8)
    vf = np.arange(4, dtype=np.int64)
    neigh = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int64)

    for bad_md in (float("nan"), float("-inf"), -1.0):
        r, c, acc, dist = locate_surface_triangles(q, neigh, vf, tx, ty, tz, qv, max_distance=bad_md)
        assert not np.any(acc)
        assert np.all(np.isinf(dist))
        assert np.all(np.isnan(r))
        assert np.all(np.isnan(c))

    # Zero max_distance accepts exact on-plane match only
    r0, c0, acc0, dist0 = locate_surface_triangles(q, neigh, vf, tx, ty, tz, qv, max_distance=0.0)
    assert list(acc0) == [True, False]
    assert dist0[0] == 0.0
    assert np.isinf(dist0[1])

    # Out-of-range valid_flat entries are safely ignored
    bad_vf = np.array([-5, 10**6, 0, 1], dtype=np.int64)
    _, _, acc_vf, _ = locate_surface_triangles(q[:1], neigh[:1], bad_vf, tx, ty, tz, qv, max_distance=1.0)
    assert list(acc_vf) == [True]

    # All-NaN coordinates with quad_valid=1 do not produce bogus row/col
    nan_g = np.full((2, 2), np.nan, dtype=np.float64)
    rn, cn, accn, distn = locate_surface_triangles(q[:1], neigh[:1], vf, nan_g, nan_g, nan_g, qv, max_distance=1.0)
    assert not accn[0]
    assert np.isnan(rn[0]) and np.isnan(cn[0]) and np.isinf(distn[0])
