"""Known winding distances and signed directions with no reference trace fed to the predictor."""
import numpy as np
from lasagna.oriented_winding_flow import OrientedField


class ConstantField:
    spacing = 1
    corner = np.zeros(3, int)

    def sample(self, xyz):
        return np.full(xyz.shape[:-1], 1 / 30., np.float32)


def test_transport_is_signed_and_closes_at_the_start():
    field = OrientedField.__new__(OrientedField)
    field.density = ConstantField()
    encoded = np.zeros((100, 16, 16), np.float32)
    field.normals = [encoded.copy(), encoded.copy()]
    start = np.array([[[8., 8., 45.]]])
    for sign in (1., -1.):
        direction = np.array([[[0., 0., sign]]])
        end, _, valid = field.advance(start, direction)
        reverse, _, closure = field.advance(end, -direction)
        assert valid.all() and closure.all()
        np.testing.assert_allclose(end, start + 30.*direction, atol=1.e-4)
        np.testing.assert_allclose(reverse, start, atol=1.e-4)


def test_absent_direction_is_unknown():
    field = OrientedField.__new__(OrientedField)
    field.density = ConstantField()
    encoded = np.full((64, 8, 8), np.nan, np.float32)
    field.normals = [encoded.copy(), encoded.copy()]
    start = np.array([[[4., 4., 32.]]])
    _, _, ok = field.advance(start, np.array([[[0.,0.,1.]]]))
    assert not ok.any()


def test_large_transport_has_the_same_paths_masks_and_orientation_as_serial():
    field = OrientedField.__new__(OrientedField)
    field.density = ConstantField()
    a = np.zeros((96, 12, 12), np.float32)
    a[38, 3, 4] = np.nan
    field.normals = [a, a.copy()]
    rng = np.random.default_rng(410)
    points = rng.uniform((2, 2, 35), (9, 9, 60), size=(16387, 3))
    direction = np.zeros_like(points)
    direction[:, 2] = np.where(np.arange(len(points)) % 2, 1., -1.)
    before = points.copy()
    expected = field._advance_batch(points, direction)
    actual = field.advance(points, direction)
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(before, points)


def test_parallel_nearest_preserves_exact_tie_indices():
    from scipy.spatial import cKDTree
    from lasagna.local_winding_continuity import query_tree

    rng = np.random.default_rng(311)
    data = rng.integers(0, 8, (1300, 3)).astype(float)
    queries = rng.integers(0, 16, (4099, 3)).astype(float) / 2
    tree = cKDTree(data)
    serial = tree.query(queries, workers=1)
    parallel = query_tree(tree, queries)
    for left, right in zip(parallel, serial):
        np.testing.assert_array_equal(left, right)
