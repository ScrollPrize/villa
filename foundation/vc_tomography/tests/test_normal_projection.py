"""Compare subray contractions with a scalar projection decomposed into tensor components."""
import copy
import numpy as np
import pytest

from test_projector import acquisition
import vc_tomography as tomo
from vc_tomography import projector as P


@pytest.mark.parametrize("device", tomo.devices())
def test_weighted_normals(device):
    ac = acquisition(8, 20, 16)
    g = dict(scans=[dict(axis=9.5)], row_time=0., pitch=.01, divergence=.0003)
    grid = P.Grid((8, 20, 24), (-9.2, 10.3, 0.), spacing=(.8, -1.1, 1.2))
    rng = np.random.default_rng(23672)
    w = rng.uniform(.1, 1., grid.shape).astype('f')
    normals = rng.integers(-127, 128, (*grid.shape, 3), dtype='b')
    normals[:, 3:5] = 0
    w[:, :, 7] = 0
    views = np.array([[0, 0, i, 1., 2.] for i in [3, 6, 11]])
    gate = P.Detector(views, (5, 13), samples=(2, 2, 3), exposure=[.9])
    op = P.Projector(ac, g, grid, gate, device=device)
    observed = op.normal_projection(w, normals)
    np.testing.assert_array_equal(op.normal_projection(w, -normals), observed)
    assert (observed >= 0).all() and (observed <= op.forward(w) + 1e-6).all()

    expected = np.zeros(gate.shape)
    n = normals.astype('d')
    n /= np.maximum(1., np.linalg.norm(n, axis=-1, keepdims=True))
    for time in [-.3, 0., .3]:
        shifted = copy.deepcopy(ac)
        shifted["scans"][0]["stretches"][0]["angle_deg"] += time * 360 / 16
        for row in [-.25, .25]:
            for col in [-.25, .25]:
                v = views + [0, 0, 0, row, col]
                single = P.Projector(shifted, g, grid, P.Detector(v, (5, 13)), device="cpu")
                per_pixel = np.broadcast_to(v[:, None, None], (*gate.shape, 5)).copy()
                per_pixel[..., 3] += np.arange(5)[:, None]
                per_pixel[..., 4] += np.arange(13)
                rays = P.rays(shifted, g, per_pixel.reshape(-1, 5))[:, 1]
                d = rays.reshape(*gate.shape, 3) * [1, -1, 1]
                d /= np.linalg.norm(d, axis=-1, keepdims=True)
                for i in range(3):
                    for j in range(i + 1):
                        field = (w * n[..., i] * n[..., j]).astype('f')
                        expected += (2 if i != j else 1) * d[..., i] * d[..., j] * single.forward(field) / 12
    np.testing.assert_allclose(observed, expected, atol=1e-6, rtol=3e-6)
    with pytest.raises(ValueError, match="normal"):
        op.normal_projection(w, normals[1:])
    with pytest.raises(ValueError, match="direct"):
        P.Projector(ac, g, grid, gate, xy_bin=2, device=device).normal_projection(w, normals)
