"""The transposes of the exact backprojector's chain (upsample_rows -> bspline_prefilter -> backproject):
backproject_adjoint, bspline_prefilter_adjoint, upsample_rows_adjoint."""
import numpy as np
import pytest

import vc_tomography
from vc_tomography import _core

from helpers import cuda_only

INTERPS = {"linear": 0, "cubic": 1, "lanczos3": 2, "bspline3": 3, "bspline5": 4}


def dot(a, b):
    return float(np.sum(a.astype(np.float64) * b.astype(np.float64)))


def fan_of(n, per_column=3e-4):
    return (per_column * (np.arange(n) - 0.5 * (n - 1))).astype(np.float32).tolist()


@pytest.mark.parametrize("interp", list(INTERPS))
@pytest.mark.parametrize("fan", [False, True])
def test_backproject_adjoint_is_the_matrix_transpose(device, interp, fan):
    """Small enough to form backproject's matrix column by column (unit rows): its transpose times a slice equals
    backproject_adjoint of the slice, entry by entry."""
    rng = np.random.default_rng(3)
    n_angles, n_det, us = 6, 24, 2.0
    angles = rng.uniform(-7, 7, n_angles).astype(np.float32)
    kw = dict(rot_center=10.7, scale=0.8, center=11.0, x0=3, y0=5, clip_outer_circle=True, clip_radius=10.0,
              interp=INTERPS[interp], u_scale=us, fan=fan_of(int(n_det / us)) if fan else None, device=device)
    ny, nx = 13, 17
    cols = []
    for k in range(n_angles * n_det):
        e = np.zeros(n_angles * n_det, np.float32)
        e[k] = 1
        cols.append(vc_tomography.backproject(e.reshape(n_angles, n_det), angles, ny, nx, **kw).ravel())
    A = np.stack(cols, 1).astype(np.float64)          # (pixels, rows' entries)
    g = rng.standard_normal((ny, nx)).astype(np.float32)
    got = vc_tomography.backproject_adjoint(g, angles, n_det, **kw)
    want = (A.T @ g.ravel().astype(np.float64)).reshape(n_angles, n_det)
    assert np.abs(want).max() > 0
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-6 * np.abs(want).max())


@pytest.mark.parametrize("interp", ["linear", "bspline3", "lanczos3"])
def test_backproject_adjoint_dot_product_larger(device, interp):
    rng = np.random.default_rng(4)
    n_angles, n_det, N = 300, 400, 192
    angles = np.sort(rng.uniform(0, 2 * np.pi, n_angles)).astype(np.float32)
    kw = dict(rot_center=201.3, scale=0.37, center=(N - 1) / 2, interp=INTERPS[interp], u_scale=2.0,
              fan=fan_of(200, 1e-4), device=device)
    q = rng.standard_normal((n_angles, n_det)).astype(np.float32)
    g = rng.standard_normal((N, N)).astype(np.float32)
    lhs = dot(vc_tomography.backproject(q, angles, N, N, **kw), g)
    rhs = dot(q, vc_tomography.backproject_adjoint(g, angles, n_det, **kw))
    assert abs(lhs - rhs) <= 1e-4 * np.sqrt(dot(q, q) * dot(g, g)) * 1e-2


def test_backproject_adjoint_of_listed_tiles(device):
    """Only the pixels backproject computes (the listed tiles) contribute."""
    rng = np.random.default_rng(5)
    n_angles, n_det = 50, 120
    angles = rng.uniform(-7, 7, n_angles).astype(np.float32)
    ny, nx, x0, y0 = 70, 101, 37, 9
    kw = dict(rot_center=58.2, scale=0.7, center=60.0, x0=x0, y0=y0, interp=1, device=device)
    g = rng.standard_normal((ny, nx)).astype(np.float32)
    ones = np.ones((n_angles, n_det), np.float32)
    for tiles in ([], [5, 2, 11]):
        mask = vc_tomography.backproject(ones, angles, ny, nx, tiles=tiles, **kw) != 0   # the computed pixels
        got = vc_tomography.backproject_adjoint(g, angles, n_det, tiles=tiles, **kw)
        want = vc_tomography.backproject_adjoint(np.where(mask, g, 0).astype(np.float32), angles, n_det, **kw)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6 * max(np.abs(want).max(), 1))
        if not tiles:
            assert not got.any()


@cuda_only
def test_backproject_adjoint_cuda_repeats_and_matches_cpu():
    rng = np.random.default_rng(6)
    n_angles, n_det, N = 400, 500, 160
    angles = rng.uniform(0, 2 * np.pi, n_angles).astype(np.float32)
    # (a fan of the size measured at BM18, 5e-8 rad a column: with fans thousands of times larger the two devices
    # round a pixel's column differently where it picks between two of the fan's entries, as backproject's do)
    kw = dict(rot_center=240.4, scale=1.3, interp=3, u_scale=2.0, fan=fan_of(250, 5e-8))
    g = rng.standard_normal((N, N)).astype(np.float32)
    a = vc_tomography.backproject_adjoint(g, angles, n_det, device="cuda", **kw)
    b = vc_tomography.backproject_adjoint(g, angles, n_det, device="cuda", **kw)
    c = vc_tomography.backproject_adjoint(g, angles, n_det, device="cpu", **kw)
    assert np.array_equal(a, b)    # fixed-point sums: the same on every run
    np.testing.assert_allclose(a, c, rtol=0, atol=1e-4 * np.abs(c).max())


def test_backproject_adjoint_zero_slice_and_bad_values(device):
    angles = np.linspace(0, 3, 10).astype(np.float32)
    out = vc_tomography.backproject_adjoint(np.zeros((20, 20), np.float32), angles, 30, rot_center=15.0, device=device)
    assert out.shape == (10, 30) and not out.any()
    if device == "cuda":
        bad = np.zeros((20, 20), np.float32)
        bad[3, 4] = np.nan
        with pytest.raises(Exception, match="not finite"):
            vc_tomography.backproject_adjoint(bad, angles, 30, rot_center=15.0, device=device)


@pytest.mark.parametrize("n", [37, 100, 5040])
@pytest.mark.parametrize("os_", [2, 3])
def test_upsample_rows_adjoint(device, n, os_):
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, n)).astype(np.float32)
    y = rng.standard_normal((4, n * os_)).astype(np.float32)
    lhs = dot(_core.upsample_rows(x, os_, device), y)
    rhs = dot(x, _core.upsample_rows_adjoint(y, n, os_, device))
    assert abs(lhs - rhs) <= 1e-5 * np.sqrt(dot(x, x) * dot(y, y))


@pytest.mark.parametrize("degree", [3, 5])
def test_bspline_prefilter_adjoint(device, degree):
    rng = np.random.default_rng(8)
    n = 61
    x = rng.standard_normal((3, n)).astype(np.float32)
    y = rng.standard_normal((3, n)).astype(np.float32)
    # the matrix, column by column: its transpose equals the adjoint
    A = np.stack([_core.bspline_prefilter(np.eye(n, dtype=np.float32)[k][None], degree, device)[0] for k in range(n)], 1)
    np.testing.assert_allclose(_core.bspline_prefilter_adjoint(y, degree, device), (A.T @ y.T).T, rtol=0, atol=1e-4)
    assert abs(dot(_core.bspline_prefilter(x, degree, device), y) - dot(x, _core.bspline_prefilter_adjoint(y, degree, device))) < 1e-3


def test_whole_exact_chain_adjoint(device):
    """rows -> upsample_rows(2) -> bspline_prefilter(3) -> backproject(bspline3, u_scale 2, fan), and back."""
    rng = np.random.default_rng(9)
    n_angles, n, N = 120, 150, 128
    angles = np.sort(rng.uniform(0, 2 * np.pi, n_angles)).astype(np.float32)
    kw = dict(rot_center=80.6, scale=0.5, interp=3, u_scale=2.0, fan=fan_of(n, 2e-4), device=device)
    q = rng.standard_normal((n_angles, n)).astype(np.float32)
    g = rng.standard_normal((N, N)).astype(np.float32)
    fwd = vc_tomography.backproject(_core.bspline_prefilter(_core.upsample_rows(q, 2, device), 3, device), angles, N, N, **kw)
    adj = _core.upsample_rows_adjoint(_core.bspline_prefilter_adjoint(vc_tomography.backproject_adjoint(g, angles, 2 * n, **kw), 3, device), n, 2, device)
    assert abs(dot(fwd, g) - dot(q, adj)) <= 1e-5 * np.sqrt(dot(fwd, fwd) * dot(g, g))
