"""The column-dependent residual is applied in transmission space before filtering."""
import numpy as np
import pytest

from helpers import raw_scan
from test_sirt_pipeline import recon


def pair(tmp_path, shift, right, gap=False):
    scans = []
    for k, start in enumerate((shift, 0) if right else (0, shift)):
        x = np.arange(96) + start - (shift + 96) // 2
        columns = 35000 + k * (200 + 10 * x + x * x)
        raw = np.broadcast_to(columns.astype(np.uint16), (65, 32, 96))
        w = np.ones((32, 96), np.float32)
        if gap and k:
            w[:, 48] = 0.
        scans.append(raw_scan(tmp_path / f"{k}.h5", raw, np.arange(65) * 360. / 64, shift_x=start, weight=w))
    return scans


@pytest.mark.parametrize("shift,right", [(32, True), (33, False)])
def test_overlap_quadratic(tmp_path, device, shift, right):
    scans = pair(tmp_path, shift, right)
    kw = dict(backprojector="fbp", rot_center=63.5, luminosity_repartition=100., angle_interp="nearest")
    old = recon(scans, device, **kw, quadratic_overlap=False)
    new = recon(scans, device, **kw, quadratic_overlap=True)
    assert new.info["quadratic_overlap"] and not old.info["quadratic_overlap"]
    a, b = [r.reconstruct(15, 16, debug=True) for r in (old, new)]
    np.testing.assert_array_equal(a["weights"], b["weights"])
    for edge in (slice(0, shift), slice(96, None)):
        np.testing.assert_array_equal(a["sino"][..., edge], b["sino"][..., edge])
    # Equal weights. The old seam sits at column 48 + round(shift / 2).
    # After removing its offset the residual is exactly quadratic.
    x = np.arange(shift, 96) - (shift + 96) // 2
    u = np.arange(-12, 13)
    delta = u + shift % 2
    d = np.average(200 + 10 * delta + delta**2, weights=np.exp(-.5 * (u / 6)**2))
    residual = (200 + 10 * x + x**2 - d) / 50000.
    f = np.linspace(0., 1., len(x))
    if not right:
        f = 1 - f
    diff = np.exp(-b["sino"]) - np.exp(-a["sino"])
    np.testing.assert_allclose(diff[..., shift:96], np.broadcast_to((.5 - f) * residual, diff[..., shift:96].shape), atol=2e-6)


@pytest.mark.parametrize("shift,gap,rep", [(32, True, 100.), (68, False, 100.), (32, False, 0.)])
def test_unsupported_overlap_keeps_original(tmp_path, device, shift, gap, rep):
    scans = pair(tmp_path, shift, True, gap)
    kw = dict(backprojector="fbp", rot_center=63.5, luminosity_repartition=rep)
    a, b = [recon(scans, device, **kw, quadratic_overlap=on) for on in (False, True)]
    assert b.info["quadratic_overlap"] == gap
    np.testing.assert_array_equal(a.reconstruct(15, 16), b.reconstruct(15, 16))
