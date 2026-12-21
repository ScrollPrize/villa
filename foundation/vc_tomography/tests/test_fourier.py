import numpy as np
import pytest

import vc_tomography
from helpers import native_arrays

MODES = {"zero": "constant", "edge": "edge", "reflect": "reflect", "symmetric": "symmetric", "wrap": "wrap"}


def numpy_reference(stack, ndim, ph, pw, top, left, mode, filt):
    h, w = stack.shape[-2:]
    out = np.empty_like(stack)
    for i, frame in enumerate(stack):
        if ndim == 2:
            padded = np.pad(frame, ((top, ph - h - top), (left, pw - w - left)), mode=MODES[mode])
            res = np.fft.irfft2(np.fft.rfft2(padded) * filt, s=(ph, pw))
            out[i] = res[top : top + h, left : left + w]
        else:
            padded = np.pad(frame, ((0, 0), (left, pw - w - left)), mode=MODES[mode])
            res = np.fft.irfft(np.fft.rfft(padded, axis=-1) * filt, n=pw, axis=-1)
            out[i] = res[:, left : left + w]
    return out


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("ndim", [1, 2])
def test_fourier_filter_matches_numpy(device, mode, ndim):
    rng = np.random.default_rng(3)
    h, w, ph, pw, top, left = 23, 37, 64, 96, 9, 21
    stack = rng.standard_normal((3, h, w)).astype(np.float32)
    shape = (ph, pw // 2 + 1) if ndim == 2 else (pw // 2 + 1,)
    filt = rng.uniform(0, 2, shape).astype(np.float32)
    f = vc_tomography.FourierFilter(ndim, h, w, ph, pw, top, left, mode, filt, device=device)
    out = f.apply(stack)
    ref = numpy_reference(stack.astype(np.float64), ndim, ph, pw, top, left, mode, filt)
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("ndim", [1, 2])
def test_fourier_adjoint_includes_all_padded_samples(device, mode, ndim):
    # An asymmetric halo spanning multiple periods and an odd padded width.
    h, w, ph, pw, top, left = 3, 5, 14, 17, 4, 9
    rng = np.random.default_rng(603)
    shape = (ph, pw // 2 + 1) if ndim == 2 else (pw // 2 + 1,)
    filt = rng.uniform(0, 2, shape).astype("f")
    op = vc_tomography.FourierFilter(ndim, h, w, ph, pw, top, left, mode, filt, device=device)
    identity = np.eye(h*w).reshape(-1, h, w)
    transposed = numpy_reference(identity, ndim, ph, pw, top, left, mode, filt).reshape(h*w, h*w)
    y = rng.normal(size=(4, h, w)).astype("f")
    expected = (y.reshape(4, -1) @ transposed.T).reshape(y.shape)
    np.testing.assert_allclose(op.adjoint(y), expected, atol=2.e-6, rtol=3.e-6)


@pytest.mark.parametrize("mode", list(MODES))
def test_short_strip_stack(device, mode):
    # Exercise both the bulk row contraction and the ordinary 2D transform
    # on one plan. The real filter need not be even along the vertical axis.
    rng = np.random.default_rng(229)
    h, w, ph, pw, top, left = 7, 31, 24, 48, 11, 9
    x = rng.normal(size=(137, h, w)).astype("f")
    y = rng.normal(size=x.shape).astype("f")
    filt = rng.uniform(-1, 1, (ph, pw//2+1)).astype("f")
    f = vc_tomography.FourierFilter(2, h, w, ph, pw, top, left, mode, filt, device=device)
    ref = numpy_reference(x.astype("d"), 2, ph, pw, top, left, mode, filt)
    adj = f.adjoint(y)
    np.testing.assert_allclose(f.apply(x), ref, atol=2.e-6, rtol=3.e-6)
    np.testing.assert_allclose(adj[:5], f.adjoint(y[:5]), atol=2.e-6, rtol=3.e-6)
    np.testing.assert_allclose(np.sum(ref*y), np.sum(x.astype("d")*adj), atol=1.e-4)


@pytest.mark.parametrize("rows", [9, 19])
def test_short_strip_phase_and_blur(device, rows):
    from vc_tomography import projector as P
    kw = dict(energy_kev=116., distance_m=0., pixel_size_m=8.64e-6, delta_beta=0.,
              sigma=.53, column_phase="1:0.65:0:0/0.3:-1.2:1:2", padding=16)
    shape = rows, 280
    x = np.random.default_rng(232).normal(size=(131, *shape)).astype("f")
    op = P.detector_response(shape, **kw, device=device)
    ref = P.detector_response(shape, **kw, device="cpu")
    np.testing.assert_allclose(op.apply(x), ref.apply(x), rtol=4.e-6, atol=2.e-6)
    np.testing.assert_allclose(op.adjoint(x), ref.adjoint(x), rtol=4.e-6, atol=2.e-6)


def test_bad_filter_size():
    with pytest.raises(ValueError, match="filter has"):
        vc_tomography.FourierFilter(2, 4, 4, 8, 8, 0, 0, "edge", np.ones(3, np.float32))


@pytest.mark.parametrize("ndim,margin", [(2, 2), (1, 0)])
def test_filter_raw_helical_strips(device, ndim, margin):
    rng = np.random.default_rng(192)
    h, w = 9, 21
    starts = np.array([3, 0, 11, 5], dtype=np.int32)
    dark = rng.uniform(100, 800, (20, w)).astype("f")
    gain = rng.uniform(20000, 30000, dark.shape).astype("f")
    raw = rng.integers(1100, 27000, (4, h, w), dtype=np.uint16)
    scale = np.array([.9, 1.01, 1.03, .85], "f")
    columns = rng.normal(0, .04, (4, w)).astype("f")
    f = np.fft.rfftfreq(36)**2
    if ndim == 2:
        f = f + np.fft.fftfreq(16)[:, None]**2
    op = vc_tomography.FourierFilter(ndim, h, w, 16, 36, 3, 7, "symmetric",
                                     (1 / (1 + 30*f)).astype("f"), device=device)
    calibrated = op.for_detector(dark, gain, margin)
    # All corrections happen in detector order. Keep the margins until
    # phase retrieval is complete and take the log only after filtering.
    rows = starts[:, None] + np.arange(h)
    t = np.maximum((raw - dark[rows]) / gain[rows], np.float32(1.e-6))
    expected = -np.log(op.apply(t * scale[:, None, None])[:, margin:h-margin])
    expected -= np.float32(.021)
    expected -= columns[:, None]
    got = calibrated.apply(raw, starts, scale, .021, columns)
    np.testing.assert_allclose(got, expected, rtol=2.e-6, atol=2.e-6)
    # Reuse the same calibration with fewer frames and no offsets.
    dark.fill(0)
    gain.fill(1)
    plain = calibrated.apply(raw[:1], starts[:1])
    np.testing.assert_allclose(plain, -np.log(op.apply(t[:1])[:, margin:h-margin]), rtol=2.e-6, atol=2.e-6)
    np.testing.assert_array_equal(got, calibrated.apply(raw, starts, scale, .021, columns))
    assert calibrated.apply(raw[:0], starts[:0]).shape == (0, h - 2*margin, w)


def test_strip_filter_into(device):
    array, host = native_arrays(device)
    f = vc_tomography.FourierFilter(2, 4, 6, 4, 6, 0, 0, "edge", np.ones(16, "f"), device=device)
    plan = f.for_detector(np.zeros((8, 6), "f"), np.ones((8, 6), "f") * 100, 1)
    raw = np.arange(1, 49, dtype=np.uint16).reshape(2, 4, 6)
    rows, scale = np.array([1, 3], "i"), np.array([1.2, .85], "f")
    columns = np.arange(12, dtype="f").reshape(2, 6) / 50
    expected = plan.apply(raw, rows, scale, .02, columns)
    out = array(np.full_like(expected, np.nan))
    plan.apply_into(raw, rows, out, scale, .02, columns)
    np.testing.assert_array_equal(host(out), expected)
    plan.apply_into(raw[:1], rows[:1], out[:1])
    np.testing.assert_array_equal(host(out[:1]), plan.apply(raw[:1], rows[:1]))
    with pytest.raises(ValueError, match="shape"):
        plan.apply_into(raw, rows, out[:1])
    with pytest.raises(TypeError):
        plan.apply_into(raw, rows, array(expected.astype("d")))
    if device == "cuda":
        with pytest.raises(ValueError, match="filter device"):
            plan.apply_into(raw, rows, expected)
    else:
        with pytest.raises(ValueError, match="overlap"):
            plan.apply_into(raw, rows, out, column_offset=out.reshape(4, 6)[:2])


def test_strip_filter_validation(device):
    op = vc_tomography.FourierFilter(2, 4, 6, 4, 6, 0, 0, "edge", np.ones(16, "f"), device=device)
    dark = np.zeros((8, 6), "f")
    gain = np.ones_like(dark)
    for invalid in (-1, 2):
        with pytest.raises(ValueError, match="margin"):
            op.for_detector(dark, gain, invalid)
    for invalid in (dark, gain * np.nan, gain[:, :5]):
        with pytest.raises(ValueError, match="gain"):
            op.for_detector(dark, invalid)
    plan = op.for_detector(dark, gain)
    raw = np.ones((2, 4, 6), dtype=np.uint16)
    for starts in ([-1, 0], [0, 5], [3]):
        with pytest.raises(ValueError, match="row"):
            plan.apply(raw, np.array(starts, "i"))
    for kw in (dict(scale=np.ones(1, "f")), dict(scale=np.array([1, 0], "f")),
               dict(scale=np.array([1, np.nan], "f")), dict(level=np.inf),
               dict(column_offset=np.ones((2, 5), "f")), dict(column_offset=np.full((2, 6), np.inf, "f"))):
        with pytest.raises(ValueError):
            plan.apply(raw, np.array([0, 1], "i"), **kw)
