"""Coherent two-channel intensity, detector derivatives and boundary handling."""
import numpy as np
import pytest

from helpers import cuda_only
from vc_tomography import projector as P

CAMERA = dict(energy_kev=116., distance_m=1.19, pixel_size_m=8.139e-6)


def stack(shape):
    rng = np.random.default_rng(492758)
    return [a.astype('f') for a in (
        rng.uniform(.05, .9, shape), rng.uniform(-180, 150, shape),
        rng.normal(size=shape), rng.normal(size=shape), rng.normal(size=shape))]


def reference(a, b, pad, camera=CAMERA):
    wave = np.exp(-.5 * (a.astype('d') + 1j * b.astype('d')))
    wave = np.pad(wave, [(0, 0)] * (a.ndim - 2) + [(pad, pad)] * 2, mode="symmetric")
    wavelength = 1.23984199e-9 / camera['energy_kev']
    fy, fx = (np.fft.fftfreq(n, camera['pixel_size_m']) for n in wave.shape[-2:])
    q = wavelength ** 2 * (fy[:, None] ** 2 + fx ** 2)
    phase = -2 * np.pi * camera['distance_m'] / wavelength * q / (1 + np.sqrt(1 - q))
    out = np.fft.ifft2(np.fft.fft2(wave) * np.exp(1j * phase))
    return abs(out[..., pad:pad+a.shape[-2], pad:pad+a.shape[-1]]) ** 2


def relative(x, y):
    return np.linalg.norm(x-y) / max(np.linalg.norm(y), 1.e-12)


@pytest.mark.parametrize("shape,pad", [((21, 34), 0), ((3, 8, 31), 4), ((2, 4, 3, 9), 12),
                                       ((37, 7, 14), 1), ((1, 1), 0)])
def test_intensity_and_derivatives(shape, pad):
    a, b, da, db, v = stack(shape)
    op = P.fresnel_response(shape[-2:], **CAMERA, padding=pad, device="cpu")
    y = op.apply(a, b)
    assert y.dtype == np.float32 and y.shape == shape
    assert relative(y, reference(a, b, pad)) < 1.e-6
    eps = 2.e-5
    ap, bp = a.astype('d'), b.astype('d')
    ta, tb = eps * da.astype('d'), eps * db.astype('d')
    dy = (reference(ap+ta, bp+tb, pad) - reference(ap-ta, bp-tb, pad)) / (2*eps)
    actual = op.jvp(a, b, da, db)
    assert relative(actual, dy) < 1.e-6
    ga, gb = op.adjoint(a, b, v)
    x = np.sum(dy * v)
    rhs = np.sum(ga.astype('d') * da + gb.astype('d') * db)
    assert abs(x - rhs) < 2.e-6 * np.linalg.norm(dy) * np.linalg.norm(v)
    r, s = np.empty_like(a), np.empty_like(b)
    op.apply_into(a, b, r)
    np.testing.assert_array_equal(r, y)
    op.jvp_into(a, b, da, db, r)
    np.testing.assert_array_equal(r, actual)
    op.adjoint_into(a, b, v, r, s)
    np.testing.assert_array_equal(r, ga)
    np.testing.assert_array_equal(s, gb)


def test_contact_and_pure_phase():
    a, b, da, db, v = stack((4, 17, 23))
    op = P.fresnel_response(a.shape[-2:], **dict(CAMERA, distance_m=0.), device="cpu")
    x = np.exp(-a)
    np.testing.assert_allclose(op.apply(a, b), x, rtol=5.e-7)
    np.testing.assert_allclose(op.jvp(a, b, da, db), -x*da, rtol=5.e-7)
    ga, gb = op.adjoint(a, b, v)
    np.testing.assert_allclose(ga, -x*v, rtol=5.e-7)
    np.testing.assert_array_equal(gb, 0.)
    op = P.fresnel_response(a.shape[-2:], **CAMERA, padding=0, device="cpu")
    np.testing.assert_allclose(op.apply(a,b).sum((-2,-1)), x.sum((-2,-1)), rtol=5.e-7)
    # A uniform phase offset cancels in intensity even away from contact.
    assert np.max(np.abs(op.jvp(a,b,np.zeros_like(a),np.ones_like(b)))) < 1.e-6
    gb = op.adjoint(a,b,v)[1]
    assert np.max(np.abs(gb.sum((-2,-1)))) < 3.e-6


def test_invalid_fresnel_plan_and_arrays():
    for override in [dict(energy_kev=0.), dict(distance_m=-1.), dict(padding=-1),
                     dict(pixel_size_m=np.nan), dict(pixel_size_m=1.e-16)]:
        with pytest.raises(ValueError):
            P.fresnel_response((3, 5), **(CAMERA | override), device="cpu")
    op = P.fresnel_response((3, 5), **CAMERA, device="cpu")
    a, b, v, x, _ = stack((4, 3, 5))
    with pytest.raises(ValueError):
        op.apply(a, b[:1])
    with pytest.raises(ValueError):
        op.apply(a[:0], b[:0])
    with pytest.raises(ValueError):
        op.apply_into(a[:-1], b[:-1], a[1:])
    with pytest.raises(ValueError):
        op.adjoint_into(a, b, v, x, x)


@cuda_only
@pytest.mark.parametrize("shape,pad", [
    ((33, 19, 132), 16), ((3, 7, 81), 11), ((4, 32, 512), 0), ((257, 7, 80), 8)
])
def test_fresnel_cuda_parity(shape, pad):
    a, b, da, db, v = stack(shape)
    def compute(device):
        op = P.fresnel_response(shape[-2:], **CAMERA, padding=pad, device=device)
        return op.apply(a,b), op.jvp(a,b,da,db), *op.adjoint(a,b,v)
    ref = compute('cpu')
    actual = compute('cuda')
    for x, y in zip(actual, ref):
        assert relative(x,y) < 1.e-5


@cuda_only
def test_fresnel_resident_buffers():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip("CUDA PyTorch unavailable")
    shape = (6, 19, 160)
    inputs = stack(shape)
    a,b,da,db,v = [torch.as_tensor(q, device='cuda') for q in inputs]
    r, s = torch.empty_like(a), torch.empty_like(a)
    cpu = P.fresnel_response(shape[-2:], **CAMERA, device='cpu')
    gpu = P.fresnel_response(shape[-2:], **CAMERA, device='cuda')
    gpu.apply_into(a, b, r)
    assert relative(r.cpu().numpy(),cpu.apply(*inputs[:2])) < 1.e-5
    gpu.jvp_into(a, b, da, db, r)
    assert relative(r.cpu().numpy(),cpu.jvp(*inputs[:4])) < 1.e-5
    gpu.adjoint_into(a,b,v,r,s)
    for t,expected in zip((r,s),cpu.adjoint(*inputs[:2],inputs[-1])):
        assert relative(t.cpu().numpy(),expected) < 1.e-5
