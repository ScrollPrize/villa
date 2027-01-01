"""Numerical and gradient contracts for native image processing and mesh labels."""
import numpy as np
import pytest

from build_support import load_build
load_build()

import vc_reader.transforms as A
from vc_reader.geometry import rasterize_mesh_slice, transform_points


def _backends():
    return ["cpu", "cuda"] if A._transforms.cuda_available() else ["cpu"]


def _torch_tensor_reference(image, sigma, rho):
    """Full convolutions provide an independent reference for separable native passes."""
    import torch
    import torch.nn.functional as F

    # Keep reference convolutions and their gradients off cuDNN's TF32 path.
    device = image.device
    image = image.cpu()
    dim = image.ndim - 2
    conv = F.conv2d if dim == 2 else F.conv3d
    def smooth(value, width):
        if width <= 0:
            return value
        radius = int(3 * width)
        x = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
        weights = torch.exp(-x.square() / (2 * width * width))
        weights = weights / weights.sum()
        kernel = weights[:, None] * weights[None, :]
        if dim == 3:
            kernel = kernel[:, :, None] * weights[None, None, :]
        kernel = kernel[None, None].expand(value.shape[1], 1, *kernel.shape)
        return conv(value, kernel, padding=radius, groups=value.shape[1])
    image = smooth(image, sigma)
    d = image.new_tensor([2, 1, -16, -27, 0, 27, 16, -1, -2]) / 96
    s = image.new_tensor([1, 4, 6, 4, 1]) / 16
    gradients = []
    for axis in range(dim):
        taps = [d if a == axis else s for a in range(dim)]
        kernel = taps[0][:, None] * taps[1][None, :]
        if dim == 3:
            kernel = kernel[:, :, None] * taps[2][None, None, :]
        gradients.append(conv(image, kernel[None, None], padding=tuple(len(t)//2 for t in taps)))
    products = torch.cat([gradients[a] * gradients[b] for a in range(dim) for b in range(a, dim)], dim=1)
    return smooth(products, rho).to(device)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("sigma,rho", [(0, 0), (.8, 1.1)])
def test_structure_tensor_values_and_backward(dim, sigma, rho):
    torch = pytest.importorskip("torch")
    from vc_reader.torch import structure_tensor
    for device in _backends():
        image = torch.tensor(np.random.default_rng(7).normal(size=(2, 1) + (7,)*dim), dtype=torch.float32, device=device, requires_grad=True)
        reference = _torch_tensor_reference(image, sigma, rho)
        actual = structure_tensor(image, sigma=sigma, rho=rho)
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)
        pipeline = A.Pipeline([A.StructureTensor(sigma=sigma, rho=rho)], backend=device)
        components = pipeline({"image": image[0].detach().cpu().numpy()}, seed=0)["image_st"]
        np.testing.assert_allclose(components, reference[0].detach().cpu().numpy(), atol=2e-6, rtol=2e-5)
        cotangent = torch.tensor(np.random.default_rng(3).normal(size=actual.shape), dtype=image.dtype, device=device)
        expected_grad, = torch.autograd.grad(reference, image, cotangent)
        actual_grad, = torch.autograd.grad(actual, image, cotangent)
        torch.testing.assert_close(actual_grad, expected_grad, atol=3e-6, rtol=3e-5)
        assert actual_grad.abs().sum() > 0


def test_structure_tensor_gradcheck():
    torch = pytest.importorskip("torch")
    from vc_reader.torch import structure_tensor
    image = torch.tensor(np.random.default_rng(9).normal(size=(1, 1, 3, 4)), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: structure_tensor(x, sigma=.4, rho=.5, scale=.375), (image,), fast_mode=True)


@pytest.mark.parametrize("shape", [(9, 11), (7, 9, 11)])
@pytest.mark.parametrize("fill", [0, 1, None])
def test_distance_transform_scipy_boundaries(shape, fill):
    scipy = pytest.importorskip("scipy.ndimage")
    mask = np.random.default_rng(42).integers(0, 2, size=shape, dtype=np.uint8) if fill is None else np.full(shape, fill, np.uint8)
    expected = scipy.distance_transform_edt(1-mask) - scipy.distance_transform_edt(mask)
    for backend in _backends():
        pipeline = A.Pipeline([A.DistanceTransform(implicit_background=True)], targets={"label": A.Label()}, backend=backend)
        actual = pipeline({"label": mask[None]}, seed=0)["label_sdt"][0]
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("shape", [(37, 41), (9, 23, 29)])
@pytest.mark.parametrize("density", [0, .02, .5, 1])
def test_distance_transform_indices_match_scipy(shape, density):
    scipy = pytest.importorskip("scipy.ndimage")
    mask = (np.random.default_rng(5).random(shape) < density).astype(np.uint8)
    distance, expected = scipy.distance_transform_edt(1 - mask, return_indices=True)
    for backend in _backends():
        pipeline = A.Pipeline([A.DistanceTransform(mode="outside", indices="_nearest", implicit_background=True)],
                              targets={"label": A.Label()}, backend=backend)
        out = pipeline({"label": mask[None]}, seed=0)
        assert out["label_nearest"].dtype == np.int32
        np.testing.assert_array_equal(out["label_nearest"], expected)
        np.testing.assert_allclose(out["label_sdt"][0], distance, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "shape",
    [(1, 1), (1, 17), (17, 1), (13, 29), (1, 1, 1), (1, 1, 17), (17, 1, 1), (2, 2, 2), (7, 13, 19)],
)
def test_distance_transform_fast_path_matches_fallback(shape):
    rng = np.random.default_rng(7)
    masks = [
        np.zeros(shape, dtype=np.uint8),
        np.ones(shape, dtype=np.uint8),
        (sum(np.indices(shape)) & 1).astype(np.uint8),
        (rng.random(shape) < .15).astype(np.uint8),
    ]
    for backend in _backends():
        for mode in ("signed", "outside", "inside"):
            for implicit_background in (False, True):
                fast = A.Pipeline(
                    [A.DistanceTransform(mode=mode, implicit_background=implicit_background)],
                    targets={"label": A.Label()},
                    backend=backend,
                )
                fallback = A.Pipeline(
                    [A.DistanceTransform(mode=mode, indices="_nearest", implicit_background=implicit_background)],
                    targets={"label": A.Label()},
                    backend=backend,
                )
                for mask in masks:
                    expected = fallback({"label": mask[None]}, seed=0)["label_sdt"]
                    actual = fast({"label": mask[None]}, seed=0)["label_sdt"]
                    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shape", [(13, 29), (7, 13, 19)])
def test_distance_transform_layouts_and_normals(shape):
    base = (np.random.default_rng(11).random((1, *shape)) < .2).astype(np.uint8)
    f_order = np.asfortranarray(base)
    assert f_order.flags.f_contiguous and not f_order.flags.c_contiguous

    if len(shape) == 2:
        padded = np.zeros((1, shape[0] * 2, shape[1] + 2), dtype=np.uint8)
        padded[:, ::2, 1:-1] = base
        strided = padded[:, ::2, 1:-1]
    else:
        padded = np.zeros((1, shape[0] * 2, shape[1] + 2, shape[2] * 2), dtype=np.uint8)
        padded[:, ::2, 1:-1, ::2] = base
        strided = padded[:, ::2, 1:-1, ::2]
    assert not strided.flags.c_contiguous and not strided.flags.f_contiguous

    normals = "_normals" if len(shape) == 3 else ""
    for backend in _backends():
        fast = A.Pipeline([A.DistanceTransform(normals=normals)], targets={"label": A.Label()}, backend=backend)
        fallback = A.Pipeline([A.DistanceTransform(indices="_nearest")], targets={"label": A.Label()}, backend=backend)
        ref = fallback({"label": base}, seed=0)
        out_c = fast({"label": base}, seed=0)
        out_f = fast({"label": f_order}, seed=0)
        out_s = fast({"label": strided}, seed=0)
        np.testing.assert_array_equal(out_c["label_sdt"], ref["label_sdt"])
        np.testing.assert_array_equal(out_f["label_sdt"], out_c["label_sdt"])
        np.testing.assert_array_equal(out_s["label_sdt"], out_c["label_sdt"])
        if normals:
            np.testing.assert_array_equal(out_f["label_normals"], out_c["label_normals"])
            np.testing.assert_array_equal(out_s["label_normals"], out_c["label_normals"])
            sdt = out_c["label_sdt"][0].astype(np.float64)
            grads = []
            for axis in range(3):
                g = sdt
                for a in range(3):
                    p = np.pad(g, [(1, 1) if k == a else (0, 0) for k in range(3)], mode="edge")
                    lo = [slice(0, g.shape[k]) if k == a else slice(None) for k in range(3)]
                    md = [slice(1, g.shape[k] + 1) if k == a else slice(None) for k in range(3)]
                    hi = [slice(2, g.shape[k] + 2) if k == a else slice(None) for k in range(3)]
                    g = p[tuple(hi)] - p[tuple(lo)] if a == axis else (3. * p[tuple(lo)] + 10. * p[tuple(md)] + 3. * p[tuple(hi)]) / 16.
                grads.append(g)
            norm = np.maximum(np.sqrt(grads[0] ** 2 + grads[1] ** 2 + grads[2] ** 2), 1e-6)
            expected_normals = np.stack([grads[0] / norm, grads[1] / norm, grads[2] / norm]).astype(np.float32)
            np.testing.assert_allclose(out_c["label_normals"], expected_normals, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("shape", [(17, 19), (9, 11, 13)])
def test_morphology_footprints_match_scipy_iterations(shape):
    scipy = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(3)
    mask = scipy.binary_dilation(rng.random(shape) > .9)
    mask[0] |= rng.random(shape[1:]) > .5
    ops = {"dilate": scipy.binary_dilation, "erode": scipy.binary_erosion, "close": scipy.binary_closing, "open": scipy.binary_opening}
    for footprint, connectivity in (("cross", 1), ("cube", len(shape))):
        structure = scipy.generate_binary_structure(len(shape), connectivity)
        for op, reference in ops.items():
            expected = reference(mask, structure=structure, iterations=2)
            for backend in _backends():
                pipeline = A.Pipeline([A.Morphology(op, radius=2, footprint=footprint)], targets={"label": A.Label()}, backend=backend)
                actual = pipeline({"label": mask[None].astype(np.uint8)}, seed=0)["label"][0]
                np.testing.assert_array_equal(actual.astype(bool), expected, err_msg=f"{footprint} {op} {backend}")


def test_direct_call_is_deterministic_and_keeps_containers():
    """Outside a Pipeline a transform always applies with a fixed seed; arrays in, field out."""
    rng = np.random.default_rng(3)
    mask = (rng.random((1, 9, 11, 13)) < .05).astype(np.uint8)
    image = rng.random((1, 16, 17), dtype=np.float32)

    distance = A.DistanceTransform(mode="outside")
    sdt = distance(mask)  # bare label array -> the field the transform creates
    sample = distance({"label": mask}, targets={"label": A.Label()})
    np.testing.assert_array_equal(sdt, sample["label_sdt"])
    assert set(sample) == {"label", "label_sdt"}

    noise = A.GaussianNoise(std=(.1, .2), p=.01)  # p is ignored and the seed fixed
    assert not np.array_equal(noise(image), image)
    np.testing.assert_array_equal(noise(image), noise(image))
    blur = A.GaussianBlur(sigma=2)
    expected = A.Pipeline([blur], targets={"image": A.Image(valid=None)})({"image": image}, seed=A._transforms.DIRECT_SEED)["image"]
    np.testing.assert_array_equal(blur(image), expected)
    with pytest.raises(ValueError, match="several fields"):
        A.DistanceTransform(normals="_n")(mask)

    torch = pytest.importorskip("torch")
    np.testing.assert_array_equal(blur(torch.from_numpy(image)).numpy(), expected)
    if "cuda" in _backends() and torch.cuda.is_available():
        from vc_reader import cuda
        on_device = blur(torch.from_numpy(image).cuda())
        assert on_device.is_cuda
        np.testing.assert_allclose(on_device.cpu().numpy(), expected, atol=1e-5)
        assert isinstance(blur(cuda.asarray(image)), cuda.DeviceArray)


def _ridge_reference(image):
    from scipy.ndimage import gaussian_filter
    smoothed = gaussian_filter(image, 2)
    smoothed = (smoothed-smoothed.min()) / (smoothed.max()-smoothed.min())
    d = image.ndim
    h = np.zeros((*image.shape, d, d), dtype=np.float64)
    for q in range(d):
        first = np.gradient(smoothed, axis=q, edge_order=2)
        for p in range(q+1):
            h[..., p, q] = h[..., q, p] = np.gradient(first, axis=p, edge_order=2)
    zero = np.trace(h, axis1=-2, axis2=-1) == 0
    values = np.linalg.eigvalsh(h * 36)
    values = np.take_along_axis(values, np.argsort(np.abs(values), axis=-1), axis=-1)
    values[zero] = 0
    largest = np.abs(values[..., -1])
    second = np.abs(values[..., -2])
    denominator = largest if d == 2 else np.sqrt(second*largest)
    rb = np.abs(values[..., 0]) / np.where(denominator == 0, 1e-10, denominator)
    ra = second / np.where(largest == 0, 1e-10, largest)
    response = (1-np.exp(-.5*np.sum(values**2, axis=-1)/1.5**2))*np.exp(-.5*rb**2/.5**2)
    if d == 3:
        response *= np.exp(-.5*ra**2/.5**2)
    response[values[..., -1] > 0] = 0
    return response


@pytest.mark.parametrize("shape", [(17, 19), (13, 15, 17)])
def test_ridges_match_numpy_reference(shape):
    pytest.importorskip("scipy.ndimage")
    image = np.random.default_rng(123).random(shape, dtype=np.float32)
    expected = _ridge_reference(image)
    for backend in _backends():
        pipeline = A.Pipeline([A.GaussianBlur(2, boundary="reflect", truncate=4, full_width=False), A.Normalize("minmax"), A.Ridges()], backend=backend)
        actual = pipeline({"image": image[None]}, seed=0)["image"][0]
        np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=3e-4)
        np.testing.assert_array_equal(actual > .5, expected > .5)


def test_mesh_slice_order_frames_and_invalid_indices():
    vertices = np.array([[1, 1, -1], [1, 5, 1], [5, 1, 1]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32)
    labels = np.array([2, 9], dtype=np.uint16)
    attributes = dict(vertex_normals=np.tile([0, 0, 1], (3, 1)).astype(np.float32),
                      face_normals=np.tile([0, 0, 1], (2, 1)).astype(np.float32), vertex_normal_flags=np.ones(2, bool),
                      vertex_tangents=np.tile([1, 0, 0], (3, 1)).astype(np.float32), vertex_bitangents=np.tile([0, 1, 0], (3, 1)).astype(np.float32),
                      face_tangents=np.tile([1, 0, 0], (2, 1)).astype(np.float32), face_bitangents=np.tile([0, 1, 0], (2, 1)).astype(np.float32), vertex_tangent_flags=np.ones(2, bool))
    cpu = rasterize_mesh_slice(vertices, faces, labels, 0, (7, 7), **attributes)
    expected = np.zeros((7, 7), dtype=np.uint16)
    expected[3, 1] = expected[2, 2] = expected[1, 3] = 9
    np.testing.assert_array_equal(cpu[0], expected)
    np.testing.assert_allclose(cpu[1][expected > 0], np.tile([0, 0, 1], (3, 1)))
    np.testing.assert_allclose(cpu[2][expected > 0], np.tile(np.eye(3), (3, 1, 1)))
    if "cuda" in _backends():
        from vc_reader.cuda import asarray
        gpu = rasterize_mesh_slice(asarray(vertices), asarray(faces), asarray(labels), 0, (7, 7), **{k: asarray(v) for k, v in attributes.items()})
        for actual, reference in zip(gpu, cpu):
            np.testing.assert_allclose(actual.numpy(), reference, atol=1e-6)
    with pytest.raises(ValueError, match="must be matrices"):
        rasterize_mesh_slice(np.array(1, np.float32), faces, labels, 0, (7, 7))
    with pytest.raises(ValueError, match="invalid mesh"):
        rasterize_mesh_slice(vertices, np.array([[0, 1, 8]], np.int32), labels[:1], 0, (7, 7))


def test_transform_points_normalizes_vectors():
    points = np.array([[1, 1, 0], [0, 0, 0]], np.float32)
    affine = np.array([[2, 0, 0, 99], [0, 1, 0, 99], [0, 0, 1, 99]], np.float32)
    result = transform_points(points, affine, vectors=True, normalize=True)
    np.testing.assert_allclose(result[0], [2/np.sqrt(5), 1/np.sqrt(5), 0], atol=1e-7)
    np.testing.assert_array_equal(result[1], 0)


def test_real_scroll_structure_and_normalization():
    from pathlib import Path
    torch = pytest.importorskip("torch")
    from vc_reader.torch import structure_tensor
    fixture = Path(__file__).resolve().parents[2] / "vesuvius/tests/ink_detection/fixtures/ink_roi_case.npz"
    if not fixture.exists():
        pytest.skip("monorepo real-scroll fixture required")
    with np.load(fixture) as data:
        crop = data["ct"][4:13, 24:48, 24:48].astype(np.float32)
    reference = (crop-crop.mean(dtype=np.float64))/crop.std(dtype=np.float64)
    for backend in _backends():
        actual = A.Pipeline([A.Normalize("zscore", nonzero=False, eps=1e-8)], backend=backend)({"image": crop[None]}, seed=0)["image"][0]
        np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=1e-6)
        image = torch.from_numpy(crop)[None, None].to(backend).requires_grad_()
        expected = _torch_tensor_reference(image, .8, 1.1)
        result = structure_tensor(image, sigma=.8, rho=1.1)
        torch.testing.assert_close(result, expected, atol=.003, rtol=3e-5)
        expected_grad, = torch.autograd.grad(expected.square().mean(), image)
        actual_grad, = torch.autograd.grad(result.square().mean(), image)
        torch.testing.assert_close(actual_grad, expected_grad, atol=.001, rtol=1e-4)


def test_balanced_contrast_moves_both_ways_within_its_bounds():
    image = np.ones((1, 4, 4), np.float32)
    pipeline = A.Pipeline([A.BrightnessMultiply(factor=A.BalancedContrast(.5, 2.))])
    factors = np.array([pipeline({"image": image}, seed=seed)["image"][0, 0, 0] for seed in range(400)])
    assert ((factors >= .5) & (factors <= 2.)).all()
    assert .35 < (factors < 1).mean() < .65
    with pytest.raises(ValueError, match="bracket one"):
        A.Pipeline([A.BrightnessMultiply(factor=A.BalancedContrast(1.2, 2.))])({"image": image}, seed=0)
