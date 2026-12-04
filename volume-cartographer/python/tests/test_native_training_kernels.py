"""Native CPU preparation APIs; select an isolated build with --vc-build-python."""
import gc
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import vc.volume as native


def _geometry_args(mode="none", shape=(7, 9, 11)):
    rng = np.random.default_rng(20260902)
    controls = []
    if mode == "1d":
        controls = [rng.uniform(-1, 1, 5).astype(np.float32)]
    elif mode in ("2d", "3d"):
        controls = [rng.uniform(-1, 1, (5, 6)).astype(np.float32)
                    for _ in range(1 if mode == "2d" else 3)]
    return dict(
        output_shape_zyx=shape,
        cp_local_zyx=np.array([2.25, 3.5, 4.75], np.float32),
        cp_volume_zyx=np.array([3.5, 2.75, 4.25], np.float32),
        output_to_source_zyx=np.array([[.9, .1, -.2], [-.1, 1.1, .2],
                                      [.2, -.1, .8]], np.float32),
        smooth_mode=mode, smooth_controls=controls,
        smooth_origin_zyx=np.array([-2, -3, -4], np.float32),
        smooth_spacing_zyx=np.array([1.25, 1.5, 1.75], np.float32),
        volume_spacing_base=2.0, base_shape_zyx=(40, 40, 40),
    )


def _control_sample(control, coordinates, origins, spacings):
    lo, hi, weights = [], [], []
    for axis, coordinate in enumerate(coordinates):
        u = np.clip((coordinate - origins[axis]) / spacings[axis],
                    0, control.shape[axis] - 1)
        lower = np.floor(u).astype(np.int64)
        lo.append(lower)
        hi.append(np.minimum(lower + 1, control.shape[axis] - 1))
        weights.append(u - lower.astype(np.float32))
    if control.ndim == 1:
        return control[lo[0]] * (1 - weights[0]) + control[hi[0]] * weights[0]
    a, b = weights
    top = control[lo[0], lo[1]] * (1 - b) + control[lo[0], hi[1]] * b
    bottom = control[hi[0], lo[1]] * (1 - b) + control[hi[0], hi[1]] * b
    return top * (1 - a) + bottom * a


def _geometry_reference(args):
    relative = np.indices(args["output_shape_zyx"], dtype=np.float32)
    relative -= args["cp_local_zyx"][:, None, None, None]
    matrix = args["output_to_source_zyx"]
    source = np.stack([row[0] * relative[0] + row[1] * relative[1] + row[2] * relative[2]
                       for row in matrix])
    mode, controls = args["smooth_mode"], args["smooth_controls"]
    origin, spacing = args["smooth_origin_zyx"], args["smooth_spacing_zyx"]
    if mode == "1d":
        source[0] -= _control_sample(controls[0], [source[2]], [origin[2]], [spacing[2]])
    elif mode == "2d":
        source[0] -= _control_sample(controls[0], source[[1, 2]], origin[[1, 2]], spacing[[1, 2]])
    elif mode == "3d":
        # Inverse shears compose sequentially: later lookups use the updated
        # coordinates, not three displacements from the original grid.
        for target, axes in ((2, [0, 1]), (1, [0, 2]), (0, [1, 2])):
            source[target] -= _control_sample(controls[target], source[axes],
                                               origin[axes], spacing[axes])
    coords = np.moveaxis((source + args["cp_volume_zyx"][:, None, None, None])
                         * args["volume_spacing_base"], 0, -1)
    valid = np.isfinite(coords).all(axis=-1)
    valid &= (coords >= 0).all(axis=-1)
    valid &= (coords <= np.array(args["base_shape_zyx"]) - 1).all(axis=-1)
    return coords, valid


@pytest.mark.parametrize("mode", ["none", "1d", "2d", "3d"])
def test_coordinates_match_independent_inverse_warp(mode):
    args = _geometry_args(mode)
    expected, valid = _geometry_reference(args)
    actual, mask = native.generate_fiber3d_coords(**args)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=8e-6)
    np.testing.assert_array_equal(mask, valid)
    repeated = native.generate_fiber3d_coords(**args)
    np.testing.assert_array_equal(actual, repeated[0])
    np.testing.assert_array_equal(mask, repeated[1])
    assert actual.shape == (*args["output_shape_zyx"], 3)
    assert actual.dtype == np.float32 and mask.dtype == np.uint8
    assert actual.flags.c_contiguous and mask.flags.c_contiguous


@pytest.mark.parametrize("mode", ["1d", "2d", "3d"])
def test_singleton_controls_and_clamped_control_boundaries(mode):
    args = _geometry_args(mode, (1, 3, 5))
    rank = 1 if mode == "1d" else 2
    args["smooth_controls"] = [np.full((1,) * rank, .75, np.float32)
                               for _ in args["smooth_controls"]]
    expected, valid = _geometry_reference(args)
    actual, mask = native.generate_fiber3d_coords(**args)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=8e-6)
    np.testing.assert_array_equal(mask, valid)


def test_coordinate_validity_includes_exact_volume_faces():
    args = _geometry_args(shape=(3, 3, 3))
    args.update(cp_local_zyx=np.ones(3, np.float32),
                cp_volume_zyx=np.zeros(3, np.float32),
                output_to_source_zyx=np.eye(3, dtype=np.float32),
                volume_spacing_base=1., base_shape_zyx=(2, 2, 2))
    coords, valid = native.generate_fiber3d_coords(**args)
    expected = np.zeros((3, 3, 3), np.uint8)
    expected[1:, 1:, 1:] = 1
    np.testing.assert_array_equal(valid, expected)
    np.testing.assert_array_equal(coords[1, 1, 1], [0, 0, 0])
    np.testing.assert_array_equal(coords[2, 2, 2], [1, 1, 1])


@pytest.mark.parametrize("changes,match", [
    ({"output_shape_zyx": (0, 2, 3)}, "positive"),
    ({"output_shape_zyx": (2147483647,) * 3}, "overflows"),
    ({"base_shape_zyx": (0, 2, 3)}, "positive"),
    ({"cp_local_zyx": np.zeros(2, np.float32)}, "shape"),
    ({"cp_volume_zyx": np.full(3, np.nan, np.float32)}, "finite"),
    ({"output_to_source_zyx": np.full((3, 3), np.inf, np.float32)}, "finite"),
    ({"smooth_spacing_zyx": np.zeros(3, np.float32)}, "positive"),
    ({"volume_spacing_base": 0.}, "positive"),
    ({"volume_spacing_base": float("nan")}, "finite"),
    ({"smooth_mode": "other"}, "smooth_mode"),
    ({"smooth_mode": "3d"}, "count"),
    ({"smooth_mode": "1d", "smooth_controls": [np.zeros((1, 2), np.float32)]}, "rank"),
    ({"smooth_mode": "1d", "smooth_controls": [np.zeros(0, np.float32)]}, "empty"),
    ({"smooth_mode": "1d", "smooth_controls": [np.full(2, np.nan, np.float32)]}, "finite"),
])
def test_coordinate_validation(changes, match):
    with pytest.raises(ValueError, match=match):
        native.generate_fiber3d_coords(**(_geometry_args() | changes))


def _value_reference(source, valid, mode, contrast, brightness, gamma):
    values = source[valid] if valid.any() else source.reshape(-1)
    mean = np.float32(values.mean(dtype=np.float64))
    normalized, center = source.copy(), mean
    if valid.any() and mode == "zscore":
        std = max(np.float32(np.sqrt(np.mean((values.astype(np.float64) - mean) ** 2))), 1e-6)
        normalized, center = (source - mean) / std, np.float32(0)
    elif valid.any() and mode == "minmax":
        divisor = max(values.max() - values.min(), 1e-6)
        normalized, center = (source - values.min()) / divisor, (mean - values.min()) / divisor
    result = (normalized - center) * np.float32(contrast) + center + np.float32(brightness)
    selected = result[valid] if valid.any() else result.reshape(-1)
    lo, hi = selected.min(), selected.max()
    if gamma != 1:
        result = np.clip((result - lo) / max(hi - lo, 1e-6), 0, 1) ** np.float32(gamma) * (hi - lo) + lo
    return result


@pytest.mark.parametrize("mode", ["none", "raw", "identity", "zscore", "minmax"])
@pytest.mark.parametrize("mask_kind", ["all", "partial", "none", "constant"])
def test_value_transform_matches_reference(mode, mask_kind):
    rng = np.random.default_rng(20260904)
    source = rng.normal(size=(7, 9, 11)).astype(np.float32)
    valid = rng.random(source.shape) > .2
    if mask_kind in ("all", "none"):
        valid[:] = mask_kind == "all"
    if mask_kind == "constant":
        source[:] = 3.25
    original, original_valid = source.copy(), valid.copy()
    args = (source, valid, mode, 1.7, .13, .71)
    actual = native.fiber3d_value_transform(*args)
    expected = _value_reference(*args)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(actual, native.fiber3d_value_transform(*args))
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(valid, original_valid)
    assert actual.dtype == np.float32 and actual.flags.c_contiguous


@pytest.mark.parametrize("mode", ["none", "raw", "identity"])
def test_value_transform_identity_owns_output(mode):
    source = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    actual = native.fiber3d_value_transform(source, np.ones(source.shape, bool), mode, 1., 0., 1.)
    np.testing.assert_array_equal(actual, source)
    assert not np.shares_memory(actual, source)
    del source
    gc.collect()
    assert actual.sum() == 276


@pytest.mark.parametrize("changes,match", [
    ({"volume": np.zeros((2, 3), np.float32)}, "shape"),
    ({"valid_mask": np.ones((1, 3, 4), bool)}, "shape must match"),
    ({"volume": np.zeros((0, 3, 4), np.float32), "valid_mask": np.ones((0, 3, 4), bool)}, "positive"),
    ({"normalization": "other"}, "unsupported"),
    ({"contrast": 0.}, "positive"),
    ({"brightness": float("nan")}, "finite"),
    ({"gamma": -.5}, "positive"),
])
def test_value_transform_validation(changes, match):
    args = dict(volume=np.zeros((2, 3, 4), np.float32), valid_mask=np.ones((2, 3, 4), bool),
                normalization="zscore", contrast=1., brightness=0., gamma=1.)
    with pytest.raises(ValueError, match=match):
        native.fiber3d_value_transform(**(args | changes))


def test_real_ct_patch_end_to_end(request):
    path = request.config.getoption("--vc-real-volume")
    if not path:
        pytest.skip("supply --vc-real-volume for real CT preparation validation")
    xyz_origin = tuple(float(v) for v in request.config.getoption("--vc-origin-xyz").split(","))
    from vc_reader.reader import open_zarr
    level = request.config.getoption("--vc-level")
    volume = open_zarr(path, level=level)
    args = _geometry_args("3d", (32, 32, 32))
    args.update(cp_local_zyx=np.full(3, 15.5, np.float32),
                cp_volume_zyx=np.array(xyz_origin[::-1], np.float32) + 15.5,
                volume_spacing_base=1., base_shape_zyx=(100000, 100000, 100000))
    coords, valid = native.generate_fiber3d_coords(**args)
    expected, expected_valid = _geometry_reference(args)
    np.testing.assert_allclose(coords, expected, rtol=0, atol=.002)
    np.testing.assert_array_equal(valid, expected_valid)

    def sample(grid, mask):
        values = volume.sample(grid.reshape(-1, 3) / 2**level, order=1).reshape(32, 32, 32)
        return np.where(mask, np.round(values), 0).astype(np.uint8)

    sampled = sample(coords, valid)
    reference = sample(expected, expected_valid)
    assert np.count_nonzero(sampled), "CT crop is empty"
    # At real base-coordinate magnitudes, float32 reassociation can round an
    # interpolated uint8 intensity by one. This does not relax native sampling.
    assert np.abs(sampled.astype(np.int16) - reference.astype(np.int16)).max() <= 1
    image = sampled.astype(np.float32) / 255
    transformed = native.fiber3d_value_transform(image, valid.astype(bool), "zscore", 1.7, .13, .71)
    expected_values = _value_reference(image, valid.astype(bool), "zscore", 1.7, .13, .71)
    error = np.abs(transformed - expected_values)
    scale = max(1., float(np.max(np.abs(expected_values))))
    print(f"value reference: max_abs={error.max()}, mean_abs={error.mean()}, scale={scale}")
    # Use the original native-value regression's scale-normalized error bounds,
    # rather than a relative tolerance at values crossing through zero.
    assert error.max() <= 1e-6 * scale
    assert error.mean() <= 1e-7 * scale
    print(f"real CT: {path}, origin XYZ={xyz_origin}, shape={sampled.shape}, nonzero={np.count_nonzero(sampled)}")


@pytest.mark.skipif(sys.platform != "darwin" or importlib.util.find_spec("torch") is None,
                    reason="Apple Silicon torch/OpenMP compatibility")
@pytest.mark.parametrize("imports", ["import torch; import vc.volume", "import vc.volume; import torch"])
def test_training_kernels_next_to_torch(imports):
    env = os.environ.copy()
    env.pop("DYLD_LIBRARY_PATH", None)
    env.pop("KMP_DUPLICATE_LIB_OK", None)
    root = Path(native.__file__).resolve().parents[1]
    script = f"""
import sys
sys.path.insert(0, {str(root)!r})
{imports}
import numpy as np
a = torch.arange(4096, dtype=torch.float32).reshape(4, 32, 32)
b = vc.volume.fiber3d_value_transform(a.numpy(), np.ones(a.shape, bool), 'minmax', 1., 0., 1.)
torch.testing.assert_close(torch.from_numpy(b), a / a.max())
"""
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=90)
