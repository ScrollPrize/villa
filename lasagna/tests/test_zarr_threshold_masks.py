"""Bit-exactness tests for separable 1D logarithmic dilation and active-frontier
geodesic mask growth in lasagna/scripts/zarr_threshold_masks.py."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import zarr_threshold_masks as ztm  # noqa: E402


def _ref_uint8_dilate_aniso(
    image: torch.Tensor,
    iterations: int,
    *,
    radius_z: int,
    radius_y: int,
    radius_x: int,
) -> torch.Tensor:
    """Reference 3D offset-loop dilation matching original upstream algorithm."""
    if iterations <= 0:
        return image
    if radius_z == 0 and radius_y == 0 and radius_x == 0:
        return image
    offsets = [
        (dz, dy, dx)
        for dz in range(-radius_z, radius_z + 1)
        for dy in range(-radius_y, radius_y + 1)
        for dx in range(-radius_x, radius_x + 1)
    ]
    out = image
    for _ in range(iterations):
        nxt = torch.zeros_like(out)
        for dz, dy, dx in offsets:
            dst, src = ztm._shift_slices(out.ndim, dz, dy, dx)
            nxt[dst] = torch.maximum(nxt[dst], out[src])
        out = nxt
    return out


def _ref_erode_aniso(
    mask: torch.Tensor,
    iterations: int,
    *,
    radius_z: int,
    radius_y: int,
    radius_x: int,
) -> torch.Tensor:
    if iterations <= 0:
        return mask
    return 1 - _ref_uint8_dilate_aniso(
        1 - mask,
        iterations=iterations,
        radius_z=radius_z,
        radius_y=radius_y,
        radius_x=radius_x,
    )


def _ref_grayscale_close(image: torch.Tensor, iterations: int, radius: int = 1) -> torch.Tensor:
    if iterations <= 0:
        return image
    dil = _ref_uint8_dilate_aniso(
        image, iterations=iterations, radius_z=radius, radius_y=radius, radius_x=radius
    )
    ero = 255 - _ref_uint8_dilate_aniso(
        255 - dil, iterations=iterations, radius_z=radius, radius_y=radius, radius_x=radius
    )
    return ero


def _ref_build_mask(
    volume: np.ndarray,
    missing_mask: np.ndarray,
    *,
    device: torch.device,
    empty_threshold: float,
    grow_threshold: float,
    initial_dilate: int,
    image_close_iterations: int,
    grow_z_iterations: int,
    grow_xy_iterations: int,
    close_iterations: int,
) -> np.ndarray:
    seed_np = (volume <= empty_threshold).astype(np.uint8, copy=False)
    seed_np[missing_mask] = 1
    mask = torch.as_tensor(seed_np, device=device)[None, None, ...]
    mask = _ref_uint8_dilate_aniso(
        mask, iterations=initial_dilate, radius_z=1, radius_y=1, radius_x=1
    )
    work = torch.as_tensor(volume, device=device).clone()
    work.mul_(1 - mask[0, 0])
    work = _ref_grayscale_close(work[None, None, ...], iterations=image_close_iterations)
    low_value = (work <= grow_threshold).to(dtype=torch.uint8)

    grow_z_iterations = max(0, int(grow_z_iterations))
    grow_xy_iterations = max(0, int(grow_xy_iterations))
    grow_steps = max(grow_z_iterations, grow_xy_iterations)
    for i in range(grow_steps):
        rz = 1 if i < grow_z_iterations else 0
        rxy = 1 if i < grow_xy_iterations else 0
        grown = _ref_uint8_dilate_aniso(
            mask, iterations=1, radius_z=rz, radius_y=rxy, radius_x=rxy
        )
        mask = torch.maximum(mask, torch.minimum(grown, low_value))

    mask = _ref_uint8_dilate_aniso(
        mask, iterations=close_iterations, radius_z=0, radius_y=1, radius_x=1
    )
    mask = _ref_erode_aniso(
        mask, iterations=close_iterations, radius_z=0, radius_y=1, radius_x=1
    )
    return (mask[0, 0] > 0).detach().cpu().numpy()


@pytest.mark.parametrize(
    "shape,iterations,radii",
    [
        ((1, 1, 1), 3, (1, 1, 1)),
        ((3, 4, 5), 5, (2, 2, 2)),  # composed radius R=10 > axis sizes 3, 4, 5
        ((1, 1, 7, 9, 11), 4, (0, 1, 2)),
        ((1, 1, 13, 17, 19), 3, (1, 2, 0)),
        ((9, 12, 15), 0, (1, 1, 1)),
        ((9, 12, 15), 2, (0, 0, 0)),
        ((11, 15, 17), 6, (1, 1, 1)),
        ((5, 31, 7), 4, (2, 1, 3)),
    ],
)
def test_uint8_dilate_aniso_bit_identical(shape, iterations, radii):
    rng = np.random.default_rng(1234 + iterations + sum(shape))
    arr = rng.integers(0, 256, size=shape, dtype=np.uint8)
    tensor = torch.from_numpy(arr)
    rz, ry, rx = radii

    expected = _ref_uint8_dilate_aniso(
        tensor, iterations=iterations, radius_z=rz, radius_y=ry, radius_x=rx
    )
    actual = ztm._uint8_dilate_aniso(
        tensor, iterations=iterations, radius_z=rz, radius_y=ry, radius_x=rx
    )
    assert actual.dtype == torch.uint8
    assert torch.equal(actual, expected)


def test_erode_and_grayscale_close_border_and_interior_bit_identical():
    rng = np.random.default_rng(99)
    # Explicitly place 1s and 0s along all 6 volume faces and 8 corners to test border padding.
    binary = torch.from_numpy(rng.integers(0, 2, size=(1, 1, 12, 18, 20), dtype=np.uint8))
    binary[:, :, 0, :, :] = 1
    binary[:, :, -1, ::2, ::2] = 1
    binary[:, :, :, 0, :] = 0
    binary[:, :, :, -1, :] = 1
    binary[:, :, :, :, 0] = 1
    binary[:, :, :, :, -1] = 0

    gray = torch.from_numpy(rng.integers(0, 256, size=(1, 1, 10, 16, 18), dtype=np.uint8))
    gray[:, :, 0, 0, :] = 255
    gray[:, :, -1, -1, :] = 0

    for iters in (0, 1, 3, 5):
        exp_erode = _ref_erode_aniso(binary, iterations=iters, radius_z=0, radius_y=1, radius_x=1)
        act_erode = ztm._erode_aniso(binary, iterations=iters, radius_z=0, radius_y=1, radius_x=1)
        assert torch.equal(act_erode, exp_erode)

        exp_erode3d = 1 - _ref_uint8_dilate_aniso(
            1 - binary, iterations=iters, radius_z=1, radius_y=1, radius_x=1
        )
        act_erode3d = ztm._erode(binary, iterations=iters, radius=1)
        assert torch.equal(act_erode3d, exp_erode3d)

        exp_close = _ref_grayscale_close(gray, iterations=iters, radius=1)
        act_close = ztm._grayscale_close(gray, iterations=iters, radius=1)
        assert torch.equal(act_close, exp_close)


@pytest.mark.parametrize("case", ["scroll_shell", "all_zero", "all_high", "early_converge", "border_contact"])
def test_build_mask_bit_identical_and_preserves_input(case):
    rng = np.random.default_rng(4242)
    shape = (16, 36, 40)
    missing = np.zeros(shape, dtype=bool)

    if case == "all_zero":
        vol = np.zeros(shape, dtype=np.uint8)
    elif case == "all_high":
        vol = np.full(shape, 255, dtype=np.uint8)
    elif case == "early_converge":
        vol = np.full(shape, 200, dtype=np.uint8)
        vol[0:2, 0:4, 0:4] = 0
        vol[2:5, 0:7, 0:7] = 3
    elif case == "border_contact":
        # Seeds and low-intensity channels touching all 6 faces (z=0, Z-1, y=0, Y-1, x=0, X-1)
        vol = rng.integers(15, 240, size=shape, dtype=np.uint8)
        vol[0, :, :] = rng.integers(0, 6, size=(shape[1], shape[2]), dtype=np.uint8)
        vol[-1, :, :] = rng.integers(0, 6, size=(shape[1], shape[2]), dtype=np.uint8)
        vol[:, 0, :] = 0
        vol[:, -1, ::2] = 0
        vol[:, :, 0] = rng.integers(0, 5, size=(shape[0], shape[1]), dtype=np.uint8)
        vol[:, :, -1] = 2
        missing[0, 0, 0] = True
        missing[-1, -1, -1] = True
    else:
        yy, xx = np.ogrid[: shape[1], : shape[2]]
        cy, cx = shape[1] / 2.0, shape[2] / 2.0
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        vol = np.zeros(shape, dtype=np.uint8)
        interior = dist < 13.0
        papyrus = (dist >= 5.0) & (dist < 12.5)
        vol[:, interior] = rng.integers(1, 10, size=(shape[0], int(interior.sum())), dtype=np.uint8)
        vol[:, papyrus] = rng.integers(30, 220, size=(shape[0], int(papyrus.sum())), dtype=np.uint8)
        vol[:, 16:20, :] = rng.integers(0, 7, size=(shape[0], 4, shape[2]), dtype=np.uint8)
        missing[0:4, 30:36, 32:40] = True

    vol_copy = vol.copy()
    params = dict(
        device=torch.device("cpu"),
        empty_threshold=0.0,
        grow_threshold=6.0,
        initial_dilate=2,
        image_close_iterations=1,
        grow_z_iterations=4,
        grow_xy_iterations=35,
        close_iterations=2,
    )

    expected = _ref_build_mask(vol.copy(), missing.copy(), **params)
    actual = ztm._build_mask(vol, missing, **params)

    assert np.array_equal(vol, vol_copy), "input volume must not be mutated in-place"
    assert actual.dtype == bool
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    "shape,init_dil,img_close,grow_z,grow_xy,close_it",
    [
        ((9, 25, 11), 0, 0, 0, 0, 0),
        ((9, 25, 11), 0, 1, 0, 14, 0),   # grow_z == 0, initial_dilate == 0, close == 0
        ((15, 9, 21), 1, 0, 10, 0, 2),   # grow_xy == 0, image_close == 0
        ((17, 13, 9), 2, 1, 9, 3, 1),    # grow_z > grow_xy (anisotropic aspect ratio)
        ((5, 29, 7), 3, 2, 2, 18, 3),    # narrow Z & X, wide Y
    ],
)
def test_build_mask_zero_iterations_and_anisotropic_schedules(
    shape, init_dil, img_close, grow_z, grow_xy, close_it
):
    rng = np.random.default_rng(700 + grow_z * 10 + grow_xy)
    vol = rng.integers(0, 25, size=shape, dtype=np.uint8)
    vol[0, 0, 0] = 0
    vol[-1, -1, -1] = 0
    missing = np.zeros(shape, dtype=bool)
    missing[0, -2:, :2] = True

    params = dict(
        device=torch.device("cpu"),
        empty_threshold=1.0,
        grow_threshold=9.0,
        initial_dilate=init_dil,
        image_close_iterations=img_close,
        grow_z_iterations=grow_z,
        grow_xy_iterations=grow_xy,
        close_iterations=close_it,
    )
    expected = _ref_build_mask(vol.copy(), missing.copy(), **params)
    actual = ztm._build_mask(vol.copy(), missing.copy(), **params)
    assert np.array_equal(actual, expected)
