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


def test_create_checks_cv2_before_overwriting_zarr_output(tmp_path, monkeypatch):
    import importlib.util

    in_zarr = tmp_path / "input.zarr"
    out_zarr = tmp_path / "existing_mask.zarr"
    vis_dir = tmp_path / "vis"
    sentinel_vals = (np.arange(64, dtype=np.uint8).reshape(4, 4, 4) + 17)

    if ztm.ZarrWriter is not None and ztm.open_zarr is not None:
        w_in = ztm.ZarrWriter.create(in_zarr, shape=(4, 4, 4), chunks=(4, 4, 4), dtype=np.uint8, overwrite=True)
        w_in[:] = np.zeros((4, 4, 4), dtype=np.uint8)
        w_out = ztm.ZarrWriter.create(out_zarr, shape=(4, 4, 4), chunks=(4, 4, 4), dtype=np.uint8, overwrite=True)
        w_out[:] = sentinel_vals
        w_out.attrs.put({"sentinel": "keep_original"})
    else:
        in_zarr.mkdir(parents=True, exist_ok=True)
        out_zarr.mkdir(parents=True, exist_ok=True)
        (in_zarr / ".zarray").write_text('{"zarr_format":2,"shape":[4,4,4],"chunks":[4,4,4],"dtype":"|u1"}', encoding="utf-8")
        (out_zarr / ".zarray").write_text('{"zarr_format":2,"shape":[4,4,4],"chunks":[4,4,4],"dtype":"|u1"}', encoding="utf-8")
        (out_zarr / ".zattrs").write_text('{"sentinel":"keep_original"}', encoding="utf-8")
        c_dir = out_zarr / "0" / "0"
        c_dir.mkdir(parents=True, exist_ok=True)
        (c_dir / "0").write_bytes(sentinel_vals.tobytes())

    before_snapshot = {
        str(p.relative_to(out_zarr)): p.read_bytes()
        for p in sorted(out_zarr.rglob("*"))
        if p.is_file()
    }
    assert before_snapshot

    monkeypatch.setitem(sys.modules, "cv2", None)
    spec = importlib.util.spec_from_file_location("_ztm_missing_cv2", ztm.__file__)
    assert spec is not None and spec.loader is not None
    mod_no_cv2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_no_cv2)

    assert mod_no_cv2.cv2 is None
    assert isinstance(mod_no_cv2._CV2_IMPORT_ERROR, ImportError)

    # Standalone morphology helpers must stay importable and exact without OpenCV.
    vol = np.full((4, 8, 8), 20, dtype=np.uint8)
    vol[0, 0, 0] = 0
    missing = np.zeros_like(vol, dtype=bool)
    params = dict(
        device=torch.device("cpu"),
        empty_threshold=0.0,
        grow_threshold=25.0,
        initial_dilate=1,
        image_close_iterations=1,
        grow_z_iterations=2,
        grow_xy_iterations=5,
        close_iterations=1,
    )
    assert np.array_equal(mod_no_cv2._build_mask(vol.copy(), missing, **params), _ref_build_mask(vol.copy(), missing, **params))

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "zarr_threshold_masks.py",
            "create",
            str(in_zarr),
            "--zarr-output",
            str(out_zarr),
            "--vis-dir",
            str(vis_dir),
        ],
    )
    with pytest.raises(ImportError) as exc_info:
        mod_no_cv2.main()

    assert exc_info.value.__cause__ is mod_no_cv2._CV2_IMPORT_ERROR
    assert str(mod_no_cv2._CV2_IMPORT_ERROR) in str(exc_info.value)

    after_snapshot = {
        str(p.relative_to(out_zarr)): p.read_bytes()
        for p in sorted(out_zarr.rglob("*"))
        if p.is_file()
    }
    assert after_snapshot == before_snapshot
    if ztm.open_zarr is not None:
        arr_after = ztm.open_zarr(out_zarr)
        assert np.array_equal(np.asarray(arr_after[...]), sentinel_vals)
        assert arr_after.attrs.get("sentinel") == "keep_original"
    assert not vis_dir.exists()


def test_adaptive_frontier_mode_transitions_and_forced_modes_bit_identical():
    # Case A: Broad border seed stops early while localized corner channel keeps growing (full-slab -> bbox switch)
    vol_a = np.full((6, 40, 40), 180, dtype=np.uint8)
    vol_a[:, 0, :] = 0
    vol_a[:, -1, :] = 0
    vol_a[:, :, 0] = 0
    vol_a[:, :, -1] = 0
    vol_a[:, 1:3, :] = 20
    vol_a[1:3, 2:36, 2:5] = 20

    # Case B: Single central seed expands into a broad low-value slab (bbox -> full-slab switch)
    vol_b = np.full((6, 36, 36), 25, dtype=np.uint8)
    vol_b[3, 18, 18] = 0
    vol_b[:, 30:, :] = 200

    # Case C: Sustained spread-out annular growth (~75% bounding box)
    yy, xx = np.ogrid[:40, :40]
    r2 = (yy - 19.5) ** 2 + (xx - 19.5) ** 2
    vol_c = np.full((6, 40, 40), 210, dtype=np.uint8)
    vol_c[:, r2 >= 18.0**2] = 0
    vol_c[:, (r2 < 18.0**2) & (r2 >= 6.0**2)] = 30

    for vol in (vol_a, vol_b, vol_c):
        missing = np.zeros(vol.shape, dtype=bool)
        params = dict(
            device=torch.device("cpu"),
            empty_threshold=0.0,
            grow_threshold=50.0,
            initial_dilate=1,
            image_close_iterations=1,
            grow_z_iterations=4,
            grow_xy_iterations=32,
            close_iterations=1,
        )
        ref = _ref_build_mask(vol.copy(), missing.copy(), **params)
        adaptive = ztm._build_mask(vol.copy(), missing.copy(), **params)
        assert np.array_equal(adaptive, ref)

        # Verify forced full-slab (0.0) and forced bbox (1.0) internal paths produce identical masks
        m_full = torch.zeros_like(torch.as_tensor(vol, dtype=torch.uint8))
        m_full[vol == 0] = 1
        m_box = m_full.clone()
        low = (torch.as_tensor(vol, dtype=torch.uint8) <= 50).to(torch.uint8)
        ztm._grow_frontier_inplace(
            m_full, low, grow_z_iterations=4, grow_xy_iterations=32, bbox_max_volume_fraction=0.0
        )
        ztm._grow_frontier_inplace(
            m_box, low, grow_z_iterations=4, grow_xy_iterations=32, bbox_max_volume_fraction=1.0
        )
        assert torch.equal(m_full, m_box)


def test_build_mask_peak_live_slab_storage_stays_at_most_six_slabs(monkeypatch):
    import gc

    shape = (8, 48, 48)
    slab_bytes = int(np.prod(shape))
    vol = np.full(shape, 35, dtype=np.uint8)
    vol[:, 0, :] = 0
    vol[:, -1, :] = 0
    vol[:, :, 0] = 0
    vol[:, :, -1] = 0
    vol[:, 12:36, 12:36] = 200
    missing = np.zeros(shape, dtype=bool)

    peak_overall = 0
    peak_growth = 0

    def _count_live_slabs() -> int:
        ptrs: set[int] = set()
        for obj in gc.get_objects():
            if type(obj) is torch.Tensor and obj.device.type == "cpu":
                st = obj.untyped_storage()
                if st.nbytes() >= slab_bytes:
                    ptrs.add(int(st.data_ptr()))
        return len(ptrs)

    orig_d1 = ztm._dilate_1d_uint8_with_scratch
    orig_df = ztm._dilate_frontier_step

    def _wrapped_d1(*args, **kwargs):
        nonlocal peak_overall
        peak_overall = max(peak_overall, _count_live_slabs())
        out = orig_d1(*args, **kwargs)
        peak_overall = max(peak_overall, _count_live_slabs())
        return out

    def _wrapped_df(*args, **kwargs):
        nonlocal peak_overall, peak_growth
        c0 = _count_live_slabs()
        peak_overall = max(peak_overall, c0)
        peak_growth = max(peak_growth, c0)
        out = orig_df(*args, **kwargs)
        c1 = _count_live_slabs()
        peak_overall = max(peak_overall, c1)
        peak_growth = max(peak_growth, c1)
        return out

    monkeypatch.setattr(ztm, "_dilate_1d_uint8_with_scratch", _wrapped_d1)
    monkeypatch.setattr(ztm, "_dilate_frontier_step", _wrapped_df)

    gc.collect()
    res = ztm._build_mask(
        vol,
        missing,
        device=torch.device("cpu"),
        empty_threshold=0.0,
        grow_threshold=50.0,
        initial_dilate=2,
        image_close_iterations=1,
        grow_z_iterations=5,
        grow_xy_iterations=24,
        close_iterations=2,
    )
    assert res.dtype == bool
    assert peak_growth <= 5, f"expected <= 5 live slabs during frontier growth, got {peak_growth}"
    assert peak_overall <= 6, f"expected <= 6 peak live slabs across _build_mask, got {peak_overall}"
