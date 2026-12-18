from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity
from vesuvius.ink_detection.stos.infer import (
    _read_aligned_windows,
    dense_window_logits,
    infer_bbox,
    infer_surface,
    main,
    shifted_field_logits,
)
from vesuvius.ink_detection.stos.model import ink_logits, sample_field, stos, stos_config


class _ArrayVolume:
    def __init__(self, data_DHW: np.ndarray) -> None:
        self.data_DHW = data_DHW
        self.shape = data_DHW.shape
        self.dtype = data_DHW.dtype

    def read_regions(self, regions, *, out=None):
        results = []
        for idx, (start_3, size_3) in enumerate(regions):
            z0, y0, x0 = (int(v) for v in start_3)
            dz, dy, dx = (int(v) for v in size_3)
            view_DHW = self.data_DHW[z0 : z0 + dz, y0 : y0 + dy, x0 : x0 + dx]
            if out is None:
                results.append(view_DHW.copy())
            else:
                out[idx][...] = view_DHW
                results.append(out[idx])
        return results


@pytest.mark.parametrize("field_stride", (4, 2))
def test_dense_window_logits_matches_sample_field(field_stride: int) -> None:
    torch.manual_seed(0)
    stem = "strided" if field_stride == 4 else "unet"
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8),
        blocks=(1, 1, 1, 1, 1, 1),
        stem=stem,
        field_width=8,
        field_stride=field_stride,
        ink_head="linear",
        view_side=64,
    )
    model = stos(config).eval()
    side = config.view_side
    reach_side = side - field_stride + 1
    ct_VDHW = torch.rand(1, side, side, side)
    valid_VDHW = torch.ones(1, side, side, side, dtype=torch.bool)
    with torch.no_grad():
        field_BCDHW = model(ct_VDHW, valid_VDHW)
        dense_DHW = dense_window_logits(model, field_BCDHW, side)[0]
        assert tuple(dense_DHW.shape) == (reach_side, reach_side, reach_side)
        rng = np.random.default_rng(1)
        coords_Q3 = rng.integers(0, reach_side, size=(512, 3))
        feat_QC = sample_field(field_BCDHW[0], torch.from_numpy(coords_Q3.astype(np.float32)), field_stride)
        ref_Q = ink_logits(model.ink, feat_QC)
        got_Q = dense_DHW[coords_Q3[:, 0], coords_Q3[:, 1], coords_Q3[:, 2]]
    torch.testing.assert_close(got_Q, ref_Q, atol=1e-5, rtol=1e-5)


def test_read_aligned_windows_matches_global_mask_tile() -> None:
    vol_DHW = np.zeros((32, 48, 48), dtype=np.uint8)
    vol_DHW[:, 8:16, 8] = 200
    vol_DHW[:, 16:24, 16:24] = 100
    raw_BDHW, valid_BDHW = _read_aligned_windows(_ArrayVolume(vol_DHW), [(0, 11, 11)], side=16, device=torch.device("cpu"))
    global_valid_DHW = tile_validity(torch.from_numpy(vol_DHW), MASK_TILE)
    expected_DHW = global_valid_DHW[0:16, 11:27, 11:27]
    assert torch.equal(valid_BDHW[0], expected_DHW)
    assert torch.equal(raw_BDHW[0], torch.from_numpy(vol_DHW[0:16, 11:27, 11:27]))


@pytest.mark.parametrize("step", (32, 16))
def test_infer_surface_arbitrary_step_matches_bruteforce(tmp_path: Path, step: int) -> None:
    from vc_reader import tifxyz

    torch.manual_seed(0)
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8),
        blocks=(1, 1, 1, 1, 1, 1),
        stem="strided",
        field_width=8,
        field_stride=4,
        ink_head="linear",
        view_side=64,
    )
    model = stos(config).eval()
    side = config.view_side
    stride = config.field_stride
    reach = float(side - stride)

    rng = np.random.default_rng(7)
    vol_DHW = rng.integers(40, 220, size=(96, 96, 96), dtype=np.uint8)
    yy_HW, xx_HW = np.meshgrid(
        np.linspace(12.25, 78.75, 11, dtype=np.float32),
        np.linspace(14.5, 81.25, 11, dtype=np.float32),
        indexing="ij",
    )
    zz_HW = np.full_like(yy_HW, 43.5)
    xyz_HW3 = np.stack([xx_HW, yy_HW, zz_HW], axis=-1)
    surf_dir = tmp_path / "surf"
    tifxyz.write(str(surf_dir), tifxyz.Surface(xyz_HW3, scale=(1.0, 1.0)), overwrite=True, mask=False)

    vol = _ArrayVolume(vol_DHW)
    prob_HW = infer_surface(
        model,
        vol,
        surf_dir,
        scale=1.0,
        batch_size=4,
        step=step,
        device=torch.device("cpu"),
        use_autocast=False,
    )

    pts_zyx_P3 = xyz_HW3[..., [2, 1, 0]].reshape(-1, 3).astype(np.float64)
    total_P = np.zeros(len(pts_zyx_P3), dtype=np.float64)
    weight_P = np.zeros(len(pts_zyx_P3), dtype=np.float64)
    sigma = side / 8.0
    half = (side - 1) / 2.0
    w_min = np.floor((pts_zyx_P3.min(axis=0) - reach) / step).astype(int)
    w_max = np.floor(pts_zyx_P3.max(axis=0) / step).astype(int)
    with torch.no_grad():
        for wz in range(w_min[0], w_max[0] + 1):
            for wy in range(w_min[1], w_max[1] + 1):
                for wx in range(w_min[2], w_max[2] + 1):
                    origin_3 = np.array([wz * step, wy * step, wx * step], dtype=np.float64)
                    vox_P3 = pts_zyx_P3 - origin_3
                    inside_P = ((vox_P3 >= 0.0) & (vox_P3 <= reach)).all(axis=1)
                    if not inside_P.any():
                        continue
                    raw_BDHW, valid_BDHW = _read_aligned_windows(
                        vol, [(int(origin_3[0]), int(origin_3[1]), int(origin_3[2]))], side, torch.device("cpu")
                    )
                    if not valid_BDHW.any():
                        continue
                    ct_BDHW = torch.where(valid_BDHW, normalize_raw_ct(raw_BDHW), 0.0)
                    field_CDHW = model(ct_BDHW, valid_BDHW)[0]
                    idx_I = np.flatnonzero(inside_P)
                    vox_I3 = torch.from_numpy(vox_P3[idx_I].astype(np.float32))
                    near_I3 = torch.floor(vox_I3 + 0.5).long().clamp(0, side - 1)
                    seen_I = valid_BDHW[0, near_I3[:, 0], near_I3[:, 1], near_I3[:, 2]].numpy()
                    if not seen_I.any():
                        continue
                    idx_S = idx_I[seen_I]
                    vox_S3 = vox_I3[seen_I]
                    feat_SC = sample_field(field_CDHW, vox_S3, stride)
                    logit_S = ink_logits(model.ink, feat_SC).numpy().astype(np.float64)
                    gauss_S = np.exp(-((vox_S3.numpy().astype(np.float64) - half) ** 2) / (2.0 * sigma**2)).prod(axis=-1)
                    total_P[idx_S] += gauss_S * logit_S
                    weight_P[idx_S] += gauss_S

    ref_HW = (1.0 / (1.0 + np.exp(-np.clip(total_P / weight_P, -40.0, 40.0)))).reshape(yy_HW.shape).astype(np.float32)
    np.testing.assert_allclose(prob_HW, ref_HW, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("tile", (7, 2048))
def test_infer_surface_full_resolution_samples_full_grid(tmp_path: Path, tile: int) -> None:
    from vc_reader import tifxyz

    torch.manual_seed(0)
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8),
        blocks=(1, 1, 1, 1, 1, 1),
        stem="strided",
        field_width=8,
        field_stride=4,
        ink_head="linear",
        view_side=64,
    )
    model = stos(config).eval()
    rng = np.random.default_rng(3)
    vol = _ArrayVolume(rng.integers(40, 220, size=(96, 96, 96), dtype=np.uint8))
    rr_HW, cc_HW = np.meshgrid(np.arange(9, dtype=np.float32), np.arange(10, dtype=np.float32), indexing="ij")
    xyz_HW3 = np.stack([14.0 + 4.0 * cc_HW, 12.0 + 4.0 * rr_HW, 40.0 + 0.5 * rr_HW + 0.1 * (cc_HW - 5.0) ** 2], axis=-1)
    xyz_HW3[0, 0] = -1.0
    surf_dir = tmp_path / "surf"
    tifxyz.write(str(surf_dir), tifxyz.Surface(xyz_HW3, scale=(0.25, 0.25)), overwrite=True, mask=False)
    kwargs = dict(scale=1.0, batch_size=4, step=32, device=torch.device("cpu"), use_autocast=False)

    stored_HW = infer_surface(model, vol, surf_dir, **kwargs)
    full_HW = infer_surface(model, vol, surf_dir, full_resolution=True, tile=tile, **kwargs)

    surface = tifxyz.read(surf_dir, mask=False)
    assert stored_HW.shape == (9, 10)
    assert full_HW.shape == tuple(surface.full_shape) == (36, 40)
    np.testing.assert_allclose(full_HW[::4, ::4], stored_HW, atol=1e-6)
    assert np.isfinite(full_HW[4:32, 4:36]).all()

    full_xyz_HW3, full_valid_HW = surface.resample_full((0, 0), (36, 40))
    full_xyz_HW3 = np.where(full_valid_HW[..., None], full_xyz_HW3, -1.0).astype(np.float32)
    dense_dir = tmp_path / "dense"
    tifxyz.write(str(dense_dir), tifxyz.Surface(full_xyz_HW3, scale=(1.0, 1.0)), overwrite=True, mask=False)
    np.testing.assert_allclose(full_HW, infer_surface(model, vol, dense_dir, **kwargs), atol=1e-6)


@pytest.mark.parametrize("tile", (7, 2048))
def test_infer_surface_full_resolution_keeps_vertices_beside_holes(tmp_path: Path, tile: int) -> None:
    from vc_reader import tifxyz

    torch.manual_seed(0)
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8),
        blocks=(1, 1, 1, 1, 1, 1),
        stem="strided",
        field_width=8,
        field_stride=4,
        ink_head="linear",
        view_side=64,
    )
    model = stos(config).eval()
    rng = np.random.default_rng(4)
    vol = _ArrayVolume(rng.integers(40, 220, size=(96, 96, 96), dtype=np.uint8))
    rr_HW, cc_HW = np.meshgrid(np.arange(9, dtype=np.float32), np.arange(10, dtype=np.float32), indexing="ij")
    xyz_HW3 = np.stack([14.0 + 4.0 * cc_HW, 12.0 + 4.0 * rr_HW, 40.0 + 0.5 * rr_HW + 0.1 * (cc_HW - 5.0) ** 2], axis=-1)
    xyz_HW3[4, 5] = -1.0  # the cells below and to the right of (3, 4), (3, 5) and (4, 4) lose a corner
    xyz_HW3[:, 9] = -1.0  # and those of the last valid column
    surf_dir = tmp_path / "surf"
    tifxyz.write(str(surf_dir), tifxyz.Surface(xyz_HW3, scale=(0.25, 0.25)), overwrite=True, mask=False)
    kwargs = dict(scale=1.0, batch_size=4, step=32, device=torch.device("cpu"), use_autocast=False)

    stored_HW = infer_surface(model, vol, surf_dir, **kwargs)
    full_HW = infer_surface(model, vol, surf_dir, full_resolution=True, tile=tile, **kwargs)

    surface = tifxyz.read(surf_dir, mask=False)
    np.testing.assert_array_equal(np.isfinite(full_HW[::4, ::4]), surface.valid)
    np.testing.assert_allclose(full_HW[::4, ::4], stored_HW, atol=1e-6)
    assert np.isnan(full_HW[13, 17]) and np.isnan(full_HW[17, 21]) and np.isnan(full_HW[10, 33])


@pytest.mark.parametrize("scale", (0.05, float(np.float32(0.05))))  # the published meshes store float32 0.05
def test_full_resolution_points_copy_stored_vertices_far_from_origin(tmp_path: Path, scale: float) -> None:
    from vc_reader import tifxyz

    from vesuvius.ink_detection.stos.infer import _full_resolution_points

    rr_HW, cc_HW = np.meshgrid(np.arange(2200, dtype=np.float32), np.arange(4, dtype=np.float32), indexing="ij")
    xyz_HW3 = np.stack([3.0 * cc_HW + 0.01 * rr_HW, 2.0 * rr_HW, 7.0 + np.sin(rr_HW / 9.0) + 0.3 * cc_HW], axis=-1)
    xyz_HW3[1948, 1] = xyz_HW3[2052, 1] = -1.0
    xyz_HW3[2100:2102, 2] = -1.0
    surf_dir = tmp_path / "surf"
    tifxyz.write(str(surf_dir), tifxyz.Surface(xyz_HW3, scale=(scale, scale)), overwrite=True, mask=False)
    surface = tifxyz.read(surf_dir, mask=False)
    assert surface.full_shape == (44000, 80)

    # From a tile start of 38912, start * 0.05 + i * 0.05 misses integers in double but not once rounded to float.
    for start, size in (((38912, 0), (130, 61)), ((41003, 7), (60, 50)), ((41960, 0), (85, 61)), ((0, 0), (45, 61))):
        xyz_hw3, valid_hw = _full_resolution_points(surface, start, size)
        raw_xyz_hw3, raw_valid_hw = surface.resample_full(start, size)
        rows = np.arange(start[0], start[0] + size[0])
        cols = np.arange(start[1], start[1] + size[1])
        on_r, on_c = rows % 20 == 0, cols % 20 == 0  # scale 0.05: stored vertex i is pixel 20 i
        vertex = np.ix_(rows[on_r] // 20, cols[on_c] // 20)
        pixel = np.ix_(np.flatnonzero(on_r), np.flatnonzero(on_c))
        stored_valid = surface.valid[vertex]
        np.testing.assert_array_equal(valid_hw[pixel], stored_valid)
        np.testing.assert_array_equal(xyz_hw3[pixel][stored_valid], surface.xyz[vertex][stored_valid])
        off_vertex = np.ones(size, dtype=bool)
        off_vertex[pixel] = False
        np.testing.assert_array_equal(valid_hw[off_vertex], raw_valid_hw[off_vertex])
        np.testing.assert_array_equal(xyz_hw3[off_vertex], raw_xyz_hw3[off_vertex])
    raw_xyz_hw3, raw_valid_hw = surface.resample_full((41020, 20), (1, 1))
    xyz_hw3, valid_hw = _full_resolution_points(surface, (41020, 20), (1, 1))
    assert not raw_valid_hw[0, 0] and valid_hw[0, 0]
    np.testing.assert_array_equal(xyz_hw3[0, 0], surface.xyz[2051, 1])


def test_infer_surface_full_resolution_refuses_interpolating_across_components(tmp_path: Path) -> None:
    from vc_reader import tifxyz

    torch.manual_seed(0)
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8),
        blocks=(1, 1, 1, 1, 1, 1),
        stem="strided",
        field_width=8,
        field_stride=4,
        ink_head="linear",
        view_side=64,
    )
    model = stos(config).eval()
    rng = np.random.default_rng(5)
    vol = _ArrayVolume(rng.integers(40, 220, size=(96, 96, 96), dtype=np.uint8))
    kwargs = dict(scale=1.0, batch_size=4, step=32, device=torch.device("cpu"), use_autocast=False)
    rr_HW, cc_HW = np.meshgrid(np.arange(4, dtype=np.float32), np.arange(4, dtype=np.float32), indexing="ij")
    xyz_HW3 = np.stack([14.0 + 4.0 * cc_HW, 12.0 + 4.0 * rr_HW, np.where(cc_HW < 2, 30.0, 60.0)], axis=-1)

    joined = tmp_path / "joined"
    surface = tifxyz.Surface(xyz_HW3, scale=(0.5, 0.5), extra={"components": [[0, 2], [2, 4]]})
    tifxyz.write(str(joined), surface, overwrite=True, mask=False)
    assert infer_surface(model, vol, joined, **kwargs).shape == (4, 4)
    with pytest.raises(ValueError, match="between stored columns 1 and 2"):
        infer_surface(model, vol, joined, full_resolution=True, **kwargs)

    empty_range = tmp_path / "empty_range"  # [0, -1) has no columns, as in vc_reader's grid
    surface = tifxyz.Surface(
        np.insert(xyz_HW3, 4, -1.0, axis=1), scale=(0.5, 0.5), extra={"components": [[0, 2], [2, 4], [0, -1]]}
    )
    tifxyz.write(str(empty_range), surface, overwrite=True, mask=False)
    with pytest.raises(ValueError, match="between stored columns 1 and 2"):
        infer_surface(model, vol, empty_range, full_resolution=True, **kwargs)

    padded = tmp_path / "padded"  # as Lasagna's export: an invalid column between the pieces
    padded_HW3 = np.insert(xyz_HW3, 2, -1.0, axis=1)
    surface = tifxyz.Surface(padded_HW3, scale=(0.5, 0.5), extra={"components": [[0, 2], [3, 5]]})
    tifxyz.write(str(padded), surface, overwrite=True, mask=False)
    full_HW = infer_surface(model, vol, padded, full_resolution=True, **kwargs)
    expected_HW = np.zeros((8, 10), dtype=bool)
    expected_HW[:7, :2] = expected_HW[:7, 6:9] = True  # pixel 7 and column 9 lie past the last vertex
    expected_HW[0:7:2, 2] = True  # the vertices of stored column 1; its cells to the right have a missing corner
    np.testing.assert_array_equal(np.isfinite(full_HW), expected_HW)


def test_full_resolution_requires_tifxyz(tmp_path: Path) -> None:
    argv = ["--checkpoint", str(tmp_path / "missing.pt"), "--volume", str(tmp_path / "missing.zarr")]
    argv += ["--out", str(tmp_path / "out.zarr"), "--bbox", "0", "0", "0", "8", "8", "8", "--full-resolution"]
    with pytest.raises(ValueError, match="--full-resolution is only supported with --tifxyz"):
        main(argv)


@pytest.mark.parametrize("field_stride", (4, 2))
def test_shifted_field_logits_matches_box_mean_and_sample_field(field_stride: int) -> None:
    torch.manual_seed(0)
    stem = "strided" if field_stride == 4 else "unet"
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8),
        blocks=(1, 1, 1, 1, 1, 1),
        stem=stem,
        field_width=8,
        field_stride=field_stride,
        ink_head="linear",
        view_side=64,
    )
    model = stos(config).eval()
    side = config.view_side
    out_span = side // field_stride - 1
    ct_VDHW = torch.rand(1, side, side, side)
    valid_VDHW = torch.ones(1, side, side, side, dtype=torch.bool)
    with torch.no_grad():
        field_BCDHW = model(ct_VDHW, valid_VDHW)
        shifted_DHW = shifted_field_logits(model, field_BCDHW)[0]
        dense_DHW = dense_window_logits(model, field_BCDHW, side)[0]
        assert tuple(shifted_DHW.shape) == (out_span, out_span, out_span)
        lim = out_span * field_stride
        box_mean_DHW = (
            dense_DHW[:lim, :lim, :lim]
            .reshape(out_span, field_stride, out_span, field_stride, out_span, field_stride)
            .mean(dim=(1, 3, 5))
        )
        torch.testing.assert_close(shifted_DHW, box_mean_DHW, atol=1e-5, rtol=1e-5)

        axis_N = torch.arange(out_span, dtype=torch.float32) * float(field_stride) + (field_stride - 1) / 2.0
        gz, gy, gx = torch.meshgrid(axis_N, axis_N, axis_N, indexing="ij")
        coords_Q3 = torch.stack([gz, gy, gx], dim=-1).reshape(-1, 3)
        feat_QC = sample_field(field_BCDHW[0], coords_Q3, field_stride)
        ref_DHW = ink_logits(model.ink, feat_QC).view(out_span, out_span, out_span)
        torch.testing.assert_close(shifted_DHW, ref_DHW, atol=1e-5, rtol=1e-5)


def test_infer_bbox_output_stride_matches_single_window_shifted_logits() -> None:
    torch.manual_seed(0)
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8),
        blocks=(1, 1, 1, 1, 1, 1),
        stem="strided",
        field_width=8,
        field_stride=4,
        ink_head="linear",
        view_side=64,
    )
    model = stos(config).eval()
    rng = np.random.default_rng(3)
    vol_DHW = rng.integers(40, 220, size=(64, 64, 64), dtype=np.uint8)
    vol = _ArrayVolume(vol_DHW)

    prob_DHW = infer_bbox(
        model,
        vol,
        (0, 0, 0, 60, 60, 60),
        batch_size=2,
        step=32,
        device=torch.device("cpu"),
        use_autocast=False,
        output_stride=4,
    )
    assert prob_DHW.shape == (15, 15, 15)

    with torch.no_grad():
        raw_BDHW, valid_BDHW = _read_aligned_windows(vol, [(0, 0, 0)], 64, torch.device("cpu"))
        ct_BDHW = torch.where(valid_BDHW, normalize_raw_ct(raw_BDHW), 0.0)
        field_BCDHW = model(ct_BDHW, valid_BDHW)
        ref_DHW = torch.sigmoid(shifted_field_logits(model, field_BCDHW)[0]).numpy()
    np.testing.assert_allclose(prob_DHW, ref_DHW, atol=1e-5, rtol=1e-5)

    odd_prob_DHW = infer_bbox(
        model,
        vol,
        (0, 0, 0, 61, 57, 50),
        batch_size=2,
        step=32,
        device=torch.device("cpu"),
        use_autocast=False,
        output_stride=4,
    )
    assert odd_prob_DHW.shape == (16, 15, 13)
