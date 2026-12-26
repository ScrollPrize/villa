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


@pytest.mark.parametrize("step, batch_size, head", [(32, 4, "linear"), (19, 7, "prototypes")])
def test_surface_band_shares_windows_and_matches_separate_calls(tmp_path: Path, step: int, batch_size: int, head: str) -> None:
    from vc_reader import tifxyz

    torch.manual_seed(4)
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8), blocks=(1, 1, 1, 1, 1, 1),
        stem="strided", field_width=8, field_stride=4, ink_head=head, view_side=64,
    )
    model = stos(config).eval()
    vol = _ArrayVolume(np.random.default_rng(3).integers(1, 240, size=(96, 96, 96), dtype=np.uint8))
    xyz = np.array([[[0.125 + c * 9.125, 18.5 + r * 9.25, 42.75 + c * 1.25 - r * 0.5] for c in range(7)] for r in range(7)], np.float32)
    direction = np.cross([9.125, 0, 1.25], [0, 9.25, -0.5])
    direction /= np.linalg.norm(direction)
    xyz[2, 3] = -1
    # The last point has no tangent. Keep it on the center plane only.
    xyz[5] = -1
    xyz[6, 1:] = -1
    kwargs = dict(scale=1.0, batch_size=batch_size, step=step, device=torch.device("cpu"), use_autocast=False)
    offsets = (3.5, 0.0, -2.0)
    counts = []
    handle = model.register_forward_pre_hook(lambda module, args: counts.append(len(args[0])))
    try:
        expected = []
        for i, delta in enumerate(offsets):
            shifted = (xyz + delta * direction).astype(np.float32)
            shifted[(shifted < 0).any(axis=-1)] = -1
            shifted[xyz[..., 0] < 0] = -1
            if delta:
                shifted[6, 0] = -1
            path = tmp_path / str(i)
            tifxyz.write(str(path), tifxyz.Surface(shifted, scale=(1.0, 1.0)), mask=False)
            expected.append(infer_surface(model, vol, path, **kwargs))
        separate = sum(counts)
        counts.clear()
        with pytest.raises(ValueError, match="eval"):
            infer_surface(model.train(), vol, tmp_path / "1", offsets=offsets, **kwargs)
        actual = infer_surface(model.eval(), vol, tmp_path / "1", offsets=offsets, **kwargs)
        assert 0 < sum(counts) < separate
        np.testing.assert_array_equal(actual, np.stack(expected), strict=True)
    finally:
        handle.remove()


def test_surface_band_npz_cli_and_offset_sign(tmp_path: Path, monkeypatch) -> None:
    from vc_reader import tifxyz
    from vesuvius.ink_detection.stos import infer

    base = Path(tmp_path / "mesh")
    xyz = np.array([[[2 + c, 2 + r, 5.25] for c in range(3)] for r in range(4)], np.float32)
    tifxyz.write(str(base), tifxyz.Surface(xyz, scale=(1.0, 1.0)), mask=False)
    out = tmp_path / "scores.npz"
    cli = ["--volume", "scan", "--checkpoint", "model", "--tifxyz", str(base), "--device", "cpu"]
    with pytest.raises(ValueError, match="npz"):
        infer.main([*cli, "--surface-offsets", "0", "2", "--out", str(tmp_path / "scores.tif")])
    with pytest.raises(ValueError, match="tifxyz"):
        infer.main([*cli[:4], "--bbox", "1", "1", "1", "2", "2", "2", "--surface-offsets", "2", "--out", str(out)])

    class ByDepth(torch.nn.Module):
        config = stos_config(view_side=64, field_stride=4)

    monkeypatch.setattr(infer, "load_checkpoint", lambda *args, **kwargs: (ByDepth(), None))
    monkeypatch.setattr(infer, "try_open_raw_zarr", lambda *args: object())

    def echo(model, volume, xyz_HW3, normal_HW3, points_HW, offsets, **kwargs):
        assert points_HW.all()
        np.testing.assert_allclose(xyz_HW3, xyz * 2)
        if normal_HW3 is None:
            return xyz_HW3[None, ..., 2].astype(np.float32)
        np.testing.assert_allclose(normal_HW3, np.broadcast_to([0, 0, 1], xyz.shape))
        return np.stack([xyz_HW3[..., 2] + d * normal_HW3[..., 2] for d in offsets]).astype(np.float32)

    monkeypatch.setattr(infer, "infer_surface_band", echo)
    infer.main([*cli, "--scale", "2", "--surface-offsets", "-1", "0", "3.25", "--out", str(out)])
    with np.load(out) as result:
        np.testing.assert_array_equal(result["offsets"], [-1, 0, 3.25])
        np.testing.assert_array_equal(result["prob_DHW"][:, 0, 0], [9.5, 10.5, 13.75])
        assert result["prob_DHW"].shape == (3, 4, 3)
        assert result["prob_DHW"].dtype == np.float32
    legacy = tmp_path / "single.npz"
    infer.main([*cli, "--scale", "2", "--out", str(legacy)])
    with np.load(legacy) as result:
        assert result.files == ["prob_HW"]
        np.testing.assert_array_equal(result["prob_HW"], xyz[..., 2] * 2, strict=True)


def test_surface_band_single_row_keeps_zero_offset(tmp_path: Path) -> None:
    from vc_reader import tifxyz

    model = stos(stos_config(widths=(4,) * 6, blocks=(1,) * 6, stem="strided", field_width=8, field_stride=4, view_side=64)).eval()
    vol = _ArrayVolume(np.random.default_rng(3).integers(1, 240, size=(64, 64, 64), dtype=np.uint8))
    kwargs = dict(scale=1.0, batch_size=2, step=32, device=torch.device("cpu"), use_autocast=False)
    line = np.array([[[10 + 3 * c, 20, 30] for c in range(4)]], np.float32)
    for i, xyz in enumerate((line, line.swapaxes(0, 1))):
        tifxyz.write(str(tmp_path / str(i)), tifxyz.Surface(xyz, scale=(1.0, 1.0)), mask=False)
        center = infer_surface(model, vol, tmp_path / str(i), **kwargs)
        actual = infer_surface(model, vol, tmp_path / str(i), offsets=(0, 1), **kwargs)
        np.testing.assert_array_equal(actual[0], center)
        assert np.isfinite(center).all() and np.isnan(actual[1]).all()
