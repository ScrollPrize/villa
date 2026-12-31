from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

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
from vesuvius.ink_detection.stos.model import cell_encoding, ink_logits, sample_field, stos, stos_config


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


def _reference_cell_encoding(sides, width, device, dtype):
    count = width // 6
    frequencies = 10_000.0 ** (-torch.arange(count, device=device, dtype=torch.float64) / count)
    axes = torch.meshgrid(*[torch.arange(n, device=device, dtype=torch.float64) for n in sides], indexing="ij")
    angles = torch.stack([axis.flatten() for axis in axes], dim=1)[:, :, None] * frequencies
    values = torch.cat([angles.sin().flatten(1), angles.cos().flatten(1)], dim=1)
    return torch.nn.functional.pad(values, (0, width - 6 * count)).to(dtype)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_cell_encoding_cpu_preserves_reference_bits(dtype) -> None:
    device = torch.device("cpu")
    expected = _reference_cell_encoding((2, 3, 4), 26, device, dtype)
    actual = cell_encoding((2, 3, 4), 26, device, dtype)
    assert torch.equal(actual, expected)


def test_cell_encoding_builds_float64_off_the_target_device(monkeypatch) -> None:
    original_arange = torch.arange
    construction_devices = []

    def checked_arange(*args, **kwargs):
        if kwargs.get("dtype") == torch.float64:
            device = torch.device(kwargs.get("device", "cpu"))
            assert device.type == "cpu"
            construction_devices.append(device)
        return original_arange(*args, **kwargs)

    monkeypatch.setattr(torch, "arange", checked_arange)
    encoding = cell_encoding((2, 3, 4), 26, torch.device("meta"), torch.float32)
    assert encoding.device.type == "meta"
    assert encoding.dtype == torch.float32
    assert encoding.shape == (24, 26)
    assert len(construction_devices) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cell_encoding_cuda_preserves_reference_bits() -> None:
    device = torch.device("cuda")
    expected = _reference_cell_encoding((2, 3, 4), 160, device, torch.float32)
    actual = cell_encoding((2, 3, 4), 160, device, torch.float32)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_cell_encoding_mps_matches_cpu_bits() -> None:
    expected = cell_encoding((2, 3, 4), 160, torch.device("cpu"), torch.float32)
    actual = cell_encoding((2, 3, 4), 160, torch.device("mps"), torch.float32)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual.cpu(), expected)


def _small_attention_model(attention):
    torch.manual_seed(31)
    model = stos(stos_config(widths=(4, 4, 8, 8, 8, 8), blocks=(1, 1, 1, 1, 1, 1),
                             field_width=8, ink_head="linear", view_side=64, attention=attention)).eval()
    # Exercise attention's contribution as well as constructing its encoding.
    with torch.no_grad():
        for block in model.attention:
            block.mixed.weight.normal_(std=0.05)
            block.mlp[2].weight.normal_(std=0.05)
    return model


@pytest.mark.parametrize("attention", (0, 1))
def test_default_spacing_preserves_cpu_output(attention) -> None:
    model = _small_attention_model(attention)
    ct = torch.rand(1, 64, 64, 64)
    valid = torch.ones_like(ct, dtype=torch.bool)
    with torch.no_grad():
        expected = model(ct, valid, torch.ones(1, dtype=torch.float64))
        with patch.object(model.encoder, "forward", wraps=model.encoder.forward) as encoder:
            actual = model(ct, valid)
        assert encoder.call_args.args[2].dtype == torch.float64
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
@pytest.mark.parametrize("attention", (0, 1))
def test_stos_forward_mps_matches_cpu(attention) -> None:
    model = _small_attention_model(attention)
    ct = torch.rand(1, 64, 64, 64)
    valid = torch.ones_like(ct, dtype=torch.bool)
    valid[:, :8, :8, :8] = False
    with torch.no_grad():
        expected = model(ct, valid)
        actual = copy.deepcopy(model).to("mps")(ct.to("mps"), valid.to("mps"))
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected, rtol=5e-4, atol=5e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
@pytest.mark.parametrize("output_stride", (1, 4))
def test_infer_bbox_mps_matches_cpu(output_stride) -> None:
    model = _small_attention_model(1)
    data = np.random.default_rng(12).integers(40, 220, size=(64, 64, 64), dtype=np.uint8)
    kwargs = dict(batch_size=1, step=32, use_autocast=False, output_stride=output_stride)
    expected = infer_bbox(model, _ArrayVolume(data), (0, 0, 0, 64, 64, 64), device=torch.device("cpu"), **kwargs)
    actual = infer_bbox(copy.deepcopy(model).to("mps"), _ArrayVolume(data), (0, 0, 0, 64, 64, 64),
                        device=torch.device("mps"), **kwargs)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=5e-4, atol=5e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_sample_field_mps_matches_cpu() -> None:
    torch.manual_seed(23)
    field = torch.randn(8, 5, 5, 5)
    coordinates = torch.tensor([[0., 0., 0.], [1.25, 2.5, 3.75], [8., 10., 12.], [16., 16., 16.]])
    expected = sample_field(field, coordinates, 4)
    actual = sample_field(field.to("mps"), coordinates.to("mps"), 4)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)
