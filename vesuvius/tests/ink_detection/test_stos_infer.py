from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity
from vesuvius.ink_detection.stos.infer import (
    HANN_AXIS_EPS,
    _read_aligned_windows,
    blend_window_3d,
    dense_window_logits,
    hann_window_3d,
    infer_bbox,
    infer_surface,
    parse_args,
    shifted_field_logits,
    surface_blend_weights,
)
from vesuvius.ink_detection.stos.model import LinearInk, ink_logits, sample_field, stos, stos_config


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


@pytest.mark.parametrize("reach_side", (15, 16))
def test_hann_window_3d_shape_symmetry_and_edge_safety(reach_side: int) -> None:
    win = hann_window_3d(reach_side, torch.device("cpu"))
    assert tuple(win.shape) == (reach_side, reach_side, reach_side)
    assert win.dtype == torch.float32
    assert torch.isfinite(win).all()
    corner_eps = HANN_AXIS_EPS ** 3
    assert float(win.min()) == pytest.approx(corner_eps, rel=1e-5)
    assert float(win.min()) > 0.0

    for axis in (0, 1, 2):
        torch.testing.assert_close(win, win.flip((axis,)), atol=1e-6, rtol=1e-6)

    center = reach_side // 2
    if reach_side % 2 == 1:
        assert float(win[center, center, center]) == pytest.approx(1.0, abs=1e-6)
    else:
        assert float(win[center - 1 : center + 1, center - 1 : center + 1, center - 1 : center + 1].max()) > 0.95
    assert float(win[0, center, center]) < 1e-3
    assert float(win[0, 0, 0]) == pytest.approx(corner_eps, rel=1e-5)


def test_blend_window_helpers_and_cli_parsing() -> None:
    unit_hann = hann_window_3d(1, torch.device("cpu"))
    assert tuple(unit_hann.shape) == (1, 1, 1)
    assert float(unit_hann.item()) == pytest.approx(1.0)

    uniform = blend_window_3d("uniform", 16, 5, torch.device("cpu"))
    assert tuple(uniform.shape) == (5, 5, 5)
    torch.testing.assert_close(uniform, torch.ones((5, 5, 5), dtype=torch.float32))

    with pytest.raises(ValueError, match="reach_side"):
        hann_window_3d(0, torch.device("cpu"))
    with pytest.raises(ValueError, match="blend_window"):
        blend_window_3d("invalid", 16, 5, torch.device("cpu"))
    with pytest.raises(ValueError, match="blend_window"):
        surface_blend_weights("invalid", np.zeros((2, 3), dtype=np.float32), side=16, reach_scalar=12.0)

    # Points exactly on 0.0 and reach_scalar boundaries must stay strictly positive.
    pts_S3 = np.array([[0.0, 0.0, 0.0], [6.0, 6.0, 6.0], [12.0, 12.0, 12.0]], dtype=np.float32)
    w_hann = surface_blend_weights("hann", pts_S3, side=16, reach_scalar=12.0)
    assert w_hann.shape == (3,)
    assert np.isfinite(w_hann).all()
    assert w_hann[0] == pytest.approx(HANN_AXIS_EPS ** 3, rel=1e-6)
    assert w_hann[1] == pytest.approx(1.0)
    assert w_hann[2] == pytest.approx(HANN_AXIS_EPS ** 3, rel=1e-6)
    assert np.all(surface_blend_weights("hann", pts_S3, side=1, reach_scalar=0.0) == 1.0)

    default_args = parse_args(["--checkpoint", "c.pt", "--volume", "v.zarr", "--bbox", "0", "0", "0", "16", "16", "16", "--out", "o.npz"])
    assert default_args.blend_window == "gaussian"
    hann_args = parse_args(["--checkpoint", "c.pt", "--volume", "v.zarr", "--bbox", "0", "0", "0", "16", "16", "16", "--out", "o.npz", "--blend-window", "hann"])
    assert hann_args.blend_window == "hann"
    uniform_args = parse_args(["--checkpoint", "c.pt", "--volume", "v.zarr", "--bbox", "0", "0", "0", "16", "16", "16", "--out", "o.npz", "--blend-window", "uniform"])
    assert uniform_args.blend_window == "uniform"


def test_infer_bbox_and_surface_hann_no_nan_at_boundaries(tmp_path: Path) -> None:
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
    reach_side = side - config.field_stride + 1

    rng = np.random.default_rng(11)
    vol_DHW = rng.integers(40, 220, size=(80, 80, 80), dtype=np.uint8)
    # Leave a zero-masked prefix so valid outer boundary voxels sit beside unseen voxels.
    vol_DHW[:16, :, :] = 0
    vol = _ArrayVolume(vol_DHW)

    default_prob = infer_bbox(
        model, vol, (16, 0, 0, 80, 80, 80), batch_size=4, step=reach_side,
        device=torch.device("cpu"), use_autocast=False,
    )
    gauss_prob = infer_bbox(
        model, vol, (16, 0, 0, 80, 80, 80), batch_size=4, step=reach_side,
        device=torch.device("cpu"), use_autocast=False, blend_window="gaussian",
    )
    np.testing.assert_array_equal(default_prob, gauss_prob)

    for window_kind in ("hann", "uniform"):
        prob_non_overlap = infer_bbox(
            model, vol, (16, 0, 0, 80, 80, 80), batch_size=4, step=reach_side,
            device=torch.device("cpu"), use_autocast=False, blend_window=window_kind,
        )
        assert prob_non_overlap.shape == (64, 80, 80)
        assert np.isfinite(prob_non_overlap).all()
        assert np.all((prob_non_overlap > 0.0) & (prob_non_overlap < 1.0))

        prob_stride4 = infer_bbox(
            model, vol, (16, 0, 0, 77, 77, 77), batch_size=4, step=32,
            device=torch.device("cpu"), use_autocast=False, output_stride=4, blend_window=window_kind,
        )
        assert prob_stride4.shape == (16, 20, 20)
        assert np.isfinite(prob_stride4).all()

    # Place surface vertices directly at window origin (0.0) and reach_scalar (60.0) edges.
    yy_HW, xx_HW = np.meshgrid(
        np.array([0.0, 30.0, 60.0], dtype=np.float32),
        np.array([0.0, 30.0, 60.0], dtype=np.float32),
        indexing="ij",
    )
    zz_HW = np.full_like(yy_HW, 30.0)
    surf_dir = tmp_path / "boundary_surf"
    tifxyz.write(str(surf_dir), tifxyz.Surface(np.stack([xx_HW, yy_HW, zz_HW], axis=-1), scale=(1.0, 1.0)), overwrite=True, mask=False)

    surface_step = int(side - config.field_stride)
    for window_kind in ("hann", "uniform"):
        surf_prob = infer_surface(
            model, vol, surf_dir, scale=1.0, batch_size=4, step=surface_step,
            device=torch.device("cpu"), use_autocast=False, blend_window=window_kind,
        )
        assert surf_prob.shape == (3, 3)
        assert np.isfinite(surf_prob).all()
        assert np.all((surf_prob > 0.0) & (surf_prob < 1.0))


class _BorderGlowMockModel(torch.nn.Module):
    """Deterministic model emitting 0.0 inside each window and +3.0 glow near its 6 faces."""

    def __init__(self, view_side: int = 32, border: int = 3, glow_logit: float = 3.0) -> None:
        super().__init__()
        self.config = stos_config(
            widths=(4, 4, 8, 8, 8, 8),
            blocks=(1, 1, 1, 1, 1, 1),
            stem="unet",
            field_width=1,
            field_stride=1,
            ink_head="linear",
            view_side=view_side,
        )
        self.ink = LinearInk(1)
        with torch.no_grad():
            self.ink.linear.weight.fill_(1.0)
            self.ink.linear.bias.zero_()
        self.border = border
        self.glow_logit = glow_logit

    def forward(self, ct_BDHW: torch.Tensor, valid_BDHW: torch.Tensor) -> torch.Tensor:
        B, D, H, W = ct_BDHW.shape
        out = torch.zeros((B, 1, D, H, W), dtype=torch.float32, device=ct_BDHW.device)
        b = self.border
        out[:, :, :b, :, :] = self.glow_logit
        out[:, :, -b:, :, :] = self.glow_logit
        out[:, :, :, :b, :] = self.glow_logit
        out[:, :, :, -b:, :] = self.glow_logit
        out[:, :, :, :, :b] = self.glow_logit
        out[:, :, :, :, -b:] = self.glow_logit
        return out


def test_hann_blend_reduces_tile_boundary_seam_gradient() -> None:
    side = 32
    step = 16
    model = _BorderGlowMockModel(view_side=side, border=1, glow_logit=3.0).eval()
    vol = _ArrayVolume(np.full((64, 64, 64), 100, dtype=np.uint8))

    probs = {
        kind: infer_bbox(
            model, vol, (0, 0, 0, 64, 64, 64), batch_size=8, step=step,
            device=torch.device("cpu"), use_autocast=False, blend_window=kind,
        )
        for kind in ("uniform", "gaussian", "hann")
    }

    def _interior_seam_jump(prob_DHW: np.ndarray) -> float:
        # Exclude the outer 1-voxel bbox perimeter (single-tile faces) and measure the
        # max gradient jump across interior tile-boundary planes at indices 16, 32, 48.
        core = prob_DHW[2:-2, 2:-2, 2:-2]
        return float(max(
            np.abs(np.diff(core, axis=0)).max(),
            np.abs(np.diff(core, axis=1)).max(),
            np.abs(np.diff(core, axis=2)).max(),
        ))

    uniform_jump = _interior_seam_jump(probs["uniform"])
    gaussian_jump = _interior_seam_jump(probs["gaussian"])
    hann_jump = _interior_seam_jump(probs["hann"])
    print(
        f"\nseam jumps (border=1): uniform={uniform_jump:.6f}, "
        f"gaussian={gaussian_jump:.6f}, hann={hann_jump:.6f}"
    )

    assert uniform_jump > 0.25
    assert hann_jump < uniform_jump * 0.01
    assert hann_jump < gaussian_jump
    assert not np.allclose(probs["hann"], probs["gaussian"], atol=1e-6)
    # Interior seam center (covered by another tile's center) stays close to true 0.5 (logit=0).
    assert abs(float(probs["hann"][16, 32, 32]) - 0.5) < 1e-3
