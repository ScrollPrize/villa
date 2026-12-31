from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity
from vesuvius.ink_detection.stos.infer import (
    _level_transforms,
    _read_aligned_windows,
    dense_window_logits,
    infer_bbox,
    infer_near_surface,
    infer_surface,
    logits_to_u8,
    shifted_field_logits,
    write_cells,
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


@pytest.mark.parametrize("batch_size", (-1, 0))
def test_near_surface_rejects_invalid_batch_size(batch_size: int) -> None:
    from types import SimpleNamespace

    model = SimpleNamespace(config=SimpleNamespace(view_side=8, field_stride=4))
    volume = _ArrayVolume(np.ones((8, 8, 8), dtype=np.uint8))
    with pytest.raises(ValueError, match="batch_size"):
        next(infer_near_surface(model, volume, np.zeros((1, 3)), margin=0, batch_size=batch_size,
                                step=8, device=torch.device("cpu"), use_autocast=False))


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


@pytest.mark.parametrize("step", (32, 16))
def test_infer_near_surface_equals_the_surface_on_the_lattice(tmp_path: Path, step: int) -> None:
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
    vol_DHW = np.random.default_rng(7).integers(40, 220, size=(96, 96, 96), dtype=np.uint8)
    vol_DHW[:, :, 48:] = 0
    vol = _ArrayVolume(vol_DHW)
    # Vertices on lattice nodes, where no interpolation is left between the two.
    yy_HW, xx_HW = np.meshgrid(np.arange(8, 88, 8), np.arange(8, 88, 8), indexing="ij")
    xyz_HW3 = np.stack([xx_HW, yy_HW, np.full_like(yy_HW, 44)], axis=-1).astype(np.float32)
    surf_dir = tmp_path / "surf"
    tifxyz.write(str(surf_dir), tifxyz.Surface(xyz_HW3, scale=(1.0, 1.0)), overwrite=True, mask=False)
    options = dict(batch_size=3, step=step, device=torch.device("cpu"), use_autocast=False)
    prob_HW = infer_surface(model, vol, surf_dir, scale=1.0, **options)
    pts_P3 = xyz_HW3[..., ::-1].reshape(-1, 3)
    cells_C3, logits_CDHW = map(np.concatenate, zip(*infer_near_surface(model, vol, pts_P3, margin=0.0, **options)))

    slot = {tuple(c): i for i, c in enumerate(cells_C3.tolist())}
    node_P3, n = (pts_P3 // 4).astype(int), step // 4
    got_P = np.array([logits_CDHW[(slot[tuple(q // n)], *(q % n))] for q in node_P3])
    assert np.isnan(got_P).any() and np.isfinite(got_P).any()
    np.testing.assert_array_equal(np.isnan(got_P), np.isnan(prob_HW.ravel()))
    np.testing.assert_allclose(1 / (1 + np.exp(-got_P)), prob_HW.ravel(), atol=1e-5, rtol=1e-5)

    wide_C3, wide_CDHW = map(np.concatenate, zip(*infer_near_surface(model, vol, pts_P3, margin=30.0, **options)))
    wide = {tuple(c): i for i, c in enumerate(wide_C3.tolist())}
    assert len(wide) > len(slot)
    for cell, i in slot.items():
        np.testing.assert_allclose(wide_CDHW[wide[cell]], logits_CDHW[i], atol=1e-5, rtol=1e-5)
    for sign in (-1, 1):
        moved_P3 = np.floor((pts_P3 + [sign * 30.0, 0, 0]) / step).astype(int)
        inside_P = ((moved_P3 >= 0) & (moved_P3 < 96 // step)).all(axis=1)
        assert all(tuple(c) in wide for c in moved_P3[inside_P].tolist())


def _ct_root(tmp_path, entry):
    from vc_reader.reader import create_group, open_node

    path = tmp_path / "ct.zarr"
    create_group(path, attrs={"multiscales": [entry]}, auth=None)
    return open_node(path)


@pytest.mark.parametrize("n", (16, 12))
def test_write_cells_places_a_sparse_volume_over_the_ct(tmp_path: Path, n: int) -> None:
    from vc_reader.reader import open_node

    rng = np.random.default_rng(3)
    cells_C3 = np.unique(rng.integers(0, 300 // n + 1, size=(12, 3)) // [3, 1, 1], axis=0)
    logits_CDHW = rng.normal(0, 6, size=(len(cells_C3), n, n, n)).astype(np.float32)
    logits_CDHW[0, 0] = np.nan
    data_CDHW = logits_to_u8(logits_CDHW)
    assert (data_CDHW[0, 0] == 0).all() and data_CDHW[1:].min() >= 1
    np.testing.assert_array_equal(data_CDHW[1:] > 128, np.rint(logits_CDHW[1:] * 12.7) > 0)
    ct = {
        "axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"],
        "datasets": [{"path": "0", "coordinateTransformations": [
            {"type": "scale", "scale": [2.4, 2.4, 2.4]}, {"type": "translation", "translation": [10.0, 0.0, 0.0]}]}],
    }
    out = tmp_path / "ink.zarr"
    write_cells(out, cells_C3, data_CDHW, volume_shape=(1200, 1200, 1199), stride=4,
                ct_root=_ct_root(tmp_path, ct), resolution=0, overwrite=False)
    full_DHW = np.zeros((300 + n,) * 3, dtype=np.uint8)
    for c, d in zip(cells_C3 * n, data_CDHW):
        full_DHW[tuple(slice(v, v + n) for v in c)] = d
    root = open_node(str(out))
    np.testing.assert_array_equal(root["0"][:], full_DHW[:300, :300, :300])
    # Coarser levels average probabilities over the voxels that have CT.
    prob_DHW = np.where(full_DHW > 0, 1 / (1 + np.exp(-(full_DHW.astype(float) - 128) / 12.7)), np.nan)
    blocks = prob_DHW[:300, :300, :300].reshape(150, 2, 150, 2, 150, 2).swapaxes(1, 2).swapaxes(3, 4).swapaxes(2, 3)
    half_DHW = blocks.reshape(150, 150, 150, 8)
    seen_DHW = np.isfinite(half_DHW).any(axis=3)
    got_DHW = root["1"][:]
    np.testing.assert_array_equal(got_DHW > 0, seen_DHW)
    np.testing.assert_allclose(
        1 / (1 + np.exp(-(got_DHW[seen_DHW].astype(float) - 128) / 12.7)), np.nanmean(half_DHW[seen_DHW], axis=1), atol=0.011
    )
    entry = root.attrs["multiscales"][0]
    assert entry["axes"] == ct["axes"]
    level_0, level_1 = (d["coordinateTransformations"] for d in entry["datasets"][:2])
    np.testing.assert_allclose(level_0[0]["scale"], [9.6] * 3)
    np.testing.assert_allclose(level_0[1]["translation"], [10.0, 0.0, 0.0])
    np.testing.assert_allclose(level_1[0]["scale"], [19.2] * 3)
    np.testing.assert_allclose(level_1[1]["translation"], [14.8, 4.8, 4.8])


def test_write_cells_at_the_volume_edge_with_series_transforms(tmp_path: Path) -> None:
    from vc_reader.reader import open_node

    cells_C3 = np.array([[10, 10, 10]])
    ct = {
        "datasets": [
            {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0] * 3}]},
            {"path": "1", "coordinateTransformations": [
                {"type": "scale", "scale": [2.0] * 3}, {"type": "translation", "translation": [0, -1, 2]}]},
        ],
        "coordinateTransformations": [{"type": "scale", "scale": [2.4, 2.4, 2.4]}],
    }
    write_cells(
        tmp_path / "ink.zarr", cells_C3, np.full((1, 12, 12, 12), 200, np.uint8), volume_shape=(508, 508, 508), stride=4,
        ct_root=_ct_root(tmp_path, ct), resolution=1, overwrite=False,
    )
    root = open_node(str(tmp_path / "ink.zarr"))
    assert (root["0"][120:, 120:, 120:] == 200).all() and int((root["0"][:] > 0).sum()) == 7**3
    transforms = root.multiscales[0]["datasets"][0]["coordinateTransformations"]
    np.testing.assert_allclose(transforms[0]["scale"], [19.2] * 3)
    np.testing.assert_allclose(transforms[1]["translation"], [0, -2.4, 4.8])


def test_write_cells_does_not_visit_the_space_between_distant_cells(tmp_path: Path, monkeypatch) -> None:
    from vc_reader.reader import open_node
    from vesuvius.ink_detection.stos import infer

    halved = []
    halve = infer._halve_logits
    monkeypatch.setattr(infer, "_halve_logits", lambda fine: halved.append(1) or halve(fine))
    cells_C3 = np.array([[0, 0, 0], [1990, 1990, 1990]])  # opposite corners of 32000^3 voxels
    write_cells(
        tmp_path / "ink.zarr", cells_C3, np.full((2, 4, 4, 4), 200, np.uint8), volume_shape=(32000,) * 3, stride=4,
        ct_root=None, resolution=0, overwrite=False,
    )
    assert len(halved) == 6  # two chunks for each of the three coarser levels
    root = open_node(str(tmp_path / "ink.zarr"))
    assert (root["0"][7960:7964, 7960:7964, 7960:7964] == 200).all()
    assert (root["3"][995, 995, 995]) > 0 and (root["3"][0, 0, 0]) > 0


def test_near_surface_ct_transforms(tmp_path: Path, monkeypatch, capsys) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vc_reader import tifxyz
    from vc_reader.reader import create_group, open_node
    from vesuvius.ink_detection.stos import infer

    def level(path, *transforms):
        return {"path": path, "coordinateTransformations": list(transforms)}

    scale = {"type": "scale", "scale": [2.4, 2.4, 2.4]}
    yy_HW, xx_HW = np.meshgrid(np.arange(4, 12, 4), np.arange(4, 12, 4), indexing="ij")
    xyz_HW3 = np.stack([xx_HW, yy_HW, np.full_like(yy_HW, 8)], axis=-1).astype(np.float32)
    tifxyz.write(str(tmp_path / "surf"), tifxyz.Surface(xyz_HW3, scale=(1.0, 1.0)), overwrite=True, mask=False)
    model = SimpleNamespace(config=SimpleNamespace(view_side=8, field_stride=4), eval=lambda: None)
    monkeypatch.setattr(infer, "load_checkpoint", lambda *args, **kwargs: (model, None))

    predict = Mock(return_value=[(np.zeros((1, 3), int), np.ones((1, 1, 1, 1)))])
    monkeypatch.setattr(infer, "infer_near_surface", predict)

    def run(name, datasets, resolution, version=2, **series):
        ct = tmp_path / f"{name}.zarr"
        entry = {"datasets": datasets, **series}
        attrs = {"multiscales": [{"version": "0.4", **entry}]}
        if version == 3:
            attrs = {"ome": {"version": "0.5", "multiscales": [entry]}}
        group = create_group(ct, attrs=attrs, version=version, auth=None)
        for path in ("0", "1"):
            group.create_array(path, shape=(16, 16, 16), chunks=(16, 16, 16), dtype=np.uint8, separator="/")[:] = 1
        infer.main(["--checkpoint", "x", "--volume", str(ct), "--tifxyz", str(tmp_path / "surf"), "--device", "cpu",
                    "--output-stride", "4", "--resolution", str(resolution), "--out", str(tmp_path / f"{name}-ink.zarr")])

    for name, datasets in (("empty", [level("0", scale), level("1")]), ("unlisted", [level("0", scale)])):
        with pytest.raises(ValueError, match="--resolution 1: .* level\\(s\\) 0 and not for this one"):
            run(name, datasets, 1)
    with pytest.raises(ValueError, match="first dataset"):
        run("selected", [level("0"), level("1", scale)], 1)
    with pytest.raises(ValueError, match="first dataset"):
        run("invalid", [level("0", {"type": "identity"}), level("1", scale)], 1, version=3)
    with pytest.raises(ValueError, match="for the whole series and not for this one"):
        run("series", [level("0"), level("1")], 1, coordinateTransformations=[scale])
    with pytest.raises(ValueError, match="declares no OME scale for this level"):
        run("unscaled", [level("0", {"type": "translation", "translation": [1, 1, 1]})], 0)
    predict.assert_not_called()

    run("none", [level("0"), level("1")], 1)
    assert "no OME transforms" in capsys.readouterr().out
    axes = [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"]
    run("nested", [level("0", scale), level("1", {"type": "scale", "scale": [4.8] * 3})], 1, version=3, axes=axes)
    assert "no OME transforms" not in capsys.readouterr().out
    entry = open_node(tmp_path / "nested-ink.zarr").multiscales[0]
    assert entry["axes"] == axes
    transforms = entry["datasets"][0]["coordinateTransformations"]
    np.testing.assert_allclose(transforms[0]["scale"], [19.2] * 3)
    np.testing.assert_allclose(transforms[1]["translation"], [1.2] * 3)


@pytest.mark.parametrize(
    ("transforms", "series", "message"),
    [
        ([{"type": "scale", "scale": [2.4, 2.4]}], {}, "OME scale of .* three finite positive"),
        ([{"type": "scale", "scale": [9.6, -4, 0]}], {}, "OME scale of .* three finite positive"),
        ([{"type": "scale", "scale": [2.4, 2.4, float("nan")]}], {}, "OME scale of .* three finite positive"),
        ([{"type": "scale", "path": "scale"}], {}, "OME scale of None"),
        ([{"type": "scale", "scale": [2.4] * 3}, {"type": "translation", "translation": [1, 1]}], {}, "OME translation of"),
        ([{"type": "scale", "scale": [2.4] * 3}, {"type": "translation", "translation": [0, 0, float("inf")]}], {},
         "OME translation of"),
        ([{"type": "translation", "translation": [1, 1, 1]}], {}, "declares no OME scale for this level"),
        ([{"type": "scale", "scale": [2.4] * 3}], {"coordinateTransformations": [{"type": "affine"}]}, "type 'affine'"),
        ([{"type": "scale", "scale": [2.4] * 3}], {"axes": [{"name": a} for a in "xyz"]}, "needs z, y, x"),
        ([], {"axes": ["c", "z", "y", "x"]}, "needs z, y, x"),
    ],
)
def test_level_transforms_refuses_what_cannot_place_the_ink(transforms, series, message) -> None:
    with pytest.raises(ValueError, match=message):
        _level_transforms({"datasets": [{"path": "0", "coordinateTransformations": transforms}], **series}, 0)


def test_level_transforms_accepts_negative_translations_and_named_axes() -> None:
    transforms = [{"type": "scale", "scale": [2, 2.4, 2.4]}, {"type": "translation", "translation": [-1, 0, 0.5]}]
    ct = {"axes": ["z", "y", "x"], "datasets": [{"path": "0", "coordinateTransformations": transforms}]}
    assert _level_transforms(ct, 0) == transforms


def test_write_cells_refuses_a_level_without_transforms(tmp_path: Path) -> None:
    ct = {"datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [2.4, 2.4, 2.4]}]}, {"path": "1"}]}
    with pytest.raises(ValueError, match="--resolution 1"):
        write_cells(tmp_path / "ink.zarr", np.zeros((1, 3), int), np.full((1, 8, 8, 8), 200, np.uint8),
                    volume_shape=(32, 32, 32), stride=4, ct_root=_ct_root(tmp_path, ct), resolution=1, overwrite=False)
    assert not (tmp_path / "ink.zarr").exists()
