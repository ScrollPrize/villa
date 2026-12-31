"""Focused regression tests for Atlas v15 localization, training step, and infer_v15 roundtrip."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from .. import dataset, infer_v15, neighbors, train
from ..losses import geometry as geometry_losses
from ..losses.phase import integer_crossing_slope_loss
from ..model import V15

BASE_V15_CFG = {
    "architecture": V15,
    "side": 192,
    "pooled_phasor_grid": 16,
    "phase_snap_width": 16,
    "phase_snap_max_turns": 0.3,
    "phase_snap_extra_dilations": [8, 16],
    "neighbor_batch_prob": 0.5,
    "neighbor_stride": 128,
}
SIDE = 40


def _planes(spacing=8, ids=(0, 1), displacement=0.0, sign=1.0):
    pts = torch.full((len(ids), 16, 3), 10.0)
    pts[..., 0] += torch.arange(len(ids))[:, None] * spacing
    pts[..., 1] += torch.arange(16)
    normals = torch.zeros_like(pts)
    normals[..., 0] = 1.0
    sheets = (
        pts,
        normals,
        torch.ones_like(pts[..., 0], dtype=torch.bool),
        torch.zeros(len(ids), dtype=torch.long),
        torch.tensor(ids, dtype=torch.long),
    )
    z = torch.arange(SIDE).view(1, 1, SIDE, 1, 1).float()
    phi = (sign * (z - 10 + displacement) / spacing + 3).expand(1, 1, SIDE, SIDE, SIDE).clone()
    return phi.requires_grad_(), sheets


def _localize(phi, sheets, coarse=None, code=None):
    if code is None:
        code = torch.ones_like(phi[:, 0], dtype=torch.uint8)
    return geometry_losses.surface_localization_loss(
        phi, coarse if coarse is not None else phi, *sheets, code=code, cfg=geometry_losses.DEFAULTS
    )


def _config(tmp_path, **patch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**BASE_V15_CFG, **patch}))
    return train.load_v9_config(path)


def test_localization_placement_slip_and_plateau():
    for spacing, sign, ids in ((8, 1.0, (9, 10)), (16, -1.0, (-1, -1))):
        phi, sheets = _planes(spacing, ids, displacement=0.5, sign=sign)
        place, cross, metrics = _localize(phi, sheets)
        assert metrics["scaled_fraction"] == 1
        assert place.item() == pytest.approx(0.125, abs=1e-5)
        assert cross.item() == pytest.approx(0.0)
        place.backward()
        assert sign * phi.grad.sum() > 0

    # Certified slip raises placement loss; flat plateau triggers crossing loss
    phi_slip, sheets_slip = _planes(ids=(3, 5))
    assert _localize(phi_slip, sheets_slip)[0] > 1.0

    coarse, sheets = _planes(ids=(-1,))
    flat = torch.full_like(coarse, 3.0, requires_grad=True)
    place, cross, m = _localize(flat, sheets, coarse)
    assert place.item() < 1e-6 and cross > 0 and m["scaled_fraction"] == 0
    cross.backward()
    assert flat.grad.abs().sum() > 0 and coarse.grad is None
    assert integer_crossing_slope_loss(flat, torch.ones_like(flat[:, 0], dtype=torch.uint8))[0] > 0

    # Empty sheets stay connected to graph with zero grad
    phi_e, sheets_e = _planes(ids=())
    p_e, c_e, _ = _localize(phi_e, sheets_e)
    assert p_e.item() == c_e.item() == 0
    (p_e + c_e).backward()
    assert phi_e.grad is not None and not phi_e.grad.any()


@pytest.mark.parametrize("key", ["context_winding_weight", "context_direction_weight"])
def test_v15_rejects_unused_context_weights(tmp_path, key):
    with pytest.raises(ValueError, match=key):
        _config(tmp_path, **{key: 1.0})


def test_v15_config_step_and_infer_roundtrip(tmp_path):
    torch.manual_seed(15)
    cfg = _config(tmp_path, side=32, pooled_phasor_grid=8, neighbor_stride=16)
    assert cfg["architecture"] == V15
    for bad in ({"phase_snap_width": 0}, {"placement_beta_vx": 0}, {"neighbor_stride": 192}):
        with pytest.raises(ValueError):
            _config(tmp_path, **bad)

    net = train.build_v9_model(cfg, init_backbone="none", grad_checkpointing=False)
    ct = torch.randint(1, 240, (1, 32, 32, 32), dtype=torch.uint8)
    pts, nrm, valid, idx, ids = _planes()[1]
    code = torch.ones_like(ct)
    batch = dict(
        ct=ct,
        code=code,
        target_band=code * 170,
        target_normal=torch.zeros(1, 3, 32, 32, 32, dtype=torch.int8),
        sheet_pts_zyx=pts,
        sheet_normals=nrm,
        sheet_valid=valid,
        sheet_cube_idx=idx,
        sheet_wrap_id=ids,
    )
    batch["target_normal"][:, 0] = 127
    step = train._V9TrainStepModule(net.train())
    loss, stats = step(batch, ct.device, cfg)
    assert torch.isfinite(loss) and "placement_loss" in stats
    loss.backward()
    for name in ("phi_24", "delta_phi_48", "band", "Q", "phasor", "snap"):
        grads = [p.grad for p in net.heads[name].parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)

    ckpt_path = tmp_path / "v15.pt"
    net.eval()
    torch.save({"cfg": cfg, "ema_model": net.state_dict()}, ckpt_path)
    restored, _ = infer_v15.load_model(ckpt_path, ct.device)
    with torch.no_grad():
        assert torch.equal(restored(ct)["phi_192"], net(ct)["phi_192"])

    batch.update(scroll=["synthetic"], low_xyz=torch.zeros(1, 3, dtype=torch.long), val_source=["tile"])
    metrics = train.run_validation(restored, [batch], ct.device, tmp_path, step=0, n_vis_cubes=0)
    assert metrics["n_cert_cubes"] == 1
    assert "coarse_extract_err" in metrics


def test_neighbor_gauge_and_placement():
    ct = torch.ones(1, 8, 8, 8)
    ct[:, :2] = 0
    phi = torch.linspace(-2, 2, ct.numel()).reshape(1, 1, 8, 8, 8).requires_grad_()
    hint = neighbors.prediction_features(dict(phi_192=phi, band=phi), ct)
    assert not hint.requires_grad and not hint[:, :, 0].any()
    torch.testing.assert_close(hint, neighbors.prediction_features(dict(phi_192=-phi + 3, band=phi), ct), atol=3e-6, rtol=0)

    target = torch.zeros_like(hint[0])
    neighbors.add_neighbor(target, hint[0], [0, 0, 4])
    lo, hi = target.chunk(2, dim=3)
    assert not lo.any()
    assert torch.equal(hi, hint[0].chunk(2, dim=3)[0])


def test_holdout_boxes_stop_jitter_and_neighbors(monkeypatch):
    volume = np.random.default_rng(8).integers(1, 240, size=(96, 96, 96), dtype=np.uint8)
    y, x = np.mgrid[2:93:2, 2:93:2]
    plane = np.stack([x, y, np.full_like(x, 48)], axis=-1).astype("f")
    patch = dict(path="plane", bbox_min=[2, 2, 48], bbox_max=[92, 92, 48])
    boxes = [[[64, 0, 0], [96, 96, 96]], [[0, 0, 0], [96, 32, 96]]]
    index = dict(
        scrolls=[dict(scroll="test", volume="ct", z_cut=96, patches=[patch, dict(patch, held_out=True)], holdout_boxes=boxes)],
        train_windows=[dict(scroll_idx=0, low_xyz=[32, 32, 32], n_patches=1)],
    )
    monkeypatch.setattr(dataset, "split_window_tile", lambda *a, **k: pytest.fail("hashed tiles must not apply"))
    ds = dataset.AtlasV9Dataset(
        index, "train", side=32, batch_size=1, multiview_every_n_batches=0,
        enable_intensity_aug=False, jitter_vx=12, neighbor_batch_prob=1.0, neighbor_stride=16,
    )
    ds._volumes[0] = volume
    monkeypatch.setattr(ds, "_get_surface", lambda path: (plane, np.ones_like(x, dtype=bool)))
    for i in range(12):
        item = ds[i]
        assert item["sheet_pts_zyx"].shape[0] == 1
    with pytest.raises(RuntimeError, match="overlaps a validation block"):
        ds._read_ct(ds._volumes[0], 0, np.array([32, 32, 40]))


def test_quads_binning_and_cuda_parity():
    from ...kernels import quad_cuda as cuda, quad_sdf as cpu

    if cpu._load_native_lib() is None:
        pytest.skip("No C++ compiler")
    sheets = []
    for z, slope in ((4.0, 0.0), (8.0, 0.0), (14.0, 0.25)):
        q = np.array([[[z, -1, 0], [z, 13, 0], [z + slope, -1, 15], [z + slope, 13, 15]]], np.float32)
        center = q.mean(1)
        n = np.array([[15.0, 0.0, -slope]], np.float32)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        sheets.append(dict(quads=q, centroids=center, tri1_n=n, tri2_n=n, radii=np.linalg.norm(q - center[:, None], axis=-1).max(1)))

    packed_tuple = cuda.pack_quads(17, sheets, shell=4.5, half=3.0)
    packed, offsets, ids = packed_tuple
    assert len(packed) == 3 and offsets[0] == 0 and offsets[-1] == len(ids)
    if torch.cuda.is_available():
        ref = cpu.compute_exact_quad_sdf_native(17, sheets, shell=4.5, half=3.0, lateral=1.5, near_normal=2.0)
        got = cuda.quad_distances(packed_tuple, 17, torch.device("cuda"), shell=4.5, half=3.0, lateral=1.5, near_normal=2.0)
        for a, b in zip(got, ref):
            if a.dtype == torch.float32:
                np.testing.assert_allclose(a.cpu().numpy(), b, atol=1e-4, rtol=1e-4, equal_nan=True)
            else:
                np.testing.assert_array_equal(a.cpu().numpy(), b)
