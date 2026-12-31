"""Focused tests for Atlas v2/v3/v15 checkpoint loading, CT normalization, and volume inference."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
import torch
from vc_reader.reader import ZarrWriter, create_group, open_zarr

from vesuvius.neural_tracing.winding_models.wsm import infer_volume as IV
from vesuvius.neural_tracing.winding_models.wsm.model import (
    DEFAULT_CT_NORM,
    AtlasV9Model,
    build_v9_model,
    normalize_ct,
)


def test_normalize_ct_and_infer_training_parity(tmp_path):
    rng = np.random.default_rng(1234)
    ct_u8 = rng.integers(20, 220, size=(2, 32, 32, 32), dtype=np.uint8)
    ct_u8[0, :, :, :16] = 0
    ct_u16 = ct_u8.astype(np.uint16) * np.uint16(257)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_u8 = normalize_ct(torch.from_numpy(ct_u8).to(dev), mode="zscore_nonzero")
    n_u16 = normalize_ct(torch.from_numpy(ct_u16).to(dev), mode="zscore_nonzero")
    assert n_u8.shape == (2, 1, 32, 32, 32)
    fg0 = torch.from_numpy(ct_u8[0] > 0).to(dev)
    assert float(n_u8[0, 0][~fg0].abs().max()) == 0.0
    assert float((n_u8 - n_u16).abs().max()) < 1e-4

    net = AtlasV9Model(init_backbone="none", pooled_phasor_grid=4, ct_norm=DEFAULT_CT_NORM).to(dev).eval()
    with torch.no_grad():
        train_out = net(torch.from_numpy(ct_u8).to(dev))
    inf_u8 = IV.predict_tile_batch(net, ct_u8, dev, use_bf16=False, q_half_res=False, emit_tifxyz=True)
    inf_u16 = IV.predict_tile_batch(net, ct_u16, dev, use_bf16=False, q_half_res=False, emit_tifxyz=True)

    train_band_u8 = np.clip(np.rint(train_out["band"].float().sigmoid()[:, 0].cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(inf_u8["band_u8"], train_band_u8)
    np.testing.assert_allclose(inf_u8["Q"], train_out["Q"].float().cpu().numpy(), atol=1e-5)
    np.testing.assert_allclose(inf_u8["Q"], inf_u16["Q"], atol=1e-4)

    # Checkpoint cfg ct_norm roundtrip + legacy wsm_v2 fallback ("zscore")
    ckpt_new = tmp_path / "new.pt"
    torch.save({"step": 10, "cfg": {"pooled_phasor_grid": 4, "ct_norm": "zscore_nonzero"}, "ema_model": net.state_dict()}, ckpt_new)
    loaded_new, meta_new = IV.load_atlas_checkpoint(ckpt_new, torch.device("cpu"))
    assert loaded_new.ct_norm == "zscore_nonzero" and meta_new["ct_norm"] == "zscore_nonzero"

    ckpt_legacy = tmp_path / "legacy.pt"
    torch.save({"step": 25000, "cfg": {"pooled_phasor_grid": 4}, "ema_model": net.state_dict()}, ckpt_legacy)
    loaded_old, meta_old = IV.load_atlas_checkpoint(ckpt_legacy, torch.device("cpu"))
    assert loaded_old.ct_norm == "zscore" and meta_old["ct_norm"] == "zscore"


def test_load_atlas_checkpoint_with_sheet_snap_head(tmp_path):
    torch.manual_seed(0)
    cfg = {
        "side": 32,
        "pooled_phasor_grid": 8,
        "pooled_phasor_max_turns": 0.55,
        "channels_last_3d": False,
        "phase_snap_width": 4,
        "phase_snap_max_turns": 0.3,
    }
    net = AtlasV9Model(init_backbone="none", pooled_phasor_grid=8, phase_snap_width=4)
    torch.nn.init.normal_(net.heads["snap"].out_proj.weight, std=0.5)
    ckpt_path = tmp_path / "snap.pt"
    torch.save({"step": 1, "cfg": cfg, "ema_model": net.state_dict()}, ckpt_path)

    model, _ = IV.load_atlas_checkpoint(ckpt_path, torch.device("cpu"))
    assert "snap" in model.heads
    ct = np.random.default_rng(0).integers(20, 220, size=(1, 32, 32, 32), dtype=np.uint8)
    tile = IV.predict_tile_batch(model, ct, torch.device("cpu"), use_bf16=False)
    with torch.no_grad():
        out = model(torch.from_numpy(ct)[:, None])
    snap96 = torch.nn.functional.avg_pool3d(out["snap_192"].float(), 2, 2)[0, 0]
    pre96 = (out["base_96"].float() + out["phasor_delta_96"].float())[0, 0]
    assert np.allclose(tile["phi_96"][0], (pre96 + snap96).numpy(), atol=1e-5)


def test_infer_volume_smoke_and_int8_q(tmp_path):
    zpath = tmp_path / "vol.zarr"
    create_group(zpath, version=2)
    ct = np.random.default_rng(7).integers(30, 210, size=(32, 32, 32), dtype=np.uint8)
    w = ZarrWriter.create(zpath / "0", shape=ct.shape, chunks=(32, 32, 32), dtype="uint8", version=2)
    w[:] = ct

    net = AtlasV9Model(init_backbone="none", pooled_phasor_grid=8)
    ckpt_path = tmp_path / "v2_smoke.pt"
    torch.save(
        {
            "step": 100,
            "cfg": {"side": 32, "pooled_phasor_grid": 8, "pooled_phasor_max_turns": 0.55, "channels_last_3d": False},
            "ema_model": net.state_dict(),
        },
        ckpt_path,
    )

    out_dir = tmp_path / "out_infer"
    summary = IV.run_volume_inference(
        volume=str(zpath),
        out_dir=out_dir,
        ckpt=ckpt_path,
        volume_scale=0,
        side=32,
        overlap=8,
        chunk_size=32,
        q_dtype="int8",
        gpus=[],
        fp32=True,
        emit_tifxyz=False,
    )
    assert summary["stage2_sync"]["n_active_tiles"] >= 1
    q_arr = open_zarr(out_dir / "fields.zarr" / "Q")[:]
    assert q_arr.dtype == np.int8 and q_arr.shape[0] == 5


def test_median_phase_preserves_supported_crossings():
    base = torch.linspace(-0.7, 0.7, 32).expand(8, 8, 32).contiguous()
    views = [base - 0.12, base + 0.04, base + 0.08]
    bands = [torch.ones_like(base)] * 3
    qs = [torch.zeros(5, *base.shape)] * 3
    b, q, mean = IV._fuse_tta_views_single(views, bands, qs)
    bm, qm, median = IV._fuse_tta_views_single(views, bands, qs, median_phase=True)
    assert torch.equal(b, bm) and torch.equal(q, qm)
    assert not torch.equal(mean, median)


def test_coarse_context_is_the_box_the_model_was_trained_on(tmp_path):
    """Level 1 holds its own index times two, so what is read back says which voxels of level 0 it covers."""
    side, shape = 32, (48, 64, 56)
    zpath = tmp_path / "vol.zarr"
    create_group(zpath, version=2)
    z, y, x = np.meshgrid(*(np.arange(n // 2) for n in shape), indexing="ij")
    code = (1 + z + 40 * y + 1600 * x).astype(np.uint16)
    w = ZarrWriter.create(zpath / "1", shape=code.shape, chunks=(16, 16, 16), dtype="uint16", version=2)
    w[:] = code
    reader = open_zarr(zpath, level=1)

    for origin in [(8, 16, 12), (0, 0, 0), (16, 32, 24), (40, 60, 50)]:
        ctx = IV.read_coarse_context(reader, origin, side)
        assert ctx.shape == (side, side, side) and ctx.dtype == np.uint16
        low = np.asarray(origin) - side // 2  # as in AtlasSurfaceDataset._read_context
        for c in [(0, 0, 0), (15, 16, 17), (31, 31, 31), (8, 24, 3)]:
            v = low // 2 + np.asarray(c)
            inside = ((v >= 0) & (v < np.asarray(code.shape))).all()
            assert ctx[c] == (code[tuple(v)] if inside else 0)


def _tiny_v4_checkpoint(path):
    cfg = {
        "architecture": "atlas_surface_v15",
        "side": 32,
        "pooled_phasor_grid": 4,
        "coarse_pyramid_2x": True,
        "coarse_48_heads": True,
        "coarse_48_channels": 32,
        "phase_head_res": True,
        "phase_snap_width": 8,
        "decoder_width_96": 16,
        "decoder_width_192": 16,
        "ct_norm": "zscore_nonzero",
        "channels_last_3d": False,
    }
    torch.manual_seed(3)
    net = build_v9_model(cfg, init_backbone="none", grad_checkpointing=False).eval()
    for name in ("delta_phi_coarse_48", "delta_phi_24"):  # both start at zero, a trained net uses them
        for p in net.heads[name].parameters():
            torch.nn.init.normal_(p, std=0.3)
    torch.save({"step": 1, "cfg": cfg, "ema_model": net.state_dict()}, path)
    return net


def test_predict_tile_batch_gives_v4_its_context_in_every_view(tmp_path):
    net = _tiny_v4_checkpoint(tmp_path / "v4.pt")
    model, meta = IV.load_atlas_checkpoint(tmp_path / "v4.pt", torch.device("cpu"))
    assert meta["coarse_pyramid_2x"] and model.coarse_pyramid_2x
    rng = np.random.default_rng(5)
    ct, ctx = (rng.integers(20, 220, size=(2, 32, 32, 32), dtype=np.uint8) for _ in range(2))
    dev = torch.device("cpu")

    one = IV.predict_tile_batch(model, ct, dev, use_bf16=False, context_batch=ctx)
    with torch.no_grad():
        out = net(torch.from_numpy(ct)[:, None], context_ct=torch.from_numpy(ctx)[:, None])
    np.testing.assert_allclose(one["Q"], out["Q"].float().numpy(), atol=1e-5)
    np.testing.assert_allclose(one["phi_192_f16"], out["phi_192"][:, 0].float().numpy(), atol=2e-3)
    assert not np.allclose(one["phi_96"], IV.predict_tile_batch(model, ct, dev, use_bf16=False, context_batch=ctx[::-1])["phi_96"], atol=1e-2)

    # Each view has to see the tile and its context turned by the same permutation
    seen = []

    class Spy(torch.nn.Module):
        def forward(self, x, context_ct):
            seen.append((x.clone(), context_ct.clone()))
            return net(x, context_ct=context_ct)

    for tta in ("axis_up_3_median", "axis_up_3", "z_plus_side_2"):
        seen.clear()
        IV.predict_tile_batch(Spy(), ct, dev, use_bf16=False, tta=tta, context_batch=ctx)
        assert len(seen) == (2 if tta == "z_plus_side_2" else 3)
        for x, c in seen:
            for bi in range(2):
                fits = [
                    pm for pm in ((0, 1, 2), IV._PERM_Y_UP, IV._PERM_X_UP)
                    if torch.equal(x[bi, 0], torch.from_numpy(ct[bi]).permute(pm))
                ]
                assert len(fits) == 1 and torch.equal(c[bi, 0], torch.from_numpy(ctx[bi]).permute(fits[0]))


def test_infer_volume_runs_v4_and_needs_the_next_level(tmp_path):
    _tiny_v4_checkpoint(tmp_path / "v4.pt")
    zpath = tmp_path / "vol.zarr"
    create_group(zpath, version=2)
    rng = np.random.default_rng(11)
    levels = {"0": (56, 56, 56), "1": (28, 28, 28), "2": (20, 28, 28)}
    for name, shape in levels.items():
        w = ZarrWriter.create(zpath / name, shape=shape, chunks=(28, 28, 28), dtype="uint8", version=2)
        w[:] = rng.integers(30, 210, size=shape, dtype=np.uint8)

    asked = []
    read = IV.read_coarse_context
    kw = dict(volume=str(zpath), ckpt=tmp_path / "v4.pt", side=32, overlap=8, chunk_size=32, gpus=[], fp32=True, emit_tifxyz=False)
    with mock.patch.object(IV, "read_coarse_context", side_effect=lambda r, o, s: asked.append((tuple(r.shape), o)) or read(r, o, s)):
        summary = IV.run_volume_inference(out_dir=tmp_path / "out", volume_scale=0, batch_size=1, **kw)
    assert summary["stage2_sync"]["n_active_tiles"] == 8
    assert sorted(asked) == sorted(((28, 28, 28), (a, b, c)) for a in (0, 24) for b in (0, 24) for c in (0, 24))
    phase = open_zarr(tmp_path / "out" / "fields.zarr" / "phase")[:]
    assert np.isfinite(phase).all() and np.ptp(phase) > 0

    # Every tile keeps its own context when several go through the model at once
    IV.run_volume_inference(out_dir=tmp_path / "out3", volume_scale=0, batch_size=3, **kw)
    np.testing.assert_allclose(open_zarr(tmp_path / "out3" / "fields.zarr" / "phase")[:], phase, atol=1e-3)

    with pytest.raises(ValueError, match="twice the voxel size"):
        IV.run_volume_inference(out_dir=tmp_path / "out1", volume_scale=1, **kw)
