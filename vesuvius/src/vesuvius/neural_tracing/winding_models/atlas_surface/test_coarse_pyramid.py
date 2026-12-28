"""Unit tests for the shared-backbone coarse-to-fine 2x residual phase pyramid."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from vc_reader.reader import ZarrWriter, create_group, write_pyramid

from . import dataset, losses_v15, model as atlas_model, train


def _tiny_coarse_pyramid(**overrides) -> atlas_model.AtlasV9Model:
    kw = dict(
        init_backbone="none",
        geometry_v15=True,
        coarse_pyramid_2x=True,
        coarse_delta_24_max_turns=2.0,
        coarse_delta_48_max_turns=1.0,
        phase_head_res=True,
        pooled_phasor_grid=4,
        phase_snap_width=8,
        widths=(32, 24, 16, 16),
    )
    kw.update(overrides)
    return atlas_model.AtlasV9Model(**kw)


def test_crop_coarse_with_halo_exact_coordinates_and_gradients():
    # Coarse grid 24^3 covers [0, 384)^3 with cell centers at 16*t + 8.
    gd = 24
    coords = torch.arange(gd, dtype=torch.float32) * 16.0 + 8.0
    zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing="ij")
    a, b, c, d = 0.031, -0.027, 0.043, -1.7
    phi_global = (a * zz + b * yy + c * xx + d)[None, None].clone().requires_grad_(True)

    # Check both centered default and all off-center origins including stride-128 {2, 10} and edges {1, 11}.
    u = torch.arange(gd, dtype=torch.float32) * 8.0 + 4.0
    uz, uy, ux = torch.meshgrid(u, u, u, indexing="ij")
    origins = [(6, 6, 6), (2, 2, 2), (10, 10, 10), (1, 11, 5), (11, 1, 9)]
    for oz, oy, ox in origins:
        expected = a * (16.0 * oz + uz) + b * (16.0 * oy + uy) + c * (16.0 * ox + ux) + d
        out_tuple = atlas_model.crop_coarse_with_halo(phi_global, (oz, oy, ox))
        assert out_tuple.shape == (1, 1, gd, gd, gd)
        assert torch.allclose(out_tuple[0, 0], expected, atol=1e-4), f"Mismatch at origin {(oz, oy, ox)}"
        out_tensor = atlas_model.crop_coarse_with_halo(phi_global, torch.tensor([[oz, oy, ox]]))
        assert torch.equal(out_tuple, out_tensor)

    # Default None == centered (6, 6, 6)
    assert torch.equal(
        atlas_model.crop_coarse_with_halo(phi_global, None),
        atlas_model.crop_coarse_with_halo(phi_global, (6, 6, 6)),
    )

    # Batched reuse of a single B=1 phi_global across multiple fine origins (zero-copy broadcast).
    batch_ori = torch.tensor(origins, dtype=torch.long)
    out_batch = atlas_model.crop_coarse_with_halo(phi_global, batch_ori)
    assert out_batch.shape == (len(origins), 1, gd, gd, gd)
    for i, ori in enumerate(origins):
        assert torch.equal(out_batch[i : i + 1], atlas_model.crop_coarse_with_halo(phi_global, ori))

    # Sparse gradient routing: only the [o-1 : o+13] halo slice gets gradients.
    phi_g = phi_global.detach().clone().requires_grad_(True)
    oz, oy, ox = 2, 10, 5
    atlas_model.crop_coarse_with_halo(phi_g, torch.tensor([[oz, oy, ox]])).square().sum().backward()
    mask = torch.zeros((gd, gd, gd), dtype=torch.bool)
    mask[oz - 1 : oz + 13, oy - 1 : oy + 13, ox - 1 : ox + 13] = True
    grad = phi_g.grad[0, 0]
    assert (grad[mask].abs() > 0).all()
    assert (grad[~mask] == 0).all()

    with pytest.raises(ValueError, match="halo-safe"):
        atlas_model.crop_coarse_with_halo(phi_global, (0, 6, 6))
    with pytest.raises(ValueError, match="halo-safe"):
        atlas_model.crop_coarse_with_halo(phi_global, (12, 6, 6))


def test_coarse_pyramid_forward_bounds_gauge_and_all_param_grads():
    torch.manual_seed(7)
    m = _tiny_coarse_pyramid()
    groups = m.parameter_groups(coarse_lr=1.5e-4)
    names = [g["name"] for g in groups]
    assert "coarse_pyramid" in names
    # Verify unique 3-char prefixes (train.py logs gn_{name[:3]}).
    prefixes = [n[:3] for n in names]
    assert len(prefixes) == len(set(prefixes)), f"Prefix collision in {names}"
    assert "phi_24" not in m.heads and "phi_coarse" in m.heads and "delta_phi_24" in m.heads

    ct = torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8)
    ctx = torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8)
    ori = torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long)

    out = m(ct, context_ct=ctx, fine_origin_cells=ori, predict_context=True)
    assert out["phi_global"].shape == (2, 1, 4, 4, 4)
    assert out["phi_context"] is out["phi_global"]
    assert out["phi_coarse_24"].shape == (2, 1, 4, 4, 4)
    assert out["delta_phi_24"].shape == (2, 1, 4, 4, 4)
    assert out["phi_96"].shape == (2, 1, 16, 16, 16)
    assert out["phi_192"].shape == (2, 1, 32, 32, 32)
    assert out["c_cube"].shape == (2,)
    # Single regional zero-centering on phi_global.
    assert out["phi_global"].mean(dim=(2, 3, 4)).abs().max() < 1e-5

    # Verify strict residual bounds even under extreme head activations.
    with torch.no_grad():
        m.heads["delta_phi_24"].linear.weight.fill_(50.0)
        m.heads["delta_phi_48"].linear.weight.fill_(-50.0)
    out_sat = m(ct, context_ct=ctx, fine_origin_cells=ori)
    assert out_sat["delta_phi_24"].abs().max() <= 2.0 + 1e-6
    assert out_sat["delta_phi_48"].abs().max() <= 1.0 + 1e-6

    # Verify gradients reach every trainable parameter (DDP-safe, zero unused params).
    m = _tiny_coarse_pyramid()
    out = m(ct, context_ct=ctx, fine_origin_cells=ori)
    # Build minimal certified 2-wrap sheets for geometry_loss.
    pts = torch.tensor([
        [[8.0, 16.0, 16.0]] * 12,
        [[20.0, 16.0, 16.0]] * 12,
        [[10.0, 16.0, 16.0]] * 12,
        [[22.0, 16.0, 16.0]] * 12,
    ], dtype=torch.float32)
    pts += torch.randn_like(pts) * 0.5
    nrm = torch.zeros_like(pts)
    nrm[..., 0] = 1.0
    val = torch.ones((4, 12), dtype=torch.bool)
    cidx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    wids = torch.tensor([0, 2, 0, 2], dtype=torch.long)
    code = torch.ones((2, 32, 32, 32), dtype=torch.uint8)
    cfg = dict(
        losses_v15.DEFAULTS,
        coarse_deep_sup_weight=0.25,
        coarse_delta_24_max_turns=2.0,
        coarse_delta_48_max_turns=1.0,
    )
    geom, metrics = losses_v15.geometry_loss(
        out, ct, code, (pts, nrm, val, cidx, wids), None, None, cfg,
    )
    loss = geom + out["band"].square().mean() + out["Q"].square().mean()
    loss.backward()
    for key in ("coarse_winding_loss", "delta_24_rms", "delta_48_rms", "delta_24_sat", "delta_48_sat"):
        assert key in metrics and torch.isfinite(metrics[key])
    missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Parameters without gradients: {missing}"
    assert m.coarse_scale_embed.grad.abs().sum() > 0


def test_shared_regional_inference_preserves_phase_coordinate_system():
    torch.manual_seed(11)
    m = _tiny_coarse_pyramid().eval()
    ct_a = torch.randint(20, 220, (1, 64, 64, 64), dtype=torch.uint8)
    ct_b = torch.randint(20, 220, (1, 64, 64, 64), dtype=torch.uint8)
    ctx = torch.randint(20, 220, (1, 64, 64, 64), dtype=torch.uint8)

    # Coarse grid is 8^3 -> valid origins in [1, 3].
    o_a, o_b = (1, 2, 2), (3, 2, 2)
    with torch.no_grad():
        phi_global = m.predict_coarse(ctx)
        assert phi_global.shape == (1, 1, 8, 8, 8)
        out_e2e = m(ct_a, context_ct=ctx, fine_origin_cells=o_a)
        out_reuse = m(ct_a, phi_global=phi_global, fine_origin_cells=o_a)
        assert torch.allclose(out_e2e["phi_192"], out_reuse["phi_192"], atol=1e-6)
        assert torch.allclose(out_e2e["phi_96"], out_reuse["phi_96"], atol=1e-6)

        # Batched regional inference with B=1 phi_global shared across two fine crops.
        out_b = m(ct_b, phi_global=phi_global, fine_origin_cells=o_b)
        out_pair = m(
            torch.cat([ct_a, ct_b], dim=0),
            phi_global=phi_global,
            fine_origin_cells=torch.tensor([o_a, o_b], dtype=torch.long),
        )
        assert torch.allclose(out_pair["phi_192"][0:1], out_reuse["phi_192"], atol=1e-5)
        assert torch.allclose(out_pair["phi_192"][1:2], out_b["phi_192"], atol=1e-5)

        # Regional phase gauge preservation: a strong ramp along Z in phi_global MUST survive in phi_96
        # (NOT be erased by per-crop mean-centering!).
        z_ramp = torch.linspace(-8.0, 8.0, 8).view(1, 1, 8, 1, 1).expand(1, 1, 8, 8, 8).contiguous()
        out_r_a = m(ct_a, phi_global=z_ramp, fine_origin_cells=o_a)
        out_r_b = m(ct_b, phi_global=z_ramp, fine_origin_cells=o_b)
        # Origins differ by 2 coarse cells = 2/7 * 16 = 4.57 turns; delta_24/48 are zero-init here!
        mean_diff = float(out_r_b["phi_96"].mean() - out_r_a["phi_96"].mean())
        assert abs(mean_diff - (2.0 / 7.0) * 16.0) < 0.05, f"Regional gauge lost: mean_diff={mean_diff}"

        # Shared regional circular phase_offset eliminates +-0.5 branch-cut 1-turn jumps!
        # Construct two crops whose true shared phase sits at +0.49 vs +0.51 (= -0.49 mod 1).
        band_hi = torch.full((1, 1, 64, 64, 64), 0.95)
        phi_near_cut_a = torch.full((1, 1, 64, 64, 64), 3.49)
        phi_near_cut_b = torch.full((1, 1, 64, 64, 64), 3.51)
        al_a, c_a, _ = atlas_model.align_phase_circular_3d(phi_near_cut_a, band_hi)
        al_b, c_b, _ = atlas_model.align_phase_circular_3d(phi_near_cut_b, band_hi)
        # Independent per-crop alignment jumps by ~1.0 turn!
        assert abs(float(al_b.mean() - al_a.mean())) > 0.9
        # Shared regional offset aligns both to the exact same integer sheet!
        c_reg = atlas_model.regional_phase_offset([phi_near_cut_a, phi_near_cut_b], [band_hi, band_hi])
        assert abs(float((phi_near_cut_b - c_reg).mean() - (phi_near_cut_a - c_reg).mean()) - 0.02) < 1e-5

        # Passing shared phase_offset into forward yields exact alignment on base_192.
        out_shared_a = m(ct_a, phi_global=z_ramp, fine_origin_cells=o_a, phase_offset=c_reg)
        out_shared_b = m(ct_b, phi_global=z_ramp, fine_origin_cells=o_b, phase_offset=c_reg)
        assert torch.allclose(out_shared_a["c_cube"], c_reg.reshape(1))
        assert torch.allclose(out_shared_b["c_cube"], c_reg.reshape(1))
        base_diff = float(out_shared_b["base_192"].mean() - out_shared_a["base_192"].mean())
        assert abs(base_diff - mean_diff) < 1e-4


def test_warm_start_v15_to_coarse_pyramid():
    torch.manual_seed(3)
    src = atlas_model.AtlasV9Model(
        init_backbone="none",
        geometry_v15=True,
        phase_head_res=True,
        pooled_phasor_grid=4,
        phase_snap_width=8,
        widths=(32, 24, 16, 16),
    )
    dst = _tiny_coarse_pyramid()
    ck = {"ema_model": src.state_dict(), "cfg": {"architecture": atlas_model.V15, "coarse_pyramid_2x": False}}
    train._warm_start_from_ema(dst, ck)

    # phi_coarse cloned verbatim from src phi_24; delta_phi_24 & coarse_scale_embed start at zero.
    for k, v in src.heads["phi_24"].state_dict().items():
        assert torch.equal(dst.heads["phi_coarse"].state_dict()[k], v), k
    assert (dst.coarse_scale_embed == 0).all()
    ct = torch.randint(20, 220, (1, 32, 32, 32), dtype=torch.uint8)
    with torch.no_grad():
        out = dst.eval()(ct, context_ct=ct)
    assert (out["delta_phi_24"] == 0).all()


def test_dataset_random_coarse_origin_oh_and_holdout(monkeypatch, tmp_path):
    # Side=64 -> coarse grid 8^3, fine spans 4^3, margin=1 -> valid o_coarse in [1, 3].
    coarse = np.random.default_rng(17).integers(1, 255, size=(128,) * 3, dtype=np.uint8)
    path = tmp_path / "ct.zarr"
    create_group(path, version=2)
    writer = ZarrWriter.create(path / "0", shape=(256,) * 3, chunks=(32,) * 3, dtype="uint8", version=2)
    writer[:] = coarse.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    write_pyramid(path, levels=1, reduction="mean", threads=1)

    # Build two valid planes spanning [0, 256) in XY at z=110 and z=140.
    g = np.linspace(4.0, 250.0, 64, dtype=np.float32)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    planes = {}
    patches = []
    for i, zval in enumerate((110.0, 140.0)):
        xyz = np.stack([xx, yy, np.full_like(xx, zval)], axis=-1)
        planes[f"p{i}"] = (xyz, np.ones(xx.shape, dtype=bool))
        patches.append(dict(path=f"p{i}", bbox_min=[0, 0, int(zval) - 1], bbox_max=[255, 255, int(zval) + 1]))
    index = dict(
        scrolls=[dict(scroll="test", volume=str(path), patches=patches, holdout_boxes=[], z_cut=256)],
        train_windows=[dict(scroll_idx=0, low_xyz=[96, 96, 96], n_patches=2, wrap_ids={"0": 0, "1": 1})],
    )
    ds = dataset.AtlasV9Dataset(
        index, "train", side=64, batch_size=1, jitter_vx=8, context_2x=True,
        coarse_random_origin=True, coarse_origin_margin_cells=1,
        multiview_every_n_batches=0, enable_intensity_aug=False,
    )
    monkeypatch.setattr(ds, "_get_surface", lambda p: planes[p])
    ds._get_volume(0)

    seen_origins = set()
    items = [ds[i] for i in range(16)]
    batch = dataset.collate_v9_batch(items)
    assert batch["fine_origin_cells"].shape == (16, 3)
    for i in range(16):
        oz, oy, ox = [int(v) for v in batch["fine_origin_cells"][i].tolist()]
        assert 1 <= oz <= 3 and 1 <= oy <= 3 and 1 <= ox <= 3
        seen_origins.add((oz, oy, ox))
        # Exact alignment after arbitrary O_h flip + perm: context sub-box matches downsampled fine CT!
        sub = batch["context_ct"][i, 8 * oz : 8 * oz + 32, 8 * oy : 8 * oy + 32, 8 * ox : 8 * ox + 32]
        assert torch.equal(sub, batch["ct"][i, ::2, ::2, ::2]), f"Misaligned at item {i}, ori={(oz, oy, ox)}"
    assert len(seen_origins) > 1, "Expected randomized fine_origin_cells across samples"

    # Deferred NativeCTAugment preserves the exact same O_h-transformed fine_origin_cells alignment!
    native = dataset.AtlasV9Dataset(
        index, "train", side=64, batch_size=1,
        context_2x=True, coarse_random_origin=True, coarse_origin_margin_cells=1,
        defer_ct_aug=True, jitter_vx=8, multiview_every_n_batches=0,
    )
    monkeypatch.setattr(native, "_get_surface", lambda p: planes[p])
    native_batch = dataset.collate_v9_batch([native[i] for i in range(4)])
    train.NativeCTAugment({"Gamma": {"gamma": 1.0, "p": 0.0}})(native_batch, "cpu")
    for i in range(4):
        oz, oy, ox = [int(v) for v in native_batch["fine_origin_cells"][i].tolist()]
        sub = native_batch["context_ct"][i, 8 * oz : 8 * oz + 32, 8 * oy : 8 * oy + 32, 8 * ox : 8 * ox + 32]
        assert torch.equal(sub, native_batch["ct"][i, ::2, ::2, ::2])

    # Holdout guard must reject off-center coarse boxes overlapping a holdout block.
    low = np.array([96, 96, 96], dtype=np.int64)
    # Place a holdout box at z in [192, 224) -> coarse_lo[0] + 128 must be <= 192 -> o_z >= 2!
    ds.holdout_boxes[0] = np.array([[[192, 0, 0], [224, 256, 256]]], dtype=np.int64)
    assert not ds._coarse_box_allowed(0, low - 16 * np.array([1, 2, 2]))
    assert ds._coarse_box_allowed(0, low - 16 * np.array([2, 2, 2]))
    with pytest.raises(RuntimeError, match="held-out context"):
        ds._read_context(0, low, fine_origin_cells=(1, 2, 2))


@pytest.mark.parametrize("full_checkpoint", [False, True])
@pytest.mark.parametrize("projections", ["none", "outputs", "outputs_qkv", "mlp"])
def test_checkpointed_coarse_attention_gradients(full_checkpoint, projections):
    torch.manual_seed(13)
    model = _tiny_coarse_pyramid(coarse_grad_checkpointing=True, grad_checkpointing=full_checkpoint,
                                 triton_attention_48=True, checkpoint_save_attention=True,
                                 checkpoint_save_projections=projections)
    ct = torch.randint(1, 255, (1, 32, 32, 32), dtype=torch.uint8)
    block = model.backbone.blocks[0]
    params = (model.coarse_scale_embed, block.attn.qkv.weight, block.mlp.fc1.weight, block.mlp.fc2.weight)

    def run(enabled):
        if projections == "none":
            model.backbone.checkpoint_save_attention = enabled
        else:
            model.coarse_grad_checkpointing = enabled
            model.grad_checkpointing = model.backbone.grad_checkpointing = enabled and full_checkpoint
        phase = model.predict_coarse(ct)
        return phase.detach(), *torch.autograd.grad(phase.square().mean(), params)

    for actual, expected in zip(run(True), run(False)):
        torch.testing.assert_close(actual, expected)


def test_outputs_qkv_checkpoint_policy():
    from torch.utils.checkpoint import CheckpointPolicy
    from ..kernels.attention48 import _projection_policy

    x = torch.empty(7, 16)
    qkv = torch.empty(16, 48)
    kwargs = dict(mode="outputs_qkv", width=16, hidden=64, save_attention=False)
    for op, args in ((torch.ops.aten.mm.default, (x,)), (torch.ops.aten.addmm.default, (torch.empty(48), x))):
        assert _projection_policy(None, op, *args, qkv, **kwargs) == CheckpointPolicy.MUST_SAVE
    gate = _projection_policy(None, torch.ops.aten.addmm.default, torch.empty(128), x, torch.empty(16, 128), **kwargs)
    assert gate == CheckpointPolicy.PREFER_RECOMPUTE


def test_winograd_checkpoint_policy():
    from torch.utils.checkpoint import CheckpointPolicy

    op = torch.ops.winding_atlas.winograd_conv.default
    pointwise = torch.empty(32, 32, 1, 1, 1)
    for policy in (atlas_model._save_convolutions, atlas_model._save_spatial_convolutions):
        assert policy(None, op) == CheckpointPolicy.MUST_SAVE
    assert atlas_model._save_spatial_convolutions(
        None, torch.ops.aten.convolution.default, None, pointwise
    ) == CheckpointPolicy.PREFER_RECOMPUTE


def test_resolve_config_coarse_pyramid(tmp_path):
    base_cfg = json.loads((Path(__file__).parent / "configs/atlas30k_coarse_pyramid.json").read_text())
    base_cfg["warm_start"] = ""
    cfg_path = tmp_path / "cp.json"
    cfg_path.write_text(json.dumps(base_cfg))
    resolved = train.load_v9_config(cfg_path)
    assert resolved["coarse_pyramid_2x"] is True
    assert resolved["coarse_deep_sup_weight"] == 0.25
    assert resolved["checkpoint_save_attention"] is False
    assert resolved["checkpoint_save_projections"] == "none"
    assert resolved["triton_attention_48"] is False
    assert resolved["triton_stem_grad"] is False
    assert resolved["triton_encoder_grad"] is False
    assert resolved["triton_decoder_grad"] is False
    assert resolved["cuda_winograd"] is False
    assert resolved["triton_head_projection"] is False
    assert resolved["compile_phasor"] is False
    assert resolved["decoder_grad_checkpointing"] is True
    for key in ("checkpoint_save_attention", "checkpoint_save_projections", "decoder_grad_checkpointing",
                "triton_attention_48", "triton_stem_grad", "triton_encoder_grad", "triton_decoder_grad",
                "cuda_winograd", "triton_head_projection", "compile_phasor"):
        cfg_path.write_text(json.dumps(dict(base_cfg, **{key: "false"})))
        with pytest.raises(ValueError, match=key):
            train.load_v9_config(cfg_path)

    cfg_path.write_text(json.dumps(dict(base_cfg, checkpoint_save_attention=True, decoder_grad_checkpointing=False,
                                      checkpoint_save_projections="outputs_qkv", triton_head_projection=True,
                                      cuda_winograd=True)))
    model = train.build_v9_model(train.load_v9_config(cfg_path), init_backbone="none", grad_checkpointing=True)
    assert any(hasattr(layer, "_winograd_fallback") for layer in model.backbone.modules())
    assert model.backbone.grad_checkpointing and model.backbone.checkpoint_save_attention
    assert not model.decoder_grad_checkpointing
    for layer in (model.heads["band"], model.heads["Q"][3], model.heads["snap"].out_proj):
        assert isinstance(layer, atlas_model.HeadProjection3d)
    assert model.heads["Q"][3].fp32_out
    cfg_path.write_text(json.dumps(dict(base_cfg, decoder_grad_checkpointing="selective")))
    assert train.load_v9_config(cfg_path)["decoder_grad_checkpointing"] == "selective"

    bad = dict(base_cfg, context_2x=True)
    cfg_path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="mutually exclusive"):
        train.load_v9_config(cfg_path)


@pytest.mark.parametrize("mode", ["selective", "spatial"])
def test_decoder_selective_checkpoint_gradients(mode):
    torch.manual_seed(7)
    decoder = atlas_model.CleanTrilinearDecoder(widths=(32, 24, 16, 16))
    ct = torch.randn(1, 1, 16, 16, 16)
    tokens = torch.randn(1, 480, 2, 2, 2, requires_grad=True)
    skips = [torch.randn(1, c, n, n, n) for c, n in [(32, 16), (64, 8), (128, 4)]]

    def run(mode):
        out = decoder(ct, tokens, skips, use_ckpt=mode)[-1]
        grads = torch.autograd.grad(out.square().mean(), (tokens, *decoder.parameters()))
        return out.detach(), *grads

    for actual, expected in zip(run(mode), run(False)):
        torch.testing.assert_close(actual, expected)
