"""Unit tests for the 1-ViT Coarse + FineUNetRefiner (`coarse_unet_2x`) and Siamese overlap consistency."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from vc_reader.reader import ZarrWriter, create_group, write_pyramid

from . import dataset, losses_v15, model as atlas_model, train


def _tiny_coarse_unet(**overrides) -> atlas_model.AtlasV9Model:
    kw = dict(
        init_backbone="none",
        geometry_v15=True,
        coarse_unet_2x=True,
        coarse_delta_48_max_turns=1.5,
        phase_head_res=True,
        pooled_phasor_grid=0,
        phase_snap_width=8,
        phase_snap_max_turns=0.45,
        widths=(32, 24, 16, 16),
    )
    kw.update(overrides)
    return atlas_model.AtlasV9Model(**kw)


def test_crop_coarse_with_halo_scale4_exact():
    gd = 24
    coords = torch.arange(gd, dtype=torch.float32) * 16.0 + 8.0
    zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing="ij")
    a, b, c, d = 0.029, -0.041, 0.017, 2.3
    phi_global = (a * zz + b * yy + c * xx + d)[None, None]

    u48 = torch.arange(2 * gd, dtype=torch.float32) * 4.0 + 2.0
    uz, uy, ux = torch.meshgrid(u48, u48, u48, indexing="ij")
    for oz, oy, ox in ((6, 6, 6), (2, 10, 2), (1, 11, 5)):
        expected = a * (16.0 * oz + uz) + b * (16.0 * oy + uy) + c * (16.0 * ox + ux) + d
        got = atlas_model.crop_coarse_with_halo(phi_global, (oz, oy, ox), scale=4)
        assert got.shape == (1, 1, 2 * gd, 2 * gd, 2 * gd)
        assert torch.allclose(got[0, 0], expected, atol=1e-4), f"scale=4 mismatch at {(oz, oy, ox)}"
        got_t = atlas_model.crop_coarse_with_halo(phi_global, torch.tensor([[oz, oy, ox]]), scale=4)
        assert torch.equal(got, got_t)


def test_coarse_unet_single_vit_forward_bounds_and_all_param_grads():
    torch.manual_seed(13)
    m = _tiny_coarse_unet()
    groups = m.parameter_groups(coarse_lr=5e-5, decoder_lr=2e-4, head_lr=3e-4, snap_lr=3e-4)
    names = [g["name"] for g in groups]
    assert "coarse_pyramid" in names and "refinement" not in names
    assert len({n[:3] for n in names}) == len(names)
    assert "phi_coarse" in m.heads and "delta_phi_48" in m.heads and "snap" in m.heads
    assert "phi_24" not in m.heads and "delta_phi_24" not in m.heads and "phasor" not in m.heads

    # Count backbone block calls: MUST run ONCE when context_ct is passed, and ZERO times when phi_global is reused!
    bb_calls = [0]
    h = m.backbone.blocks[0].register_forward_hook(lambda *_: bb_calls.__setitem__(0, bb_calls[0] + 1))
    ct = torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8)
    ctx = torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8)
    ori = torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long)

    out = m(ct, context_ct=ctx, fine_origin_cells=ori, predict_context=True)
    assert bb_calls[0] == 1, f"Expected exactly 1 ViT forward, got {bb_calls[0]}"
    assert out["phi_context"] is out["phi_global"]
    assert out["phi_global"].mean(dim=(2, 3, 4)).abs().max() < 1e-5
    assert out["delta_phi_48"].abs().max() <= 1.5 + 1e-6
    assert out["snap_192"].abs().max() <= 0.45 + 1e-6

    with torch.no_grad():
        bb_calls[0] = 0
        out_reuse = m.eval()(ct, phi_global=out["phi_global"].detach(), fine_origin_cells=ori)
        assert bb_calls[0] == 0, f"Expected 0 ViT forwards on phi_global reuse, got {bb_calls[0]}"
        assert torch.allclose(out_reuse["phi_192"], m.eval()(ct, context_ct=ctx, fine_origin_cells=ori)["phi_192"], atol=1e-5)
    h.remove()

    # Full training step backward reaches EVERY trainable parameter (zero unused params in DDP).
    m.train()
    out = m(ct, context_ct=ctx, fine_origin_cells=ori)
    pts = torch.tensor([
        [[8.0, 16.0, 16.0]] * 12,
        [[20.0, 16.0, 16.0]] * 12,
        [[10.0, 16.0, 16.0]] * 12,
        [[22.0, 16.0, 16.0]] * 12,
    ], dtype=torch.float32) + torch.randn((4, 12, 3)) * 0.5
    nrm = torch.zeros_like(pts); nrm[..., 0] = 1.0
    val = torch.ones((4, 12), dtype=torch.bool)
    cidx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    wids = torch.tensor([0, 2, 0, 2], dtype=torch.long)
    code = torch.ones((2, 32, 32, 32), dtype=torch.uint8)
    cfg = dict(losses_v15.DEFAULTS, coarse_deep_sup_weight=0.25, coarse_delta_48_max_turns=1.5)
    geom, metrics = losses_v15.geometry_loss(out, ct, code, (pts, nrm, val, cidx, wids), None, None, cfg)
    loss = geom + out["band"].square().mean() + out["Q"].square().mean()
    loss.backward()
    for key in ("coarse_winding_loss", "delta_48_rms", "delta_48_sat"):
        assert key in metrics and torch.isfinite(metrics[key])
    missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Parameters without gradients: {missing}"


def test_coarse_unet_full_encoder_checkpoint():
    torch.manual_seed(70)
    model = _tiny_coarse_unet(grad_checkpointing=True, checkpoint_save_attention=True)
    ct = torch.randint(1, 255, (2, 32, 32, 32), dtype=torch.uint8)
    params = (model.backbone.down_projection.stem.convs[0].conv.weight,
              model.backbone.blocks[0].attn.qkv.weight, model.coarse_scale_embed)

    def run(full):
        model.coarse_grad_checkpointing = full
        phase = model.predict_coarse(ct)
        return phase.detach(), *torch.autograd.grad(phase.square().mean(), params)

    torch.testing.assert_close(run(True), run(False))


def test_fine_checkpoint_and_pair_outputs():
    torch.manual_seed(71)
    model = _tiny_coarse_unet().eval()
    ct = torch.randint(1, 255, (2, 32, 32, 32), dtype=torch.uint8)
    phi = torch.randn(2, 1, 4, 4, 4, requires_grad=True)
    kwargs = dict(phi_global=phi, fine_origin_cells=(1, 1, 1), phase_offset=torch.tensor([0.2, -0.3]))
    params = (phi, *model.decoder.parameters(), *model.heads["Q"].parameters())

    def run(checkpointed):
        model.grad_checkpointing = checkpointed
        out = model(ct, **kwargs)
        loss = sum(out[key].square().mean() for key in ("Q", "band", "phi_96", "phi_192"))
        return out, torch.autograd.grad(loss, params)

    full, grads = run(False)
    replay, replay_grads = run(True)
    torch.testing.assert_close(replay, full)
    torch.testing.assert_close(replay_grads, grads)

    def unused(*_):
        pytest.fail("The EMA pair does not need orientation")

    hook = model.heads["Q"].register_forward_pre_hook(unused)
    with torch.no_grad():
        target = model(ct, pair_target=True, **kwargs)
    hook.remove()
    torch.testing.assert_close(target, {k: full[k] for k in ("phi_96", "phi_192", "band")})


def test_siamese_dataset_shift_oh_and_native_aug(monkeypatch, tmp_path):
    coarse = np.random.default_rng(29).integers(1, 255, size=(128,) * 3, dtype=np.uint8)
    path = tmp_path / "ct.zarr"
    create_group(path, version=2)
    writer = ZarrWriter.create(path / "0", shape=(256,) * 3, chunks=(32,) * 3, dtype="uint8", version=2)
    writer[:] = coarse.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    write_pyramid(path, levels=1, reduction="mean", threads=1)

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

    for defer in (False, True):
        ds = dataset.AtlasV9Dataset(
            index, "train", side=64, batch_size=2, jitter_vx=8, context_2x=True,
            coarse_random_origin=True, coarse_origin_margin_cells=1,
            siamese_fine_pair=True, siamese_max_shift_cells=2,
            defer_ct_aug=defer, multiview_every_n_batches=0, enable_intensity_aug=defer,
        )
        monkeypatch.setattr(ds, "_get_surface", lambda p: planes[p])
        batch = dataset.collate_v9_batch([ds[i] for i in range(6)])
        if defer:
            train.NativeCTAugment({"Gamma": {"gamma": 1.0, "p": 0.0}})(batch, "cpu")
            assert "pair_ct_aug_plan" not in batch
        assert batch["pair_valid"].all()
        saw_diff_orient = False
        for i in range(6):
            oa = batch["pair_o_a_world"][i].tolist()
            ob = batch["pair_o_b_world"][i].tolist()
            assert oa != ob, "Siamese pair must be shifted"
            fa, pa = tuple(bool(v) for v in batch["pair_flips_a"][i].tolist()), tuple(int(v) for v in batch["pair_perm_a"][i].tolist())
            fb, pb = tuple(bool(v) for v in batch["pair_flips_b"][i].tolist()), tuple(int(v) for v in batch["pair_perm_b"][i].tolist())
            if (fa, pa) != (fb, pb):
                saw_diff_orient = True
            # Verify exact world-space overlap voxel identity after inverting both independent O_h transforms!
            dv = [16 * (ob[ax] - oa[ax]) for ax in range(3)]
            sl_a = tuple(slice(max(0, d), min(64, 64 + d)) for d in dv)
            sl_b = tuple(slice(max(0, -d), min(64, 64 - d)) for d in dv)
            cta_w = atlas_model.invert_oh_to_vol(batch["ct"][i], fa, pa)[sl_a]
            ctb_w = atlas_model.invert_oh_to_vol(batch["pair_ct"][i], fb, pb)[sl_b]
            assert torch.equal(cta_w, ctb_w), f"Overlap CT mismatch (defer={defer}, i={i})"
            # Verify pair_o_b_aug aligns pair_ct with context_ct transformed into Crop B's O_h frame!
            ctx_w = atlas_model.invert_oh_to_vol(batch["context_ct"][i], fa, pa)
            ctx_b = atlas_model.apply_oh_to_vol(ctx_w, fb, pb)
            oz, oy, ox = [int(v) for v in batch["pair_o_b_aug"][i].tolist()]
            sub = ctx_b[8 * oz : 8 * oz + 32, 8 * oy : 8 * oy + 32, 8 * ox : 8 * ox + 32]
            assert torch.equal(sub, batch["pair_ct"][i, ::2, ::2, ::2])
        assert saw_diff_orient, "Expected independent O_h orientations across Siamese pairs"


def test_siamese_overlap_loss_alignment_and_end_to_end_step():
    # 1) Exact world-space agreement -> 0 loss; 1-turn slip -> large loss + grads into phi_96, phi_192, band!
    side = 64
    w_coords = torch.arange(128, dtype=torch.float32) + 0.5
    zz, yy, xx = torch.meshgrid(w_coords, w_coords, w_coords, indexing="ij")
    world_192 = (0.04 * zz - 0.03 * yy + 0.02 * xx)
    w_coords_96 = torch.arange(64, dtype=torch.float32) * 2.0 + 1.0
    z9, y9, x9 = torch.meshgrid(w_coords_96, w_coords_96, w_coords_96, indexing="ij")
    world_96 = (0.04 * z9 - 0.03 * y9 + 0.02 * x9)

    oa = (1, 2, 1)
    ob = (3, 1, 2)  # shifted along all 3 axes!
    fa, pa = (True, False, True), (2, 0, 1)
    fb, pb = (False, True, False), (1, 2, 0)

    def crop(vol, origin, step):
        return vol[origin[0] * step : origin[0] * step + vol.shape[0] // 2,
                   origin[1] * step : origin[1] * step + vol.shape[1] // 2,
                   origin[2] * step : origin[2] * step + vol.shape[2] // 2]

    p192_a = atlas_model.apply_oh_to_vol(crop(world_192, oa, 16), fa, pa)[None, None].requires_grad_(True)
    p192_b = atlas_model.apply_oh_to_vol(crop(world_192, ob, 16), fb, pb)[None, None]
    p96_a = atlas_model.apply_oh_to_vol(crop(world_96, oa, 8), fa, pa)[None, None].requires_grad_(True)
    p96_b = atlas_model.apply_oh_to_vol(crop(world_96, ob, 8), fb, pb)[None, None]
    band_a = torch.full((1, 1, side, side, side), 2.0, requires_grad=True)
    band_b = torch.full((1, 1, side, side, side), 2.0)
    ct_a = torch.ones((1, side, side, side), dtype=torch.uint8)
    ct_b = torch.ones((1, side, side, side), dtype=torch.uint8)
    batch = dict(
        pair_valid=torch.tensor([True]),
        pair_o_a_world=torch.tensor([oa]),
        pair_o_b_world=torch.tensor([ob]),
        pair_flips_a=torch.tensor([fa]),
        pair_perm_a=torch.tensor([pa]),
        pair_flips_b=torch.tensor([fb]),
        pair_perm_b=torch.tensor([pb]),
    )
    loss_zero, m_zero = losses_v15.siamese_overlap_loss(
        dict(phi_96=p96_a, phi_192=p192_a, band=band_a),
        dict(phi_96=p96_b, phi_192=p192_b, band=band_b),
        ct_a, ct_b, batch, band_weight=0.0,
    )
    assert float(loss_zero.detach()) < 1e-6 and float(m_zero["siamese_paired"]) == 1.0

    # Inject a 1-turn slip + band disagreement on Student A -> large loss & finite gradients into phi_96, phi_192, band!
    loss_slip, _ = losses_v15.siamese_overlap_loss(
        dict(phi_96=p96_a + 1.0, phi_192=p192_a + 1.0, band=band_a - 1.0),
        dict(phi_96=p96_b, phi_192=p192_b, band=band_b),
        ct_a, ct_b, batch, band_weight=0.25,
    )
    assert float(loss_slip.detach()) > 1.5
    loss_slip.backward()
    for t in (p96_a, p192_a, band_a):
        assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0

    # 2) End-to-end siamese_pair_target + siamese_overlap_loss uses ZERO EMA ViT calls!
    torch.manual_seed(5)
    student = _tiny_coarse_unet()
    ema = _tiny_coarse_unet().eval()
    ema.load_state_dict(student.state_dict())
    ema_vit_calls = [0]
    h = ema.backbone.blocks[0].register_forward_hook(lambda *_: ema_vit_calls.__setitem__(0, ema_vit_calls[0] + 1))

    n_diff = side // 16
    oa_aug = tuple((n_diff - oa[a] if fa[a] else oa[a]) for a in range(3))
    oa_aug = tuple(oa_aug[p] for p in pa)
    ob_aug = tuple((n_diff - ob[a] if fb[a] else ob[a]) for a in range(3))
    ob_aug = tuple(ob_aug[p] for p in pb)
    ct1 = torch.randint(20, 220, (1, side, side, side), dtype=torch.uint8)
    ctx1 = torch.randint(20, 220, (1, side, side, side), dtype=torch.uint8)
    ct2 = torch.randint(20, 220, (1, side, side, side), dtype=torch.uint8)
    batch["pair_ct"] = ct2
    batch["pair_o_b_aug"] = torch.tensor([ob_aug])
    out_a = student(ct1, context_ct=ctx1, fine_origin_cells=torch.tensor([oa_aug]))
    out_b = losses_v15.siamese_pair_target(ema, out_a["phi_global"], out_a["c_cube"], batch, ct1.device)
    assert ema_vit_calls[0] == 0, f"EMA ViT must NOT run during Siamese target, got {ema_vit_calls[0]}"
    h.remove()
    sloss, sm = losses_v15.siamese_overlap_loss(out_a, out_b, ct1, ct2, batch)
    assert torch.isfinite(sloss) and float(sm["siamese_paired"]) == 1.0
    sloss.backward()
    assert student.heads["snap"].out_proj.weight.grad.abs().sum() > 0
    assert student.heads["delta_phi_48"].linear.weight.grad.abs().sum() > 0


def test_warm_start_coarse_unet_from_coarse_pyramid_and_v15():
    torch.manual_seed(9)
    # 1) Warm-start from coarse_pyramid_2x (e.g., atlas30k_coarse_pyramid/best.pt)
    src_cp = atlas_model.AtlasV9Model(
        init_backbone="none", geometry_v15=True, coarse_pyramid_2x=True,
        phase_head_res=True, pooled_phasor_grid=4, phase_snap_width=8, widths=(32, 24, 16, 16),
    )
    with torch.no_grad():
        src_cp.coarse_scale_embed.fill_(0.123)
    dst = _tiny_coarse_unet()
    train._warm_start_from_ema(dst, {"ema_model": src_cp.state_dict(), "cfg": {"coarse_pyramid_2x": True}})
    assert torch.equal(dst.coarse_scale_embed, src_cp.coarse_scale_embed)
    assert torch.equal(dst.coarse_token_features.tokens_proj[0].weight, src_cp.decoder.tokens_proj[0].weight)
    assert torch.equal(dst.heads["phi_coarse"].linear.weight, src_cp.heads["phi_coarse"].linear.weight)

    # 2) Warm-start from single-scale v15 (clones heads.phi_24 -> heads.phi_coarse)
    src_v15 = atlas_model.AtlasV9Model(
        init_backbone="none", geometry_v15=True, phase_head_res=True,
        pooled_phasor_grid=4, phase_snap_width=8, widths=(32, 24, 16, 16),
    )
    dst2 = _tiny_coarse_unet()
    train._warm_start_from_ema(dst2, {"ema_model": src_v15.state_dict(), "cfg": {"architecture": atlas_model.V15}})
    assert torch.equal(dst2.heads["phi_coarse"].linear.weight, src_v15.heads["phi_24"].linear.weight)
    assert torch.equal(dst2.coarse_token_features.bottom2.second.weight, src_v15.decoder.bottom2.second.weight)


def test_resolve_config_coarse_unet_siamese(tmp_path):
    base_cfg = json.loads((Path(__file__).parent / "configs/atlas30k_coarse_unet_siamese.json").read_text())
    base_cfg["warm_start"] = ""
    cfg_path = tmp_path / "cu.json"
    cfg_path.write_text(json.dumps(base_cfg))
    resolved = train.load_v9_config(cfg_path)
    assert resolved["coarse_unet_2x"] is True
    assert resolved["pooled_phasor_grid"] == 0
    assert resolved["siamese_overlap_weight"] == 0.5

    # Mutual exclusion check
    cfg_path.write_text(json.dumps(dict(base_cfg, coarse_pyramid_2x=True)))
    with pytest.raises(ValueError, match="mutually exclusive"):
        train.load_v9_config(cfg_path)
    # Reject pooled_phasor_grid > 0 on coarse_unet_2x
    cfg_path.write_text(json.dumps(dict(base_cfg, pooled_phasor_grid=16)))
    with pytest.raises(ValueError, match="PooledPhasorHead"):
        train.load_v9_config(cfg_path)
