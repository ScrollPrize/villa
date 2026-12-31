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
    assert torch.equal(dst.decoder.encoder.stem.convs[0].conv.weight, src_cp.backbone.down_projection.stem.convs[0].conv.weight)
    assert torch.equal(dst.decoder.encoder.stages[3].blocks[0].conv1.conv.weight, src_cp.backbone.down_projection.stages[3].blocks[0].conv1.conv.weight)
    assert torch.equal(dst.decoder.block_48.first.weight, src_cp.decoder.block_48.first.weight)
    assert torch.equal(dst.heads["band"].weight, src_cp.heads["band"].weight)
    assert torch.equal(dst.heads["Q"][0].weight, src_cp.heads["Q"][0].weight)
    assert torch.equal(dst.heads["snap"].inp.weight, src_cp.heads["snap"].inp.weight)
    # delta_phi_48 stays fresh (zero-init)
    assert dst.heads["delta_phi_48"].linear.weight.abs().max() == 0.0
    # Fine encoder must be an independent clone (mutating fine encoder does not touch coarse down_projection)
    assert dst.decoder.encoder.stem.convs[0].conv.weight.data_ptr() != dst.backbone.down_projection.stem.convs[0].conv.weight.data_ptr()

    # 1b) Verify widened 128/64 decoder (`block_96_ext`) also transfers 100% of decoder + band/Q/snap
    src_w = atlas_model.AtlasV9Model(
        init_backbone="none", geometry_v15=True, coarse_pyramid_2x=True,
        phase_head_res=True, pooled_phasor_grid=4, phase_snap_width=8, widths=(256, 128, 128, 64),
    )
    dst_w = atlas_model.AtlasV9Model(
        init_backbone="none", geometry_v15=True, coarse_unet_2x=True,
        phase_head_res=True, pooled_phasor_grid=0, phase_snap_width=8, widths=(256, 128, 128, 64),
    )
    train._warm_start_from_ema(dst_w, {"ema_model": src_w.state_dict(), "cfg": {"coarse_pyramid_2x": True}})
    assert torch.equal(dst_w.decoder.block_96_ext.first.weight, src_w.decoder.block_96_ext.first.weight)
    assert torch.equal(dst_w.decoder.block_192.first.weight, src_w.decoder.block_192.first.weight)
    assert torch.equal(dst_w.heads["band"].weight, src_w.heads["band"].weight)
    assert torch.equal(dst_w.heads["Q"][0].weight, src_w.heads["Q"][0].weight)
    assert torch.equal(dst_w.heads["snap"].inp.weight, src_w.heads["snap"].inp.weight)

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
    assert resolved["coarse_band_q"] is True
    assert resolved["coarse_band_q_weight"] == 0.5
    assert resolved["pooled_phasor_grid"] == 16
    assert resolved["siamese_overlap_weight"] == 0.5

    # Also allow pooled_phasor_grid == 0 on coarse_unet_2x
    cfg_path.write_text(json.dumps(dict(base_cfg, pooled_phasor_grid=0)))
    assert train.load_v9_config(cfg_path)["pooled_phasor_grid"] == 0

    # Mutual exclusion check
    cfg_path.write_text(json.dumps(dict(base_cfg, coarse_pyramid_2x=True)))
    with pytest.raises(ValueError, match="mutually exclusive"):
        train.load_v9_config(cfg_path)


def test_distill_2vit_teacher_target_loss_and_anneal_schedule():
    torch.manual_seed(23)
    assert train.compute_distill_scale(1, 1500, 1500) == 1.0
    assert train.compute_distill_scale(1500, 1500, 1500) == 1.0
    assert abs(train.compute_distill_scale(2250, 1500, 1500) - 0.5) < 1e-6
    assert train.compute_distill_scale(3000, 1500, 1500) == 0.0
    assert train.compute_distill_scale(5000, 1500, 1500) == 0.0

    teacher = atlas_model.AtlasV9Model(
        init_backbone="none", geometry_v15=True, coarse_pyramid_2x=True,
        phase_head_res=True, pooled_phasor_grid=4, phase_snap_width=8, widths=(32, 24, 16, 16),
    ).eval()
    student = _tiny_coarse_unet()

    # Teacher must ONLY run its fine ViT (1 call), NEVER predict_coarse!
    t_coarse_calls = [0]
    orig_pc = teacher.predict_coarse
    def _wrap_pc(*a, **kw):
        t_coarse_calls[0] += 1
        return orig_pc(*a, **kw)
    teacher.predict_coarse = _wrap_pc

    ct = torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8)
    ctx = torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8)
    ori = torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long)

    out_s = student(ct, context_ct=ctx, fine_origin_cells=ori, return_y24=True)
    assert "y_24" in out_s
    t_out = losses_v15.distill_teacher_target(teacher, ct, out_s["phi_global"], out_s["c_cube"], ori)
    assert t_coarse_calls[0] == 0, "Teacher must reuse student phi_global without calling predict_coarse"
    assert tuple(t_out["y_24"].shape) == tuple(out_s["y_24"].shape)

    dloss, dm = losses_v15.distill_2vit_loss(out_s, t_out, ct)
    assert torch.isfinite(dloss) and float(dloss.detach()) > 0.0
    for k in ("distill_feat_loss", "distill_phase_loss", "distill_band_loss", "distill_q_loss"):
        assert k in dm and torch.isfinite(dm[k])
    dloss.backward()
    for mod in (student.decoder.coarse_geom_proj, student.decoder.ctx_24_a.c1[0],
                student.heads["delta_phi_48"].linear, student.heads["snap"].out_proj,
                student.heads["band"], student.heads["Q"][0]):
        assert mod.weight.grad is not None and torch.isfinite(mod.weight.grad).all() and mod.weight.grad.abs().sum() > 0
    # Crucial: distillation MUST NOT push gradients into phi_global / coarse ViT (prevents runaway coarse drift).
    assert student.heads["phi_coarse"].linear.weight.grad is None
    assert student.backbone.blocks[0].attn.qkv.weight.grad is None


def test_invert_oh_to_Q_all_48_elements():
    import itertools
    torch.manual_seed(42)
    n = torch.randn(1, 3, 4, 4, 4)
    n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-6)
    M = torch.einsum("bixyz,bjxyz->bxyzij", n, n) - torch.eye(3)[None, None, None, None] / 3.0
    Q = atlas_model.matrix_to_Q(M, channel_dim=1)

    for flips in itertools.product((False, True), repeat=3):
        for perm in itertools.permutations((0, 1, 2)):
            Q_rot = atlas_model.apply_oh_to_Q(Q, flips, perm)
            Q_back = atlas_model.invert_oh_to_Q(Q_rot, flips, perm)
            assert torch.allclose(Q_back, Q, atol=1e-5), f"invert(apply(Q)) failed for {flips}, {perm}"
            Q_rt = atlas_model.apply_oh_to_Q(atlas_model.invert_oh_to_Q(Q, flips, perm), flips, perm)
            assert torch.allclose(Q_rt, Q, atol=1e-5), f"apply(invert(Q)) failed for {flips}, {perm}"

            # Verify exact normal-vector equivariance: Q(P n(x)) == apply_oh_to_Q(Q(n(x)))
            n_sp = atlas_model.apply_oh_to_vol(n, flips, perm)
            P = torch.zeros((3, 3), dtype=n.dtype)
            for dst, src in enumerate(perm):
                P[dst, src] = -1.0 if flips[src] else 1.0
            n_rot = torch.einsum("ij,bjxyz->bixyz", P, n_sp)
            M_exp = torch.einsum("bixyz,bjxyz->bxyzij", n_rot, n_rot) - torch.eye(3)[None, None, None, None] / 3.0
            Q_exp = atlas_model.matrix_to_Q(M_exp, channel_dim=1)
            assert torch.allclose(Q_rot, Q_exp, atol=1e-5), f"Normal equivariance mismatch for {flips}, {perm}"


def test_coarse_band_q_forward_loss_siamese_and_zero_init_parity():
    torch.manual_seed(91)
    m_base = _tiny_coarse_unet(coarse_band_q=False, pooled_phasor_grid=4).eval()
    m_cbq = _tiny_coarse_unet(coarse_band_q=True, pooled_phasor_grid=4).eval()

    # 1) Exact zero-init transplant parity from coarse_band_q=False -> coarse_band_q=True
    sd = {k: v.clone() for k, v in m_base.state_dict().items()}
    old_w = sd["decoder.coarse_geom_proj.weight"]
    new_w = torch.zeros((old_w.shape[0], 10, 1, 1, 1), dtype=old_w.dtype)
    new_w[:, :4] = old_w
    sd["decoder.coarse_geom_proj.weight"] = new_w
    for k in ("heads.band_coarse.weight", "heads.band_coarse.bias",
              "heads.Q_coarse.weight", "heads.Q_coarse.bias"):
        sd[k] = torch.zeros_like(m_cbq.state_dict()[k])
    m_cbq.load_state_dict(sd, strict=True)

    ct = torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8)
    ctx = torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8)
    ori = torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long)

    with torch.no_grad():
        out_base = m_base(ct, context_ct=ctx, fine_origin_cells=ori)
        out_cbq = m_cbq(ct, context_ct=ctx, fine_origin_cells=ori)
    for k in ("phi_global", "phi_96", "phi_192", "band", "Q"):
        assert torch.allclose(out_base[k], out_cbq[k], atol=1e-5), f"Zero-init parity mismatch on {k}"
    assert out_cbq["band_global"].shape == (2, 1, 4, 4, 4)
    assert out_cbq["Q_global"].shape == (2, 5, 4, 4, 4)
    assert out_cbq["band_coarse_24"].shape == (2, 1, 4, 4, 4)
    assert out_cbq["Q_coarse_24"].shape == (2, 5, 4, 4, 4)

    # Verify coarse band/Q heads are in coarse_pyramid parameter group
    groups = {g["name"]: {id(p) for p in g["params"]} for g in m_cbq.parameter_groups(
        coarse_lr=5e-5, decoder_lr=2e-4, head_lr=3e-4, snap_lr=3e-4)}
    assert id(m_cbq.heads["band_coarse"].weight) in groups["coarse_pyramid"]
    assert id(m_cbq.heads["Q_coarse"].weight) in groups["coarse_pyramid"]

    # 2) Single ViT forward + 0 ViT calls on reuse + fine losses CANNOT leak grads into coarse heads!
    m_cbq.train()
    # Non-zero weights on coarse_geom_proj[:, 4:] to test detachment strictly
    with torch.no_grad():
        m_cbq.decoder.coarse_geom_proj.weight[:, 4:].normal_(0, 0.1)
        m_cbq.heads["band_coarse"].weight.normal_(0, 0.1)
        m_cbq.heads["Q_coarse"].weight.normal_(0, 0.1)
    bb_calls = [0]
    h = m_cbq.backbone.blocks[0].register_forward_hook(lambda *_: bb_calls.__setitem__(0, bb_calls[0] + 1))
    out = m_cbq(ct, context_ct=ctx, fine_origin_cells=ori, return_y24=True)
    assert bb_calls[0] == 1
    fine_only_loss = out["band"].square().mean() + out["Q"].square().mean() + out["delta_phi_48"].square().mean()
    fine_only_loss.backward()
    assert m_cbq.heads["band_coarse"].weight.grad is None, "Fine loss leaked grad into band_coarse!"
    assert m_cbq.heads["Q_coarse"].weight.grad is None, "Fine loss leaked grad into Q_coarse!"
    assert m_cbq.heads["phi_coarse"].linear.weight.grad is None, "Fine loss leaked grad into phi_coarse!"
    m_cbq.zero_grad()

    # 3) Full backward including coarse_band_q_loss (both GT + distill) reaches EVERY trainable parameter!
    out = m_cbq(ct, context_ct=ctx, fine_origin_cells=ori, return_y24=True)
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
    target_band = torch.randint(0, 2, (2, 32, 32, 32)).float()
    target_nrm = torch.zeros((2, 3, 32, 32, 32)); target_nrm[:, 0] = 1.0
    t_distill = {"band": torch.randn(2, 1, 32, 32, 32), "Q": torch.randn(2, 5, 32, 32, 32)}
    cfg = dict(losses_v15.DEFAULTS, coarse_deep_sup_weight=0.25, coarse_delta_48_max_turns=1.5)
    geom, _ = losses_v15.geometry_loss(out, ct, code, (pts, nrm, val, cidx, wids), None, None, cfg)
    cbq_loss, cbq_m = losses_v15.coarse_band_q_loss(
        out, ct, target_band, code, target_nrm, t_distill=t_distill, distill_scale=0.5,
    )
    assert torch.isfinite(cbq_loss) and float(cbq_m["coarse_band_loss"]) > 0 and float(cbq_m["coarse_q_loss"]) > 0
    total = geom + cbq_loss + out["band"].square().mean() + out["Q"].square().mean()
    total.backward()
    missing = [n for n, p in m_cbq.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Parameters without gradients: {missing}"
    h.remove()

    # 4) Siamese pair target with band_global_a & Q_global_a uses ZERO EMA ViT calls!
    ema = _tiny_coarse_unet(coarse_band_q=True, pooled_phasor_grid=4).eval()
    ema.load_state_dict(m_cbq.state_dict())
    ema_calls = [0]
    h2 = ema.backbone.blocks[0].register_forward_hook(lambda *_: ema_calls.__setitem__(0, ema_calls[0] + 1))
    side = 32
    fa, pa = (True, False, True), (2, 0, 1)
    fb, pb = (False, True, False), (1, 2, 0)
    batch = dict(
        pair_valid=torch.tensor([True]),
        pair_o_a_world=torch.tensor([[1, 1, 1]]),
        pair_o_b_world=torch.tensor([[1, 0, 1]]),
        pair_o_b_aug=torch.tensor([[1, 1, 1]]),
        pair_flips_a=torch.tensor([fa]),
        pair_perm_a=torch.tensor([pa]),
        pair_flips_b=torch.tensor([fb]),
        pair_perm_b=torch.tensor([pb]),
        pair_ct=torch.randint(20, 220, (1, side, side, side), dtype=torch.uint8),
    )
    with torch.no_grad():
        out_a = m_cbq.eval()(ct[:1], context_ct=ctx[:1], fine_origin_cells=ori[:1])
        out_b = losses_v15.siamese_pair_target(
            ema, out_a["phi_global"], out_a["c_cube"], batch, ct.device,
            band_global_a=out_a["band_global"], Q_global_a=out_a["Q_global"],
        )
    assert ema_calls[0] == 0, f"EMA ViT must NOT run during Siamese target, got {ema_calls[0]}"
    assert all(torch.isfinite(out_b[k]).all() for k in ("phi_96", "phi_192", "band"))
    h2.remove()


def test_coarse_pyramid_2x_siamese_pair_target_and_config(tmp_path):
    torch.manual_seed(101)
    student = atlas_model.AtlasV9Model(
        init_backbone="none", geometry_v15=True, coarse_pyramid_2x=True,
        phase_head_res=True, pooled_phasor_grid=4, phase_snap_width=8, widths=(32, 24, 16, 16),
    )
    ema = atlas_model.AtlasV9Model(
        init_backbone="none", geometry_v15=True, coarse_pyramid_2x=True,
        phase_head_res=True, pooled_phasor_grid=4, phase_snap_width=8, widths=(32, 24, 16, 16),
    ).eval()
    ema.load_state_dict(student.state_dict())

    # EMA must NOT call predict_coarse during Siamese target (reuses student phi_global!)
    coarse_calls = [0]
    orig_pcf = ema.predict_coarse_fields
    def _wrap(*a, **kw):
        coarse_calls[0] += 1
        return orig_pcf(*a, **kw)
    ema.predict_coarse_fields = _wrap
    q_calls = [0]
    h_q = ema.heads["Q"].register_forward_pre_hook(lambda *_: q_calls.__setitem__(0, q_calls[0] + 1))

    side = 32
    ct1 = torch.randint(20, 220, (1, side, side, side), dtype=torch.uint8)
    ctx1 = torch.randint(20, 220, (1, side, side, side), dtype=torch.uint8)
    ct2 = torch.randint(20, 220, (1, side, side, side), dtype=torch.uint8)
    fa, pa = (True, False, True), (2, 0, 1)
    fb, pb = (False, True, False), (1, 2, 0)
    batch = dict(
        pair_valid=torch.tensor([True]),
        pair_o_a_world=torch.tensor([[1, 1, 1]]),
        pair_o_b_world=torch.tensor([[1, 0, 1]]),
        pair_o_b_aug=torch.tensor([[1, 1, 1]]),
        pair_flips_a=torch.tensor([fa]),
        pair_perm_a=torch.tensor([pa]),
        pair_flips_b=torch.tensor([fb]),
        pair_perm_b=torch.tensor([pb]),
        pair_ct=ct2,
    )
    out_a = student(ct1, context_ct=ctx1, fine_origin_cells=torch.tensor([[1, 1, 1]]))
    out_b = losses_v15.siamese_pair_target(ema, out_a["phi_global"], out_a["c_cube"], batch, ct1.device)
    assert coarse_calls[0] == 0, f"EMA coarse ViT must not run, got {coarse_calls[0]}"
    assert q_calls[0] == 0, f"EMA Q head must be skipped via pair_target=True, got {q_calls[0]}"
    h_q.remove()
    sloss, sm = losses_v15.siamese_overlap_loss(out_a, out_b, ct1, ct2, batch)
    assert torch.isfinite(sloss) and float(sm["siamese_paired"]) == 1.0
    sloss.backward()
    assert student.heads["delta_phi_24"].linear.weight.grad.abs().sum() > 0
    assert student.heads["delta_phi_48"].linear.weight.grad.abs().sum() > 0
    assert student.heads["snap"].out_proj.weight.grad.abs().sum() > 0

    # Validate atlas30k_coarse_pyramid_siamese.json resolves cleanly with Siamese + speedups
    base_cfg = json.loads((Path(__file__).parent / "configs/atlas30k_coarse_pyramid_siamese.json").read_text())
    base_cfg["warm_start"] = ""
    cfg_path = tmp_path / "cp.json"
    cfg_path.write_text(json.dumps(base_cfg))
    resolved = train.load_v9_config(cfg_path)
    assert resolved["coarse_pyramid_2x"] is True
    assert resolved["siamese_overlap_weight"] == 0.5
    assert resolved["face_start_step"] == 5500
    assert resolved["triton_attention_48"] is True
    assert resolved["context_label_weight"] == 0.5
    assert resolved["context_signed_loss"] is True


def test_full_box_phi_global_supervision_same_sheet_tifxyz_and_shifted_origin(monkeypatch):
    # Side=64 -> full coarse box width=128 (8^3 cells of 16 vx, outer centers at 7.5 and 119.5).
    # Shifted fine_origin_cells = (1, 3, 2) with fine low=(32, 64, 48) -> coarse_lo = (16, 16, 16).
    # Inside coarse box [16..144)^3:
    #   Comp 0, k=0: p0 (huge 40x40=1600 pts at z_rel=10, x_rel in [20..60])
    #                + p1 (tiny 4x4=16 pts at z_rel=10, x_rel in [104..108], connected via same-sheet delta=0 window!)
    #   Comp 0, k=2: p2 (20x20=400 pts at z_rel=74, x_rel in [20..40])
    #   Comp 1 (disconnected, opposite sign): p3 (k=0 at z_rel=74) and p4 (k=2 at z_rel=10)
    #   p5: held_out=True (must NEVER be sampled!)
    patches = [
        dict(path=str(i), bbox_min=[0, 0, 0], bbox_max=[200, 200, 200], held_out=(i == 5))
        for i in range(6)
    ]
    scrolls = [dict(scroll="test", patches=patches, holdout_boxes=[], z_cut=256)]
    windows = [
        dict(scroll_idx=0, low_xyz=[48, 64, 32], n_patches=2, wrap_ids={"0": 0, "2": 2}),
        # Same-sheet-only window bridging separate tifxyz p1 onto p0 with delta=0!
        dict(scroll_idx=0, low_xyz=[48, 64, 32], n_patches=2, wrap_ids={"0": 0, "1": 0}),
        # Disconnected component with opposite sign + held_out p5 (which must be ignored)
        dict(scroll_idx=0, low_xyz=[48, 64, 32], n_patches=3, wrap_ids={"3": 0, "4": 2, "5": 4}),
    ]
    ds = dataset.AtlasV9Dataset(
        dict(scrolls=scrolls, train_windows=windows), "train", side=64,
        context_2x=True, coarse_random_origin=True, context_labels=True,
        context_signed_labels=True, context_border_margin=7.5, context_max_points=128,
        multiview_every_n_batches=0,
    )
    assert ds.context_labels[0][0] == ds.context_labels[0][1], "Same-sheet tifxyz p0 and p1 must share (comp, k)"
    assert 5 not in ds.context_labels[0], "Held-out patch must not enter context_labels"

    coarse_lo = np.array([16.0, 16.0, 16.0], dtype=np.float32)  # z, y, x

    def _plane(z_rel, y0, y1, x0, x1):
        yy, xx = np.mgrid[y0:y1, x0:x1]
        zz = np.full_like(xx, z_rel, dtype=np.float32)
        xyz = np.stack((xx + coarse_lo[2], yy + coarse_lo[1], zz + coarse_lo[0]), axis=-1).astype(np.float32)
        return xyz, np.ones(xx.shape, dtype=bool)

    surfs = {
        "0": _plane(10.0, 20, 60, 20, 60),    # 1600 pts (huge) at z_rel=10 (near outer border!)
        "1": _plane(10.0, 20, 24, 104, 108),  # 16 pts (tiny separate tifxyz, same sheet!) at x_rel=104..107
        "2": _plane(74.0, 20, 40, 20, 40),    # 400 pts at z_rel=74 (dz=64 -> dk=2)
        "3": _plane(74.0, 80, 90, 80, 90),    # Comp 1, k=0
        "4": _plane(10.0, 80, 90, 80, 90),    # Comp 1, k=2 (opposite sign!)
        "5": _plane(42.0, 40, 50, 40, 50),    # held_out
    }
    monkeypatch.setattr(ds, "_get_surface", lambda path: surfs[path])

    low = np.array([32, 64, 48], dtype=np.int64)
    origin_cells = np.array([1, 3, 2], dtype=np.int64)  # low - 16*origin = (16, 16, 16)
    orient = ((True, False, True), (2, 0, 1))
    ctx = np.ones((64, 64, 64), dtype=np.uint8)
    pts = ds._context_points(3, 0, low, ctx, orient, set(), fine_origin_cells=origin_cells)
    assert pts.shape == (4, 128, 5)
    assert (pts[:2, :, 4].sum(dim=-1) - 1.0).abs().max() < 1e-5

    # Verify BOTH huge p0 and tiny same-sheet p1 received equal total weight (~0.25 each = 0.50 for k=0)!
    c0 = pts[0]
    w_all = c0[:, 4].numpy()
    k_all = c0[:, 3].numpy()
    active = w_all > 0
    # Un-transform coordinates back to unrotated coarse-box ZYX to distinguish p0 (x<70) vs p1 (x>90)
    flips, perm = orient
    inv_perm = [0, 0, 0]
    for dst, src in enumerate(perm):
        inv_perm[src] = dst
    coords = c0[active, :3].numpy()
    coords_unperm = coords[:, inv_perm]
    for ax in range(3):
        if flips[ax]:
            coords_unperm[:, ax] = 127.0 - coords_unperm[:, ax]
    k_act = k_all[active]
    w_act = w_all[active]
    w_p0 = w_act[(k_act == 0) & (coords_unperm[:, 2] < 70)].sum()
    w_p1 = w_act[(k_act == 0) & (coords_unperm[:, 2] > 90)].sum()
    assert abs(w_p0 - 0.25) < 1e-4 and abs(w_p1 - 0.25) < 1e-4, f"Expected balanced 0.25/0.25 weights, got {w_p0:.4f}/{w_p1:.4f}"

    # Verify exact linear 8^3 phi_global field in O_h-rotated coarse box gives ~0 loss on BOTH opposite-sign components!
    centers = torch.arange(8, dtype=torch.float32) * 16.0 + 7.5
    zz, yy, xx = torch.meshgrid(centers, centers, centers, indexing="ij")
    phi_unrot = (zz / 32.0)[None, None]  # slope 1/32 turns/vx -> dz=64 gives dk=2 exactly
    phi_rot = atlas_model.apply_oh_to_vol(phi_unrot, *orient).requires_grad_(True)
    loss0, cov0 = losses_v15.context_signed_label_loss(phi_rot, pts[None], 64)
    assert float(cov0) == 1.0 and float(loss0.detach()) < 1e-5, f"Expected ~0 loss on exact linear field, got {float(loss0.detach())}"

    # Inject a phantom +1 wrap error ONLY at p1's outer region (z_rel=10, x_rel>90) -> sharp loss & non-zero grad!
    phi_bad_unrot = phi_unrot.clone()
    phi_bad_unrot[:, :, :2, :, 5:] += 1.0
    phi_bad = atlas_model.apply_oh_to_vol(phi_bad_unrot, *orient).detach().requires_grad_(True)
    loss_bad, _ = losses_v15.context_signed_label_loss(phi_bad, pts[None], 64)
    assert float(loss_bad.detach()) > 0.1
    loss_bad.backward()
    grad_unrot = atlas_model.invert_oh_to_vol(phi_bad.grad, *orient)
    assert grad_unrot[:, :, :2, :, 5:].abs().sum() > 0, "Expected gradient directly on outer p1 cells"

    # End-to-end _V9TrainStepModule check on coarse_pyramid_2x with standalone context_label_weight (NO face teacher!)
    torch.manual_seed(77)
    m = atlas_model.AtlasV9Model(
        init_backbone="none", geometry_v15=True, coarse_pyramid_2x=True,
        phase_head_res=True, pooled_phasor_grid=4, phase_snap_width=8, widths=(32, 24, 16, 16),
    )
    step_mod = train._V9TrainStepModule(m, compile_loss=False)
    cfg = dict(losses_v15.DEFAULTS, architecture=atlas_model.V15, coarse_pyramid_2x=True,
               coarse_deep_sup_weight=0.25, coarse_delta_24_max_turns=2.0, coarse_delta_48_max_turns=1.0,
               context_label_weight=0.5, context_signed_loss=True)
    ct = torch.randint(20, 220, (1, 32, 32, 32), dtype=torch.uint8)
    ctx_t = torch.randint(20, 220, (1, 32, 32, 32), dtype=torch.uint8)
    # Build simple 2-wrap context_points for side=32 (width=64)
    cpts = torch.zeros((1, 4, 16, 5), dtype=torch.float32)
    cpts[0, 0, :8, :3] = torch.tensor([10.0, 20.0, 20.0])
    cpts[0, 0, 8:, :3] = torch.tensor([42.0, 20.0, 20.0])
    cpts[0, 0, :8, 3] = 0.0
    cpts[0, 0, 8:, 3] = 2.0
    cpts[0, 0, :, 4] = 1.0 / 16.0
    batch = dict(
        ct=ct, context_ct=ctx_t, fine_origin_cells=torch.tensor([[1, 1, 1]]), context_points=cpts,
        target_band=torch.zeros((1, 32, 32, 32), dtype=torch.uint8),
        code=torch.ones((1, 32, 32, 32), dtype=torch.uint8),
        target_normal=torch.zeros((1, 3, 32, 32, 32), dtype=torch.int8),
        sheet_pts_zyx=torch.tensor([[[8.0, 16.0, 16.0]] * 8, [[20.0, 16.0, 16.0]] * 8]),
        sheet_normals=torch.tensor([[[1.0, 0.0, 0.0]] * 8, [[1.0, 0.0, 0.0]] * 8]),
        sheet_valid=torch.ones((2, 8), dtype=torch.bool),
        sheet_cube_idx=torch.tensor([0, 0], dtype=torch.long),
        sheet_wrap_id=torch.tensor([0, 2], dtype=torch.long),
    )
    total, metrics = step_mod(batch, torch.device("cpu"), cfg, context_supervision_scale=1.0)
    assert torch.isfinite(total)
    assert float(metrics["context_labeled"]) == 1.0
    assert float(metrics["context_label_weight"]) == 0.5
    assert float(metrics["context_label_loss"]) > 0.0
    total.backward()
    assert m.heads["phi_coarse"].linear.weight.grad.abs().sum() > 0


def test_coarse_siamese_dataset_loss_and_end_to_end_step(monkeypatch, tmp_path):
    # 1) Dataset sampling + NativeCTAugment: verify 1-per-batch collation and exact world-space overlap identity!
    coarse = np.random.default_rng(77).integers(1, 255, size=(128,) * 3, dtype=np.uint8)
    path = tmp_path / "ct_cs.zarr"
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
    ds = dataset.AtlasV9Dataset(
        index, "train", side=64, batch_size=2, jitter_vx=4, context_2x=True,
        coarse_random_origin=True, coarse_origin_margin_cells=1,
        coarse_siamese_pair=True, coarse_siamese_max_shift_cells=2,
        defer_ct_aug=True, multiview_every_n_batches=0, enable_intensity_aug=True,
    )
    monkeypatch.setattr(ds, "_get_surface", lambda p: planes[p])
    batch = dataset.collate_v9_batch([ds[0], ds[1]])
    train.NativeCTAugment({"Gamma": {"gamma": 1.0, "p": 0.0}})(batch, "cpu")
    assert "coarse_pair_ct_aug_plan" not in batch
    # Only item 0 per batch gets a coarse Siamese pair -> batch-1 tensor!
    assert tuple(batch["coarse_pair_ct"].shape) == (1, 64, 64, 64)
    assert bool(batch["coarse_pair_valid"][0])
    dc = [int(v) for v in batch["coarse_pair_shift_cells"][0].tolist()]
    assert any(d != 0 for d in dc), "Coarse Siamese pair must be shifted"
    fa = tuple(bool(v) for v in batch["coarse_pair_flips_a"][0].tolist())
    pa = tuple(int(v) for v in batch["coarse_pair_perm_a"][0].tolist())
    fb = tuple(bool(v) for v in batch["coarse_pair_flips_b"][0].tolist())
    pb = tuple(int(v) for v in batch["coarse_pair_perm_b"][0].tolist())
    dv2 = [8 * d for d in dc]  # 16 native vx = 8 2x-context voxels per coarse cell
    sl_a = tuple(slice(max(0, d), min(64, 64 + d)) for d in dv2)
    sl_b = tuple(slice(max(0, -d), min(64, 64 - d)) for d in dv2)
    ca_w = atlas_model.invert_oh_to_vol(batch["context_ct"][0], fa, pa)[sl_a]
    cb_w = atlas_model.invert_oh_to_vol(batch["coarse_pair_ct"][0], fb, pb)[sl_b]
    assert torch.equal(ca_w, cb_w), "Coarse Siamese overlap context CT mismatch!"

    # 2) Signed gauge invariance (s=-1, c=+3.7) & border-masking behavior on coarse_siamese_loss!
    gd = 8
    c = torch.arange(16, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(c, c, c, indexing="ij")
    world = 0.25 * zz - 0.15 * yy + 0.10 * xx
    dc_t = (2, -1, 1)
    # Box A starts at (2, 2, 2) in world grid; Box B starts at (4, 1, 3)
    fa2, pa2 = (True, False, True), (2, 0, 1)
    fb2, pb2 = (False, True, False), (1, 2, 0)
    wa = world[2:10, 2:10, 2:10]
    wb = -world[4:12, 1:9, 3:11] + 3.7  # opposite sign + arbitrary offset!
    phi_a = atlas_model.apply_oh_to_vol(wa, fa2, pa2)[None, None].requires_grad_(True)
    phi_b = atlas_model.apply_oh_to_vol(wb, fb2, pb2)[None, None]
    ctx_a = torch.ones((1, 64, 64, 64), dtype=torch.uint8)
    ctx_b = torch.ones((1, 64, 64, 64), dtype=torch.uint8)
    cbatch = dict(
        coarse_pair_valid=torch.tensor([True]),
        coarse_pair_shift_cells=torch.tensor([dc_t]),
        coarse_pair_flips_a=torch.tensor([fa2]),
        coarse_pair_perm_a=torch.tensor([pa2]),
        coarse_pair_flips_b=torch.tensor([fb2]),
        coarse_pair_perm_b=torch.tensor([pb2]),
    )
    l_zero, m_zero = losses_v15.coarse_siamese_loss(phi_a, phi_b, ctx_a, ctx_b, cbatch)
    assert float(l_zero.detach()) < 1e-5 and float(m_zero["coarse_siamese_paired"]) == 1.0

    # Corrupt EMA B's outermost 1-cell border ONLY -> loss MUST stay ~0 because B's outer border is excluded!
    phi_b_edge = phi_b.clone()
    phi_b_edge[:, :, 0, :, :] += 50.0
    phi_b_edge[:, :, -1, :, :] -= 50.0
    l_edge, _ = losses_v15.coarse_siamese_loss(phi_a, phi_b_edge, ctx_a, ctx_b, cbatch)
    assert float(l_edge.detach()) < 1e-5, f"EMA B outer border leaked into loss: {float(l_edge.detach())}"

    # Corrupt Student A's outer border cell (z=7 in A, which sits inside B's interior at z=5!) -> sharp loss + grad!
    wa_bad = wa.clone()
    wa_bad[7, 3:6, 3:6] += 1.5
    phi_a_bad = atlas_model.apply_oh_to_vol(wa_bad, fa2, pa2)[None, None].detach().requires_grad_(True)
    l_bad, _ = losses_v15.coarse_siamese_loss(phi_a_bad, phi_b, ctx_a, ctx_b, cbatch)
    assert float(l_bad.detach()) > 0.01
    l_bad.backward()
    g_unrot = atlas_model.invert_oh_to_vol(phi_a_bad.grad[0, 0], fa2, pa2)
    assert g_unrot[7, 3:6, 3:6].abs().sum() > 0, "Expected gradient supervising Student A's outer border!"

    # 3) End-to-end _V9TrainStepModule + 5k decay config resolution (0 fine decoder calls on EMA coarse target!)
    base_cfg = json.loads((Path(__file__).parent / "configs/atlas30k_coarse_pyramid_5k_coarse_siam.json").read_text())
    base_cfg["warm_start"] = ""
    cfg_path = tmp_path / "cp5k.json"
    cfg_path.write_text(json.dumps(base_cfg))
    resolved = train.load_v9_config(cfg_path)
    assert resolved["steps"] == 5000 and resolved["lr_decay_steps"] == 5000
    assert resolved["coarse_siamese_weight"] == 0.25 and resolved["coarse_siamese_max_shift_cells"] == 8
    assert resolved["context_label_weight"] == 0.5 and resolved["context_signed_loss"] is True

    torch.manual_seed(88)
    m = atlas_model.AtlasV9Model(
        init_backbone="none", geometry_v15=True, coarse_pyramid_2x=True,
        phase_head_res=True, pooled_phasor_grid=4, phase_snap_width=8, widths=(32, 24, 16, 16),
    )
    ema = atlas_model.AtlasV9Model(
        init_backbone="none", geometry_v15=True, coarse_pyramid_2x=True,
        phase_head_res=True, pooled_phasor_grid=4, phase_snap_width=8, widths=(32, 24, 16, 16),
    ).eval()
    ema.load_state_dict(m.state_dict())
    dec_calls = [0]
    h = ema.decoder.block_48.register_forward_pre_hook(lambda *_: dec_calls.__setitem__(0, dec_calls[0] + 1))
    step_mod = train._V9TrainStepModule(m, compile_loss=False)
    cfg_step = dict(losses_v15.DEFAULTS, architecture=atlas_model.V15, coarse_pyramid_2x=True,
                    coarse_deep_sup_weight=0.25, coarse_delta_24_max_turns=2.0, coarse_delta_48_max_turns=1.0,
                    coarse_siamese_weight=0.25)
    t_batch = dict(
        ct=torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8),
        context_ct=torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8),
        fine_origin_cells=torch.tensor([[1, 1, 1], [1, 1, 1]]),
        coarse_pair_ct=torch.randint(20, 220, (1, 32, 32, 32), dtype=torch.uint8),
        coarse_pair_valid=torch.tensor([True]),
        coarse_pair_shift_cells=torch.tensor([[1, 0, -1]]),
        coarse_pair_flips_a=torch.tensor([fa2]),
        coarse_pair_perm_a=torch.tensor([pa2]),
        coarse_pair_flips_b=torch.tensor([fb2]),
        coarse_pair_perm_b=torch.tensor([pb2]),
        target_band=torch.zeros((2, 32, 32, 32), dtype=torch.uint8),
        code=torch.ones((2, 32, 32, 32), dtype=torch.uint8),
        target_normal=torch.zeros((2, 3, 32, 32, 32), dtype=torch.int8),
        sheet_pts_zyx=torch.tensor([[[8.0, 16.0, 16.0]] * 8, [[20.0, 16.0, 16.0]] * 8]),
        sheet_normals=torch.tensor([[[1.0, 0.0, 0.0]] * 8, [[1.0, 0.0, 0.0]] * 8]),
        sheet_valid=torch.ones((2, 8), dtype=torch.bool),
        sheet_cube_idx=torch.tensor([0, 0], dtype=torch.long),
        sheet_wrap_id=torch.tensor([0, 2], dtype=torch.long),
    )
    total, metrics = step_mod(t_batch, torch.device("cpu"), cfg_step, ema_model=ema, mv_scale=1.0)
    assert dec_calls[0] == 0, f"EMA coarse target must NOT run fine decoder, got {dec_calls[0]}"
    h.remove()
    assert torch.isfinite(total)
    assert float(metrics["coarse_siamese_paired"]) == 1.0
    assert float(metrics["coarse_siamese_weight"]) == 0.25
    assert float(metrics["coarse_siamese_loss"]) >= 0.0
    total.backward()
    assert m.heads["phi_coarse"].linear.weight.grad.abs().sum() > 0
