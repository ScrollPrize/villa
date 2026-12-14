"""Synthetic geometry and training integration for the single-field placement objective."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface import certify_wrap_ids, dataset, losses, train
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model, PhaseOrigin, PointwisePhaseHead
from vesuvius.neural_tracing.winding_models.atlas_surface.prepare_distillation import (
    accepted, candidate_windows, extend_candidates, reselect, score_target, write_results,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import infer_cube_all_windings


def test_final_decoder_second_convolution_precision():
    for stage in ("distill", "placement"):
        path = Path(__file__).parent / f"configs/atlas_joint_192_{stage}.json"
        assert json.loads(path.read_text())["fp32_block_192_second"] is True
    assert train.load_v9_config(None)["fp32_block_192_second"] is False
    torch.manual_seed(42)
    decoder = AtlasV9Model(init_backbone="none", fp32_block_192_second=True).decoder
    assert all(not b.fp32_second for b in (decoder.bottom1, decoder.bottom2, decoder.block_48, decoder.block_96))
    block = decoder.block_192
    dtypes = {}

    def capture(layer, inputs, out):
        dtypes[layer] = (inputs[0].dtype, out.dtype)

    for layer in (block.first, block.second, block.skip):
        layer.register_forward_hook(capture)
    x = torch.randn(1, 64, 8, 8, 8, requires_grad=True)
    # Some oneDNN CPU targets support BF16 Conv3d forward only.
    with torch.backends.mkldnn.flags(enabled=False):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = block(x)
        out.square().mean().backward()
    assert dtypes[block.first][1] == dtypes[block.skip][1] == torch.bfloat16
    assert dtypes[block.second] == (torch.float32, torch.float32)
    assert out.dtype == torch.float32
    for p in (x, block.first.weight, block.second.weight, block.skip.weight):
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0


@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last_3d])
def test_phase_mlp_tiled_outputs_and_gradients_match_whole_volume(layout):
    torch.manual_seed(12)
    head = PointwisePhaseHead(32, 120)
    assert sum(p.numel() for p in head.parameters()) == 4081
    features = torch.randn(2, 32, 49, 8, 8).contiguous(memory_format=layout).requires_grad_()
    actual = head(features)
    expected = head.layers(features)
    torch.testing.assert_close(actual, expected)
    params = (features, *head.parameters())
    grads = torch.autograd.grad(actual.square().mean(), params)
    reference = torch.autograd.grad(expected.square().mean(), params)
    for g, ref in zip(grads, reference):
        assert g.norm() > 0
        torch.testing.assert_close(g, ref)
    with torch.no_grad():
        torch.testing.assert_close(head.eval()(features), expected)


def test_placement_mlp_transfers_pyramid_and_resumes_own_optimizer():
    torch.manual_seed(24)
    teacher = AtlasV9Model(init_backbone="none")
    opt = torch.optim.AdamW(teacher.parameter_groups())
    shared_name, shared = next(teacher.decoder.named_parameters())
    for p in (shared, *teacher.heads.parameters()):
        p.grad = torch.ones_like(p)
    opt.step()
    ck = dict(model=teacher.state_dict(), ema_model=teacher.state_dict(), opt=opt.state_dict())
    model = AtlasV9Model(init_backbone="none", single_phase_head=True, raw_single_phase=True,
                         predict_band=False, predict_orientation=False, phase_head_width=120)
    train._replace_pyramid(ck, teacher, model)
    model.load_state_dict(ck["model"], strict=True)
    assert set(model.heads) == {"phi_192"}
    for name in model.heads.state_dict():
        torch.testing.assert_close(ck["ema_model"]["heads." + name], ck["model"]["heads." + name])
    model.load_state_dict(ck["ema_model"], strict=True)
    carried = model.decoder.get_parameter(shared_name)
    torch.testing.assert_close(carried, shared)
    opt2 = torch.optim.AdamW(model.parameter_groups())
    opt2.load_state_dict(ck["opt"])
    torch.testing.assert_close(opt2.state[carried], opt.state[shared])
    assert all(p not in opt2.state for p in model.heads.parameters())
    phase = model(torch.randint(1, 255, (1, 32, 32, 32), dtype=torch.uint8))["phi_192"]
    phase.square().mean().backward()
    assert all(p.grad.norm() > 0 for p in model.heads.parameters())
    opt2.step()
    saved = dict(model=model.state_dict(), ema_model=model.state_dict(), opt=opt2.state_dict())
    train._drop_auxiliary_heads(saved, model)
    model.load_state_dict(saved["model"], strict=True)
    opt2.load_state_dict(saved["opt"])
    assert all(opt2.state[p]["step"] == 1 for p in model.heads.parameters())


def test_raw_single_phase_keeps_the_projection_and_its_mean_gradient():
    torch.manual_seed(13)
    model = AtlasV9Model(init_backbone="none", single_phase_head=True, raw_single_phase=True).eval()
    ct = torch.randint(1, 255, (1, 32, 32, 32), dtype=torch.uint8)
    projected = []

    def capture(module, inputs, output):
        projected.append(output)

    hook = model.heads["phi_192"].register_forward_hook(capture)
    out = model(ct)
    hook.remove()
    phase = out["phi_192"]
    assert phase is projected[0]
    torch.testing.assert_close(out["phi_96"], F.avg_pool3d(phase, 2))
    torch.testing.assert_close(train._audit_phase(out, 0, out["band"].sigmoid()), phase)
    phase.mean().backward()
    assert model.heads["phi_192"].weight.grad.norm() > 0
    assert model.heads["band"].weight.grad is None
    with torch.no_grad():
        model.heads["band"].weight.zero_()
        model.heads["band"].bias.fill_(-100.)
        changed = model(ct)
        torch.testing.assert_close(changed["phi_192"], phase)
        torch.testing.assert_close(model(ct, phase_only=True)["phi_96"], out["phi_96"])


def test_phase_origin_corrects_only_the_common_fraction():
    origin = PhaseOrigin(2, [0., 1., -1.])
    phase = torch.arange(16.).reshape(1, 1, 1, 1, -1) / 4.
    phase = (phase + torch.tensor([.2, -.35]).view(-1, 1, 1, 1, 1)).requires_grad_()
    features = torch.zeros(2, 2, 1, 1, 16)
    features[:, 0, ..., ::4] = 1.
    features[:, 1, ..., 2::4] = 1.
    features.requires_grad_()
    out = origin(phase, features)
    torch.testing.assert_close(out[..., ::4], torch.arange(4.).expand_as(out[..., ::4]))
    torch.testing.assert_close(out.diff(), phase.diff())
    torch.testing.assert_close(origin(-phase, features), -out)
    torch.testing.assert_close(origin(phase + 3., features), out + 3.)
    # The output at one point depends on other points. The total shift gradient cancels.
    out[..., 1].sum().backward()
    assert phase.grad[..., 0].abs().min() > 0
    torch.testing.assert_close(phase.grad.sum(-1), torch.zeros_like(out[..., 0]))
    assert features.grad.abs().sum() > 0


def test_phase_origin_empty_evidence_and_warm_start(tmp_path):
    for weights in ([0., 0.], [1.], [0., float("nan")]):
        with pytest.raises(ValueError, match="phase_origin_weights"):
            PhaseOrigin(1, weights)
    origin = PhaseOrigin(1, [0., 1.])
    x = torch.rand(1, 1, 2, 2, 2, requires_grad=True)
    out = origin(x, torch.zeros_like(x))
    torch.testing.assert_close(out, x)
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert torch.isfinite(origin.weight.grad).all()
    path = tmp_path / "cfg.json"
    cfg = json.loads((Path(__file__).parent / "configs/atlas_joint_192_origin.json").read_text())
    path.write_text(json.dumps(dict(cfg, warm_start=str(path))))
    cfg = train.load_v9_config(path)
    assert cfg["select_anchored"] and not train.load_v9_config(None)["select_anchored"]
    kwargs = dict(init_backbone="none", single_phase_head=True, raw_single_phase=True,
                  predict_band=False, predict_orientation=False, phase_head_width=cfg["phase_head_width"])
    source = AtlasV9Model(**kwargs)
    net = AtlasV9Model(**kwargs, phase_origin_weights=cfg["phase_origin_weights"])
    train._warm_start_from_ema(net, dict(ema_model=source.state_dict()))
    torch.testing.assert_close(net.heads["phase_origin"].weight, torch.tensor(cfg["phase_origin_weights"]))
    ct = torch.randint(0, 256, (1, 32, 32, 32), dtype=torch.uint8)
    with torch.no_grad():
        raw = source.eval()(ct)["phi_192"]
    pred = net.eval()(ct)
    diff = pred["phi_192"] - raw
    torch.testing.assert_close(diff, diff.mean().expand_as(diff))
    torch.testing.assert_close(pred["phi_96"], F.avg_pool3d(pred["phi_192"], 2))
    pred["phi_192"].square().mean().backward()
    assert net.heads["phase_origin"].weight.grad.norm() > 0
    assert net.heads["phi_192"].layers[0].weight.grad.norm() > 0


def _volume(x):
    return x.expand(1, 1, 32, 32, 32)


def _sheets(xs=(16.,)):
    pts = torch.full((len(xs), 8, 3), 16.)
    pts[..., 1] = torch.arange(12., 20.)
    pts[..., 2] = torch.tensor(xs)[:, None]
    normals = torch.zeros_like(pts)
    normals[..., 2] = 1.
    return (pts, normals, torch.ones(len(xs), 8, dtype=torch.bool),
            torch.zeros(len(xs), dtype=torch.long), torch.arange(len(xs)))


def test_offline_gate_fits_one_offset_and_rejects_wrong_spacing():
    p, n, v, _, ids = _sheets((8., 24.))
    item = dict(sheet_pts_zyx=p, sheet_normals=n, sheet_valid=v, sheet_wrap_id=ids)
    x = torch.arange(32.) - 8.
    for sign in (-1, 1):
        score = score_target(_volume(sign * x / 16 + .375)[0], item)
        assert accepted(score) and score["shift"] == pytest.approx(-.375)
        assert not accepted(score_target(_volume(sign * x / 8)[0], item))
    assert not accepted(score_target(_volume(x * 0)[0], item))
    ids[1] = -1
    assert score_target(_volume(x / 16)[0], item) is None


def test_pooled_reselection_retains_certified_limits_and_only_requests_missing(tmp_path):
    score = dict(max_bias=.45, min_recall=.2, worst_p90=8., shift=-.125,
                 certified=[0, 2], bias=[.2, .45, .1], recall=[.7, .2, .5], p90=[4., 8., 2.],
                 crop_recall=.5, crop_p90=5.)
    assert not accepted(score) and accepted(score, 5.)
    for bad in (dict(crop_recall=.499), dict(crop_p90=5.01), dict(recall=[.49, .2, .7]),
                dict(bias=[.26, .45, .1]), dict(p90=[4.01, 8., 2.])):
        assert not accepted({**score, **bad}, 5.)
    pool = [dict(low_xyz=[i, 0, 0], scroll_idx=1, score=score) for i in range(3)]
    pool[1]["score"] = None
    previous = dict(candidates=3, windows=[dict(id=2, scroll_idx=1, low_xyz=[2, 0, 0], shift=-.125)])
    index = dict(train_windows=pool)
    assert reselect(index, previous, pool, 5.) == ([2], [0])
    cfg = dict(distill_cache=tmp_path, warm_start="v9.pt", side=192, seed=12)
    args = SimpleNamespace(scores_only=None, extend_from=None, pooled_p90=5.)
    write_results(args, cfg, b"index", pool, {i: w["score"] for i, w in enumerate(pool)}, 12000)
    assert json.loads((tmp_path / "scores.json").read_text()) == pool
    saved = json.loads((tmp_path / "manifest.json").read_text())
    assert [w["id"] for w in saved["windows"]] == [0, 2]
    assert saved["pooled_p90"] == 5. and saved["candidates"] == 3
    with pytest.raises(ValueError, match="every candidate"):
        reselect(index, previous, pool[:1], 5.)
    previous["windows"][0]["shift"] = .25
    with pytest.raises(ValueError, match="disagree"):
        reselect(index, previous, pool, 5.)


def test_extension_preserves_prefix_and_does_not_retry_rejected_candidates():
    windows = [dict(scroll_idx=i % 2, low_xyz=[i, 0, 0], wrap_ids={"a": 2, "b": 4}) for i in range(17)]
    index = dict(train_windows=windows + windows[:3])
    initial = candidate_windows(index, 12, 6)
    previous = dict(candidates=6, windows=[dict(initial[1], id=1)])
    extended = extend_candidates(index, 12, previous)
    assert extended[:6] == initial
    assert len(extended) == 17
    assert sorted(w["low_xyz"][0] for w in extended) == list(range(17))
    previous["windows"][0]["low_xyz"] = [-1, 0, 0]
    with pytest.raises(ValueError, match="candidate order"):
        extend_candidates(index, 12, previous)


def test_cached_distillation_uses_only_approved_pairs_and_resumes(tmp_path):
    win = dict(scroll_idx=0, low_xyz=[0, 0, 0], wrap_ids={"a": 1, "b": 2})
    holdout = dict(win, low_xyz=[0, 0, 8])
    index = dict(scrolls=[dict(patches=[], z_cut=8, scroll="s")], side=8,
                 train_windows=[win, win, dict(win, wrap_ids={})], val_windows=[holdout])
    assert candidate_windows(index, 17, 0) == [win]
    target = np.arange(1, 65, dtype=np.float32).reshape(4, 4, 4)
    np.save(tmp_path / "9.npy", target)
    vol = target.repeat(2, 0).repeat(2, 1).repeat(2, 2).astype(np.uint8)

    def loader(window, offset):
        ds = dataset.DistillationDataset(
            index, "train", target_dir=tmp_path, jitter_vx=0, multiview_every_n_batches=0,
            enable_intensity_aug=False, sample_offset=offset,
            manifest=dict(side=8, windows=[dict(window, id=9)]))
        ds._get_volume = lambda _: vol
        return ds

    with pytest.raises(ValueError, match="outside"):
        loader(holdout, 0)
    ds, restart = loader(win, 0), loader(win, 4)
    for i in range(6):
        row = ds[i + 4]
        assert set(row) == {"teacher_phase", "ct"}
        torch.testing.assert_close(row, restart[i])
        torch.testing.assert_close(row["ct"][::2, ::2, ::2].float(), row["teacher_phase"][0])


def test_distill_raw_loss_geometry_and_independent_configs(tmp_path):
    root = Path(__file__).parent / "configs"
    path = tmp_path / "config.json"
    raw = json.loads((root / "atlas_joint_192_distill.json").read_text())
    assert raw["warm_start"].endswith("atlas_joint_192_v9_1/ckpt_012000.pt")
    raw["warm_start"] = str(path)
    path.write_text(json.dumps(raw))
    cfg = train.load_v9_config(path)
    assert not cfg["phase_teacher_checkpoint"] and not cfg["resume"]
    for bad in (dict(jitter_vx=1), dict(phase_placement_weight=.1), dict(phase_shared_integer_targets=True),
                dict(dense_placement=True), dict(phase_teacher_checkpoint="legacy.pt")):
        path.write_text(json.dumps({**raw, **bad}))
        with pytest.raises(ValueError):
            train.load_v9_config(path)
    ref = torch.zeros(1, 1, 16, 16, 16)
    ref += (torch.arange(16.) - 8.) / 8.
    target = train.trilinear_upsample_3d(ref, (32, 32, 32))
    phi = (target + .15 + .01 * (-1.)**torch.arange(32.)[:, None]).requires_grad_()
    batch = dict(ct=torch.ones_like(phi[:, 0], dtype=torch.uint8), teacher_phase=ref)
    total, stats = train._V9TrainStepModule(lambda _: dict(phi_192=phi))(
        batch, torch.device("cpu"), cfg, band_guided_scale=1., mv_scale=1., ema_model=None)
    assert set(stats) == {"teacher_mae", "distill_loss", "surface_loss", "interpolation_loss"}
    assert stats["teacher_mae"].item() == pytest.approx(.15)
    assert stats["interpolation_loss"] > 0 and stats["surface_loss"] > 0
    expected = (F.smooth_l1_loss(phi, target, beta=.1) + cfg["phase_interpolation_weight"] *
                stats["interpolation_loss"] + cfg["phase_surface_weight"] * stats["surface_loss"])
    torch.testing.assert_close(total, expected)
    total.backward()
    assert phi.grad.sum() > .9


def test_distill_warm_start_and_ema_handoff():
    teacher = AtlasV9Model(init_backbone="none")
    student = AtlasV9Model(init_backbone="none", single_phase_head=True, raw_single_phase=True,
                           phase_head_width=120, predict_band=False, predict_orientation=False)
    fresh = [p.detach().clone() for p in student.heads.parameters()]
    train._warm_start_from_ema(student, dict(ema_model=teacher.state_dict()), distill=True)
    assert all(torch.equal(a, b) for a, b in zip(fresh, student.heads.parameters()))
    for key, param in teacher.state_dict().items():
        if not key.startswith("heads."):
            assert torch.equal(student.state_dict()[key], param)
    ck = dict(ema_model={k: v.clone() for k, v in student.state_dict().items()})
    with torch.no_grad():
        for p in student.heads.parameters():
            p.zero_()
    train._warm_start_from_ema(student, ck)
    assert all(torch.equal(a, b) for a, b in zip(fresh, student.heads.parameters()))


def _place(phi, sheets=None):
    pts, _, valid, idx, ids = sheets if sheets is not None else _sheets()
    return losses.phase_placement_loss(phi, pts, valid, idx, ids)


def _geometry(phi, ct=None):
    if ct is None:
        ct = torch.ones_like(phi[:, 0], dtype=torch.uint8)
    return losses.ddp_weighted_means(*losses.phase_geometry_sums(phi, ct))


@pytest.mark.parametrize("slope", [.04, .08, .16, -.08])
def test_shift_penalty_and_recovery(slope):
    x = torch.arange(32.) - 16
    costs = []
    for shift in [0., .25, 1., 2.]:
        offset = torch.tensor(shift, requires_grad=True)
        loss, stats = _place(_volume((x - offset) * slope))
        loss.backward()
        costs.append(loss.item())
        if shift:
            assert offset.grad > 0
        else:
            assert abs(offset.grad) < 1.e-5
    assert all(a < b for a, b in zip(costs, costs[1:]))
    # The same one-voxel displacement should cost the same in loose and tight windings.
    reference, _ = _place(_volume((x - 1.) * .1))
    assert costs[2] == pytest.approx(reference.item(), rel=1.e-5)


def test_missing_crossing_has_recovery_gradient():
    x = torch.arange(32.) - 16
    offset = torch.tensor(6., requires_grad=True)
    loss, _ = _place(_volume((x - offset) * .05))
    loss.backward()
    assert loss.item() == pytest.approx(5.5) and offset.grad > 0


def test_recover_subvoxel_crossing_by_optimization():
    # The label is between voxel centers. Adjust a single translation, holding spacing fixed.
    sheets = _sheets((16.3,))
    offset = torch.tensor(-2., requires_grad=True)
    for _ in range(12):
        phi = _volume((torch.arange(32.) - 16.3 - offset) / 12.)
        loss, _ = _place(phi, sheets)
        grad, = torch.autograd.grad(loss, offset)
        offset = (offset - grad).detach().requires_grad_()
    assert abs(offset) < .01


@pytest.mark.parametrize("slope", [0., .009, -.009])
def test_weak_local_slope_supervises_only_center_despite_strong_outer_ramp(slope):
    x = torch.arange(32.) - 16.
    phi = _volume(.04 + x * torch.where(x.abs() <= 2, slope, .12)).requires_grad_()
    loss, stats = _place(phi)
    loss.backward()
    assert torch.isfinite(loss)
    assert phi.grad[..., 16].sum() > 0
    assert not phi.grad[..., :16].any() and not phi.grad[..., 17:].any()


def test_certified_spacing_and_orientation():
    sheets = _sheets((8., 16., 24.))
    x = torch.arange(32.) - 8
    correct, _ = _place(_volume(x / 8), sheets)
    sheets[1][1] *= -1  # Normal directions can differ across annotations.
    other_gauge, _ = _place(_volume(7. - x / 8), sheets)
    torch.testing.assert_close(correct, other_gauge)
    # Both fields cross integers at the labels, but the second skips a winding.
    skipped, _ = _place(_volume(x / 4), sheets)
    assert skipped > correct + 1.


def test_placement_assigns_one_integer_shift_per_crop():
    # In crop 0, independent rounding would give 3, 4 instead of the
    # certified two-turn gap. Crop 1 runs backwards and skips a winding.
    phase = torch.tensor([2.6, -1.8, 4.3, -3.8, 1.2, -2.8, 99.])[:, None].repeat(1, 16)
    cube = torch.tensor([0, 0, 0, 1, 1, 1, 0])
    ids = torch.tensor([0, -1, 2, 5, 0, 4, 1])
    valid = torch.ones_like(phase, dtype=torch.bool)
    valid[2, 8:] = False  # Equal sheet weights despite different sample counts.
    valid[6, 7:] = False  # Too few points to influence the shift.
    phase[~valid] = 1000.
    phase.requires_grad_()
    target, centers = losses._integer_targets(phase, valid, cube, ids, 2, placement=True)
    assert target[:, 0].tolist() == [2, -2, 4, -4, 1, -3, 0]
    assert not target.requires_grad and not centers[6].any()
    shifted, _ = losses._integer_targets(phase + 7, valid, cube, ids, 2, placement=True)
    torch.testing.assert_close(shifted[:6], target[:6] + 7)


def test_placement_uses_sheet_means_for_the_shared_shift():
    phase = torch.tensor([[.46] * 5 + [.66] * 3, [1.46] * 5 + [1.66] * 3])
    valid = torch.ones_like(phase, dtype=torch.bool)
    levels, _ = losses._integer_targets(
        phase, valid, torch.tensor([0, 0]), torch.tensor([0, 1]), 1, placement=True,
    )
    assert levels[:, 0].tolist() == [1, 2]


def test_folded_sheet_uses_one_integer_on_both_arms():
    signed = (torch.arange(32.) - 15.5).abs() - 1.5
    sheets = _sheets((14., 17.))
    sheets[-1][:] = 0
    phi = _volume(signed * .08)
    loss, _ = _place(phi, sheets)
    changed = phi.clone()
    changed[..., 17:] += .4
    after, _ = _place(changed, sheets)
    assert loss == 0 and after > 0


def test_directional_geometry_preserves_ramps_and_separates_bending():
    z, y, x = torch.meshgrid(*[torch.arange(32.)]*3, indexing="ij")
    affine = _volume((x + 2*y - z - 32.) / 32.)
    torch.testing.assert_close(_geometry(affine), torch.zeros(2), atol=1.e-6, rtol=0)
    # Mixed derivatives matter on oblique planes with varying spacing.
    q = x + y - 32.
    interp, bend = _geometry(_volume(q / 16. + q.square() / 2048.))
    assert interp > 0 and bend < 1.e-6
    # Fractional interpolation and stair steps agree at every integer.
    ramp = (x-16.) / 8.
    stairs = _volume(ramp - .12 * torch.sin(2 * torch.pi * ramp))
    interp, bend = _geometry(stairs)
    assert interp > .01 and bend < 1.e-6
    wobble = _volume(ramp + .04 * torch.cos(torch.pi * y)).requires_grad_()
    interp, bend = _geometry(wobble)
    assert interp < 1.e-6 and bend > .1
    bend.backward()
    assert torch.isfinite(wobble.grad).all() and (wobble.grad * (wobble.detach() - ramp)).sum() > 0
    # Identical shape at half the phase scale should have identical curvature here.
    torch.testing.assert_close(_geometry(wobble.detach() / 2)[1], bend)


def test_s_turn_and_reflection():
    _, y, x = torch.meshgrid(*[torch.arange(32.)]*3, indexing="ij")
    # A smooth S with a nonlinear tangent, sampled at exact surface locations.
    phi = _volume((x - 16. - 3.*torch.sin((y - 16.) * torch.pi / 8)) / 12.)
    sheets = _sheets()
    t = (sheets[0][..., 1] - 16.) * torch.pi / 8
    sheets[0][..., 2] += 3.*torch.sin(t)
    sheets[1][..., 1] = -3.*torch.pi/8 * torch.cos(t)
    good, stats = _place(phi, sheets)
    shifted, _ = _place(phi + .1, sheets)
    assert good < shifted
    torch.testing.assert_close(_geometry(phi), _geometry(-phi.transpose(2, 4)))


def test_masking_empty_crops_and_border():
    phi = _volume((torch.arange(32.) - 1.) / 10.).requires_grad_()
    sheets = _sheets((1.,))
    loss, stats = _place(phi, sheets)
    assert torch.isfinite(loss)
    empty = tuple(s[:0] for s in sheets)
    zero, _ = _place(phi, empty)
    ct = torch.zeros_like(phi[:, 0])
    total = zero + _geometry(phi, ct).sum()
    total.backward()
    assert total == 0 and phi.grad.abs().sum() == 0


@pytest.mark.parametrize("old_band,keep_q", [(True, True), (True, False), (False, False)])
def test_remove_auxiliary_heads_preserves_phase_ema_and_optimizer(old_band, keep_q):
    torch.manual_seed(13)
    kwargs = dict(init_backbone="none", single_phase_head=True, raw_single_phase=True)
    original = AtlasV9Model(**kwargs, predict_band=old_band).eval()
    optimizer = torch.optim.AdamW(original.parameter_groups())
    for i, param in enumerate(original.heads.parameters()):
        param.grad = torch.full_like(param, .1 * (i + 1))
    optimizer.step()
    ck = dict(model=original.state_dict(), ema_model=original.state_dict(), opt=optimizer.state_dict())
    new = AtlasV9Model(**kwargs, predict_band=False, predict_orientation=keep_q).eval()
    train._warm_start_from_ema(new, ck)
    train._drop_auxiliary_heads(ck, new)
    train._drop_auxiliary_heads(ck, new)  # Already migrated.
    new.load_state_dict(ck["model"], strict=True)
    assert ck["ema_model"].keys() == new.state_dict().keys()
    assert set(new.heads) == ({"Q", "phi_192"} if keep_q else {"phi_192"})
    new_opt = torch.optim.AdamW(new.parameter_groups())
    new_opt.load_state_dict(ck["opt"])
    assert len(new_opt.state) == len(list(new.heads.parameters()))
    for name, param in new.heads.named_parameters():
        old = original.heads.get_parameter(name)
        torch.testing.assert_close(new_opt.state[param], optimizer.state[old])
    ct = torch.randint(1, 255, (1, 32, 32, 32), dtype=torch.uint8)
    with torch.no_grad():
        out, ref = new(ct), original(ct)
        assert set(out) == ({"phi_192", "phi_96", "Q"} if keep_q else {"phi_192", "phi_96"})
        for key in out:
            torch.testing.assert_close(out[key], ref[key])


def test_phase_only_extraction_and_validation():
    phase = _volume((torch.arange(32.) - 8.) / 16.)
    meshes = infer_cube_all_windings(phi_192=phase)
    assert [w["k"] for w in meshes["windings"]] == [0, 1]
    for w in meshes["windings"]:
        assert "band_p" not in w
        assert abs(w["verts_zyx"][:, 2] - (8 + 16 * w["k"])).max() < 1.e-4
    with pytest.raises(ValueError, match="band"):
        infer_cube_all_windings(phi_96=F.avg_pool3d(phase, 2))
    pts, normals, valid, _, ids = _sheets((8., 24.))
    ct = torch.ones_like(phase[0, 0], dtype=torch.uint8)
    field = F.avg_pool3d(phase, 2)[0]
    target = torch.zeros(3, 32, 32, 32, dtype=torch.int8)
    target[2] = 127
    q = losses.normal_to_Q(target[None].float()/127.)[0]
    args = (q, field, None, None, ct, ct, ct * 255, target, pts, normals, valid, ids)
    vm = losses.evaluate_implicit_cube(None, *args, phi_192_single=phase[0])
    only = losses.evaluate_implicit_cube(None, None, field, None, None, ct, ct, ct * 255,
                                         None, pts, normals, valid, ids, phi_192_single=phase[0])
    assert "orient_deg_err" not in only and "deg=" not in train._validation_line("test", only, 0.)
    assert train.compute_best_selection_score(only) == train.compute_best_selection_score(vm)
    old = losses.evaluate_implicit_cube(phase[0].sigmoid(), *args, phi_192_single=phase[0])
    assert vm["extract_err"] == 0 and vm["orient_deg_err"] < .1
    assert not any(k.startswith(("band_", "masked_", "circ_R")) for k in vm)
    assert train.compute_best_selection_score(vm) == train.compute_best_selection_score(old)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_anchored_recall_tracks_signed_identity_and_unique_crossings(sign):
    pts, normals, valid, _, ids = _sheets((8., 16., 24.))
    ct = torch.ones(32, 32, 32, dtype=torch.uint8)

    def evaluate(profile, labels=ids):
        phase = _volume(5. + sign * profile)
        return losses.evaluate_implicit_cube(
            None, None, F.avg_pool3d(phase, 2)[0], None, None, ct, ct, ct * 255,
            None, pts, normals, valid, labels, phi_192_single=phase[0],
        )

    ramp = (torch.arange(32.) - 8.) / 8
    good = evaluate(ramp)
    assert good["cert_anchor_recall"] == good["cert_signed_acc"] == good["cert_all_ids"] == 1
    # Every annotation has an exact root, but an extra winding follows the first.
    skipped = evaluate(ramp + (torch.arange(32.) - 8).clamp(0., 8.) / 8)
    assert skipped["extract_recall"] == 1 and skipped["cert_all_ids"] == 0
    assert skipped["cert_anchor_recall"] <= skipped["cert_signed_acc"] == pytest.approx(1 / 3)
    folded = evaluate(1. - (ramp - 1.).abs())
    assert folded["wrap_count_exact_acc"] == pytest.approx(2 / 3)
    assert folded["cert_signed_acc"] == pytest.approx(1 / 3)
    duplicate = ramp.clone()
    duplicate[15], duplicate[17] = 1.125, .875
    repeated = evaluate(duplicate)
    assert repeated["cert_extract_recall"] == 1
    assert repeated["cert_anchor_recall"] == pytest.approx(2 / 3)
    assert train.compute_best_selection_score(good, train.ANCHORED_SELECTION) == 0
    assert train.compute_best_selection_score(skipped, train.ANCHORED_SELECTION) > 0
    with pytest.raises(ValueError, match="distinct certified"):
        train.compute_best_selection_score(evaluate(ramp, -torch.ones_like(ids)), train.ANCHORED_SELECTION)


def test_bilinear_lattice_respects_holes_jumps_and_crop():
    y, x = np.mgrid[:6, :9].astype(np.float32)
    xyz = np.stack((100 + x * 2, 200 + y * 2, 308 + x * y * .125), axis=-1)
    xyz[:, 7:, 0] += 8.  # Valid long edges stay in dense training only.
    valid = np.ones(x.shape, bool)
    valid[2, 2] = False
    low = np.array([300, 200, 100])
    cells = dataset.extract_valid_quads_zyx(xyz, valid, low, low + 32)["cell_rc"]
    cloud = dataset._dense_tifxyz_points(xyz, valid, cells, low, 32)
    assert len(cloud) == (5 * 8 - 4 - 5) * 4
    assert len(np.unique(cloud[:, :3], axis=0)) == len(cloud)
    z, y, x = cloud[:, :3].T
    assert not (((x >= 2) & (x < 6)) & ((y >= 2) & (y < 6))).any()
    assert not ((x >= 12) & (x < 22)).any()
    dense_cells = dataset.extract_valid_quads_zyx(xyz, valid, low, low + 32, jump=None)["cell_rc"]
    dense = dataset._dense_tifxyz_points(xyz, valid, dense_cells, low, 32)
    assert len(dense) == (5 * 8 - 4) * 4
    assert (dense[:, 2] == 17).any()
    assert not (((dense[:, 2] >= 2) & (dense[:, 2] < 6)) & ((dense[:, 1] >= 2) & (dense[:, 1] < 6))).any()
    np.testing.assert_allclose(z[(x == 1) & (y == 1)], [8.03125])
    np.testing.assert_allclose(np.linalg.norm(cloud[:, 3:], axis=1), 1, atol=1.e-6)
    cropped = dataset._dense_tifxyz_points(xyz, valid, cells, low, 12)
    np.testing.assert_array_equal(cropped, cloud[(cloud[:, :3] <= 11).all(1)])
    assert not dataset.AtlasV9Dataset({"scrolls": [], "val_windows": []}, "val",
                                      dense_placement=True).dense_placement


def test_dense_graph_keeps_secondary_component_and_excludes_validation(tmp_path):
    def edge(i, j):
        return [dict(p_a=a, p_b=b, dir_a=d, dir_b=d, c_strict=1, c_loose=1)
                for a, b, d in [(i, j, 1), (j, i, -1)]] * 30

    observations = {"train_windows:0": edge(1, 2) + edge(3, 4),
                    "val_highz_pool:0": edge(2, 3), "val_tile_pool:0": edge(4, 5)}
    present = [dict(split_key="train_windows", win_idx=0, patches=[1, 2, 3, 4])]
    (tmp_path / "obs_rank00.json").write_text(json.dumps(
        dict(obs_by_group=observations, present_by_window=present)))
    index = dict(scrolls=[{}], train_windows=[dict(scroll_idx=0)], val_highz_pool=[], val_tile_pool=[])
    args = SimpleNamespace(min_rays=24, min_consensus=.85, max_val_windows=1,
                           highz_val_frac=.8, out_index=tmp_path / "index.json")
    certify_wrap_ids._merge_certification_shards(index, tmp_path, args)
    graph = json.loads(args.out_index.read_text())["train_patch_graph"]["0"]
    assert set(graph) == {"1", "2", "3", "4"}
    assert graph["1"][0] == graph["2"][0] != graph["3"][0] == graph["4"][0]
    assert len(index["train_windows"][0]["wrap_ids"]) == 2


def test_certified_window_sampling_uses_distinct_ids_and_resumes():
    pair = dict(scroll_idx=0, n_patches=2, wrap_ids={"0": 5, "1": 8})
    same = dict(scroll_idx=0, n_patches=3, wrap_ids={"0": 5, "1": 5, "2": -1})
    single = dict(scroll_idx=1, n_patches=1)
    data = dict(scrolls=[dict(patches=[]), dict(patches=[])],
                train_windows=[same, single, pair], val_windows=[single, pair])

    def draw(prob, count, offset=0, index=data):
        ds = dataset.AtlasV9Dataset(index, "train", certified_window_prob=prob, sample_offset=offset,
                                    multi_sheet_prob=1., jitter_vx=0)
        return [ds._sample_train_window(ds._sample_rng(i)) for i in range(count)]

    assert draw(1., 10) == [pair] * 10
    assert all(w != pair for w in draw(0., 20))
    assert draw(1., 3, index={**data, "train_windows": [single]}) == [single] * 3
    assert draw(0., 3, index={**data, "train_windows": [pair]}) == [pair] * 3
    assert all(w != single for w in draw(None, 20))
    draws = draw(.7, 100)
    assert all(w in draws for w in data["train_windows"])
    assert draws[37:] == draw(.7, 63, offset=37)
    val = dataset.AtlasV9Dataset(data, "val", certified_window_prob=1.)
    assert val.windows == [single, pair] and val.jitter_vx == 0


def _targets(phases, labels):
    return losses._dense_placement_targets([torch.full((8,), x) for x in phases], labels)


def test_dense_components_have_independent_directions_and_offsets():
    labels = [(7, 9), (7, 11), (4, 9), (4, 10), None]
    levels, assigned, inferred = _targets([2.1, 4.1, -3.9, -4.9, 1.1], labels)
    assert levels.tolist() == [2, 4, -4, -5, 1]
    assert assigned.all() and inferred.tolist() == [False] * 4 + [True]
    # Each group accepts the relative phase within tolerance, but rounds
    # the shared fractional offset differently. No consensus across groups.
    _, assigned, _ = _targets([2.45, 4.45, -3.45, -4.45, 1.5], labels)
    assert assigned.tolist() == [True] * 4 + [False]


def test_dense_relative_votes_need_two_distinct_references_and_do_not_chain():
    # The common bias puts sheet 2 above a half-integer. Relative votes
    # round down, while independent rounding would move it to level 4.
    labels = [(5, 0), (5, 1), None, (8, 7)]
    levels, assigned, inferred = _targets([.40, 1.40, 3.57, 4.62], labels)
    assert assigned.tolist() == [True, True, True, False]
    assert inferred.tolist() == [False, False, True, False]
    torch.testing.assert_close(levels, torch.tensor([0., 1., 3., 4.62]))
    # One close anchor cannot override the other anchor's residual.
    assert not _targets([.40, 1.30, 3.51], labels[:3])[1][-1]
    # A certified zero gap constrains the two sheets but supplies one ID.
    assert _targets([.1, .1, 2.1], [(2, 1), (2, 1), None])[1].tolist() == [True, True, False]
    assert not _targets([.1, 1.1, 2.1], [(2, 1), (8, 2), None])[1].any()
    assert _targets([1.7], [None])[0].item() == 2


@pytest.mark.parametrize("sign", [-1., 1.])
def test_interval_uses_fitted_levels_and_leaves_fractional_values_free(sign):
    pts = _sheets((8., 24.))[0].flatten(0, 1)
    samples = torch.tensor([[16., 16., x, 0., 1., (x - 8) / 16] for x in range(10, 23, 2)])
    x = (torch.arange(32.) - 8) / 16
    x[10:23:2] = torch.tensor([-.2, 0., .15, .6, .8, 1., 1.2])
    phi = _volume(5. + sign * x).requires_grad_()
    placement, interval, m = losses.dense_placement_loss(
        phi, pts, [[8, 8]], [[(3, 8), (3, 9)]], [samples], areas=[[1., 4.]],
    )
    assert placement == 0
    assert interval.item() == pytest.approx(2 * (.225**2 + .05**2) / 7, abs=1.e-7)
    assert m["interval_violation"].item() == pytest.approx(4 / 7)
    grad, = torch.autograd.grad(interval, phi)
    dx = grad[0, 0, 16, 16] * sign
    assert dx[10] < 0 and dx[12] < 0 and dx[20] > 0 and dx[22] > 0
    assert not dx[13:20].any() and dx[8] == dx[24] == 0


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("width", [8, 16])
def test_linear_gap_targets_use_directed_fraction_and_shared_levels(sign, width):
    a = 8
    pts = _sheets((a, a + width))[0].flatten(0, 1)
    samples = torch.tensor([[16., 16., a + t * width, 0., 1., t] for t in (.25, .5, .75)])

    def evaluate(x, gap):
        phi = _volume(x).requires_grad_()
        placement, loss, metrics = losses.dense_placement_loss(
            phi, pts, [[8, 8]], [[(3, 8), (3, 9)]], [gap], areas=[[1., 4.]], interval_mode="linear",
        )
        assert placement == 0
        grad, = torch.autograd.grad(loss, phi)
        return loss.detach(), metrics, grad

    ramp = -3. + sign * (torch.arange(32.) - a) / width
    loss, metrics, grad = evaluate(ramp, samples)
    assert loss == metrics["interval_mae"] == 0 and not grad.any()
    # The wrong fraction can still lie well inside the old bounds.
    ramp[a + width // 4] += sign * .25
    loss, metrics, grad = evaluate(ramp, samples)
    assert loss == pytest.approx((.25 - .05) / 3)
    assert metrics["interval_violation"] == 0
    assert metrics["interval_mae"] == pytest.approx(.25 / 3)
    assert grad.count_nonzero() == 1 and grad[0, 0, 16, 16, a + width // 4] * sign > 0
    reverse = samples.clone()
    reverse[:, 3:5] = samples[:, [4, 3]]
    reverse[:, 5] = 1. - samples[:, 5]
    torch.testing.assert_close(evaluate(ramp, reverse)[2], grad)
    ramp[a + width // 4] += sign * .75
    assert evaluate(ramp, samples)[0] == pytest.approx(.95 / 3)


def test_linear_gap_ignores_empty_crops_and_weights_labeled_crops_equally():
    phi = _volume((torch.arange(32.) - 8) / 16).repeat(3, 1, 1, 1, 1)
    phi[0, :, :, :, 16] += .25
    phi[1, :, :, :, 16] += .5
    phi.requires_grad_()
    pts = _sheets((8., 24.))[0].flatten(0, 1).repeat(3, 1)
    mid = torch.tensor([[16., 16., 16., 0., 1., .5]])
    _, loss, m = losses.dense_placement_loss(
        phi, pts, [[8, 8]] * 3, [[(0, 1), (0, 2)]] * 3,
        [mid, mid.repeat(3, 1), mid[:0]], areas=[[1., 1.]] * 3, interval_mode="linear",
    )
    assert loss.item() == pytest.approx((.20 + .45) / 2)
    assert m["interval_mae"] == pytest.approx((.25 + .5 * 3) / 4)
    assert m["interval_crop_fraction"] == pytest.approx(2/3)
    loss.backward()
    assert not phi.grad[2].any()


def test_interval_builder_rejects_obstructions_gaps_and_unrelated_components():
    from vesuvius.neural_tracing.winding_models.atlas_surface.test_atlas_v9 import _make_plane_patch_record

    ct = np.full((48,) * 3, 120, np.uint8)

    def plane(z, label, count=16):
        patch = _make_plane_patch_record(z, 4., 44., 4., 44., step=2.)
        patch.update(graph_label=label, area_in=1600.,
                     dense_points=np.zeros((count, 6), np.float32))
        return patch

    def gaps(*records):
        return dataset.build_v9_crop_targets(ct, list(records), points_per_sheet=16)["intervals"]

    a, b = plane(10., (3, 3)), plane(30., (3, 4))
    # A skipped sliver must not shift the packed IDs. Window IDs are absent.
    cloud = gaps(plane(4., None, 4), a, b)
    assert len(cloud) > 0
    assert (cloud[:, 3:5] == [0, 1]).all()
    assert cloud[:, 0].min() == pytest.approx(11.) and cloud[:, 0].max() == pytest.approx(29.)
    np.testing.assert_allclose(cloud[:, 5], (cloud[:, 0] - 10.) / 20., atol=1.e-6)
    assert not len(gaps(a, plane(30., (3, 5))))
    assert not len(gaps(a, plane(30., (4, 4))))
    assert not len(gaps(a, plane(30., None)))
    assert not len(gaps(a, plane(30., (3, 4), 4)))
    assert not len(gaps(a, plane(20., None), b))
    ct[20] = 0
    assert not len(gaps(a, b))


def test_intervals_reject_returning_arm_and_ambiguous_voxels():
    # d1 sees a returning arm even when d2 has no separate sheet there.
    a = np.array([[2., 8., 8.]], np.float32)
    b = np.array([[14., 8., 8.]], np.float32)
    n = np.array([[1., 0., 0.]], np.float32)
    ct = np.ones((16,) * 3, np.uint8)
    z = np.arange(16.)[:, None, None]
    d1 = np.broadcast_to(np.minimum(abs(z - 2), abs(z - 14)), ct.shape)
    d2 = np.full_like(d1, np.inf)
    clean = dataset._interval_samples(a, b, n, -n, (0, 1), ct, d1, d2)
    assert len(clean) == 11
    np.testing.assert_allclose(clean[:, 5], np.arange(1, 12) / 12, atol=1.e-6)
    folded = np.minimum(d1, abs(z - 6))
    assert not len(dataset._interval_samples(a, b, n, n, (0, 1), ct, folded, d2))
    other = clean.copy()
    other[:, 3:5] = [2, 3]
    assert not len(dataset._unique_interval_samples([clean, other], 16))
    assert len(dataset._unique_interval_samples([clean, clean], 16)) == 11


def test_geometry_only_sheets_ignore_each_sheet_shift_but_penalize_wobble():
    pts = _sheets((8., 24.))[0]
    _, y, x = torch.meshgrid(*([torch.arange(32.)] * 3), indexing="ij")

    def evaluate(shift):
        phi = (x / 12 + (y == 12) * .14 + (x < 16) * shift)[None, None].requires_grad_()
        value, gap, metrics = losses.dense_placement_loss(
            phi, pts.flatten(0, 1),
            [[8, 8]], [[None, None]], [torch.empty(0, 6)], areas=[[1., 4.]],
        )
        assert metrics["integer_sheet_fraction"] == metrics["phase_integer_mae"] == gap == 0
        grad, = torch.autograd.grad(value, phi)
        for side in grad.chunk(2, dim=-1):
            assert side.abs().max() > .001
            assert side.sum().abs() < 1.e-5
        return value, grad

    torch.testing.assert_close(evaluate(.37), evaluate(0.), rtol=1.e-4, atol=1.e-6)


def test_dense_integer_metrics_ignore_shape_only_sheets_and_crops():
    # In crop 0 both anchors miss by two voxels. The third sheet has a
    # half-turn disagreement and would look perfect against its own mean.
    phi = _volume((torch.arange(32.) - 6.) / 10.).repeat(2, 1, 1, 1, 1)
    pts = _sheets((8., 18., 23., 8., 18.))[0]
    groups = [[(3, 0), (3, 1), None], [None, None]]
    _, _, metrics = losses.dense_placement_loss(
        phi, pts.flatten(0, 1),
        [[8, 8, 8], [8, 8]], groups, [torch.empty(0, 6)] * 2,
        areas=[[1., 4., 9.], [4., 1.]],
    )
    assert metrics["integer_sheet_fraction"].item() == pytest.approx(2 / 5)
    assert metrics["phase_integer_mae"].item() == pytest.approx(.2)


def test_dense_area_weighting_respects_crop_boundaries_and_gradients():
    phi = _volume((torch.arange(32.) - 8.) / 12.).repeat(2, 1, 1, 1, 1).requires_grad_()
    pts = _sheets((8., 22., 9.))[0]

    # The target integers for these sheets are 0, 1 and 0 both separately
    # and jointly. Equal point counts with areas 1:9 must contribute 1:3.
    individual = []
    for j, i in enumerate([0, 0, 1]):
        loss, _, _ = losses.dense_placement_loss(
            phi[i:i+1], pts[j], [[8]], [[None]], [torch.empty(0, 6)], areas=[[1.]],
        )
        individual.append(loss)
    expected = ((individual[0] + 3 * individual[1]) / 4 + individual[2]) / 2
    expected_grad, = torch.autograd.grad(expected, phi)
    for areas in ([[1., 9.], [100.]], [[4., 36.], [1.]]):
        actual, _, _ = losses.dense_placement_loss(
            phi, pts.flatten(0, 1), [[8, 8], [8]],
            [[(0, 0), (0, 1)], [None]], [torch.empty(0, 6)] * 2, areas=areas,
        )
        torch.testing.assert_close(actual, expected)
        grad, = torch.autograd.grad(actual, phi)
        torch.testing.assert_close(grad, expected_grad)


def test_dense_placement_matches_sparse_equal_areas():
    # Two certified sheets in crop 0, one uncertified sheet in crop 1.
    z, y, x = torch.meshgrid(*([torch.arange(32.)] * 3), indexing="ij")
    phi = torch.stack(((x - 8.) / 12. + .05 * (y - 7), (16.4 - x) / 11.))[:, None].requires_grad_()
    pts = torch.full((3, 19, 3), 16.)
    pts[:, :, 1] = torch.arange(19.) + 1
    pts[:, :, 2] = torch.tensor([8.2, 20., 16.])[:, None]
    lengths = [[19, 8], [15]]
    valid = torch.arange(19)[None] < torch.tensor([19, 8, 15])[:, None]
    ids = torch.tensor([0, 1, -1])
    reference, stats = losses.phase_placement_loss(phi, pts, valid, torch.tensor([0, 0, 1]), ids)
    expected, = torch.autograd.grad(reference, phi)
    actual, interval, metrics = losses.dense_placement_loss(
        phi, pts[valid], lengths, [[(0, 0), (0, 1)], [None]], [torch.empty(0, 6)] * 2,
        areas=[[1., 1.], [9.]],
    )
    torch.testing.assert_close(actual, reference)
    assert metrics["integer_sheet_fraction"] == 1
    assert metrics["inferred_sheet_fraction"] == interval == 0
    torch.testing.assert_close(metrics["phase_integer_mae"], stats["phase_integer_mae"])
    grad, = torch.autograd.grad(actual, phi)
    torch.testing.assert_close(grad, expected, atol=1.e-6, rtol=1.e-5)


@pytest.mark.parametrize("keep_q", [True, False])
def test_placement_training_step(tmp_path, keep_q):
    cfg = json.loads((Path(__file__).parent / "configs/atlas_joint_192_placement.json").read_text())
    assert not cfg["predict_orientation"] and not cfg["orient_loss_weight"]
    assert cfg["dense_placement"]
    assert cfg["phase_interval_mode"] == "linear"
    assert train.load_v9_config(None)["phase_interval_mode"] == "bounds"
    assert cfg["phase_head_width"] == 120 and train.load_v9_config(None)["phase_head_width"] == 0
    assert not cfg["resume"] and "phase_teacher_checkpoint" not in cfg
    assert cfg["warm_start"].endswith("/atlas_joint_192_distill/ckpt_001500.pt")
    assert cfg["jitter_vx"] == 0 and cfg["certified_window_prob"] == .70
    if keep_q:
        cfg.update(predict_orientation=True, orient_loss_weight=2.)
    path = tmp_path / "cfg.json"
    cfg["warm_start"] = str(path)
    path.write_text(json.dumps(cfg))
    resolved = train.load_v9_config(path)
    assert resolved["raw_single_phase"] and not train.load_v9_config(None)["raw_single_phase"]
    assert not resolved["predict_band"] and train.load_v9_config(None)["predict_band"]
    phi = _volume((torch.arange(32.) - 16.5) / 8.).requires_grad_()
    ct = torch.ones_like(phi[:, 0], dtype=torch.uint8)
    normals = torch.zeros(1, 3, 32, 32, 32, dtype=torch.int8)
    normals[:, 2] = 127
    pts, _, valid, _, _ = _sheets((16., 24.))
    batch = dict(ct=ct, code=ct, target_normal=normals,
                 dense_points=pts[valid], intervals=[torch.tensor([[16., 16., 16.5, 0., 1., .0625]])],
                 dense_lengths=[[8, 8]], dense_groups=[[(0, 0), (0, 1)]], dense_areas=[[64., 64.]])
    out = dict(phi_192=phi)
    if keep_q:
        out["Q"] = torch.zeros(1, 5, 32, 32, 32, requires_grad=True)
    else:
        del batch["target_normal"]
    total, stats = train._V9TrainStepModule(lambda _: out)(
        batch, torch.device("cpu"), resolved, band_guided_scale=1., mv_scale=1., ema_model=None)
    assert not {"band_loss", "phase_gt_loss", "phase_localization_loss", "cross_center", "phase_d2_loss"} & stats.keys()
    assert stats["interval_loss"] == pytest.approx(.5 * .0625**2 / .1)
    assert stats["interval_mae"] == pytest.approx(.0625)
    expected = (resolved["phase_placement_weight"] * stats["phase_placement_loss"]
                + resolved["phase_interval_weight"] * stats["interval_loss"]
                + resolved["phase_interpolation_weight"] * stats["interpolation_loss"]
                + resolved["phase_surface_weight"] * stats["surface_loss"]
                + resolved["orient_loss_weight"] * stats.get("orient_loss", 0.))
    torch.testing.assert_close(total, expected)
    total.backward()
    assert phi.grad.sum() < 0
    assert ("orient_loss" in stats) == keep_q
    if keep_q:
        assert out["Q"].grad.norm() > 0
    for bad in (dict(phase_crossing_weight=1.), dict(phase_surface_weight=-1.),
                dict(phase_interval_weight=-1.), dict(dense_placement=False),
                dict(phase_interval_mode="other"), dict(phase_interval_mode=True),
                dict(phase_head_width=-1), dict(phase_head_width=True), dict(phase_head_width=2.5),
                dict(fp32_block_192_second="false"),
                dict(dense_placement="false"), dict(certified_window_prob=1.01),
                dict(certified_window_prob=-.01), dict(certified_window_prob=True),
                dict(predict_orientation=False, orient_loss_weight=1.), dict(predict_orientation="false"),
                dict(predict_band="false"), dict(raw_single_phase=False), dict(band_loss_weight=1.),
                dict(single_phase_head=False), dict(raw_single_phase="false")):
        path.write_text(json.dumps({**cfg, **bad}))
        with pytest.raises(ValueError):
            train.load_v9_config(path)
