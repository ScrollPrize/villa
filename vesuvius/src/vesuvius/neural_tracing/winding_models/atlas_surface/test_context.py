"""Regression tests for fine Atlas targets with double-field CT context."""
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from vc_reader.reader import ZarrWriter, create_group, write_pyramid

from . import context_metrics, dataset, losses_v15, train
from .model import apply_oh_to_vol
from .test_atlas_v15 import _holdout_dataset, _planes


def _aug_config():
    return json.loads((Path(__file__).parent / "configs/atlas30k_context.json").read_text())["native_ct_aug"]


def test_context_center_augmentation_and_split(monkeypatch, tmp_path):
    ds = _holdout_dataset(monkeypatch, [], jitter_vx=9, context_2x=True)
    coarse = np.random.default_rng(10).integers(1, 255, size=(48,)*3, dtype=np.uint8)
    path = tmp_path / "ct.zarr"
    create_group(path, version=2)
    writer = ZarrWriter.create(path / "0", shape=(96,)*3, chunks=(32,)*3, dtype="uint8", version=2)
    writer[:] = coarse.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    ds.scrolls[0]["volume"] = str(path)
    ds._volumes.clear()
    with pytest.raises(ValueError, match="Precompute"):
        ds._get_volume(0)
    write_pyramid(path, levels=1, reduction="mean", threads=1)
    ds._get_volume(0)
    edge = ds._read_context(0, np.zeros(3, dtype=np.int64))
    assert not edge[:8].any()
    np.testing.assert_array_equal(edge[8:, 8:, 8:], coarse[:24, :24, :24])
    batch = dataset.collate_v9_batch([ds[i] for i in range(4)])
    assert not (batch["low_xyz"] % 2).any()
    # Aligned even origins and O_h transforms keep each center block inside the same fine pair.
    assert torch.equal(batch["context_ct"][:, 8:24, 8:24, 8:24], batch["ct"][:, ::2, ::2, ::2])
    assert torch.equal(train._context_kwargs(batch, "cpu", [3, 1])["context_ct"], batch["context_ct"][[3, 1]])
    # The worker samples exactly the same labels and orientation, even on resume.
    native = dataset.AtlasV9Dataset(
        dict(scrolls=ds.scrolls, train_windows=ds.windows), "train", side=32, batch_size=1,
        context_2x=True, defer_ct_aug=True, jitter_vx=9, multiview_every_n_batches=0, sample_offset=2)
    monkeypatch.setattr(native, "_get_surface", ds._get_surface)
    monkeypatch.setattr(dataset, "apply_nonlinear_ct_aug", lambda *_: pytest.fail("double augmentation"))
    item = native[0]
    native.sample_offset = 0
    assert item["ct_aug_plan"] == native[2]["ct_aug_plan"]
    reference = dataset.collate_v9_batch([ds[2]])
    deferred = dataset.collate_v9_batch([item])
    train.NativeCTAugment({"Gamma": {"gamma": 1., "p": 0.}})(deferred, "cpu")
    for key in ("ct", "context_ct", "code", "target_band", "target_normal", "sheet_pts_zyx", "sheet_normals"):
        assert torch.equal(deferred[key], reference[key]), key
    low = np.array([32, 32, 32])
    ds.holdout_boxes[0] = np.array([[[65, 30, 30], [70, 40, 40]]])
    assert not len(ds._in_holdout(0, low))
    with pytest.raises(RuntimeError, match="held-out context"):
        ds._read_context(0, low)
    ds.holdout_boxes[0] = np.empty((0, 2, 3))
    ds.z_cuts[0] = 79
    assert not ds._context_allowed(0, low)
    ds.z_cuts[0] = 80
    assert ds._context_allowed(0, low)


def test_native_ct_orientation_and_support():
    raw = torch.arange(8**3).reshape(8, 8, 8).byte()
    plans = [(flips, perm, [1, 2]) for flips in itertools.product((False, True), repeat=3)
             for perm in itertools.permutations(range(3))]
    ct = raw.expand(len(plans), -1, -1, -1)
    batch = dict(ct=ct, context_ct=ct, ct_aug_plan=plans)
    train.NativeCTAugment({"GaussianBlur": {"p": 0.}})(batch, "cpu")
    for i, (flips, perm, _) in enumerate(plans):
        expected = dataset.apply_oh_np_vol(raw.numpy(), flips, perm)
        np.testing.assert_array_equal(batch["ct"][i].numpy(), expected)
    assert torch.equal(batch["ct"], batch["context_ct"])
    # Normalized blur must not darken the edge against padding.
    ct = torch.zeros((1, 16, 16, 16), dtype=torch.uint8)
    ct[:, 4:12, :, :] = 125
    batch = dict(ct=ct, context_ct=ct, ct_aug_plan=[plans[0]])
    train.NativeCTAugment({"GaussianBlur": {"p": 1., "sigma": .65}})(batch, "cpu")
    assert torch.equal(batch["ct"], ct)


@pytest.mark.parametrize("axis,high", list(itertools.product(range(3), (False, True))))
def test_face_consistency_world_coordinates_and_gradients(axis, high):
    # Unique world-space samples catch an off-by-one or an inadvertent reflection.
    raw = torch.rand((64,)*3, generator=torch.Generator().manual_seed(42))
    view = dict(axis=axis, high=high, student_orientation=((True, False, True), (2, 0, 1)),
                teacher_orientation=((False, True, False), (1, 2, 0)))
    other = [slice(16, 48)] * 3
    other[axis] = slice(32, 64) if high else slice(0, 32)
    student = apply_oh_to_vol(raw[16:48, 16:48, 16:48], *view["student_orientation"])[None, None]
    teacher = apply_oh_to_vol(2 - raw[tuple(other)], *view["teacher_orientation"])[None, None]
    view.update(ct=torch.ones_like(teacher[:, 0]), context_ct=torch.ones_like(teacher[:, 0]))

    class Teacher(torch.nn.Module):
        def forward(self, ct, context_ct):
            assert not torch.is_grad_enabled() and context_ct is view["context_ct"]
            return dict(phi_192=teacher, band=torch.zeros_like(teacher))

    target = losses_v15.face_target(Teacher().eval(), view)
    ct = torch.ones_like(student[:, 0])
    assert losses_v15.face_consistency_loss(student, ct, view, target) < 2.e-6
    coarse = torch.zeros((1, 1, 16, 16, 16), requires_grad=True)
    _, count = losses_v15.face_consistency_losses(student, ct, view, target, global_phi=coarse)
    assert count < 2.e-6  # Teacher sign and offset differ, but the relative turns agree.
    slip = torch.zeros_like(raw[16:48, 16:48, 16:48])
    slip.narrow((axis + 1) % 3, 16, 16).fill_(1.)
    slipped = (student + apply_oh_to_vol(slip, *view["student_orientation"])).requires_grad_()
    position, count = losses_v15.face_consistency_losses(slipped, ct, view, target, global_phi=coarse)
    assert position < 2.e-6 and count > .1
    assert torch.autograd.grad(position, coarse, allow_unused=True) == (None,)
    count.backward()
    for grad in (slipped.grad, coarse.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert losses_v15.face_consistency_losses(slipped, ct * 0, view, target, global_phi=coarse)[1] == 0
    shifted = (student + .2).requires_grad_()
    assert losses_v15.face_consistency_loss(shifted, ct * 0, view, target) == 0
    loss = losses_v15.face_consistency_loss(shifted, ct, view, target)
    loss.backward()
    assert loss > .1 and torch.isfinite(shifted.grad).all()
    assert (shifted.grad != 0).sum() == 4 * 28 * 28
    view["ct"].zero_()
    assert losses_v15.face_consistency_loss(shifted, ct, view, losses_v15.face_target(Teacher().eval(), view)) == 0


def test_face_count_pair_weights_and_replay():
    student = torch.tensor([0., 1., 2., 4.], requires_grad=True)
    teacher = torch.tensor([5., 4., 3., 2.], requires_grad=True)
    weights = torch.tensor([1., .5, .25, 1.], requires_grad=True)
    state = torch.random.get_rng_state()
    loss = losses_v15.face_count_loss(student, teacher, weights)
    assert torch.equal(state, torch.random.get_rng_state())
    p = losses_v15._face_partners(4, student.device)
    assert torch.equal(p.sort().values, torch.arange(4)) and (p != torch.arange(4)).all()
    w = weights * weights[p]
    # Exactly one turn of error for every pair straddling the last endpoint.
    assert torch.allclose(loss, (w[3] + w[p == 3].sum()) / w.sum().clamp_min(1.))
    loss.backward()
    assert student.grad[3] > 0 and teacher.grad is None and weights.grad is None
    masked = weights.detach().clone()
    masked[-1] = 0
    assert losses_v15.face_count_loss(student, teacher, masked) == 0
    assert losses_v15.face_count_loss(teacher, student, weights) == loss


def test_context_label_components_sampling_and_gradients(monkeypatch):
    patches = [dict(path=str(i), bbox_min=[0]*3, bbox_max=[191]*3, held_out=i == 5) for i in range(6)]
    scrolls = [dict(scroll="test", patches=patches, holdout_boxes=[], z_cut=192)]
    windows = [dict(scroll_idx=0, low_xyz=[64]*3, n_patches=2, wrap_ids=ids) for ids in (
        {"0": 0, "1": 2}, {"1": 0, "2": 3}, {"3": 0, "4": 1, "5": 9})]
    index = dict(scrolls=scrolls, train_windows=windows)
    ds = dataset.AtlasV9Dataset(index, "train", side=64, context_2x=True, context_labels=True,
                                multiview_every_n_batches=0)
    g = ds.context_labels[0]
    assert g[2] == (0, 5) and g[3][0] != g[2][0] and 5 not in g
    with pytest.raises(ValueError, match="Inconsistent"):
        dataset.context_wrap_components(scrolls, windows + [dict(scroll_idx=0, wrap_ids={"0": 0, "2": 6})])

    def surface(path):
        assert int(path) not in (4, 5)
        y, x = np.mgrid[78:86, 85:93]
        z = 32 + 20 + [0, 2, 5, 0][int(path)] * 16
        return np.stack((x, y, np.full_like(x, z)), -1).astype("f"), np.ones_like(x, bool)

    monkeypatch.setattr(ds, "_get_surface", surface)
    orient = ((True, False, False), (2, 0, 1))
    ctx = np.ones((64,) * 3, np.uint8)
    pairs = ds._context_pairs(2, 0, np.array([64]*3), ctx, orient, {4})
    assert pairs[:, 6].max() == 5
    ds.sample_offset = 2
    assert torch.equal(ds._context_pairs(0, 0, np.array([64]*3), ctx, orient, {4}), pairs)
    # The native Z axis was flipped then moved to Y. The two outer labels are outside the fine crop.
    field = ((127 - (torch.arange(4)*32 + 15.5)) / 16).view(1, 1, 1, 4, 1).expand(1, 1, 4, 4, 4)
    loss, coverage = losses_v15.context_label_loss(field, pairs[None], 64)
    assert coverage == 1 and loss < 1e-6
    scale = torch.tensor(.5, requires_grad=True)
    loss, _ = losses_v15.context_label_loss(field * scale, pairs[None], 64)
    loss.backward()
    assert loss > 0 and scale.grad < 0
    blank = ds._context_pairs(0, 0, np.array([64]*3), ctx * 0, orient, {4})
    assert losses_v15.context_label_loss(field, blank[None], 64) == (0, 0)


@pytest.mark.parametrize("shifts", [(1, 0, 0), (0, -1, 1), (-1, 1, -1), (1, -1, 1)])
def test_directed_context_loss_and_diagonal_overlap(shifts):
    axis = next(i for i, d in enumerate(shifts) if d)
    view = dict(axis=axis, high=shifts[axis] > 0, shifts=shifts,
                student_orientation=((True, False, True), (2, 0, 1)),
                teacher_orientation=((False, True, False), (1, 2, 0)))
    v = torch.rand((128,)*3, generator=torch.Generator().manual_seed(6))
    lo = [32 + 32 * d for d in shifts]
    inner = v[32:96, 32:96, 32:96]
    other = v[tuple(slice(i, i+64) for i in lo)]
    a = losses_v15._face_slice(apply_oh_to_vol(inner, *view["student_orientation"]), view, teacher=False)
    b = losses_v15._face_slice(apply_oh_to_vol(other, *view["teacher_orientation"]), view, teacher=True)
    assert a.numel() and torch.equal(a, b)
    def field(z, y, x):
        return (z[:, None, None] + 2*y[None, :, None] - 3*x[None, None, :]) / 16
    coarse = field(*([torch.arange(4)*32+16.]*3))
    fine = field(*[torch.arange(8)*8 + 4. + i for i in lo])
    student = apply_oh_to_vol(coarse, *view["student_orientation"])[None, None]
    teacher = apply_oh_to_vol(7 - fine, *view["teacher_orientation"])
    def losses(scale):
        return losses_v15.context_winding_losses(student * scale, torch.ones_like(inner)[None], view,
                                                 (teacher, torch.ones_like(teacher)), directional=True)
    loss, (direct, pred, ref) = losses(1.)
    assert loss < 1e-6 and direct < 1e-6 and pred == ref and pred > 0
    scale = torch.tensor(.5, requires_grad=True)
    _, (direct, pred, ref) = losses(scale)
    direct.backward()
    assert scale.grad < 0 and pred == ref * .5
    assert losses(0.)[1][0] > 0


def test_context_label_resume(tmp_path):
    configs = Path(__file__).parent / "configs"
    old = json.loads((configs / "atlas30k_face_34k.json").read_text())
    new = json.loads((configs / "atlas30k_face_34k_labels.json").read_text())
    assert new["resume"] == old["out"] + "/ckpt_026000.pt"
    assert all(new[k] == v for k, v in old.items() if k != "resume")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(dict(new, resume="")))
    cfg = train.load_v9_config(path)
    assert not cfg["resume_reset_opt"] and not cfg["resume_reset_best"]
    assert train.compute_ramp_scale(26250, cfg["context_supervision_start_step"],
                                    cfg["context_supervision_ramp_steps"]) == .5
    path.write_text(json.dumps(dict(new, resume="", face_diagonal_prob=1.1)))
    with pytest.raises(ValueError, match="face_diagonal_prob"):
        train.load_v9_config(path)


def test_face_count_resume_config(tmp_path):
    configs = Path(__file__).parent / "configs"
    old = json.loads((configs / "atlas30k_face_30k_w05.json").read_text())
    new = json.loads((configs / "atlas30k_face_30k_count.json").read_text())
    assert new == dict(old, resume=old["out"] + "/last.pt", face_count_weight=.1)
    path = tmp_path / "config.json"

    def load(cfg, **changes):
        path.write_text(json.dumps(dict(cfg, resume="", **changes)))
        return train.load_v9_config(path)

    assert load(old)["face_count_weight"] == 0.
    assert load(new)["face_count_weight"] == .1
    with pytest.raises(ValueError, match="face_count_weight"):
        load(new, face_count_weight=-1.)
    with pytest.raises(ValueError, match="native_ct_aug"):
        load(new, face_consistency_weight=0., native_ct_aug=None)


def test_34k_continuation():
    configs = Path(__file__).parent / "configs"
    old = json.loads((configs / "atlas30k_face_30k_w05.json").read_text())
    new = json.loads((configs / "atlas30k_face_34k.json").read_text())
    assert new["resume"] == old["out"] + "/ckpt_024000.pt"
    assert new["out"] != old["out"] and new["steps"] == 34000
    assert new["face_consistency_weight"] == .5
    assert new["face_count_weight"] == new["context_winding_weight"] == .1
    assert all(new[k] == v for k, v in old.items() if k not in {"out", "resume", "steps", "lr_decay_steps"})

    def scale(cfg, step):
        return train.compute_lr_scales(step, cfg["steps"], schedule=cfg["lr_schedule"],
                                       decay_steps=cfg["lr_decay_steps"], decay_power=cfg["lr_decay_power"])

    assert scale(new, 24000) == scale(old, 24000)
    assert scale(new, 34000) == (.05, .05)
    assert all(a < b for a, b in zip(scale(new, 24001), scale(new, 24000)))
    for step, expected in [(24000, 0.), (24250, .5), (24500, 1.), (34000, 1.)]:
        assert train.compute_ramp_scale(step, new["winding_aux_start_step"], new["winding_aux_ramp_steps"]) == expected
        assert train.compute_ramp_scale(step, new["face_start_step"], new["face_ramp_steps"]) == 1.


@pytest.mark.parametrize("axis,high", list(itertools.product(range(3), (False, True))))
def test_context_winding_world_alignment(axis, high):
    view = dict(axis=axis, high=high, student_orientation=((True, False, True), (2, 0, 1)),
                teacher_orientation=((False, True, False), (1, 2, 0)))
    # 128³ native field, teacher covers 64³ extending 32 voxels beyond the fine face.
    world = torch.arange(128, dtype=torch.float32) + .5
    centers = torch.arange(4, dtype=torch.float32) * 32 + 16

    def field(z, y, x):
        return (z[:, None, None] * y[None, :, None] / 64 + 3 * x[None, None, :]) / 32

    coords = [world[32:96]] * 3
    coords[axis] = world[64:] if high else world[:64]
    teacher = apply_oh_to_vol(7 - field(*coords), *view["teacher_orientation"])[None, None]
    student = apply_oh_to_vol(field(centers, centers, centers), *view["student_orientation"])[None, None]
    view.update(ct=torch.ones_like(teacher[:, 0]), context_ct=torch.ones_like(teacher[:, 0]))

    class Teacher(torch.nn.Module):
        def forward(self, ct, context_ct):
            return dict(phi_192=teacher, band=torch.zeros_like(teacher))

    target = losses_v15.face_target(Teacher().eval(), view, include_context=True)[2]
    assert losses_v15.context_winding_loss(student, view["ct"], view, target) < 1.e-5
    # Perturb only the outermost context token plane facing the chosen neighbor.
    slip = torch.zeros((4,) * 3)
    slip.select(axis, -1 if high else 0).fill_(1.)
    changed = (student + apply_oh_to_vol(slip, *view["student_orientation"])).requires_grad_()
    loss = losses_v15.context_winding_loss(changed, view["ct"], view, target)
    assert loss > .05
    loss.backward()
    assert changed.grad.abs().sum() > 0
    assert losses_v15.context_winding_loss(changed, view["ct"] * 0, view, target) == 0


@pytest.mark.parametrize("with_context", [False, True])
def test_face_count_training_step(tmp_path, with_context):
    torch.manual_seed(8)
    path = tmp_path / "config.json"
    config = "atlas30k_face_34k.json" if with_context else "atlas30k_face_30k_count.json"
    cfg = json.loads((Path(__file__).parent / "configs" / config).read_text())
    path.write_text(json.dumps(dict(cfg, resume="", side=32, pooled_phasor_grid=8, neighbor_stride=16)))
    cfg = train.load_v9_config(path)
    net = train.build_v9_model(cfg, init_backbone="none", grad_checkpointing=False).eval()
    step = train._V9TrainStepModule(net)
    ct = torch.randint(1, 240, (1, 32, 32, 32), dtype=torch.uint8)
    pts, normals, valid, ids, wraps = _planes()[1]
    batch = dict(ct=ct, context_ct=ct, code=torch.ones_like(ct), target_band=torch.full_like(ct, 170),
                 target_normal=torch.zeros(1, 3, 32, 32, 32), sheet_pts_zyx=pts, sheet_normals=normals,
                 sheet_valid=valid, sheet_cube_idx=ids, sheet_wrap_id=wraps)
    orientation = ((False,) * 3, (0, 1, 2))
    view = dict(ct=ct.roll(16, 1), context_ct=ct.roll(8, 1), axis=0, high=True,
                teacher_orientation=orientation, student_orientation=orientation)
    with torch.no_grad():
        _, missing = step(batch, ct.device, cfg)
        assert missing["face_paired"] == missing["face_count_loss"] == 0
        batch["face_teacher"] = view
        if with_context:
            assert missing["context_winding_loss"] == 0
        ref, orig = step(batch, ct.device, dict(cfg, face_count_weight=0., context_winding_weight=0.), ema_model=net)
        assert "face_count_loss" not in orig
    total, metrics = step(batch, ct.device, cfg, ema_model=net, winding_aux_scale=.5)
    assert metrics["face_weight"] == .5 and metrics["face_count_weight"].item() == pytest.approx(.05)
    assert metrics["face_count_loss"] > 0 and metrics["face_loss"] == orig["face_loss"]
    if with_context:
        assert metrics["context_winding_weight"].item() == pytest.approx(.05)
        assert metrics["context_winding_loss"] > 0
        ref = ref + .05 * metrics["context_winding_loss"]
    torch.testing.assert_close(total, ref + .05 * metrics["face_count_loss"])
    assert "face_count_weight=0.05000" in train._v15_train_metrics({k: v.item() for k, v in metrics.items()})
    total.backward()
    grad = net.heads["phi_24"].linear.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_label_supervision_without_teacher_and_with_diagonal(tmp_path):
    torch.manual_seed(8)
    cfg = json.loads((Path(__file__).parent / "configs/atlas30k_face_34k_labels.json").read_text())
    path = tmp_path / "config.json"
    path.write_text(json.dumps(dict(cfg, resume="", side=64, pooled_phasor_grid=8, neighbor_stride=32)))
    cfg = train.load_v9_config(path)
    net = train.build_v9_model(cfg, init_backbone="none", grad_checkpointing=False).eval()
    step = train._V9TrainStepModule(net)
    ct = torch.randint(1, 240, (1, 64, 64, 64), dtype=torch.uint8)
    pts, normals, valid, ids, wraps = _planes()[1]
    pairs = torch.tensor([[[16., 48., 32., 100., 48., 32., 3.]]])
    batch = dict(ct=ct, context_ct=ct, context_pairs=pairs, code=torch.ones_like(ct),
                 target_band=torch.full_like(ct, 170), target_normal=torch.zeros(1, 3, 64, 64, 64),
                 sheet_pts_zyx=pts, sheet_normals=normals, sheet_valid=valid, sheet_cube_idx=ids, sheet_wrap_id=wraps)
    with torch.no_grad():
        _, missing = step(batch, ct.device, cfg, context_supervision_scale=.5)
        assert missing["context_labeled"] == 1 and missing["context_label_loss"] > 0
        assert missing["context_direction_loss"] == missing["face_paired"] == 0
        orientation = ((False,) * 3, (0, 1, 2))
        batch["face_teacher"] = dict(ct=ct, context_ct=ct, axis=0, high=True, shifts=(1, -1, 0),
                                     student_orientation=orientation, teacher_orientation=orientation)
        baseline, _ = step(batch, ct.device, cfg, ema_model=net, context_supervision_scale=0.)
    total, m = step(batch, ct.device, cfg, ema_model=net, context_supervision_scale=.5)
    assert m["face_diagonal"] == 1 and m["context_direction_loss"] > 0
    assert m["face_weight"] == .5 and m["context_winding_weight"] == .1
    torch.testing.assert_close(total, baseline + .05*m["context_label_loss"] + .025*m["context_direction_loss"])
    assert "outer_ref=" in train._v15_train_metrics({k: v.item() for k, v in m.items()})
    total.backward()
    assert net.context_encoder.scale_embed.grad.isfinite().all()


def test_shifted_context_resume_and_holdout(monkeypatch):
    base = _holdout_dataset(monkeypatch, [], jitter_vx=0, context_2x=True)
    ds = dataset.AtlasV9Dataset(dict(scrolls=base.scrolls, train_windows=base.windows), "train",
        side=32, batch_size=2, context_2x=True, defer_ct_aug=True, jitter_vx=0,
        multiview_every_n_batches=0, face_teacher=True)
    ds._volumes = base._volumes
    monkeypatch.setattr(ds, "_get_surface", base._get_surface)
    monkeypatch.setattr(ds, "_read_context", lambda si, low: np.ones((32,)*3, np.uint8))
    item = ds[2]
    assert "face_teacher" not in ds[3]
    ds.sample_offset = 2
    batch = dataset.collate_v9_batch([ds[0], ds[1]])
    view = batch["face_teacher"]
    assert view["ct_aug_plan"] == item["face_teacher"]["ct_aug_plan"]
    assert view["ct_aug_plan"][0][2] != batch["ct_aug_plan"][0][2]
    aug = train.NativeCTAugment({"Gamma": {"p": 0., "gamma": 1.}})
    aug(batch, "cpu")
    aug(view, "cpu")
    assert torch.equal(losses_v15._face_slice(batch["ct"][0], view, teacher=False),
                       losses_v15._face_slice(view["ct"][0], view, teacher=True))
    ds.face_diagonal_prob = 1.
    diagonal = ds[0]
    assert sum(map(abs, diagonal["face_teacher"]["shifts"])) in (2, 3)
    assert diagonal["ct_aug_plan"] == item["ct_aug_plan"]
    assert diagonal["face_teacher"]["shifts"] == ds[0]["face_teacher"]["shifts"]
    # Surround the student context [16,80)^3 with holdouts on every side.
    ds.holdout_boxes[0] = np.array([[[lo if d == axis else 0 for d in range(3)],
                                    [hi if d == axis else 96 for d in range(3)]]
                                   for axis in range(3) for lo, hi in ((0, 16), (80, 96))])
    fallback = ds[0]
    assert fallback["face_teacher"] is None
    assert fallback["ct_aug_plan"] == item["ct_aug_plan"]
    assert torch.equal(fallback["sheet_pts_zyx"], item["sheet_pts_zyx"])


@pytest.mark.parametrize("name", _aug_config())
def test_native_ct_single_effect(name):
    # A standalone vc_reader transform ignores p. The pipeline must honor both endpoints.
    ct = torch.randint(1, 255, (1, 32, 32, 32), generator=torch.Generator().manual_seed(4), dtype=torch.uint8)
    for p in (0., 1.):
        batch = dict(ct=ct, context_ct=ct, ct_aug_plan=[((False,)*3, (0, 1, 2), [37, 58])])
        train.NativeCTAugment({name: dict(_aug_config()[name], p=p)})(batch, "cpu")
        assert torch.equal(batch["ct"], ct) == (p == 0.)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_native_ct_replay_and_rank_device(backend):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    current = torch.cuda.current_device() if backend == "cuda" else None
    device = torch.device("cpu" if current is None else f"cuda:{(current + 1) % torch.cuda.device_count()}")
    ct = torch.randint(1, 255, (2, 32, 32, 32), generator=torch.Generator().manual_seed(9), dtype=torch.uint8)
    ct[:, :4] = 0
    plans = [((True, False, True), (2, 0, 1), [3, 4]), ((False,)*3, (0, 1, 2), [5, 6])]
    aligned = torch.stack([ct[0].flip([0, 2]).permute(2, 0, 1), ct[1]])
    augment = train.NativeCTAugment({k: dict(v, p=1.) for k, v in _aug_config().items()})
    first = dict(ct=ct, context_ct=ct, ct_aug_plan=plans)
    augment(first, device)
    # Replay a resident batch with an unindexed device while the default GPU can differ.
    resident = ct.to(device)
    replay = dict(ct=resident, context_ct=resident, ct_aug_plan=plans)
    augment(replay, torch.device(backend))
    assert "ct_aug_plan" not in first
    for key in ("ct", "context_ct"):
        assert first[key].device == device and first[key].dtype == torch.uint8
        assert torch.equal(first[key].cpu() > 0, aligned > 0)
        assert torch.equal(first[key], replay[key])
    assert not torch.equal(first["ct"], first["context_ct"])
    if current is not None:
        assert torch.cuda.current_device() == current


def test_context_figure_display_alignment(tmp_path):
    from .context_figures import _aligned_context, save_context_figure
    ct = np.ones((32,) * 3, dtype=np.uint8)
    # Native center is the middle half of the 2x field. Include an opposite sign and a free offset.
    coarse = np.broadcast_to(np.array([9., 1.], dtype=np.float32), (2, 2, 2)).copy()
    fine = np.broadcast_to((np.arange(32, dtype=np.float32) - 15.5) / 4, ct.shape).copy()
    shown, label = _aligned_context(coarse, fine, ct)
    np.testing.assert_allclose(shown[16, 16, 8:24], fine[0, 0].reshape(16, 2).mean(1))
    assert "sign -1" in label
    png = tmp_path / "context.png"
    save_context_figure(png, ct, fine, ct, coarse, "Test", 15, 16)
    assert png.read_bytes().startswith(b"\x89PNG")


def test_context_warm_start_and_joint_blocks(tmp_path, monkeypatch):
    torch.manual_seed(20)
    cfg = json.loads((Path(__file__).parent / "configs/atlas30k_context.json").read_text())
    cfg.update(side=32, pooled_phasor_grid=8, neighbor_stride=16, warm_start="")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    cfg = train.load_v9_config(path)
    old = train.build_v9_model(dict(cfg, context_2x=False), init_backbone="none", grad_checkpointing=False)
    net = train.build_v9_model(cfg, init_backbone="none", grad_checkpointing=False)
    train._warm_start_from_ema(net, {"ema_model": old.state_dict()})
    state = net.state_dict()
    assert all(torch.equal(value, state[k]) for k, value in old.state_dict().items())
    with torch.no_grad():
        fine = torch.randint(1, 240, (1, 32, 32, 32), dtype=torch.uint8)
        expected = old.eval()(fine)["phi_192"]
        net.eval()
        full = net(fine, context_ct=fine.flip(1))["phi_192"]
        shared = net(fine, context_ct=fine.flip(1), predict_context=True)
        assert shared["phi_context"].shape == (1, 1, 2, 2, 2)
        torch.testing.assert_close(shared["phi_192"], full, rtol=0, atol=0)
        probe = context_metrics.paired_forward(net, fine, fine.flip(1))
        torch.testing.assert_close(probe["without_context"]["phi_192"], expected, rtol=0, atol=0)
        torch.testing.assert_close(probe["phi_192"], full, rtol=0, atol=0)
        assert probe["context_attention"].shape == (1, 14)
        assert (probe["context_attention"] > 0).all() and (probe["context_attention"] < 1).all()
        pts, normals, valid, ids, wraps = _planes()[1]
        batch = dict(ct=fine, context_ct=fine.flip(1), scroll=["synthetic"], val_source=["tile"],
                     low_xyz=torch.zeros(1, 3, dtype=torch.long), code=torch.ones_like(fine),
                     target_band=torch.full_like(fine, 170), target_normal=torch.zeros(1, 3, 32, 32, 32),
                     sheet_pts_zyx=pts, sheet_normals=normals, sheet_valid=valid,
                     sheet_cube_idx=ids, sheet_wrap_id=wraps)
        drawn = []
        monkeypatch.setattr(train, "save_context_figure", lambda path, *args: drawn.append((path.name, args)))
        monkeypatch.setattr(train, "save_v9_val_figure", lambda *args, **kw: (12, 14))
        monkeypatch.setattr(train, "save_v9_flattened_sheets_figure", lambda *args, **kw: None)
        metrics = train.run_validation(net, [batch, batch], fine.device, tmp_path, step=0,
                                       n_vis_cubes=0, context_probe=True, context_preview_dir=tmp_path)
        train.run_validation(net, [batch], fine.device, tmp_path, step=1, n_vis_cubes=1,
                             figure_labels={("synthetic", (0, 0, 0)): "cube0"}, context_figures=True)
        train._log_train_batch_audit(net, net, batch, fine.device, tmp_path, 2, context_figures=True)
        assert [name for name, _ in drawn] == ["val_000000_probe0_synthetic_z0_context.png",
                                               "val_000001_cube0_synthetic_z0_context.png",
                                               "train_000002_synthetic_z0_context.png"]
        for _, args in drawn:
            np.testing.assert_array_equal(args[3], shared["phi_context"][0, 0].numpy())
        assert drawn[-1][1][-2:] == drawn[-2][1][-2:] == (12, 14)
        assert metrics["ctx_probe_cubes"] == metrics["ctx_anchor_cubes"] == 1
        assert metrics["ctx_anchor_on"] == metrics["cert_anchor_recall"]
        assert metrics["ctx_attention"] == pytest.approx(float(probe["context_attention"].mean()))
    del old
    bad = dict(state)
    del bad["context_encoder.scale_embed"]
    with pytest.raises(RuntimeError, match="context_encoder"):
        train._warm_start_from_ema(net, {"ema_model": bad})
    groups = net.parameter_groups(context_lr=cfg["context_lr"])
    group, = [g for g in groups if g["name"] == "context"]
    assert set(group["params"]) == set(net.context_encoder.parameters())
    assert group["lr"] == cfg["context_lr"]
    net.train()
    fine = torch.randint(1, 240, (1, 32, 32, 32), dtype=torch.uint8)
    with pytest.raises(ValueError, match="context_ct"):
        net(fine)
    with pytest.raises(ValueError, match="eval-mode"):
        net(fine, ablate_context=True)
    inputs = []
    def capture(block, args, kwargs):
        inputs.append((args[0].shape[1], kwargs["rope_coords"]))
    hooks = [block.register_forward_pre_hook(capture, with_kwargs=True) for block in net.backbone.blocks]
    out = net(fine, context_ct=fine.flip(1), predict_context=True)
    for hook in hooks:
        hook.remove()
    assert out["phi_192"].shape == (1, 1, 32, 32, 32)
    assert len(inputs) == 14
    for length, coords in inputs:
        assert length == net.backbone.num_prefix_tokens + 4**3 + 2**3
        assert torch.equal(coords[:64], net.backbone._get_shared_per_block_rope_coords((4,)*3))
        assert torch.equal(coords[64:], 2 * net.backbone._get_shared_per_block_rope_coords((2,)*3))
    # The auxiliary prediction alone reaches both the original head and the context encoder.
    grads = torch.autograd.grad(out["phi_context"].square().mean(),
                                (net.heads["phi_24"].linear.weight, net.context_encoder.scale_embed),
                                retain_graph=True)
    assert all(g.isfinite().all() and g.norm() > 0 for g in grads)
    out["phi_96"].square().mean().backward()
    for param in net.context_encoder.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.norm() > 0


def test_context_attention_matches_explicit_softmax():
    torch.manual_seed(11)
    q, k, v = torch.randn(3, 2, 3, 13, 8).unbind()
    with context_metrics.ContextAttention(prefix=2, fine=8, coarse=3) as probe:
        output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    weights = ((q @ k.transpose(-1, -2)) / (8**.5)).softmax(-1)
    torch.testing.assert_close(output, weights @ v)
    torch.testing.assert_close(probe.layers[0], weights[:, :, 2:10, 10:].sum(-1).mean((1, 2)))


def test_context_gain_and_fixed_subset():
    base = dict(scroll_idx=0, wrap_ids={"a": 0, "b": 1}, low_xyz=[2, 2, 2])
    windows = [base, base, dict(base, low_xyz=[4]*3, val_groups=["side"]),
               dict(base, low_xyz=[6]*3, wrap_ids={}), dict(base, low_xyz=[8]*3)]
    assert train.context_indices(windows, ["a"], 5, {"side"}) == [0, 4]
    full = dict(cert_anchor_recall=.9, wrap_count_exact_acc=.8, extract_err=.5)
    off = dict(cert_anchor_recall=.8, wrap_count_exact_acc=float("nan"), extract_err=.7)
    m = context_metrics.paired_metrics(torch.tensor([.2, .4]), full, off)
    assert m["ctx_attention"] == pytest.approx(.3)
    assert m["ctx_anchor_gain"] == pytest.approx(.1)
    assert m["ctx_error_gain"] == pytest.approx(.2)
    assert "ctx_wrap_gain" not in m and "ctx_wrap_on" not in m


def test_dedicated_context_phase_head_step0_parity_and_opt_extension():
    base_cfg = json.loads((Path(__file__).parent / "configs/atlas30k_face_34k_labels.json").read_text())
    old_net = train.build_v9_model(base_cfg, init_backbone="none", grad_checkpointing=False).eval()
    new_cfg = dict(base_cfg, context_phase_head=True, context_head_lr=5e-5)
    new_net = train.build_v9_model(new_cfg, init_backbone="none", grad_checkpointing=False).eval()
    sd = dict(old_net.state_dict())
    cloned = train._clone_context_phase_head(new_net, sd)
    assert cloned and all(k.startswith("heads.phi_context.") for k in cloned)
    sd.update(cloned)
    new_net.load_state_dict(sd, strict=True)

    fine = torch.randint(1, 240, (1, 32, 32, 32), dtype=torch.uint8)
    ctx = fine.flip(1)
    with torch.no_grad():
        o_old = old_net(fine, context_ct=ctx, predict_context=True)
        o_new = new_net(fine, context_ct=ctx, predict_context=True)
    for k in ("phi_192", "phi_96", "phi_context", "band", "Q"):
        torch.testing.assert_close(o_new[k], o_old[k], atol=0.0, rtol=0.0)

    # Gradients from phi_context stay decoupled from heads["phi_24"].
    new_net.train()
    o_tr = new_net(fine, context_ct=ctx, predict_context=True)
    g_ctx, g_24 = torch.autograd.grad(
        o_tr["phi_context"].square().mean(),
        (new_net.heads["phi_context"].linear.weight, new_net.heads["phi_24"].linear.weight),
        allow_unused=True,
    )
    assert g_ctx is not None and g_ctx.norm() > 0 and g_24 is None

    # Extending an older optimizer state dict appends the trailing phi_context group cleanly.
    old_opt = torch.optim.AdamW(old_net.parameter_groups(context_lr=2e-5))
    for p in old_net.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    old_opt.step()
    new_groups = new_net.parameter_groups(context_lr=4e-5, context_head_lr=5e-5)
    assert new_groups[-1]["name"] == "phi_context" and new_groups[-1]["lr"] == 5e-5
    new_opt = torch.optim.AdamW(new_groups)
    new_opt.load_state_dict(train._extend_fiber_opt_state(old_opt.state_dict(), new_opt))
    assert len(new_opt.param_groups) == len(old_opt.param_groups) + 1


def test_signed_face_and_context_losses(monkeypatch):
    # 1) Signed integer-offset face loss catches both 1-turn half-face slips and fractional shifts.
    raw = torch.rand((64,) * 3, generator=torch.Generator().manual_seed(7))
    view = dict(axis=0, high=True, shifts=(1, 0, 0),
                student_orientation=((True, False, True), (2, 0, 1)),
                teacher_orientation=((False, True, False), (1, 2, 0)))
    student = apply_oh_to_vol(raw[16:48, 16:48, 16:48], *view["student_orientation"])[None, None]
    teacher = apply_oh_to_vol(3.0 - raw[32:64, 16:48, 16:48], *view["teacher_orientation"])[None, None]
    view.update(ct=torch.ones_like(teacher[:, 0]), context_ct=torch.ones_like(teacher[:, 0]))

    class Teacher(torch.nn.Module):
        def forward(self, ct, context_ct):
            return dict(phi_192=teacher, band=torch.zeros_like(teacher))

    target = losses_v15.face_target(Teacher().eval(), view)
    ct = torch.ones_like(student[:, 0])
    coarse = torch.zeros((1, 1, 16, 16, 16), requires_grad=True)
    # Exact signed match with integer offset k=3 -> 0 loss.
    assert losses_v15.face_signed_loss(student, ct, view, target, global_phi=coarse) < 1e-6
    # Non-integer offset +0.3 -> nonzero loss (integer offset enforced).
    assert losses_v15.face_signed_loss(student + 0.3, ct, view, target, global_phi=coarse) > 0.1
    # 1-turn slip on half the face -> nonzero loss and gradients into BOTH phi_192 and phi_96.
    slip = torch.zeros_like(raw[16:48, 16:48, 16:48])
    slip[:, 16:, :].fill_(1.0)
    slipped = (student + apply_oh_to_vol(slip, *view["student_orientation"])).requires_grad_()
    loss = losses_v15.face_signed_loss(slipped, ct, view, target, global_phi=coarse)
    assert loss > 0.2
    loss.backward()
    assert slipped.grad.abs().sum() > 0 and coarse.grad.abs().sum() > 0

    # 2) Signed context winding loss catches folding (0->2->0) that unsigned pair spans miss.
    ramp = torch.arange(4, dtype=torch.float32).view(4, 1, 1).expand(4, 4, 4)
    folded = torch.tensor([0., 1., 2., 1.], dtype=torch.float32).view(4, 1, 1).expand(4, 4, 4)
    w = torch.ones_like(ramp)
    assert losses_v15.signed_phase_fit_loss(ramp, -ramp + 5.3, w) < 1e-6
    assert losses_v15.signed_phase_fit_loss(folded, ramp, w) > 0.15

    # 3) Signed context label loss handles independent signs per component & catches folding.
    patches = [dict(path=str(i), bbox_min=[0] * 3, bbox_max=[191] * 3, held_out=False) for i in range(5)]
    scrolls = [dict(scroll="test", patches=patches, holdout_boxes=[], z_cut=192)]
    windows = [dict(scroll_idx=0, low_xyz=[64] * 3, n_patches=3, wrap_ids={"0": 0, "1": 2, "2": 4}),
               dict(scroll_idx=0, low_xyz=[64] * 3, n_patches=2, wrap_ids={"3": 0, "4": 2})]
    ds = dataset.AtlasV9Dataset(dict(scrolls=scrolls, train_windows=windows), "train", side=64,
                                context_2x=True, context_labels=True, context_signed_labels=True,
                                multiview_every_n_batches=0)

    def surface(path):
        idx = int(path)
        y, x = np.mgrid[78:86, 85:93]
        # Comp 0 increases in Z (z=52, 84, 116 -> k=0, 2, 4); comp 1 decreases in Z (z=116, 84 -> k=0, 2).
        z = [52, 84, 116, 116, 84][idx]
        return np.stack((x, y, np.full_like(x, z)), -1).astype("f"), np.ones_like(x, bool)

    monkeypatch.setattr(ds, "_get_surface", surface)
    orient = ((True, False, False), (2, 0, 1))
    ctx = np.ones((64,) * 3, np.uint8)
    pts = ds._context_points(2, 0, np.array([64] * 3), ctx, orient, set())
    assert pts.shape == (4, 256, 5) and (pts[:2, :, 4].sum(dim=-1) > 0.99).all()
    field = ((127 - (torch.arange(4) * 32 + 15.5)) / 16).view(1, 1, 1, 4, 1).expand(1, 1, 4, 4, 4)
    loss, cov = losses_v15.context_signed_label_loss(field, pts[None], 64)
    assert cov == 1.0 and loss < 1e-6
    scale = torch.tensor(0.5, requires_grad=True)
    loss2, _ = losses_v15.context_signed_label_loss(field * scale, pts[None], 64)
    loss2.backward()
    assert loss2 > 0.1 and scale.grad < 0
