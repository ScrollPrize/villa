"""Dense fibre labels: encoding, O_h transform, store reading, the fibre head and its loss."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import (
    MISSING,
    decode_fiber_labels,
    encode_fiber_labels,
    oh_code_np,
    oh_vector_components,
)


def _angle_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Sign-free angle between unit vectors along dim 0."""
    return torch.rad2deg(torch.acos((a * b).sum(0).abs().clamp(max=1.0)))


def test_encode_decode_round_trip():
    g = torch.Generator().manual_seed(0)
    axis = torch.randn(3, 6, 7, 8, generator=g)
    p_h, p_v = torch.rand(6, 7, 8, generator=g), torch.rand(6, 7, 8, generator=g)
    code = encode_fiber_labels(p_h, p_v, axis)
    assert code.dtype == torch.uint8 and code.shape == (4, 6, 7, 8) and int(code[:2].max()) <= 248
    t = decode_fiber_labels(code)
    assert t["valid"].all()
    assert (t["p_h"] - p_h).abs().max() <= 0.5 / 31 + 1e-6 and (t["p_v"] - p_v).abs().max() <= 0.5 / 31 + 1e-6
    present = (p_h + p_v) >= 0.5
    assert torch.equal(t["has_axis"], present)
    unit = axis / axis.norm(dim=0, keepdim=True)
    assert float(_angle_deg(t["axis"][:, present], unit[:, present]).max()) < 1.0
    assert (t["axis"][:, ~present] == 0).all()
    code[0, 0, 0, 0] = MISSING
    t = decode_fiber_labels(code)
    assert not t["valid"][0, 0, 0] and t["p_h"][0, 0, 0] == 0 and not t["has_axis"][0, 0, 0]
    ignore = torch.zeros(6, 7, 8, dtype=torch.bool)
    ignore[2, 3, 4] = True                                            # e.g. the AFV 'intersection' class
    code = encode_fiber_labels(p_h, p_v, axis, ignore=ignore)
    assert (code[:, 2, 3, 4] == MISSING).all() and int((code[0] == MISSING).sum()) == 1
    assert not decode_fiber_labels(code)["valid"][2, 3, 4]


def test_oh_transform_matches_the_dataset_normal_transform():
    """Voxel transform of the code + component transform of the decoded axis = the dataset's transform of a normal field."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import apply_oh_np_crop

    rng = np.random.default_rng(1)
    s = 8
    n = rng.normal(size=(3, s, s, s)).astype(np.float32)
    n /= np.linalg.norm(n, axis=0, keepdims=True)
    n_i8 = np.round(n * 127).astype(np.int8)
    n_q = n_i8.astype(np.float32) / np.linalg.norm(n_i8.astype(np.float32), axis=0, keepdims=True)
    code = encode_fiber_labels(torch.ones(s, s, s), torch.zeros(s, s, s), torch.from_numpy(n_q)).numpy()
    dummy = np.zeros((s, s, s), np.uint8)
    pts = np.zeros((1, 1, 3), np.float32)
    for flips in itertools.product((False, True), repeat=3):
        for perm in itertools.permutations(range(3)):
            _, _, _, n_ref, _, _, _, _ = apply_oh_np_crop(
                dummy, dummy, dummy, n_i8, pts, pts, np.ones((1, 1), bool), flips, perm)
            t = decode_fiber_labels(torch.from_numpy(oh_code_np(code, flips, perm)))
            got = oh_vector_components(t["axis"], flips, perm, dim=0)
            ref = torch.from_numpy(n_ref.astype(np.float32))
            ref = ref / ref.norm(dim=0, keepdim=True)
            assert float(_angle_deg(got.flatten(1), ref.flatten(1)).max()) < 1.0, (flips, perm)


def test_store_reads_crops_and_pads_with_missing(tmp_path):
    from vc_reader.reader.writer import ZarrWriter
    from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import CHANNELS, FiberLabelStore

    grid = tmp_path / "grid" / "S1.zarr"
    data = np.arange(4 * 128 ** 3, dtype=np.uint64).reshape(4, 128, 128, 128) % 200
    for ch, name in enumerate(CHANNELS):
        w = ZarrWriter.create(grid / name, shape=(128, 128, 128), chunks=(64, 64, 64), dtype=np.uint8,
                              compressor="vc-delta3d", fill_value=MISSING, separator="/", version=2)
        w.write_chunk((0, 0, 0), data[ch, :64, :64, :64].astype(np.uint8))
    store = FiberLabelStore(tmp_path)
    crop = store.read_window("S1", (-8, 10, 20), 64)
    assert crop.shape == (4, 64, 64, 64)
    assert (crop[:, :8] == MISSING).all()                                    # outside the volume
    assert np.array_equal(crop[:, 8:, :54, :44], data[:, :56, 10:64, 20:64].astype(np.uint8))
    assert (crop[:, 8:, 54:] == MISSING).all()                               # a chunk never written
    assert (store.read_window("absent", (0, 0, 0), 16) == MISSING).all()
    assert (store.read_pseudo("absent", (0, 0, 0), 16) == MISSING).all()


def _label_code(s: int, axis_zyx, *, h: bool) -> torch.Tensor:
    p = torch.ones(s, s, s)
    a = torch.tensor(axis_zyx, dtype=torch.float32).view(3, 1, 1, 1).expand(3, s, s, s)
    return encode_fiber_labels(p if h else 0 * p, 0 * p if h else p, a)


def _pred_for(code: torch.Tensor, *, swap: bool = False) -> torch.Tensor:
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q

    t = decode_fiber_labels(code)
    q = normal_to_Q(t["axis"], channel_dim=0)
    ph, pv = (t["p_v"], t["p_h"]) if swap else (t["p_h"], t["p_v"])
    return torch.cat([(ph * 2 - 1)[None] * 12, (pv * 2 - 1)[None] * 12, q, q])


def test_fiber_loss_prefers_correct_predictions():
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_label_loss

    s = 8
    code = _label_code(s, (0.0, 0.6, 0.8), h=True)[None]
    ident = torch.zeros(1, 3, dtype=torch.bool), torch.arange(3)[None]
    good, bad = _pred_for(code[0])[None], _pred_for(code[0], swap=True)[None]
    l_good, _ = fiber_label_loss(good, code, *ident)
    l_bad, _ = fiber_label_loss(bad, code, *ident)
    assert float(l_good) < 0.05 < float(l_bad)
    # a wrong axis costs direction loss
    wrong = good.clone()
    wrong[0, 2:] = _pred_for(_label_code(s, (1.0, 0.0, 0.0), h=True))[2:]
    l_wrong, m_wrong = fiber_label_loss(wrong, code, *ident)
    assert float(m_wrong["fiber_dir"]) > 0.5 and float(l_wrong) > float(l_good)
    # unlabelled cube: zero loss, head still in the graph
    pred = good.clone().requires_grad_(True)
    l_none, m_none = fiber_label_loss(pred, torch.full_like(code, MISSING), *ident)
    l_none.backward()
    assert float(l_none) == 0.0 and pred.grad is not None and float(m_none["fiber_cubes"]) == 0.0


def test_fiber_loss_follows_the_sample_o_h_transform():
    """A prediction made in the transformed frame matches labels whose code was transformed by the dataset helpers."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_label_loss
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q

    s = 6
    axis = torch.tensor([0.2, 0.9, -0.4])
    code = _label_code(s, axis.tolist(), h=False)
    flips, perm = (True, False, True), (2, 0, 1)
    code_t = torch.from_numpy(oh_code_np(code.numpy(), flips, perm))[None]
    axis_t = oh_vector_components(axis.view(3, 1), flips, perm, dim=0).view(3, 1, 1, 1).expand(3, s, s, s)
    q = normal_to_Q(axis_t, channel_dim=0)
    pred = torch.cat([torch.full((1, s, s, s), -12.0), torch.full((1, s, s, s), 12.0), q, q])[None]
    args = torch.tensor([flips]), torch.tensor([perm])
    _, m = fiber_label_loss(pred, code_t, *args)
    assert float(m["fiber_dir"]) < 1e-3
    _, m_id = fiber_label_loss(pred, code_t, torch.zeros(1, 3, dtype=torch.bool), torch.arange(3)[None])
    assert float(m_id["fiber_dir"]) > 0.1   # ignoring the component transform is wrong


def test_fiber_head_is_optional_has_its_own_group_and_warm_starts():
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_label_metrics
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import FIBER_CHANNELS, AtlasV9Model
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import _warm_start_from_ema

    torch.manual_seed(0)
    plain = AtlasV9Model(init_backbone="none", grad_checkpointing=False)
    fib = AtlasV9Model(init_backbone="none", grad_checkpointing=False, fiber_head=True)
    _warm_start_from_ema(fib, {"ema_model": plain.state_dict()})
    ct = torch.rand(1, 32, 32, 32) * 255
    with torch.no_grad():
        a, b = plain.eval()(ct), fib.eval()(ct)
    assert "fiber" not in a and b["fiber"].shape == (1, FIBER_CHANNELS, 32, 32, 32)
    for k in a:
        assert torch.equal(a[k], b[k]), k                                  # the head changes no other output
    names = [g["name"] for g in fib.parameter_groups()]
    assert names[-1] == "fiber" and "fiber" not in [g["name"] for g in plain.parameter_groups()]
    groups = fib.parameter_groups(fiber_lr=1e-3)
    assert groups[-1]["lr"] == 1e-3
    group_ids = [{id(p) for p in g["params"]} for g in groups]
    assert sum(len(g) for g in group_ids) == len(set().union(*group_ids))   # disjoint
    m = fiber_label_metrics(_pred_for(_label_code(8, (0.0, 0.6, 0.8), h=True)), _label_code(8, (0.0, 0.6, 0.8), h=True))
    assert m["fiber_dice_h"] == 1.0 and m["fiber_axis_deg_h"] < 1.0 and "fiber_dice_v" not in m


def test_fiber_metrics_and_figure_follow_the_sample_o_h_transform(tmp_path):
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_label_metrics
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import fiber_audit_slices, save_fiber_figure

    s, axis = 8, torch.tensor([0.2, 0.9, -0.4])
    flips, perm = (True, False, True), (2, 0, 1)
    code_t = torch.from_numpy(oh_code_np(_label_code(s, axis.tolist(), h=True).numpy(), flips, perm))
    axis_t = oh_vector_components(axis.view(3, 1), flips, perm, dim=0).view(3, 1, 1, 1).expand(3, s, s, s)
    q = normal_to_Q(axis_t / axis_t.norm(dim=0, keepdim=True), channel_dim=0)
    pred = torch.cat([torch.full((1, s, s, s), 12.0), torch.full((1, s, s, s), -12.0), q, q])
    assert fiber_label_metrics(pred, code_t, flips, perm)["fiber_axis_deg_h"] < 1.0
    assert fiber_label_metrics(pred, code_t)["fiber_axis_deg_h"] > 10.0   # untransformed label axis is wrong
    out = tmp_path / "val_000001_cube0_S_z0_fibers.png"
    save_fiber_figure(out, np.random.rand(s, s, s).astype(np.float32),
                      fiber_audit_slices(pred, code_t, 3, 4, flips, perm), "test", z_slice=3, y_slice=4)
    assert out.stat().st_size > 1000


def _tube(shape, direction, centre, radii, along_axis_extent=None):
    """Bool mask of an elliptic tube through `centre` along unit `direction`; radii (r1, r2) across it."""
    d = torch.tensor(direction, dtype=torch.float32); d = d / d.norm()
    e = torch.tensor([1.0, 0.0, 0.0]) if abs(float(d[0])) < 0.9 else torch.tensor([0.0, 1.0, 0.0])
    u = torch.nn.functional.normalize(torch.linalg.cross(d, e), dim=0); w = torch.linalg.cross(d, u)
    g = torch.stack(torch.meshgrid(*(torch.arange(n, dtype=torch.float32) for n in shape), indexing="ij"))
    r = g - torch.tensor(centre, dtype=torch.float32).view(3, 1, 1, 1)
    a, b, t = (r * u.view(3, 1, 1, 1)).sum(0), (r * w.view(3, 1, 1, 1)).sum(0), (r * d.view(3, 1, 1, 1)).sum(0)
    m = (a / radii[0]) ** 2 + (b / radii[1]) ** 2 <= 1.0
    if along_axis_extent is not None:
        m &= t.abs() <= along_axis_extent
    return m, d.view(3, 1, 1, 1).expand(3, *shape).clone(), t


def test_thin_fiber_mask_keeps_one_connected_full_length_line():
    from scipy import ndimage as ndi
    from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import thin_fiber_mask

    shape = (48, 48, 48)
    for direction, radii in (((0.3, 0.9, 0.3), (3.5, 3.5)), ((0.0, 0.2, 1.0), (5.0, 2.0))):   # round, flattened
        fat, axis, t = _tube(shape, direction, (24.0, 24.0, 24.0), radii, along_axis_extent=16.0)
        line, ignore = thin_fiber_mask(fat.float(), axis)
        assert not bool(ignore.any())
        _, n = ndi.label(line.numpy(), structure=np.ones((3, 3, 3)))
        assert n == 1                                                     # no gaps
        tl, tf = t[line], t[fat]
        assert float(tl.max() - tl.min()) >= 0.9 * float(tf.max() - tf.min())   # keeps the length
        assert int(line.sum()) <= 2.0 * float(tl.max() - tl.min() + 1)          # about one voxel per voxel of length
        assert int(line.sum()) < 0.1 * int(fat.sum())


def test_thin_fiber_mask_ignores_tiny_pieces_and_drives_the_loss():
    from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import thin_fiber_mask
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_label_loss, fiber_targets

    shape = (32, 32, 32)
    speck = torch.zeros(shape); speck[10:11, 10:12, 10:12] = 1.0                    # 4 voxels
    axis = torch.zeros(3, *shape); axis[0] = 1.0
    line, ignore = thin_fiber_mask(speck, axis, min_voxels=5)
    assert not bool(line.any()) and bool(ignore.any()) and bool((ignore <= (speck > 0)).all())

    fat, ax, _ = _tube(shape, (0.0, 0.0, 1.0), (16.0, 16.0, 16.0), (3.0, 3.0))
    code = encode_fiber_labels(fat.float(), torch.zeros(shape), ax)[None]
    ident = torch.zeros(1, 3, dtype=torch.bool), torch.arange(3)[None]
    thin = {"sigma": 2.0, "half_width": 0.6, "min_voxels": 5}
    t = fiber_targets(code, *ident, thin)
    assert 0 < int(t["t_h"].sum()) < 0.1 * int(fat.sum()) and float(t["w_h"].sum()) == float(fat.sum())

    def pred(mask):
        q = torch.zeros(5, *shape)
        return torch.cat([torch.where(mask, 12.0, -12.0)[None], torch.full((1, *shape), -12.0), q, q])[None]
    l_line, _ = fiber_label_loss(pred(t["t_h"][0] > 0.5), code, *ident, thin=thin)
    l_fat, _ = fiber_label_loss(pred(fat), code, *ident, thin=thin)
    assert float(l_line) < float(l_fat)                                   # thick predictions now cost


def test_balanced_fiber_bce_penalises_predicting_no_fibre_on_sparse_lines():
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_label_loss

    shape = (32, 32, 32)
    fat, ax, _ = _tube(shape, (0.0, 0.0, 1.0), (16.0, 16.0, 16.0), (3.0, 3.0))
    code = encode_fiber_labels(fat.float(), torch.zeros(shape), ax)[None]
    ident = torch.zeros(1, 3, dtype=torch.bool), torch.arange(3)[None]
    thin = {"sigma": 2.0, "half_width": 0.6, "min_voxels": 5}
    q = torch.zeros(1, 5, *shape)
    nothing = torch.cat([torch.full((1, 2, *shape), -12.0), q, q], dim=1)
    _, plain = fiber_label_loss(nothing, code, *ident, thin=thin)
    _, balanced = fiber_label_loss(nothing, code, *ident, thin=thin, pos_weight_max=100.0)
    assert float(plain["fiber_bce"]) < 0.05           # the collapse: no fibre anywhere is nearly free
    assert float(balanced["fiber_bce"]) > 1.0         # balanced: worse than guessing 0.5 everywhere (0.69)
    assert float(balanced["fiber_bce"]) > 20 * float(plain["fiber_bce"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vc_reader distance transform needs CUDA")
def test_line_heatmap_is_a_gaussian_ridge_inside_the_fibre():
    from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import line_heatmap
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_targets

    shape = (32, 32, 32)
    line = torch.zeros(shape, dtype=torch.bool, device="cuda")
    line[16, 16, 4:28] = True
    body = torch.zeros_like(line)
    body[13:20, 13:20, 2:30] = True
    h = line_heatmap(line, body, 1.5)
    assert float(h[16, 16, 10]) == 1.0
    assert abs(float(h[16, 18, 10]) - math.exp(-0.5 * (2 / 1.5) ** 2)) < 1e-5
    assert float(h[16, 21, 10]) == 0.0                          # outside the body
    assert float(line_heatmap(torch.zeros_like(line), body, 1.5).abs().sum()) == 0.0

    fat, ax, _ = _tube(shape, (0.0, 0.0, 1.0), (16.0, 16.0, 16.0), (3.0, 3.0))
    code = encode_fiber_labels(fat.float(), torch.zeros(shape), ax)[None].cuda()
    ident = [[False] * 3], [[0, 1, 2]]
    thin = {"sigma": 2.0, "half_width": 0.6, "min_voxels": 5}
    hard = fiber_targets(code, *ident, thin)["t_h"]
    soft = fiber_targets(code, *ident, {**thin, "heat_sigma": 1.5})["t_h"]
    assert torch.equal(soft == 1.0, hard == 1.0)                # the ridge peaks exactly on the line
    assert float(soft.sum()) > 4 * float(hard.sum())             # much more positive mass than the bare line
    assert float(soft[~fat[None].cuda()].abs().sum()) == 0.0


def test_thin_fiber_masks_batch_equals_single_volumes():
    from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import thin_fiber_mask, thin_fiber_masks

    shape = (28, 28, 28)
    fat_a, ax_a, _ = _tube(shape, (0.0, 0.3, 1.0), (14.0, 14.0, 14.0), (3.5, 3.5))
    fat_b, ax_b, _ = _tube(shape, (1.0, 0.0, 0.2), (14.0, 12.0, 15.0), (5.0, 2.0))
    p = torch.stack([fat_a.float(), torch.zeros(shape), fat_b.float()])
    ax = torch.stack([ax_a, ax_a, ax_b])
    line, ign = thin_fiber_masks(p, ax)
    for i in range(3):
        l1, i1 = thin_fiber_mask(p[i], ax[i])
        assert torch.equal(line[i], l1) and torch.equal(ign[i], i1)
    assert not bool(line[1].any())
    assert int(line[0].sum()) > 0 and int(line[2].sum()) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled loss terms run on CUDA")
def test_fiber_loss_compiled_terms_match_eager():
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_label_loss

    torch.manual_seed(0)
    shape = (32, 32, 32)
    fat, ax, _ = _tube(shape, (0.0, 0.2, 1.0), (16.0, 16.0, 16.0), (3.0, 3.0))
    code = torch.stack([encode_fiber_labels(fat.float(), torch.zeros(shape), ax),
                        encode_fiber_labels(torch.zeros(shape), fat.float(), ax)]).cuda()
    flips, perm = torch.zeros(2, 3, dtype=torch.bool), torch.arange(3).repeat(2, 1)
    thin = {"sigma": 2.0, "half_width": 0.6, "min_voxels": 5, "heat_sigma": 1.5}
    base = torch.randn(2, 12, *shape, device="cuda")
    res = []
    for compiled in (False, True):
        pred = base.clone().requires_grad_(True)
        loss, m = fiber_label_loss(pred, code, flips, perm, thin=thin, pos_weight_max=30.0,
                                   compile_terms=compiled)
        loss.backward()
        res.append((loss.detach(), pred.grad))
    assert torch.allclose(res[0][0], res[1][0], rtol=1e-4, atol=1e-6)
    assert torch.allclose(res[0][1], res[1][1], rtol=1e-3, atol=1e-8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vc_reader EDT runs on CUDA")
def test_line_tent_is_a_truncated_distance_and_flags_unsure_voxels():
    from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import line_tent

    shape = (32, 32, 32)
    line = torch.zeros(shape, dtype=torch.bool, device="cuda")
    line[16, 16, 4:28] = True
    known = torch.ones_like(line)
    known[:, :, 30:] = False                                    # an unlabelled slab
    t, unsure = line_tent(line, known, 5.0)
    assert float(t[16, 16, 10]) == 1.0
    assert abs(float(t[16, 18, 10]) - (1.0 - 2.0 / 5.0)) < 1e-6
    assert float(t[16, 23, 10]) == 0.0                          # beyond the reach
    assert not bool(unsure[16, 18, 10]) and not bool(unsure[16, 8, 16])
    assert bool(unsure[16, 1, 10])                              # a line just outside the crop could be nearer
    assert bool(unsure[16, 16, 29])                             # next to the unlabelled slab
    t0, u0 = line_tent(torch.zeros_like(line), known, 5.0)
    assert float(t0.abs().sum()) == 0.0
    assert not bool(u0[16, 16, 16]) and bool(u0[16, 16, 28])


def _tent_case():
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_targets

    shape = (32, 32, 32)
    fat, ax, _ = _tube(shape, (0.0, 0.0, 1.0), (16.0, 16.0, 16.0), (3.0, 3.0))
    code = encode_fiber_labels(fat.float(), torch.zeros(shape), ax)[None].cuda()
    ident = [[False] * 3], [[0, 1, 2]]
    thin = {"sigma": 2.0, "half_width": 0.6, "min_voxels": 5}
    return fat.cuda(), code, ident, thin, fiber_targets


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vc_reader EDT runs on CUDA")
def test_fiber_targets_tent_has_no_body_mask_and_ignores_unsure_voxels():
    fat, code, ident, thin, fiber_targets = _tent_case()
    hard = fiber_targets(code, *ident, thin)
    tent = fiber_targets(code, *ident, {**thin, "tent": 5.0})
    assert torch.equal(tent["t_h"] == 1.0, hard["t_h"] == 1.0)  # peaks exactly on the line
    outside = ~fat[None] & (tent["t_h"] > 0)
    assert bool(outside.any())                                  # reaches past the fibre body
    assert float(tent["t_h"].max()) == 1.0 and float(tent["t_h"].min()) == 0.0
    assert int(tent["valid_h"].sum()) < int(hard["valid_h"].sum())  # crop-border voxels near the line are ignored
    assert bool(tent["valid_h"][0, 16, 16, 0])                  # on the line: certain
    assert not bool(tent["valid_h"][0, 16, 18, 0])              # 2 vx off it at the face: a line outside could be nearer
    assert bool(tent["valid_h"][0, 16, 16, 16])
    with pytest.raises(ValueError):
        fiber_targets(code, *ident, {**thin, "tent": 5.0, "heat_sigma": 1.5})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vc_reader EDT runs on CUDA")
def test_tent_loss_is_lowest_at_the_target_and_metrics_score_ridges():
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_label_loss, fiber_label_metrics
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q

    fat, code, ident, thin, fiber_targets = _tent_case()
    thin = {**thin, "tent": 5.0}
    tg = fiber_targets(code, *ident, thin)
    t = tg["t_h"]
    pred = torch.zeros(1, 12, *t.shape[1:], device="cuda")
    pred[:, 0] = torch.logit(t.clamp(1e-4, 1 - 1e-4))
    pred[:, 1] = -10.0
    pred[:, 2:7] = normal_to_Q(tg["axis"], channel_dim=1)
    flips, perm = torch.zeros(1, 3, dtype=torch.bool), torch.arange(3)[None]

    def loss(p):
        return float(fiber_label_loss(p, code, flips, perm, thin=thin, pos_weight_max=1.0, dice_weight=0.0)[1]["fiber_bce"])

    best = loss(pred)
    for shift in (-0.5, 0.5):
        moved = pred.clone(); moved[:, 0] += shift
        assert loss(moved) > best
    m = fiber_label_metrics(pred[0], code[0], thin=thin)
    assert m["fiber_ridge_prec_h"] > 0.95 and m["fiber_ridge_rec_h"] > 0.95
    assert m["fiber_ridge_peak_h"] > 0.99 and m["fiber_ridge_ring_h"] < 0.25
    low = pred.clone(); low[:, 0] = torch.logit((0.4 * t).clamp(1e-4, 1 - 1e-4))  # calibrated but unsure: low peaks
    m_low = fiber_label_metrics(low[0], code[0], thin=thin)
    assert m_low["fiber_ridge_prec_h"] > 0.95 and m_low["fiber_ridge_rec_h"] > 0.95
    assert abs(m_low["fiber_ridge_peak_h"] - 0.4) < 0.01
    off = pred.clone(); off[:, 0] = torch.roll(off[:, 0], 4, dims=2)  # every line 4 vx off
    m_off = fiber_label_metrics(off[0], code[0], thin=thin)
    assert m_off["fiber_ridge_prec_h"] < 0.2 and m_off["fiber_ridge_rec_h"] < 0.2


def test_grown_fiber_head_resumes_outputs_ema_and_optimizer_state():
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import (
        _extend_fiber_opt_state,
        _grown_fiber_layers,
        _warm_start_from_ema,
    )

    torch.manual_seed(0)
    ct = torch.rand(1, 32, 32, 32) * 255
    old = AtlasV9Model(init_backbone="none", grad_checkpointing=False, fiber_head=True)
    old_opt = torch.optim.AdamW(old.parameter_groups(fiber_lr=1e-3), weight_decay=1e-4)
    old(ct)["fiber"].square().mean().backward()
    old_opt.step()
    saved_model, saved_opt = old.state_dict(), old_opt.state_dict()

    new = AtlasV9Model(init_backbone="none", grad_checkpointing=False, fiber_head=True, fiber_extra_dilations=(1, 2))
    grown = _grown_fiber_layers(new, saved_model)
    assert sorted(grown) == [f"heads.fiber.extra.{i}.{w}" for i in (0, 1) for w in ("bias", "weight")]
    new.load_state_dict({**saved_model, **grown}, strict=True)
    assert _grown_fiber_layers(new, new.state_dict()) == {}            # nothing to add once present
    with torch.no_grad():
        a, b = old.eval()(ct), new.eval()(ct)
    for k in a:
        assert torch.equal(a[k], b[k]), k                                # zero residual layers change no output

    opt = torch.optim.AdamW(new.parameter_groups(fiber_lr=1e-3), weight_decay=1e-4)
    opt.load_state_dict(_extend_fiber_opt_state(saved_opt, opt))
    n_old = len(old_opt.param_groups[-1]["params"])
    for p_old, p_new in zip(old_opt.param_groups[-1]["params"], opt.param_groups[-1]["params"][:n_old]):
        assert torch.equal(old_opt.state[p_old]["exp_avg_sq"], opt.state[p_new]["exp_avg_sq"])
    for p in opt.param_groups[-1]["params"][n_old:]:
        assert p not in opt.state                                        # new layers start without Adam state
    for g_old, g_new in zip(old_opt.param_groups[:-1], opt.param_groups[:-1]):
        for p_old, p_new in zip(g_old["params"], g_new["params"]):
            assert (p_old in old_opt.state) == (p_new in opt.state)
            if p_old in old_opt.state:
                assert torch.equal(old_opt.state[p_old]["exp_avg"], opt.state[p_new]["exp_avg"])
    new.train()
    new(ct)["fiber"].square().mean().backward()
    assert all(float(p.grad.abs().sum()) > 0 for n, p in new.named_parameters() if ".extra.0.weight" in n
               and n.startswith("heads.fiber"))                         # the zero layers still learn
    opt.step()

    warm = AtlasV9Model(init_backbone="none", grad_checkpointing=False, fiber_head=True, fiber_extra_dilations=(1, 2))
    _warm_start_from_ema(warm, {"ema_model": saved_model})               # warm start grows the head the same way
    with torch.no_grad():
        assert torch.equal(warm.eval()(ct)["fiber"], a["fiber"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vc_reader EDT runs on CUDA")
def test_l1_presence_loss_is_lowest_at_the_tent_and_needs_tent_targets():
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_label_loss
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q

    fat, code, ident, thin, fiber_targets = _tent_case()
    tent = {**thin, "tent": 5.0}
    tg = fiber_targets(code, *ident, tent)
    t, valid = tg["t_h"], tg["valid_h"]
    pred = torch.zeros(1, 12, *t.shape[1:], device="cuda")
    pred[:, 0] = torch.logit(t.clamp(1e-4, 1 - 1e-4))
    pred[:, 1] = -10.0
    pred[:, 2:7] = normal_to_Q(tg["axis"], channel_dim=1)
    flips, perm = torch.zeros(1, 3, dtype=torch.bool), torch.arange(3)[None]

    def run(p, **kw):
        return fiber_label_loss(p, code, flips, perm, thin=tent, dice_weight=0.0, presence_loss="l1", **kw)[1]

    m = run(pred)
    assert "fiber_l1" in m and "fiber_bce" not in m
    assert float(m["fiber_l1"]) < 0.01                                    # in voxels: ~0 at the target
    half = pred.clone(); half[:, 0] = torch.logit((0.5 * t).clamp(1e-4, 1 - 1e-4))
    v = valid[0]
    expect = 5.0 * float((0.5 * t[0][v]).mean()) + 5.0 * float(torch.sigmoid(torch.tensor(-10.0)))
    assert abs(float(run(half)["fiber_l1"]) - expect) < 1e-3              # T * |p - t|, mean over valid voxels
    for shift in (-0.5, 0.5):
        moved = pred.clone(); moved[:, 0] += shift
        assert float(run(moved)["fiber_l1"]) > float(m["fiber_l1"])
    torch.manual_seed(0)
    noisy = pred + 0.5 * torch.randn_like(pred)                          # off the L1 kink at p = t
    g = noisy.clone().requires_grad_(True)
    eager = fiber_label_loss(g, code, flips, perm, thin=tent, presence_loss="l1")[0]
    gc = noisy.clone().requires_grad_(True)
    comp = fiber_label_loss(gc, code, flips, perm, thin=tent, presence_loss="l1", compile_terms=True)[0]
    (eager + comp).backward()
    assert torch.allclose(eager, comp, rtol=1e-4)
    assert float((~torch.isclose(g.grad, gc.grad, rtol=1e-3, atol=1e-8)).float().mean()) < 1e-4
    with pytest.raises(ValueError):
        fiber_label_loss(pred, code, flips, perm, thin=thin, presence_loss="l1")       # hard lines: no tent
    with pytest.raises(ValueError):
        fiber_label_loss(pred, code, flips, perm, thin=tent, presence_loss="mse")


def test_config_rejects_l1_presence_without_tent(tmp_path):
    import json

    from vesuvius.neural_tracing.winding_models.atlas_surface import train

    base = {"fiber_head": True, "fiber_loss_weight": 0.25, "fiber_thin": True}
    good = tmp_path / "good.json"
    good.write_text(json.dumps({**base, "fiber_thin_tent": 5.0, "fiber_presence_loss": "l1",
                                "fiber_head_extra_dilations": [1, 2]}))
    cfg = train.load_v9_config(good)
    assert cfg["fiber_presence_loss"] == "l1" and cfg["fiber_head_extra_dilations"] == [1, 2]
    for patch in ({"fiber_presence_loss": "l1"}, {"fiber_thin_tent": 5.0, "fiber_presence_loss": "huber"}):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({**base, **patch}))
        with pytest.raises(ValueError):
            train.load_v9_config(bad)
    bad_dec = tmp_path / "bad_dec.json"
    bad_dec.write_text(json.dumps({"fiber_head": False, "fiber_decoder": True}))
    with pytest.raises(ValueError):
        train.load_v9_config(bad_dec)
    good_dec = tmp_path / "good_dec.json"
    good_dec.write_text(json.dumps({**base, "fiber_decoder": True, "fiber_thin_tent": 3.0,
                                    "fiber_fg_weight": 6.0, "fiber_body_weight": 1.0}))
    cfg_dec = train.load_v9_config(good_dec)
    assert cfg_dec["fiber_decoder"] is True and cfg_dec["fiber_fg_weight"] == 6.0


def test_fiber_decoder_parallel_branch_warm_starts_and_bypasses_block_192():
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import FIBER_V2_CHANNELS, AtlasV9Model
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import _warm_start_from_ema

    torch.manual_seed(0)
    plain = AtlasV9Model(init_backbone="none", grad_checkpointing=False)
    dec = AtlasV9Model(init_backbone="none", grad_checkpointing=False, fiber_head=True, fiber_decoder=True,
                       fiber_decoder_checkpoint=True)
    _warm_start_from_ema(dec, {"ema_model": plain.state_dict()})
    ct = torch.rand(1, 32, 32, 32) * 255
    with torch.no_grad():
        a, b = plain.eval()(ct), dec.eval()(ct)
    assert b["fiber"].shape == (1, FIBER_V2_CHANNELS, 32, 32, 32)
    for k in a:
        assert torch.equal(a[k], b[k]), k
    # Fiber-only backward reaches shared y_96/backbone/down_projection, but NOT decoder.block_192!
    dec.train()
    dec.zero_grad(set_to_none=True)
    out = dec(ct)
    out["fiber"].square().mean().backward()
    assert all(p.grad is None for p in dec.decoder.block_192.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in dec.decoder.block_96.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in dec.backbone.down_projection.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in dec.heads["fiber"].parameters())
    groups = dec.parameter_groups(fiber_lr=3e-4)
    assert groups[-1]["name"] == "fiber" and groups[-1]["lr"] == 3e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vc_reader EDT runs on CUDA")
def test_fiber_v2_loss_fg_body_and_tent3_metrics():
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_label_loss, fiber_label_metrics
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q

    fat, code, ident, thin, fiber_targets = _tent_case()
    tent3 = {**thin, "tent": 3.0}
    tg = fiber_targets(code, *ident, tent3)
    t_h, p_h = tg["t_h"], tg["w_h"]
    pred = torch.zeros(1, 14, *t_h.shape[1:], device="cuda")
    pred[:, 0] = torch.logit(t_h.clamp(1e-4, 1 - 1e-4))
    pred[:, 1] = -10.0
    pred[:, 2:7] = normal_to_Q(tg["axis"], channel_dim=1)
    pred[:, 12] = torch.logit(p_h.clamp(1e-4, 1 - 1e-4))
    pred[:, 13] = -10.0
    flips, perm = torch.zeros(1, 3, dtype=torch.bool), torch.arange(3)[None]

    kw = dict(thin=tent3, dice_weight=0.0, fg_weight=6.0, body_weight=1.0, body_dice_weight=0.5)
    l_best, m_best = fiber_label_loss(pred, code, flips, perm, **kw)
    assert "fiber_body_bce" in m_best and "fiber_body_dice" in m_best
    for shift in (-0.5, 0.5):
        moved = pred.clone(); moved[:, 0] += shift
        assert float(fiber_label_loss(moved, code, flips, perm, **kw)[0]) > float(l_best)

    # Metrics work at tent=3.0 including ring (4-5 vx) and body_dice
    m = fiber_label_metrics(pred[0], code[0], thin=tent3)
    assert m["fiber_ridge_prec_h"] > 0.95 and m["fiber_ridge_rec_h"] > 0.95
    assert m["fiber_ridge_peak_h"] > 0.99 and m["fiber_ridge_ring_h"] < 0.01
    assert m["fiber_body_dice_h"] > 0.99

    # Compiled vs eager match on 14-ch output
    torch.manual_seed(0)
    noisy = pred + 0.5 * torch.randn_like(pred)
    g1 = noisy.clone().requires_grad_(True)
    l1, _ = fiber_label_loss(g1, code, flips, perm, compile_terms=False, **kw)
    g2 = noisy.clone().requires_grad_(True)
    l2, _ = fiber_label_loss(g2, code, flips, perm, compile_terms=True, **kw)
    (l1 + l2).backward()
    assert torch.allclose(l1, l2, rtol=1e-4, atol=1e-6)
    assert torch.allclose(g1.grad, g2.grad, rtol=1e-3, atol=1e-8)

    # bf16 pred (FiberDecoder under autocast) produces finite loss & grads matching fp32 closely
    g_bf = noisy.to(torch.bfloat16).detach().requires_grad_(True)
    l_bf, _ = fiber_label_loss(g_bf, code, flips, perm, compile_terms=True, **kw)
    l_bf.backward()
    assert torch.isfinite(l_bf) and torch.isfinite(g_bf.grad).all()
    assert torch.allclose(l_bf, l2, rtol=1e-2, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Triton filter_small_cc_3d & compiled losses test")
def test_sync_free_cc_and_compiled_192_losses():
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        band_ridge_integer_loss,
        integer_crossing_slope_loss,
        sheet_integer_loss,
        snap_slope_loss,
    )
    from vesuvius.neural_tracing.winding_models.kernels.components import filter_small_cc_3d

    # 1. filter_small_cc_3d CUDA vs CPU exact match
    lab = torch.zeros((3, 16, 16, 16), dtype=torch.int32)
    lab[0, 2:4, 2, 2] = 1         # 2 vx (<5)
    lab[0, 8:14, 8, 8] = 2        # 6 vx (>=5)
    lab[2, 5:10, 5, 5] = 1        # 5 vx (>=5)
    lab[2, 12:15, 12, 12] = 2     # 3 vx (<5)
    k_cpu, s_cpu = filter_small_cc_3d(lab, 5)
    k_gpu, s_gpu = filter_small_cc_3d(lab.cuda(), 5)
    assert torch.equal(k_cpu, k_gpu.cpu()) and torch.equal(s_cpu, s_gpu.cpu())

    # 2. Sync-free & compiled integer_crossing_slope, band_ridge_integer, snap_slope, sheet_integer
    torch.manual_seed(0)
    phi = torch.randn(2, 1, 16, 16, 16, device="cuda", requires_grad=True)
    snap = (0.05 * torch.randn(2, 1, 16, 16, 16, device="cuda")).requires_grad_(True)
    bp = torch.rand(2, 1, 16, 16, 16, device="cuda")
    ct = torch.ones(2, 16, 16, 16, device="cuda")
    for fn, args in (
        (integer_crossing_slope_loss, (phi, ct)),
        (band_ridge_integer_loss, (phi, bp, ct)),
        (snap_slope_loss, (snap, phi.detach(), ct)),
    ):
        r_e = fn(*args)
        r_c = torch.compile(fn)(*args)
        assert torch.allclose(r_e[0], r_c[0], rtol=1e-4, atol=1e-6)
    # Empty-weight edge cases (zero foreground / zero band) return finite 0 loss and finite 0 grad
    l_r0, m_r0 = band_ridge_integer_loss(phi, torch.zeros_like(bp), ct)
    l_s0, m_s0 = snap_slope_loss(snap, torch.zeros_like(phi), ct)
    assert float(l_r0) == 0.0 and math.isnan(float(m_r0["ridge_frac_mae"]))
    assert float(l_s0) == 0.0 and float(m_s0["snap_slope_viol"]) == 0.0
    l_sh0, m_sh0 = sheet_integer_loss(
        phi,
        torch.zeros(2, dtype=torch.long, device="cuda"),
        torch.zeros(2, 16, 3, device="cuda"),
        torch.zeros(2, 16, dtype=torch.bool, device="cuda"),
        coord_shape=(16, 16, 16),
    )
    assert float(l_sh0) == 0.0 and math.isnan(float(m_sh0["sheet_int_mae"]))


def test_unified_64ch_shared_decoder_exact_merge_and_crosstalk():
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
        DECODER_WIDTHS,
        FIBER_V2_CHANNELS,
        AtlasV9Model,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import _warm_start_from_ema

    torch.manual_seed(0)
    src = AtlasV9Model(
        init_backbone="none",
        grad_checkpointing=False,
        pooled_phasor_grid=8,
        phase_snap_width=16,
        phase_snap_extra_dilations=(8,),
        fiber_head=True,
        fiber_decoder=True,
        fiber_decoder_checkpoint=False,
    )
    # Give snap & phasor non-zero out_proj weights so we verify snap/phasor channel alignment too!
    with torch.no_grad():
        src.heads["snap"].out_proj.weight.normal_(0.0, 0.1)
        src.heads["phasor"].out_proj.weight.normal_(0.0, 0.1)
    unified = AtlasV9Model(
        init_backbone="none",
        grad_checkpointing=False,
        widths=(DECODER_WIDTHS[0], DECODER_WIDTHS[1], 128, 64),
        decoder_ctx_48=True,
        decoder_ctx_96=True,
        phase_head_res=True,
        extra_vit_blocks=2,
        pooled_phasor_grid=8,
        phase_snap_width=16,
        phase_snap_extra_dilations=(8,),
        fiber_head=True,
        fiber_decoder=False,
        fiber_out_channels=FIBER_V2_CHANNELS,
    )
    _warm_start_from_ema(unified, {"ema_model": src.state_dict()})

    ct = torch.rand(1, 32, 32, 32) * 255
    with torch.no_grad():
        a = src.eval()(ct)
        b = unified.eval()(ct)
    assert b["fiber"].shape == (1, FIBER_V2_CHANNELS, 32, 32, 32)
    # Exact step-0 parity for BOTH every winding output AND all 15 fiber channels!
    for k in (
        "band", "Q", "phi_24_c", "delta_phi_48", "delta_phi_96",
        "phi_96", "phasor_delta_96", "snap_192", "phi_192", "fiber",
    ):
        assert torch.allclose(a[k], b[k], atol=1e-5, rtol=1e-5), (k, float((a[k] - b[k]).abs().max()))

    # Verify full bidirectional sheet <-> fiber crosstalk gradients at 96³ & 192³, AND step-1 grads on extra ViT blocks!
    unified.train()
    opt = torch.optim.SGD(unified.parameters(), lr=1e-2)
    opt.zero_grad(set_to_none=True)
    out = unified(ct)
    (out["band"].square().mean() + out["phi_96"].square().mean() + out["phi_192"].square().mean() + out["fiber"].square().mean()).backward()
    assert float(unified.heads["band"].weight.grad[:, 32:].abs().sum()) > 0
    assert float(unified.heads["snap"].inp.weight.grad[:, 32:64].abs().sum()) > 0
    assert float(unified.heads["delta_phi_96"].weight.grad[:, 64:].abs().sum()) > 0
    assert float(unified.heads["fiber"].weight.grad[:, :32].abs().sum()) > 0
    assert float(unified.decoder.proj_96[0].weight.grad[:32, 64:].abs().sum()) > 0
    assert float(unified.decoder.proj_96[0].weight.grad[32:, :64].abs().sum()) > 0
    assert float(unified.decoder.ctx_96.c1[0].weight.grad[64:, :64].abs().sum()) > 0
    assert float(unified.decoder.ctx_96.c2[1].weight.grad[:64].abs().sum()) > 0
    assert float(unified.decoder.block_192.second.weight.grad[:32, 32:].abs().sum()) > 0
    assert float(unified.decoder.block_192.second.weight.grad[32:, :32].abs().sum()) > 0
    assert float(unified.decoder.ctx_48.c2[1].weight.grad.abs().sum()) > 0
    # Extra ViT blocks & nonlinear ResidualPhaseHeads wake up immediately on step 1!
    for ph_name in ("phi_24", "delta_phi_48"):
        assert float(unified.heads[ph_name].res_out.weight.grad.abs().sum()) > 0
    for bi in (10, 11):
        assert float(unified.backbone.blocks[bi].attn.proj.weight.grad.abs().sum()) > 0
        assert float(unified.backbone.blocks[bi].mlp.fc2.weight.grad.abs().sum()) > 0
    opt.step()
    # On step 2, qkv / fc1 / gamma_1 / gamma_2 and ResidualPhaseHead.res_block all receive non-zero gradients too!
    opt.zero_grad(set_to_none=True)
    out2 = unified(ct)
    (out2["band"].square().mean() + out2["phi_96"].square().mean() + out2["phi_192"].square().mean() + out2["fiber"].square().mean()).backward()
    for ph_name in ("phi_24", "delta_phi_48"):
        assert float(unified.heads[ph_name].res_block.c1[0].weight.grad.abs().sum()) > 0
        assert float(unified.heads[ph_name].res_block.c2[0].weight.grad.abs().sum()) > 0
    for bi in (10, 11):
        assert float(unified.backbone.blocks[bi].attn.qkv.weight.grad.abs().sum()) > 0
        assert float(unified.backbone.blocks[bi].mlp.fc1.weight.grad.abs().sum()) > 0
        assert float(unified.backbone.blocks[bi].gamma_1.grad.abs().sum()) > 0
        assert float(unified.backbone.blocks[bi].gamma_2.grad.abs().sum()) > 0


def test_fiber_sheet_ortho_loss_is_zero_when_orthogonal_and_scale_invariant():
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_sheet_ortho_loss
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q

    shape = (8, 8, 8)
    n = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1, 1).expand(1, 3, *shape)
    t_h = torch.tensor([0.0, 1.0, 0.0]).view(1, 3, 1, 1, 1).expand(1, 3, *shape)
    t_v = torch.tensor([0.0, 0.0, 1.0]).view(1, 3, 1, 1, 1).expand(1, 3, *shape)
    q_n = normal_to_Q(n, channel_dim=1)
    q_h = normal_to_Q(t_h, channel_dim=1)
    q_v = normal_to_Q(t_v, channel_dim=1)
    bp = torch.full((1, 1, *shape), 0.9)
    ct = torch.ones((1, *shape))
    # Build 14-ch fiber pred with strong body logits; V parallel to n must NOT incur any ortho loss!
    fib_ortho = torch.cat([torch.zeros(1, 2, *shape), q_h, q_n, torch.full((1, 2, *shape), 4.0)], dim=1)
    l_ok, m_ok = fiber_sheet_ortho_loss(q_n, fib_ortho, bp, ct)
    assert float(l_ok) < 1e-5 and float(m_ok["fiber_ortho_nt2"]) < 1e-4

    # Scale invariance: scaling Q_n or Q_h by 5x or 0.2x still gives 0 when orthogonal
    l_sc, _ = fiber_sheet_ortho_loss(5.0 * q_n, torch.cat([torch.zeros(1, 2, *shape), 0.2 * q_h, 3.0 * q_v, torch.full((1, 2, *shape), 4.0)], dim=1), bp, ct)
    assert float(l_sc) < 1e-4

    # Parallel (t_h = n) has high loss and drives gradients into Q_pred and Q_h ONLY (never Q_v or body logits)!
    q_n_g = q_n.clone().requires_grad_(True)
    fib_bad = torch.cat([torch.zeros(1, 2, *shape), q_n.clone(), q_n.clone(), torch.full((1, 2, *shape), 4.0)], dim=1).requires_grad_(True)
    l_bad, m_bad = fiber_sheet_ortho_loss(q_n_g, fib_bad, bp, ct)
    assert float(l_bad) > 0.8 and float(m_bad["fiber_ortho_nt2"]) > 0.95
    l_bad.backward()
    assert float(q_n_g.grad.abs().sum()) > 0 and float(fib_bad.grad[:, 2:7].abs().sum()) > 0
    assert float(fib_bad.grad[:, 7:12].abs().sum()) == 0.0  # V axis is NOT constrained by sheet normal!
    assert float(fib_bad.grad[:, 12:].abs().sum()) == 0.0  # body logits are detached!


def test_clean_6ch_dual_masked_concentric_hv_encode_decode_and_loss():
    """Verify 6-ch clean dual-masked concentric H/V encoding, independent valid_h / valid_v masks,
    exact along-sheet-only negatives (zero cross-sheet negatives), and thin-oval V-fiber tracking."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import (
        decode_fiber_labels_oh,
        encode_clean_fiber_labels,
        rasterize_concentric_hfiber_box,
        rasterize_concentric_vfiber_cube,
        track_clean_vfibers_cube,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import fiber_label_loss, fiber_targets

    # 1) Concentric H-fiber rasterizer: sheet in XY plane (z=16, normal=+Z), H-fiber along +X at y=24, width=10
    shape = (32, 48, 48)
    xs = np.linspace(4.0, 44.0, 41, dtype=np.float32)
    pts_h = np.stack([np.full_like(xs, 16.0), np.full_like(xs, 24.0), xs], axis=-1)
    nrm_h = np.zeros_like(pts_h); nrm_h[:, 0] = 1.0  # normal = +Z
    gy, gx = np.meshgrid(np.arange(4, 44, dtype=np.float32), np.arange(4, 44, dtype=np.float32), indexing="ij")
    patch_pts = np.stack([np.full_like(gy, 16.0), gy, gx], axis=-1).reshape(-1, 3)

    pos_h, amb_h, neg_h, cl_h, axis_h = rasterize_concentric_hfiber_box(
        [(pts_h, nrm_h, 10.0)], [], patch_pts, np.zeros(3, dtype=np.int32), shape
    )
    assert pos_h[16, 24, 24] and cl_h[16, 24, 24] > 0.95
    # Across-sheet (+/- n = z=16 +- 5) MUST NEVER be marked negative (strictly along-sheet neg only!)
    assert not neg_h[11, 24, 24] and not neg_h[21, 24, 24]
    # Along-sheet outside Amber (y = 24 + 5 + 4 + 2 = 35, z=16) MUST be Cyan negative!
    assert neg_h[16, 35, 24] and neg_h[16, 13, 24]
    # Amber halo in across-sheet direction (z=16 +- 4 = 12, 20) is ignored (~pos & ~neg)
    assert amb_h[12, 24, 24] and not pos_h[12, 24, 24] and not neg_h[12, 24, 24]

    # 2) Thin-oval border-to-border V-fiber tracker & rasterizer on a synthetic 96^3 cube (sheet normal=+X)
    S = 96
    pv_raw = np.zeros((S, S, S), dtype=np.float32)
    axis_v_in = np.zeros((3, S, S, S), dtype=np.float32)
    axis_v_in[0] = 1.0  # vertical along +Z
    normal_q = np.zeros((3, S, S, S), dtype=np.float32)
    normal_q[2] = 1.0  # sheet normal = +X -> along-sheet b = Y!
    zz, yy, xx = np.meshgrid(np.arange(S), np.arange(S), np.arange(S), indexing="ij")
    # Put one border-to-border vertical fiber at (y=48, x=48), oval wider in Y than X, plus one short floating stub!
    pv_raw = np.exp(-0.5 * (((yy - 48.0) / 4.0) ** 2 + ((xx - 48.0) / 2.0) ** 2)).astype(np.float32)
    # Punch a 20-vx H-fiber crossing gap in the middle (z=40..59) -> must be bridged as Amber link!
    pv_raw[40:60] = 0.0
    # Add a floating stub at (y=20, x=20, z=30..50) -> must be rejected by border-to-border filter!
    stub = np.exp(-0.5 * (((yy - 20.0) / 2.5) ** 2 + ((xx - 20.0) / 2.0) ** 2)).astype(np.float32)
    pv_raw[30:50] = np.maximum(pv_raw[30:50], stub[30:50])

    tracks = track_clean_vfibers_cube(pv_raw, axis_v_in, normal_q)
    assert len(tracks) == 1, f"Expected 1 border-to-border track (stub rejected), got {len(tracks)}"
    pos_v, amb_v, neg_v, cl_v, axis_v = rasterize_concentric_vfiber_cube(tracks, pv_raw, (S, S, S))
    assert pos_v[20, 48, 48] and cl_v[20, 48, 48] > 0.9
    # Bridged gap z=50 is Amber (NOT pos, NOT neg)
    assert amb_v[50, 48, 48] and not pos_v[50, 48, 48] and not neg_v[50, 48, 48]
    # Thin oval check: wider along sheet Y (pos_v at y=48+3, x=48) than across sheet X (NOT pos_v at y=48, x=48+2)
    assert pos_v[20, 51, 48] and not pos_v[20, 48, 50]
    # Zero cross-sheet negatives along X!
    assert not neg_v[20, 48, 53] and not neg_v[20, 48, 43]
    # Along-sheet Cyan negative flanking along Y!
    assert neg_v[20, 48 + 9, 48] or neg_v[20, 48 + 8, 48]

    # 3) 6-ch encode -> decode -> fiber_targets -> fiber_label_loss with DISJOINT valid_h and valid_v masks!
    vh = torch.from_numpy(pos_h | neg_h)
    vv = torch.zeros(shape, dtype=torch.bool)
    pv_small = torch.zeros(shape, dtype=torch.float32)
    clv_small = torch.zeros(shape, dtype=torch.float32)
    vv[4:10, 4:10, 4:10] = True  # completely disjoint from vh (which is around z=16)!
    pv_small[6:8, 6:8, 6:8] = 1.0
    clv_small[6:8, 6:8, 6:8] = 1.0
    axis_m = torch.from_numpy(axis_h)
    axis_m[0, 6:8, 6:8, 6:8] = 1.0
    code6 = encode_clean_fiber_labels(
        torch.from_numpy(pos_h.astype(np.float32)), pv_small,
        torch.from_numpy(cl_h), clv_small, axis_m, vh, vv,
    )
    assert code6.shape == (6, *shape) and code6.dtype == torch.uint8
    flips = torch.zeros((1, 3), dtype=torch.bool)
    perm = torch.tensor([[0, 1, 2]], dtype=torch.long)
    ft = fiber_targets(code6[None], flips, perm, thin={"tent": 3.0})
    assert torch.equal(ft["valid_h"][0], vh)
    assert torch.equal(ft["valid_v"][0], vv)
    assert not (ft["valid_h"][0] & ft["valid_v"][0]).any()
    pred = torch.zeros((1, 14, *shape), requires_grad=True)
    loss, met = fiber_label_loss(
        pred, code6[None], flips, perm,
        body_weight=0.5, fg_weight=6.0, thin=None,
    )
    assert torch.isfinite(loss) and float(loss) > 0.0 and float(met["fiber_cubes"]) == 1.0
    loss.backward()
    # Both H and V heads receive gradients strictly on their own valid masks!
    assert float(pred.grad[0, 0][vh].abs().sum()) > 0 and float(pred.grad[0, 0][~vh].abs().sum()) == 0.0
    assert float(pred.grad[0, 1][vv].abs().sum()) > 0 and float(pred.grad[0, 1][~vv].abs().sum()) == 0.0
    assert float(pred.grad[0, 12][vh].abs().sum()) > 0 and float(pred.grad[0, 12][~vh].abs().sum()) == 0.0
    assert float(pred.grad[0, 13][vv].abs().sum()) > 0 and float(pred.grad[0, 13][~vv].abs().sum()) == 0.0


@pytest.mark.parametrize("from_decoder", [False, True])
def test_warm_start_keeps_the_first_14_channels_of_a_15_channel_fibre_head(from_decoder, capsys):
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import DECODER_WIDTHS, AtlasV9Model
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import _warm_start_from_ema

    torch.manual_seed(0)
    kw = dict(init_backbone="none", grad_checkpointing=False, fiber_head=True)
    wide = dict(kw, widths=(DECODER_WIDTHS[0], DECODER_WIDTHS[1], 128, 64), decoder_ctx_96=True)
    old = (AtlasV9Model(**kw, fiber_decoder=True, fiber_decoder_checkpoint=False) if from_decoder
           else AtlasV9Model(**wide, fiber_out_channels=15))
    sd = old.state_dict()
    if from_decoder:                                                       # a checkpoint from when it had 15 outputs
        for k in ("heads.fiber.out_proj.weight", "heads.fiber.out_proj.bias"):
            sd[k] = torch.cat([sd[k], torch.randn_like(sd[k][:1])])
    new = AtlasV9Model(**wide, fiber_out_channels=14)
    _warm_start_from_ema(new, {"ema_model": sd})
    assert "kept fibre output channels 0-13" in capsys.readouterr().out
    ct = torch.rand(1, 32, 32, 32) * 255
    with torch.no_grad():
        a, b = old.eval()(ct)["fiber"], new.eval()(ct)["fiber"]
    assert b.shape[1] == 14 and torch.allclose(a[:, :14], b, atol=1e-5, rtol=1e-5)
