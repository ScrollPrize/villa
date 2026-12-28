"""Regression checks for single-field localization and migration from the no-fiber model."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from . import infer_v15, losses_v15, neighbors, train
from .losses import integer_crossing_slope_loss
from .model import V15

CONFIG = Path(__file__).parent / "configs" / "atlas30k_v15.json"
SIDE = 40


def _planes(spacing=8, ids=(0, 1), displacement=0., sign=1.):
    pts = torch.full((len(ids), 16, 3), 10.)
    pts[..., 0] += torch.arange(len(ids))[:, None] * spacing
    pts[..., 1] += torch.arange(16)
    normals = torch.zeros_like(pts)
    normals[..., 0] = 1.
    sheets = (pts, normals, torch.ones_like(pts[..., 0], dtype=torch.bool),
              torch.zeros(len(ids), dtype=torch.long), torch.tensor(ids, dtype=torch.long))
    z = torch.arange(SIDE).view(1, 1, SIDE, 1, 1).float()
    phi = (sign * (z - 10 + displacement) / spacing + 3).expand(1, 1, SIDE, SIDE, SIDE).clone()
    return phi.requires_grad_(), sheets


def _localize(phi, sheets, coarse=None, code=None):
    if code is None:
        code = torch.ones_like(phi[:, 0], dtype=torch.uint8)
    return losses_v15.surface_localization_loss(
        phi, coarse if coarse is not None else phi, *sheets, code=code, cfg=losses_v15.DEFAULTS
    )


@pytest.mark.parametrize("spacing,sign", [(8, 1.), (16, -1.)])
@pytest.mark.parametrize("ids", [(9, 10), (-1, -1)])
def test_placement_uses_voxels_and_preserves_sign_symmetry(spacing, sign, ids):
    phi, sheets = _planes(spacing, ids, displacement=.5, sign=sign)
    place, cross, metrics = _localize(phi, sheets)
    assert metrics["scaled_fraction"] == 1
    assert place.item() == pytest.approx(.125, abs=1e-5)
    assert cross.item() == pytest.approx(0.)
    place.backward()
    assert sign * phi.grad.sum() > 0
    # The slope denominator must not reward increasing steepness.
    assert phi.grad[:, :, 8].abs().max() == 0


def test_certified_slip_and_ambiguous_unknown():
    phi, sheets = _planes(ids=(3, 5))
    assert _localize(phi, sheets)[0] > 1.0
    phi, sheets = _planes(ids=(-1,), displacement=4.)
    # Half-turn ties must not choose an arbitrary winding. Keep within-patch constancy.
    place, cross, _ = _localize(phi, sheets)
    assert place.item() < 1e-6 and cross.item() == 0
    varied = phi + torch.arange(SIDE).view(1, 1, 1, SIDE, 1) * .001
    assert _localize(varied, sheets)[0] > 0


def test_plateau_reversal_and_separation_mask():
    coarse, sheets = _planes(ids=(-1,))
    flat = torch.full_like(coarse, 3., requires_grad=True)
    place, cross, m = _localize(flat, sheets, coarse)
    assert place.item() < 1e-6 and cross > 0 and m["scaled_fraction"] == 0
    assert _localize(6 - coarse, sheets, coarse)[1] > cross
    cross.backward()
    assert flat.grad.abs().sum() > 0 and coarse.grad is None
    code = torch.ones_like(flat[:, 0], dtype=torch.uint8)
    code[:, 12] = 2
    assert _localize(flat, sheets, coarse, code)[1] == 0
    assert integer_crossing_slope_loss(flat, code)[0] > 0


def test_empty_sheet_rank_stays_connected():
    phi, sheets = _planes(ids=())
    place, cross, _ = _localize(phi, sheets)
    assert place.item() == cross.item() == 0
    (place + cross).backward()
    assert phi.grad is not None and not phi.grad.any()


def _config(tmp_path, **patch):
    data = json.loads(CONFIG.read_text())
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**data, "warm_start": "", **patch}))
    return train.load_v9_config(path)


def test_v15_config_isolated_from_legacy_losses(tmp_path):
    cfg = _config(tmp_path)
    assert cfg["architecture"] == V15
    assert not any(k.startswith(("hfiber_", "fiber_", "phasor_loss", "multiview_")) for k in cfg)
    for patch in ({"hfiber_loss_weight": 1.}, {"phase_snap_width": 0}, {"placement_slope_min": .3},
                  {"placement_beta_vx": 0}, {"phase_gt_192_weight": 1.}, {"crossing_margin": float("nan")},
                  {"quad_backend": "bad"}, {"neighbor_stride": 127}, {"neighbor_stride": 192}, {"neighbor_batch_prob": 1.1}):
        with pytest.raises(ValueError):
            _config(tmp_path, **patch)


def test_migrate_train_and_infer(tmp_path):
    torch.manual_seed(15)
    cfg = _config(tmp_path, side=32, pooled_phasor_grid=8, neighbor_stride=16)
    previous = dict(cfg)
    previous.pop("architecture")
    old = train.build_v9_model(previous, init_backbone="none", grad_checkpointing=False).eval()
    for key in ("phasor", "snap"):
        torch.nn.init.normal_(old.heads[key].out_proj.weight, std=.02)
    torch.nn.init.normal_(old.heads["delta_phi_96"].weight, std=.01)
    net = train.build_v9_model(cfg, init_backbone="none", grad_checkpointing=False).eval()
    train._warm_start_from_ema(net, {"ema_model": old.state_dict()})
    assert "delta_phi_96" not in net.heads
    torch.nn.init.zeros_(old.heads["delta_phi_96"].weight)
    ct = torch.randint(1, 240, (1, 32, 32, 32), dtype=torch.uint8)
    with torch.no_grad():
        hint = torch.randn(1, 3, 16, 16, 16)
        ref, out = old(ct), net(ct, neighbor=hint)
        for key in ("band", "Q", "phi_96", "phi_192", "snap_192"):
            assert torch.equal(out[key], ref[key])
        assert "delta_phi_96" not in out
    del old, ref
    probe = net(ct)
    assert not probe["base_192"].requires_grad
    base_params = list(net.heads["phi_24"].parameters()) + list(net.heads["delta_phi_48"].parameters())
    grads = torch.autograd.grad(probe["phi_192"].mean(), base_params, allow_unused=True)
    assert all(g is None for g in grads)
    del probe
    pts, nrm, valid, idx, ids = _planes()[1]
    code = torch.ones_like(ct)
    batch = dict(ct=ct, code=code, target_band=code * 170, target_normal=torch.zeros(1, 3, 32, 32, 32, dtype=torch.int8),
                 sheet_pts_zyx=pts, sheet_normals=nrm, sheet_valid=valid, sheet_cube_idx=idx, sheet_wrap_id=ids)
    batch["target_normal"][:, 0] = 127
    step = train._V9TrainStepModule(net.train())
    loss, stats = step(batch, ct.device, cfg)
    assert torch.isfinite(loss) and "placement_loss" in stats and "phasor_place" not in stats
    loss.backward()
    for name in ("phi_24", "delta_phi_48", "band", "Q", "phasor", "snap"):
        grads = [p.grad for p in net.heads[name].parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(g.abs().max() > 0 for g in grads), name
    assert torch.count_nonzero(net.decoder.neighbor.weight.grad) == 0
    net.zero_grad(set_to_none=True)
    from copy import deepcopy
    ema = deepcopy(net).eval().requires_grad_(False)
    batch.update(mv_has_pair=True, mv_cube_idx=0, mv_ct_pair=ct, mv_shift_zyx=torch.tensor([0, 16, 0]))
    loss, stats = step(batch, ct.device, cfg, ema_model=ema)
    assert stats["conditioned"] == 1 and stats["overlap_loss"] > 0
    loss.backward()
    assert net.decoder.neighbor.weight.grad.norm() > 0
    assert all(p.grad is None for p in ema.parameters())
    del ema
    torch.nn.init.normal_(net.decoder.neighbor.weight, std=.1)
    path = tmp_path / "v15.pt"
    torch.save({"cfg": cfg, "ema_model": net.state_dict()}, path)
    del step, net
    restored, _ = infer_v15.load_model(path, ct.device)
    with torch.no_grad():
        assert torch.equal(restored(ct)["phi_192"], out["phi_192"])
        assert not torch.equal(restored(ct, neighbor=hint)["phi_192"], out["phi_192"])
    batch.update(scroll=["synthetic"], low_xyz=torch.zeros(1, 3, dtype=torch.long), val_source=["tile"])
    metrics = train.run_validation(restored, [batch], ct.device, tmp_path, step=0, n_vis_cubes=0)
    assert metrics["n_cert_cubes"] == 1
    assert "coarse_extract_err" in metrics and "delta_phi_96_rms" not in metrics
    assert train.compute_best_selection_score(metrics, train.ANCHORED_SELECTION) == 1 - metrics["cert_anchor_recall"]
    # Background figures: same metrics and the same images as rendering them inline.
    procs, shown = [], {}
    for name, figure_procs in (("inline", None), ("background", procs)):
        again = train.run_validation(restored, [batch], ct.device, tmp_path / name, step=0, n_vis_cubes=1,
                                     figure_procs=figure_procs)
        assert again == pytest.approx(metrics, nan_ok=True)
        assert all(proc.wait() == 0 for proc in procs)
        shown[name] = {p.name: p.read_bytes() for p in (tmp_path / name / "vis_val").iterdir()}
    assert len(procs) == 1 and len(shown["inline"]) == 3 and shown["inline"] == shown["background"]
    train.run_validation(restored, [batch], ct.device, tmp_path / "picked", step=0, is_main=False,
                         figure_labels={("synthetic", (0, 0, 0)): "other0_x0_y0", ("elsewhere", (0, 0, 0)): "cube0"})
    picked = {p.name.replace("other0_x0_y0", "cube0"): p.read_bytes() for p in (tmp_path / "picked/vis_val").iterdir()}
    assert picked == shown["inline"]
    # Paired crops: scored alone and given the neighbour, drawn once, without changing the ordinary metrics.
    key = ("synthetic", (0, 0, 0))
    for shift in ((0, 16, 0), (16, 0, 0)):
        paired = train.run_validation(restored, [batch], ct.device, tmp_path / f"pair{shift[0]}", step=0, n_vis_cubes=0,
                                      pairs={key: (ct[0], shift)}, pair_labels={key: "cube0"})
        assert {k: paired[k] for k in metrics} == pytest.approx(metrics, nan_ok=True)
        assert paired["pair_cubes"] == 1 and paired["pair_extract_err_alone"] == pytest.approx(metrics["extract_err"])
        assert paired["pair_overlap_alone"] != paired["pair_overlap_given"]
        assert "1 crops" in train.val_pairs.pair_line(0, paired)
        assert [p.name for p in (tmp_path / f"pair{shift[0]}/vis_val").iterdir()] == ["pair_000000_cube0_synthetic_z0.png"]
    row, = json.loads((tmp_path / "background" / "val_cubes" / "000000.json").read_text())
    # A side group is reported but leaves every other metric, including the selection score, without its cubes.
    key = (str(batch["scroll"][0]), tuple(batch["low_xyz"][0].tolist()))
    side = train.run_validation(restored, [batch], ct.device, tmp_path / "side", step=0, n_vis_cubes=0,
                                cube_groups={key: ("old",)}, side_groups=frozenset({"old"}))
    assert side["old_extract_recall"] == metrics["extract_recall"]
    assert "extract_recall" not in side and "cert_anchor_recall" not in side
    assert row["scroll"] == "synthetic" and row["cert_anchor_recall"] == pytest.approx(metrics["cert_anchor_recall"])


def test_expand_val_windows_keeps_current_windows_first():
    from vesuvius.neural_tracing.winding_models.atlas_surface.expand_val_windows import expand_val_windows

    pool = [dict(scroll_idx=s, low_xyz=[0, 0, 192 * i], n_patches=2, wrap_ids={"0": 0, "1": 1} if i % 2 else {})
            for s in (0, 1) for i in range(20)]
    index = dict(val_windows=[dict(pool[1], val_source="highz")], val_highz_pool=pool, val_tile_pool=[],
                 train_windows=[1, 2])
    out = expand_val_windows(index, 15)
    keys = [(w["scroll_idx"], w["low_xyz"][2]) for w in out["val_windows"]]
    assert out["val_windows"][0] == index["val_windows"][0] and len(set(keys)) == len(keys) == 15
    assert all(w["wrap_ids"] for w in out["val_windows"]) and out["train_windows"] == [1, 2]
    assert len(index["val_windows"]) == 1


def test_label_rich_val_windows(monkeypatch):
    from vesuvius.neural_tracing.winding_models.atlas_surface import expand_val_windows as E

    rows, cols = np.meshgrid(np.arange(0, 192, 4.0), np.arange(0, 192, 4.0), indexing="ij")
    flat = lambda z: np.stack([cols, rows, np.full_like(rows, z)], -1).astype(np.float32)
    bent = np.stack([cols, rows, 90 + np.abs(cols - 96)], -1).astype(np.float32)
    surfaces = dict(a=flat(50.0), b=flat(60.0), c=bent)
    monkeypatch.setattr(E, "_surface", lambda path: (surfaces[path], np.ones(rows.shape, bool)))
    patches = [dict(path=k, bbox_min=[0, 0, 0], bbox_max=[192, 192, 192]) for k in "abc"]
    window = dict(scroll_idx=0, low_xyz=[0, 0, 0], wrap_ids={"0": 0, "1": 1, "2": -1})
    stats = E.label_stats(window, patches)
    assert 3.2 < stats["area"] < 3.5 and stats["spacing"] == 10 and 40 < stats["bend"] < 50
    assert E.label_groups(window, stats) == ["dense", "curved", "tight"]
    assert E.label_groups(dict(window, wrap_ids={}), stats) == ["unnumbered"]

    def win(s, i, wraps):
        return dict(scroll_idx=s, low_xyz=[0, 0, 192 * i], n_patches=2, wrap_ids={str(k): k for k in range(wraps)})
    pool = [win(s, i, 2 if i else 0) for s in (0, 1) for i in range(10)]
    area = {E.window_key(w): dict(area=w["low_xyz"][2] / 576, bend=0.0, spacing=None) for w in pool}
    current = [dict(w, val_source="highz") for w in (pool[1], pool[0], pool[10], pool[11])]
    index = dict(val_windows=current, val_highz_pool=pool, val_tile_pool=[], train_windows=[1], scrolls=[{}, {}])
    out = E.select_by_labels(index, area, per_scroll=3, n_keep=2, exclude=frozenset({(1, 0, 0, 192 * 9)}))
    keys = [E.window_key(w) for w in out["val_windows"]]
    # The empty unnumbered window outside n_keep goes; each scroll fills up with its densest usable windows.
    assert keys[:3] == [E.window_key(w) for w in (pool[1], pool[0], pool[11])]
    assert {(k[0], k[3] // 192) for k in keys[3:]} == {(0, 9), (0, 8), (1, 8), (1, 7)}
    assert out["train_windows"] == [1] and all("val_groups" in w for w in out["val_windows"])


def test_neighbor_gauge_and_placement():
    ct = torch.ones(1, 8, 8, 8)
    ct[:, :2] = 0
    phi = torch.linspace(-2, 2, ct.numel()).reshape(1, 1, 8, 8, 8).requires_grad_()
    def features(phase):
        return neighbors.prediction_features(dict(phi_192=phase, band=phi), ct)
    hint = features(phi)
    assert not hint.requires_grad and not hint[:, :, 0].any()
    torch.testing.assert_close(hint, features(-phi + 3), atol=3e-6, rtol=0)
    for axis, sign in ((a, s) for a in range(3) for s in (1, -1)):
        target = torch.zeros_like(hint[0])
        shift = [0, 0, 0]
        shift[axis] = 4 * sign
        neighbors.add_neighbor(target, hint[0], shift)
        lo, hi = target.chunk(2, dim=axis + 1)
        missing, covered = (lo, hi) if sign > 0 else (hi, lo)
        assert not missing.any()
        assert torch.equal(covered, hint[0].chunk(2, dim=axis + 1)[int(sign < 0)])


class _Planes(torch.nn.Module):
    """CT encodes a global coordinate. Neighboring tiles disagree by sign and turns."""
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, ct, neighbor=None):
        self.calls.append(None if neighbor is None else neighbor.clone())
        x = ct[:, None].float()
        phase = (x - 1) / 8
        if x[0, 0, 0, 0, 0] > 1:
            phase = 5 - phase
        return dict(phi_192=phase, band=torch.zeros_like(x), Q=x.expand(-1, 5, -1, -1, -1))


@pytest.mark.parametrize("conditioned", [True, False])
def test_volume_round_trip(tmp_path, conditioned):
    from vc_reader.reader import open_zarr
    ct = np.broadcast_to(np.arange(1, 40, dtype=np.uint16), (16, 15, 39)).copy()
    ct[:, 0, 4:] = 0
    model = _Planes().eval()
    path = tmp_path / "fields.zarr"
    stats = infer_v15.predict_volume(model, ct, path, device=torch.device("cpu"), side=16,
                                     stride=8, conditioned=conditioned, scratch=tmp_path)
    assert stats == dict(tiles=4, components=1, conflicting_edges=0)
    assert model.calls[:4] == [None] * 4
    if conditioned:
        assert len(model.calls) == 8
        assert all(x[:, 2].any() for x in model.calls[4:])
        assert not model.calls[4][:, :, :, :, :4].any()
        assert not model.calls[-1][:, :, :, :, 4:].any()
    else:
        assert len(model.calls) == 4
    def read(key):
        return open_zarr(str(path / key))[:]
    np.testing.assert_array_equal(read("component"), ct != 0)
    np.testing.assert_allclose(read("phase"), np.where(ct, (ct.astype(float) - 1) / 8, 0), atol=1e-6)
    np.testing.assert_allclose(read("band"), (ct != 0) * .5, atol=1e-6)
    np.testing.assert_allclose(read("Q")[0], ct, atol=1e-5)


def test_reject_ambiguous_gauge_and_slips():
    fields = np.ones((7, 4, 4, 4), np.float32)
    assert infer_v15._relation(fields, fields) is None
    box = (slice(None),) * 3
    for component, turns in ((1, 1), (2, .25)):
        parts = [(fields, (1, 1, 0), box, box), (fields, (component, 1, turns), box, box)]
        blended, owner = infer_v15._blend(parts, fields.shape[1:], fields[0])
        assert (owner == 1).all() and (blended[0] == 1).all()


def test_neighbor_dataset_shared_augmentation_resume_and_holdouts(monkeypatch):
    from . import dataset
    volume = np.random.default_rng(8).integers(1, 240, size=(80, 80, 80), dtype=np.uint8)
    y, x = np.mgrid[20:53:2, 20:53:2]
    plane = np.stack([x, y, np.full_like(x, 36)], axis=-1).astype("f")
    patch = dict(path="plane", bbox_min=[20, 20, 36], bbox_max=[52, 52, 36])
    index = dict(scrolls=[dict(scroll="test", volume="ct", z_cut=52, patches=[patch])],
                 train_windows=[dict(scroll_idx=0, low_xyz=[20, 20, 20], n_patches=1)])
    ds = dataset.AtlasV9Dataset(index, "train", side=32, jitter_vx=0, batch_size=2,
                                multiview_every_n_batches=0, neighbor_batch_prob=1.,
                                neighbor_stride=16, enable_intensity_aug=False)
    ds._volumes[0] = volume
    monkeypatch.setattr(ds, "_get_surface", lambda path: (plane, np.ones_like(x, dtype=bool)))
    def train_tile(scroll, xyz, side):
        assert xyz[2] + side <= 52
        return "train"
    monkeypatch.setattr(dataset, "split_window_tile", train_tile)
    item = ds[2]
    assert item["mv_has_pair"] and not ds[3]["mv_has_pair"]
    shift = item["mv_shift_zyx"].tolist()
    assert sorted(map(abs, shift)) == [0, 0, 16]
    target, source = neighbors.overlap(32, shift)
    assert torch.equal(item["ct"][target], item["mv_ct_pair"][source])
    ds.sample_offset = 2
    replay = ds[0]
    assert torch.equal(item["mv_ct_pair"], replay["mv_ct_pair"])
    monkeypatch.setattr(dataset, "split_window_tile", lambda *a, **k: "val")
    fallback = ds[0]
    assert not fallback["mv_has_pair"]
    for key in ("ct", "target_band", "sheet_pts_zyx"):
        assert torch.equal(item[key], fallback[key])


def _holdout_dataset(monkeypatch, boxes, **options):
    """A 32-voxel crop at the centre of a plane, with validation blocks (xyz bounds) around it."""
    from . import dataset
    volume = np.random.default_rng(8).integers(1, 240, size=(96, 96, 96), dtype=np.uint8)
    y, x = np.mgrid[2:93:2, 2:93:2]
    plane = np.stack([x, y, np.full_like(x, 48)], axis=-1).astype("f")
    patch = dict(path="plane", bbox_min=[2, 2, 48], bbox_max=[92, 92, 48])
    index = dict(scrolls=[dict(scroll="test", volume="ct", z_cut=96, patches=[patch, dict(patch, held_out=True)],
                               holdout_boxes=boxes)],
                 train_windows=[dict(scroll_idx=0, low_xyz=[32, 32, 32], n_patches=1)])
    monkeypatch.setattr(dataset, "split_window_tile", lambda *a, **k: pytest.fail("hashed tiles must not apply"))
    ds = dataset.AtlasV9Dataset(index, "train", side=32, batch_size=1, multiview_every_n_batches=0,
                                enable_intensity_aug=False, **options)
    ds._volumes[0] = volume
    monkeypatch.setattr(ds, "_get_surface", lambda path: (plane, np.ones_like(x, dtype=bool)))
    return ds


def test_holdout_boxes_stop_jitter_and_neighbors(monkeypatch):
    boxes = [[[64, 0, 0], [96, 96, 96]], [[0, 0, 0], [96, 32, 96]], [[0, 64, 64], [32, 96, 96]]]
    ds = _holdout_dataset(monkeypatch, boxes, jitter_vx=12, neighbor_batch_prob=1., neighbor_stride=16)
    lows, paired = [], 0
    read = ds._read_ct
    monkeypatch.setattr(ds, "_read_ct", lambda vol, s, low: lows.append(np.array(low)) or read(vol, s, low))
    for i in range(60):
        item = ds[i]
        assert item["sheet_pts_zyx"].shape[0] == 1  # the held-out copy of the plane is never a label
        paired += item["mv_has_pair"]
    lows = np.array(lows)[:, ::-1]
    for lo, hi in np.array(boxes):
        assert not ((lows < hi) & (lows + 32 > lo)).all(axis=1).any()
    assert paired and lows[:, 0].min() < 32 and lows[:, 1].max() > 32  # still moves where nothing is held out
    with pytest.raises(RuntimeError, match="overlaps a validation block"):
        read(ds._volumes[0], 0, np.array([32, 32, 40]))


def test_training_window_inside_a_holdout_box_is_an_error(monkeypatch):
    ds = _holdout_dataset(monkeypatch, [[[40, 40, 40], [80, 80, 80]]], jitter_vx=4)
    with pytest.raises(RuntimeError, match="lies in a validation block"):
        ds[0]


def _quad_inputs():
    # Two equidistant planes plus a partially clipped and tilted sheet.
    sheets = []
    for z, slope in ((4., 0.), (8., 0.), (14., .25)):
        q = np.array([[[z, -1, 0], [z, 13, 0], [z + slope, -1, 15], [z + slope, 13, 15]]], np.float32)
        center = q.mean(1)
        n = np.array([[15., 0., -slope]], np.float32)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        sheets.append(dict(quads=q, centroids=center, tri1_n=n, tri2_n=n,
                           radii=np.linalg.norm(q - center[:, None], axis=-1).max(1)))
    return sheets


def test_quads_binned_in_input_order():
    from ..kernels import quad_cuda as cuda, quad_sdf as cpu
    if cpu._load_native_lib() is None:
        pytest.skip("No C++ compiler")
    packed, offsets, ids = cuda.pack_quads(17, _quad_inputs(), shell=4.5, half=3.)
    assert len(offsets) == 5 * 5 * 3 + 1
    assert offsets[0] == 0 and offsets[-1] == len(ids)
    assert len(packed) == 3
    for lo, hi in zip(offsets, offsets[1:]):
        assert (ids[lo:hi].diff() > 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("scale", [1., .5])
def test_cuda_quad_parity_and_rank_device(scale):
    from . import dataset as ds
    from ..kernels import quad_cuda as cuda, quad_sdf as cpu
    sheets = _quad_inputs()
    kwargs = dict(shell=ds.SHELL * scale, half=ds.HALF * scale, lateral=ds.LATERAL * scale,
                  near_normal=ds.NEAR_NORMAL * scale)
    original = torch.cuda.current_device()
    device = torch.device("cuda", torch.cuda.device_count() - 1)
    for side in (16, 17):
        packed = cuda.pack_quads(side, sheets, shell=kwargs["shell"], half=kwargs["half"])
        want = cpu.compute_exact_quad_sdf_native(side, sheets, **kwargs)
        got = cuda.quad_distances(packed, side, device, **kwargs)
        assert torch.cuda.current_device() == original
        for a, b in zip(want, got):
            assert b.device == device
            np.testing.assert_array_equal(a, b.cpu().numpy())
        flags = np.random.default_rng(0).integers(0, 8, size=(side,) * 3, dtype=np.uint8)
        flips, perm = (True, True, False), (1, 2, 0)
        batch = dict(ct=torch.zeros(1, side, side, side), quad_inputs=[(packed, torch.from_numpy(flags), flips, perm)])
        ds.materialize_quad_targets(batch, device, scale)
        band, code, *_ = ds._sheet_labels(*want[:4], flags & 1 != 0, flags & 2 != 0, flags & 4 != 0, scale)
        for key, array in (("target_band", band), ("code", code)):
            np.testing.assert_array_equal(batch[key][0].cpu().numpy(), ds.apply_oh_np_vol(array, flips, perm))
        expected = np.stack([ds.apply_oh_np_vol(want[3][a], flips, perm) * (-1 if flips[a] else 1) for a in perm])
        np.testing.assert_array_equal(batch["target_normal"][0].cpu().numpy(), expected)


def test_val_figures_keep_fixed_cubes_and_rotate_the_rest():
    windows = [dict(scroll_idx=0, low_xyz=[0, 0, i], wrap_ids={"0": 0, "1": 1} if i else {}) for i in range(21)]
    turns = [train.pick_val_figures(windows, ["s"], 2, 6, turn) for turn in range(4)]
    assert turns == [train.pick_val_figures(windows, ["s"], 2, 6, turn) for turn in range(4)]
    assert all(len(set(t.values())) == len(t) == 8 for t in turns)
    assert all(t["s", (0, 0, 1)] == "cube0" and t["s", (0, 0, 2)] == "cube1" for t in turns)
    others = [key for t in turns[:3] for key, label in t.items() if label.startswith("other")]
    assert len(set(others)) == 18 and ("s", (0, 0, 0)) not in others


def test_val_pairs_spread_over_certified_high_z_windows():
    from .val_pairs import pair_windows, read_pairs

    windows = [dict(scroll_idx=0, low_xyz=[64, 64, 64 + i], val_source="tile" if i % 3 == 0 else "highz",
                    wrap_ids={"0": 0, "1": 1} if i % 2 else {"0": 0}) for i in range(60)]
    picked = pair_windows(windows, 10)
    assert len(picked) == 10 and all(w["val_source"] == "highz" and len(w["wrap_ids"]) == 2 for w in picked)
    assert picked[0]["low_xyz"][2] < 70 and picked[-1]["low_xyz"][2] > 115 and pair_windows(windows, 0) == []

    class Data:
        scrolls = [dict(scroll="s")]
        def _get_volume(self, _):
            return None
        def _read_ct(self, _vol, _si, low):
            return np.ones((4, 4, 4), np.uint8) if low[2] > 64 or low[0] > picked[-1]["low_xyz"][2] else None

    pairs = read_pairs(Data(), picked, 32)
    assert len(pairs) == 10 and {shift for _, shift in pairs.values()} <= {(0, 0, 32), (32, 0, 0)}
