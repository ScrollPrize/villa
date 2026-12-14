"""Regression tests for direct full-resolution integer phase and v9 transfer."""
import json
from pathlib import Path

import pytest
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface import losses, train
from vesuvius.neural_tracing.winding_models.atlas_surface.flow import velocity_energy
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    AtlasV9Model, PhaseRefinementHead, ordered_phase_warp, ordered_phase_metrics, folded_phase_warp, flow_phase_warp, chart_metrics,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import infer_cube_all_windings, extract_ordered_windings


def test_v10_warm_start_and_full_resolution_gradient():
    torch.manual_seed(13)
    v9 = AtlasV9Model(init_backbone="none")
    model = AtlasV9Model(init_backbone="none", direct_phase_192=True)
    state = v9.state_dict()
    train._warm_start_from_ema(model, {"ema_model": state})
    head = model.heads["delta_phi_192"]
    assert head.weight.numel() == 32 and head.weight.count_nonzero() == 0
    assert torch.equal(model.heads["phi_24"].weight, v9.heads["phi_24"].weight)
    state.pop("heads.phi_24.weight")
    with pytest.raises(RuntimeError, match="phi_24"):
        train._warm_start_from_ema(model, {"ema_model": state})

    ct = torch.randint(10, 240, (1, 32, 32, 32), dtype=torch.uint8)
    with torch.no_grad():
        model.heads["phi_24"].weight.fill_(0.01)
    out = model(ct)
    assert out["phi_192"].shape == (1, 1, 32, 32, 32)
    assert out["phi_192"].dtype == torch.float32
    assert out["phi_192"].mean().abs() > 1e-4
    torch.testing.assert_close(out["phi_192"], losses.trilinear_upsample_3d(out["phi_96"], (32,) * 3))
    with torch.no_grad():
        teacher = model(ct, phase_only=True)
        assert set(teacher) == {"phi_96"}
        torch.testing.assert_close(teacher["phi_96"], out["phi_96"])
    out["phi_192"].mean().backward()
    assert head.weight.grad.norm() > 0


@pytest.mark.parametrize("version", ["10_1", "10_2", "11", "12"])
def test_split_phase_preserves_v9_gradients_and_trains_refinement(version):
    torch.manual_seed(17)
    config = Path(__file__).parent / f"configs/atlas_joint_192_v{version}.json"
    cfg = json.loads(config.read_text())
    v9 = AtlasV9Model(init_backbone="none").eval()
    split = AtlasV9Model(init_backbone="none", direct_phase_192=cfg["direct_phase_192"],
                         split_phase_supervision=cfg["split_phase_supervision"],
                         phase_refinement_width=cfg.get("phase_refinement_width", 0),
                         flow_phase=cfg.get("flow_phase", False),
                         ordered_phase=cfg.get("ordered_phase", False)).eval()
    train._warm_start_from_ema(split, {"ema_model": v9.state_dict()})
    head = split.heads["delta_phi_192"]
    if version in ("10_2", "11", "12"):
        assert sum(p.numel() for p in head.parameters()) == {"11": 593900, "12": 593867}.get(version, 593801)
        assert head.projection.bias.count_nonzero() == 0
        weight = head.projection.weight
        partial = dict(v9.state_dict(), **{"heads.delta_phi_192.projection.weight": weight})
        with pytest.raises(RuntimeError, match="spatial"):
            train._warm_start_from_ema(split, {"ema_model": partial})
    else:
        weight = head.weight
    assert weight.count_nonzero() == 0
    with torch.no_grad():
        # A zero kernel would hide gradient leakage through decoder features.
        weight.normal_(std=.02)
    groups = split.parameter_groups()
    for param in head.parameters():
        assert [g["name"] for g in groups if any(p is param for p in g["params"])] == ["refinement"]
    pts = torch.full((2, 8, 3), 16.)
    pts[..., 0] = torch.tensor([[8.], [24.]])
    pts[..., 1] = torch.arange(4., 12.)
    normals = torch.zeros_like(pts)
    normals[..., 0] = 1
    ct = torch.randint(10, 240, (1, 32, 32, 32), dtype=torch.uint8)
    batch = dict(ct=ct, target_band=torch.zeros_like(ct), code=torch.ones_like(ct),
                 target_normal=torch.zeros(1, 3, 32, 32, 32, dtype=torch.int8),
                 sheet_pts_zyx=pts, sheet_normals=normals, sheet_valid=torch.ones(2, 8, dtype=torch.bool),
                 sheet_cube_idx=torch.zeros(2, dtype=torch.long), sheet_wrap_id=torch.arange(2))
    with torch.no_grad():
        torch.testing.assert_close(split(ct)["phi_96"], v9(ct, phase_only=True)["phi_96"])
    for model in (v9, split):
        loss, metrics = train._V9TrainStepModule(model)(
            batch, torch.device("cpu"), dict(cfg, split_phase_supervision=model is split),
            band_guided_scale=0., mv_scale=0., ema_model=None,
        )
        loss.backward()
    assert metrics["integer_loss"] > 0
    if version == "10_2":
        assert metrics["mono192"].isfinite() and 0 <= metrics["reverse192"] <= 1
    if version in ("11", "12"):
        assert metrics["axis_min_step"] > 0 and metrics["axis_reverse"] == 0
    assert all(p.grad.norm() > 0 for p in head.parameters())
    actual = dict(split.named_parameters())
    for name, p in v9.named_parameters():
        torch.testing.assert_close(actual[name].grad, p.grad, rtol=0, atol=0)


def test_ordered_warp_repairs_teacher_and_survives_extreme_stretches():
    torch.manual_seed(20)
    axes = torch.tensor([1, -1, 2, -2, 3, -3])
    coords = torch.meshgrid(*[torch.arange(24.)] * 3, indexing="ij")
    base = torch.stack([a.sign() * coords[abs(int(a))-1] * .08 for a in axes])[:, None]
    base[:, :, 9:13, 9:13, 9:13] -= 1.
    ct = torch.ones_like(base[:, 0])
    controls = torch.randn(6, 2, 24, 24, 24) * 10
    result, detected = ordered_phase_warp(base, controls, ct)
    torch.testing.assert_close(detected, axes)
    stats = ordered_phase_metrics(result, detected, ct)
    assert stats["axis_min_step"] > .002 and stats["axis_reverse"] == 0
    for i, a in enumerate(axes):
        assert (a.sign() * result[i, 0].diff(dim=abs(int(a))-1) > 0).all()


@pytest.mark.parametrize("axis", [1, -2, 3])
def test_ordered_extraction_unique_crossings_and_invalid_field(axis):
    zyx = torch.meshgrid(*[torch.arange(16.)] * 3, indexing="ij")
    dim = abs(axis) - 1
    field = (zyx[dim] - 7.5) * (.25 if axis > 0 else -.25)
    out = folded_phase_warp(field[None, None], torch.zeros(1, 4, 16, 16, 16), torch.ones_like(field))
    out["band"] = torch.full_like(field[None, None], 5.)
    out["band"].select((dim + 1) % 3 + 2, 8).fill_(-10.)
    result = extract_ordered_windings(out)
    assert [m["k"] for m in result["windings"]] == [-1, 0, 1] and not result["rejected_levels"]
    for m in result["windings"]:
        assert abs(m["verts_zyx"][:, dim] - (7.5 + m["k"] * (4 if axis > 0 else -4))).max() < 1e-4
        assert len(m["faces"]) >= 450 and m["band_p"].min() < .01
    out["chart_phase"][:, 8].fill_(10)
    with pytest.raises(ValueError, match="strictly monotone"):
        extract_ordered_windings(out)


@pytest.mark.parametrize("shape", ["hairpin", "S"])
def test_bending_warp_preserves_material_order_through_turns(shape):
    u, v, s = torch.meshgrid(*[torch.arange(32.) - 15.5] * 3, indexing="ij")
    base = (.12 * (s - .8 * v))[None, None]
    controls = torch.zeros(1, 4, 32, 32, 32)
    bend = torch.tanh(s * .55) if shape == "hairpin" else torch.sin(s * .43)
    controls[:, 3] = v / 12 * bend
    out = folded_phase_warp(base, controls, torch.ones_like(base))
    stats = chart_metrics(out)
    assert stats["axis_min_step"] > 0 and stats["warp_min_step"] > 0
    world = out["phi_192"][0, 0]
    transitions = ((world[..., 1:] > 0) != (world[..., :-1] > 0)).sum(-1)
    assert transitions.max() >= 3
    out["band"] = torch.ones_like(base)
    result = extract_ordered_windings(out)
    assert not result["rejected_levels"]
    assert sum(m["k"] == 0 for m in result["windings"]) == 1


@pytest.mark.slow
@pytest.mark.parametrize("flow", [False, True])
def test_fit_folded_stack_with_integer_supervision(flow):
    """Learn a three-crossing S from point labels, synthetic band and coordinate features."""
    torch.manual_seed(71)
    u, y, s = torch.meshgrid(*[torch.arange(32.) - 15.5] * 3, indexing="ij")
    base = (.12 * (s - .8 * y))[None, None]
    ct = torch.ones_like(base)
    feat = torch.zeros(1, 32, 32, 32, 32)
    feat[0, 0], feat[0, 1] = s / 16, y / 16
    # The target bends y = v + A(s) * (1 - (v / 15.5)^2). Invert analytically.
    amp, freq = -6., .51
    a = amp * torch.sin(s * freq)
    v = 2 * (y - a) / (1 + (1 - 4 * a * (y - a) / 15.5**2).sqrt())
    target = .12 * (s - .8 * v)
    band = (2. - 25. * (target - target.round()).abs())[None, None]
    k = torch.arange(-1, 2)
    v0 = torch.linspace(-14, 14, 130)
    s0 = k[:, None] / .12 + .8 * v0
    y0 = v0 + amp * torch.sin(s0 * freq) * (1 - (v0 / 15.5)**2)
    dy = (1 + amp * torch.cos(s0 * freq) * freq * .8 * (1 - (v0 / 15.5)**2)
          - 2 * amp * torch.sin(s0 * freq) * v0 / 15.5**2)
    pts = torch.stack((torch.rand_like(y0) * 26 - 13, y0, s0), -1) + 15.5
    normals = torch.stack((dy * 0, dy * 0 - .8, dy), -1)
    head = PhaseRefinementHead(32, 32, ordered_warp=not flow, flow=flow)
    warp = flow_phase_warp if flow else folded_phase_warp
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0008)

    def crossings(field):
        positive = field[16, 16] > 0
        return int((positive[1:] != positive[:-1]).sum())

    assert crossings(target) == 3 and crossings(base[0, 0]) == 1
    for _ in range(200):
        optimizer.zero_grad()
        out = warp(base, head(feat, base, band), ct)
        pred = out["phi_192"]
        loss, metrics = losses.phase_gt_loss(
            base[:, :, ::2, ::2, ::2], base[:, :, ::8, ::8, ::8], pts, normals,
            s0.abs() < 13, torch.zeros(3, dtype=torch.long), k + 1, coord_shape=(32,) * 3,
            deep_sup_weight=0., phi_192=pred, fine_residual=pred - base, localization_weight=.05,
        )
        if flow:
            loss = loss + .05 * velocity_energy(out["flow_step"])
        if metrics["phase_case_a_mae"] < .025 and crossings(pred[0, 0]) == 3:
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        optimizer.step()
    assert metrics["phase_case_a_mae"] < .025 and crossings(pred[0, 0]) == 3
    assert chart_metrics(out)["axis_reverse"] == 0
    result = extract_ordered_windings(dict(out, band=band))
    assert not result["rejected_levels"]
    assert sum(m["k"] == 0 for m in result["windings"]) == 1


def test_ordered_warp_can_change_gaps_independently():
    x = torch.arange(32.).expand(1, 1, 32, 32, 32)
    controls = torch.zeros(1, 2, 32, 32, 32)
    ct = torch.ones_like(x)
    before, _ = ordered_phase_warp(x * .1, controls, ct)
    controls[:, 1, :, :, 6:10] = .25
    controls[:, 1, :, :, 20:24] = -.25
    after, _ = ordered_phase_warp(x * .1, controls, ct)
    gap_change = (after - before).diff(dim=-1)
    assert gap_change[..., 7].min() > 0 and gap_change[..., 21].max() < 0
    assert after.diff(dim=-1).min() > 0


def test_ordered_extraction_reports_boundary_split():
    field = torch.arange(16.).expand(16, 16, 16).clone() - 5.
    field[7:9] += 8.
    phase = field.movedim(-1, 0)[None]
    chart = dict(chart_phase=phase, order_axis=torch.tensor([3]),
                 warp_u=torch.arange(16.).expand(1, 16, 16),
                 warp_v=torch.arange(16.).expand_as(phase), band=torch.ones_like(phase[:, None]))
    out = extract_ordered_windings(chart)
    assert 0 in out["rejected_levels"]
    assert 0 not in {w["k"] for w in out["windings"]}


def test_spatial_head_phase_periodicity_and_band_conditioning():
    torch.manual_seed(19)
    head = PhaseRefinementHead(32, 32)
    feat = torch.randn(1, 32, 8, 8, 8)
    phase = torch.rand(1, 1, 8, 8, 8)
    logits = torch.randn_like(phase)
    zero = head(feat, phase, logits)
    assert zero.count_nonzero() == 0
    zero.mean().backward()
    assert head.projection.weight.grad.norm() > 0
    with torch.no_grad():
        head.projection.weight.normal_(std=.02)
        pred = head(feat, phase, logits)
        torch.testing.assert_close(pred, head(feat, phase + 1, logits), atol=1e-7, rtol=1e-5)
        assert not torch.allclose(pred, head(feat, phase + .25, logits))
        assert not torch.allclose(pred, head(feat, phase, -logits))


def test_refiner_uses_distant_phase_and_band_with_fixed_decoder_features():
    torch.manual_seed(21)
    head = PhaseRefinementHead(32, 32).eval()
    with torch.no_grad():
        head.projection.weight.normal_(std=.02)
    feat = torch.zeros(1, 32, 32, 16, 16)
    phase = torch.rand(1, 1, 32, 16, 16, requires_grad=True)
    logits = torch.randn_like(phase, requires_grad=True)
    pred = head(feat, phase, logits)
    pred[0, 0, 2, 2, 2].backward()
    # No local convolution or interpolation reaches the opposite corner.
    for x in (phase, logits):
        assert x.grad[0, 0, -8:, -8:, -8:].norm() > 0
    with torch.no_grad():
        logits[:, :, -8:, -8:, -8:] += 5.
        changed = head(feat, phase, logits)
        assert (pred - changed)[0, 0, 2, 2, 2].abs() > 1e-7


@pytest.mark.parametrize("sign", [-1, 1])
def test_monotonicity_penalizes_local_reversals_only_in_refinement(sign):
    # A dip at the center is invisible to the centered derivative at that point.
    coarse = (sign * torch.arange(7.)[:, None, None] * .05).expand(1, 7, 5, 5).requires_grad_()
    ct = torch.ones_like(coarse)
    def measure(residual, mask=ct):
        sums, counts = losses.phase_monotonicity_sums(coarse, coarse.detach() + residual, mask, .01)
        return sums / counts.clamp_min(1)

    torch.testing.assert_close(measure(.27), torch.zeros(2))
    torch.testing.assert_close(measure(-.5 * coarse.detach()), torch.zeros(2))
    residual = torch.zeros_like(coarse)
    residual[:, 3] = -sign * .09
    residual.requires_grad_()
    penalty, fraction = measure(residual)
    assert fraction.item() == pytest.approx(2 / 5)
    assert penalty.item() == pytest.approx((.05 / .035)**2 / 5)
    penalty.backward()
    assert coarse.grad is None
    assert measure(residual.detach() - .01 * residual.grad)[0] < penalty
    ct[:, 3] = 0
    torch.testing.assert_close(measure(residual), torch.zeros(2))
    torch.testing.assert_close(measure(residual, torch.zeros_like(ct)), torch.zeros(2))


def test_integer_huber_checks_both_neighbors():
    # The continuous Huber minimizer is 0.51 but the integer minimum is 0.
    values = [torch.tensor([-1., 0.51, 0.65])]
    _, c = losses._eval_case_a_loss(values, [0], 1.)
    assert c.item() == pytest.approx(.51, abs=1e-5)
    _, m = losses._eval_case_a_loss(values, [0], 1., integer_offset=True)
    assert m.item() == 0


@pytest.mark.parametrize("ids", [[4, 5], [-1, -1], [4, -1], [-1], [4]])
def test_integer_targets_and_voxel_localization(ids):
    n = len(ids)
    shape = (32, 16, 16)
    pts = torch.zeros(n, 8, 3)
    pts[..., 0] = torch.arange(n)[:, None] * 8 + 8
    pts[..., 1] = torch.arange(4., 12.)
    pts[..., 2] = 8.
    normals = torch.zeros_like(pts)
    normals[..., 0] = 1.
    valid = torch.ones(n, 8, dtype=torch.bool)
    idx = torch.zeros(n, dtype=torch.long)
    field = (3 - torch.arange(32.) / 8)[:, None, None].expand(shape)[None, None]
    def evaluate(offset):
        fine = torch.full_like(field, offset, requires_grad=True)
        loss, metrics = losses.phase_gt_loss(
            field[:, :, ::2, ::2, ::2], field[:, :, ::8, ::8, ::8], pts, normals, valid, idx,
            torch.tensor(ids), phi_192=field + fine, fine_residual=fine,
            coord_shape=shape, deep_sup_weight=0, localization_weight=.05,
        )
        return loss, metrics, fine
    assert evaluate(2.)[0].item() == pytest.approx(0., abs=1e-6)
    loss, metrics, fine = evaluate(.25)
    assert loss > 0
    assert metrics["phase_localization_loss"].item() == pytest.approx(1.5)
    loss.backward()
    assert fine.grad.sum() > 0


def test_direct_extraction_preserves_fractional_error():
    field = (torch.arange(16.) / 8 + .25)[:, None, None].expand(16, 16, 16)
    band = torch.zeros_like(field)
    band[8] = 1
    result = infer_cube_all_windings(band, torch.zeros(5, *field.shape), phi_192=field)
    assert result["c_cube"] == 0
    torch.testing.assert_close(result["phi_aligned"], field)
    assert [w["k"] for w in result["windings"]] == [1, 2]
    for w in result["windings"]:
        assert abs(w["verts_zyx"][:, 0] - (w["k"] * 8 - 2)).max() < 1.e-4
        assert w["band_p"].max() < .01


def test_validation_scores_raw_192_and_ablates_only_the_new_head():
    # Coarse surfaces at z=8,24. Shift only the final prediction by four
    # voxels. Circular realignment would erase this error completely.
    base = ((torch.arange(16.) * 2 + .5 - 8) / 16)[None, :, None, None].expand(1, 16, 16, 16)
    final = losses.trilinear_upsample_3d(base[None], (32,) * 3)[0] + .25
    band = torch.zeros_like(final)
    band[:, [8, 24]] = 1
    pts = torch.full((2, 8, 3), 16.)
    pts[:, :, 0] = torch.tensor([[8.], [24.]])
    normals = torch.zeros_like(pts)
    normals[..., 0] = 1
    mask = band[0].byte()
    stats = losses.evaluate_implicit_cube(
        band, torch.zeros(5, 32, 32, 32), base, torch.zeros(1, 8, 8, 8), torch.zeros_like(base),
        torch.ones_like(mask), mask, mask * 255, torch.zeros(3, 32, 32, 32),
        pts, normals, torch.ones(2, 8, dtype=torch.bool), torch.arange(2), phi_192_single=final,
        monotonicity_margin=.01,
    )
    assert stats["cert_extract_err"] == pytest.approx(4.)
    assert stats["extract_err"] == pytest.approx(4.)
    assert stats["masked_cert_err"] == 12
    assert stats["coarse_extract_recall"] == 1
    assert stats["extract_recall"] == 0
    assert stats["fine_recall_gain"] == -1
    assert stats["delta_phi_192_rms"] == pytest.approx(.25)
    assert stats["reverse192"] == stats["mono192"] == 0
    assert stats["err_true_cert"] < 1e-4


def test_v10_config_resume_takes_precedence(tmp_path):
    config = Path(__file__).parent / "configs/atlas_joint_192_v10.json"
    resume = tmp_path / "last.pt"
    resume.touch()
    cfg = train.load_v9_config(config, resume=str(resume))
    assert cfg["direct_phase_192"] and cfg["warm_start"] == ""
