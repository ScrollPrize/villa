"""Tests of the lightweight winding model and its loss on small synthetic fields."""
import torch

from vesuvius.neural_tracing.winding_models.atlas_lite.losses import (
    distinct_sheets_apart_loss,
    phase_curvature_ceiling_loss,
    points_on_integers,
)
from vesuvius.neural_tracing.winding_models.atlas_lite.model import AtlasLiteModel, AtlasLiteViT, build_lite_model
from vesuvius.neural_tracing.winding_models.atlas_lite.train import lr_scale, snap_scale

SIDE = 64


def _ramp(slope: float = 0.05) -> torch.Tensor:
    """Phase rising along z: `slope` wraps per voxel, shape (1, 1, SIDE, SIDE, SIDE)."""
    z = torch.arange(SIDE, dtype=torch.float32)
    return (slope * z)[None, None, :, None, None].expand(1, 1, SIDE, SIDE, SIDE).contiguous()


def _plane(z: float, n: int = 64) -> torch.Tensor:
    """`n` points (z, y, x) on the plane at height `z`."""
    g = torch.linspace(8.0, SIDE - 9.0, int(n ** 0.5))
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    return torch.stack((torch.full_like(yy, z), yy, xx), dim=-1).reshape(-1, 3)


def _sheets(zs):
    pts = torch.stack([_plane(z) for z in zs])
    return pts, torch.ones(pts.shape[:2], dtype=torch.bool), torch.zeros(len(zs), dtype=torch.long)


def test_model_outputs_and_detail_bound():
    model = AtlasLiteModel(width=8, depth=1, bottleneck_blocks=1, heads=2, side=32).eval()
    torch.nn.init.normal_(model.detail.weight, std=5.0)
    with torch.no_grad():
        out = model(torch.rand(1, 1, 32, 32, 32))
    assert out["band"].shape == out["phi_192"].shape == (1, 1, 32, 32, 32) and out["Q"].shape == (1, 5, 32, 32, 32)
    assert out["phi_96"].shape == (1, 1, 16, 16, 16) and out["phi_24_c"].shape == (1, 1, 4, 4, 4)
    assert torch.allclose(out["phi_192"], out["base_192"] + out["delta_phi_192"])
    assert float(out["delta_phi_192"].abs().max()) <= 0.5


def test_known_wraps_sit_on_their_integers_in_either_direction():
    phi = _ramp()                                    # integers 1, 2, 3 at z = 20, 40, 60
    pts, valid, cube = _sheets([20.0, 40.0, 60.0])
    shape = (SIDE,) * 3
    for wraps in ([7, 8, 9], [9, 8, 7]):             # the winding direction is not known in advance
        r = points_on_integers(phi, cube, pts, valid, shape, wrap_id=torch.tensor(wraps))
        assert bool(r["certified"].all()) and float(r["abs_err"].max()) < 1e-4
    r = points_on_integers(phi, cube, pts, valid, shape, wrap_id=torch.tensor([7, 9, 8]))   # wrong order
    assert float(r["abs_err"].max()) > 0.9


def test_unlabelled_sheet_is_level_and_targets_its_nearest_integer():
    pts, valid, cube = _sheets([26.0])               # phase 1.3 everywhere on the sheet
    r = points_on_integers(_ramp(), cube, pts, valid, (SIDE,) * 3, wrap_id=torch.tensor([-1]))
    assert not bool(r["certified"].any())
    assert float(r["iso_err"][0]) < 1e-4 and abs(float(r["snap_err"][0]) - 0.3) < 1e-4
    # a sheet cutting across the level sets: its mean is the integer 2, but it is not level
    tilted = pts.clone()
    tilted[..., 0] = 40.0 + (tilted[..., 2] - (SIDE - 1) / 2) * 0.5
    r = points_on_integers(_ramp(), cube, tilted, valid, (SIDE,) * 3, wrap_id=torch.tensor([-1]))
    assert float(r["snap_err"][0]) < 1e-3 and float(r["iso_err"][0]) > 0.25


def test_distinct_sheets_must_be_a_wrap_apart():
    pts, valid, cube = _sheets([20.0, 40.0])
    normals = torch.zeros_like(pts)
    normals[..., 0] = 1.0
    flags = torch.ones(2, dtype=torch.bool)
    args = (cube, pts, normals, valid, flags, ~flags, torch.ones(2))
    apart, n = distinct_sheets_apart_loss(torch.tensor([1.0, 2.0]), *args)
    assert n == 1 and float(apart) < 1e-3
    together, _ = distinct_sheets_apart_loss(torch.tensor([1.0, 1.0]), *args)      # a flat phase
    assert float(together) > 0.99
    both_known, n = distinct_sheets_apart_loss(torch.tensor([1.0, 1.0]), cube, pts, normals, valid, flags, flags, torch.ones(2))
    assert n == 0 and float(both_known) == 0.0


def test_vit_trunk_has_the_same_outputs():
    model = build_lite_model(arch="vit", width=8, dim=32, blocks=1, heads=2, side=32).eval()
    assert isinstance(model, AtlasLiteViT) and isinstance(build_lite_model(width=8, depth=1, bottleneck_blocks=1, heads=2, side=32), AtlasLiteModel)
    with torch.no_grad():
        out = model(torch.rand(2, 1, 32, 32, 32) * 255)
    assert out["band"].shape == (2, 1, 32, 32, 32) and out["Q"].shape == (2, 5, 32, 32, 32)
    assert out["phi_192"].shape == (2, 1, 32, 32, 32) and out["phi_24_c"].shape == (2, 1, 4, 4, 4)
    assert float(out["delta_phi_192"].abs().max()) <= 0.5


def test_v9_simple_keeps_the_trunk_and_swaps_the_phase_stack():
    from vesuvius.neural_tracing.winding_models.atlas_lite.train import parameter_groups
    from vesuvius.neural_tracing.winding_models.atlas_lite.v9_simple import AtlasV9SimplePhase
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model

    torch.manual_seed(0)
    v9 = AtlasV9Model(init_backbone="none", pooled_phasor_grid=4).eval()
    ct = torch.rand(1, 1, 32, 32, 32) * 255
    with torch.no_grad():
        before = v9(ct)
    coarse = v9.heads["phi_24"].weight.clone()
    model = AtlasV9SimplePhase(v9, detail_max=0.5).eval()
    assert not any(k.startswith(("v9.heads.phi_24", "v9.heads.delta_phi", "v9.heads.phasor")) for k in model.state_dict())
    with torch.no_grad():
        out = model(ct)
    # Band and orientation are the regular model's own; the ramp starts as its 1/8 phase head, the detail at zero.
    assert torch.equal(out["band"], before["band"]) and torch.equal(out["Q"], before["Q"])
    assert torch.equal(model.ramp.weight, coarse) and float(out["delta_phi_192"].abs().max()) == 0.0
    centred = out["phi_24_c"] - out["phi_24_c"].mean()
    assert torch.allclose(centred, before["phi_24_c"], atol=1e-5)
    assert out["phi_192"].shape == (1, 1, 32, 32, 32) and out["phi_96"].shape == (1, 1, 16, 16, 16)
    new = {id(model.ramp.weight), id(model.ramp.bias), id(model.detail.weight), id(model.detail.bias)}
    frozen = parameter_groups(model, 0.0)
    assert len(frozen) == 1 and {id(p) for p in frozen[0]["params"]} == new
    assert not any(p.requires_grad for p in model.v9.parameters())
    both = parameter_groups(model, 0.1)
    assert [g["lr_scale"] for g in both] == [1.0, 0.1] and {id(p) for p in both[0]["params"]} == new
    never_used = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert never_used == ["v9.backbone.mask_token", "v9.backbone.local_cls_norm.weight", "v9.backbone.local_cls_norm.bias"]
    fresh = AtlasV9SimplePhase(AtlasV9Model(init_backbone="none", pooled_phasor_grid=4), ramp_init="fresh")
    assert float(fresh.ramp.weight.abs().max()) < 0.1


def test_distill_loss_is_zero_on_the_teacher_up_to_whole_wraps():
    from vesuvius.neural_tracing.winding_models.atlas_lite.distill import distill_loss

    torch.manual_seed(0)
    target = {"band": torch.randn(2, 1, 8, 8, 8), "Q": 0.1 * torch.randn(2, 5, 8, 8, 8), "phi_192": 3.0 * torch.randn(2, 1, 8, 8, 8)}
    whole = torch.tensor([3.0, -2.0]).reshape(2, 1, 1, 1, 1)
    same = {"band": target["band"].clone(), "Q": target["Q"].clone(), "phi_192": target["phi_192"] + whole}
    total, parts = distill_loss(same, target)
    assert float(total) < 1e-5 and float(parts["d_band_iou"]) == 1.0
    off = dict(same, phi_192=same["phi_192"] + 0.3)          # a fraction of a wrap is an error, a whole wrap is not
    assert abs(float(distill_loss(off, target)[1]["d_phi_mae"]) - 0.3) < 1e-5
    assert float(distill_loss(dict(same, band=-same["band"]), target)[1]["d_band"]) > 0.1
    reverse = dict(same, phi_192=-target["phi_192"] + whole)  # the teacher's phase counted the other way
    assert float(distill_loss(reverse, target)[1]["d_phi_mae"]) > 1.0
    free = distill_loss(reverse, target, direction="free")[1]
    assert float(free["d_phi_mae"]) < 1e-5 and float(free["d_flip"]) == 1.0
    assert float(distill_loss(same, target, direction="free")[1]["d_flip"]) == 0.0
    assert float(distill_loss(dict(same, Q=same["Q"] + 0.1), target)[1]["d_q"]) > 0.04


def test_distill_frame_direction_follows_the_main_axis_not_the_teacher():
    from vesuvius.neural_tracing.winding_models.atlas_lite.distill import distill_loss, frame_direction_sign

    z, y, x = torch.meshgrid(*(torch.arange(16.0),) * 3, indexing="ij")
    ramp = (0.5 * y + 0.1 * x).reshape(1, 1, 16, 16, 16)             # 0.5 wraps per voxel toward +y: y is the main axis
    phi_t = torch.cat((ramp, -ramp))                                  # the teacher counts outward in one cube, inward in the other
    assert frame_direction_sign(phi_t).reshape(-1).tolist() == [1.0, -1.0]
    target = {"band": torch.zeros(2, 1, 16, 16, 16), "Q": torch.zeros(2, 5, 16, 16, 16), "phi_192": phi_t}
    rising = dict(target, phi_192=torch.cat((ramp, ramp)) + 2.0)      # toward +y in both cubes, two whole wraps off
    m = distill_loss(rising, target, direction="frame", grad_weight=1.0)[1]
    assert float(m["d_phi_mae"]) < 1e-5 and float(m["d_grad"]) < 1e-6 and float(m["d_flip"]) == 0.5
    as_teacher = distill_loss(dict(target), target, direction="frame", grad_weight=1.0)[1]
    assert float(as_teacher["d_phi_mae"]) > 1.0 and float(as_teacher["d_grad"]) > 1e-3
    assert float(distill_loss(dict(target), target, grad_weight=1.0)[0]) < 1e-5


def test_curvature_ceiling_ignores_ramps_and_penalises_bends():
    ct = torch.ones(1, 1, SIDE, SIDE, SIDE)
    loss, mag = phase_curvature_ceiling_loss(_ramp(), ct, ceiling=0.02)
    assert float(loss) < 1e-8 and float(mag) < 1e-4
    z = torch.arange(SIDE, dtype=torch.float32)
    bent = (0.02 * z * z)[None, None, :, None, None].expand(1, 1, SIDE, SIDE, SIDE)   # second difference 0.04
    loss, mag = phase_curvature_ceiling_loss(bent, ct, ceiling=0.02)
    assert abs(float(mag) - 0.04) < 1e-4 and abs(float(loss) - 1.0) < 1e-2


def test_schedules():
    assert lr_scale(150, 1000, 300, 200) == 0.5 and lr_scale(500, 1000, 300, 200) == 1.0
    assert abs(lr_scale(1000, 1000, 300, 200) - 0.05) < 1e-9
    assert snap_scale(2.0, 1.0) == 0.0 and snap_scale(0.25, 1.0) == 0.75 and snap_scale(0.0, 1.0) == 1.0
