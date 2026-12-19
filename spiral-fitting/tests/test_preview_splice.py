"""The interactive preview surface is spliced onto satisfied patches.

The final ``_spliced`` meshes snap the transformed surface onto every patch
that passes the splicing satisfaction profile. The live preview does the same
so what VC3D shows during a session is what the final export will sit on.
"""
import math
from types import SimpleNamespace
from unittest import mock

import numpy as np

import torch

import half_thickness
import spiral_helpers
from sample_spiral import get_spiral_yxs
from surface_orientation import GridLayout
from satisfaction_metrics import (
    _ListPatchAtlas,
    evaluate_patch_satisfaction_packed,
)

DR = 10.0
STEP = 2


class IdentityTransform:
    def __call__(self, points):
        return points

    def inv(self, points):
        return points


def spiral_vertex(theta, winding, z):
    radius = (winding + theta / (2 * math.pi)) * DR
    return [z, math.sin(theta) * radius, math.cos(theta) * radius]


def patch_on_spiral(winding, thetas, zs):
    """A patch lying on the spiral at a (possibly fractional) winding."""
    zyxs = torch.tensor(
        [[spiral_vertex(theta, winding, z) for theta in thetas] for z in zs],
        dtype=torch.float32)
    valid = torch.ones((len(zs) - 1, len(thetas) - 1), dtype=torch.bool)
    return SimpleNamespace(zyxs=zyxs, valid_quad_mask=valid,
                           area=float(valid.sum()))


def export(patches, evaluation, atlas):
    cfg = {"shell_outer_winding_idx": 12, "output_step_size": STEP,
           "model_flow_bounds_z_margin": 0}
    written = {}

    def capture(winding_grids, *args, **kwargs):
        written.update(winding_grids)
        return {"windings": sorted(winding_grids)}

    with mock.patch.object(spiral_helpers, "save_combined_tifxyz",
                           side_effect=capture):
        spiral_helpers.save_combined_preview(
            IdentityTransform(), torch.tensor(DR), patches,
            "/unused", cfg, z_begin=0, z_end=40, voxel_size_um=9.6,
            surface_id="surface", z_direction_is_top_to_bottom=None,
            patch_atlas=atlas,
            patch_satisfaction_evaluation=evaluation)
    return written


def radii(grid):
    valid = ~(grid == -1.0).all(axis=-1)
    return torch.as_tensor(grid[valid][:, 1:]).norm(dim=-1), valid


def test_preview_surface_is_spliced_onto_satisfied_patches():
    # Off the spiral by 0.3 dr (inside the splicing tolerance), so where the
    # surface lands tells the splice apart from the model.
    thetas = [0.1 * step for step in range(1, 12)]
    zs = [4.0 * step for step in range(10)]
    patch = patch_on_spiral(11.3, thetas, zs)
    patches = [patch]
    atlas = _ListPatchAtlas(patches, torch.device("cpu"))
    evaluation = evaluate_patch_satisfaction_packed(
        IdentityTransform(), torch.tensor(DR), patches, atlas, 0, 40,
        include_splicing=True)
    assert evaluation.profiles["splicing"].satisfied_patches.item()

    plain = export(patches, None, atlas)
    spliced = export(patches, evaluation, atlas)
    assert sorted(plain) == sorted(spliced) == [10, 11, 12]

    # Windings the patch does not cover are exactly the model surface.
    for winding in (10, 12):
        assert (plain[winding] == spliced[winding]).all()

    changed = (plain[11] != spliced[11]).any(axis=-1)
    assert changed.any()
    # Spliced vertices carry the patch's radius (11.3 windings out), not the
    # model's (11.0), and only under the patch's theta and z footprint.
    spliced_radii, _ = radii(spliced[11][changed])
    plain_radii, _ = radii(plain[11][changed])
    spliced_windings = spliced_radii / DR
    plain_windings = plain_radii / DR
    assert (spliced_windings > plain_windings + 0.2).all()
    assert (spliced_windings < 11.3 + thetas[-1] / (2 * math.pi) + 0.05).all()
    rows, columns = changed.nonzero()
    assert rows.min() >= 0 and rows.max() * STEP <= zs[-1]
    unchanged_thetas = torch.atan2(
        torch.as_tensor(plain[11][0, :, 1]), torch.as_tensor(plain[11][0, :, 2]))
    covered = unchanged_thetas[torch.as_tensor(columns).unique()]
    assert covered.min() >= thetas[0] - 0.05
    assert covered.max() <= thetas[-1] + 0.05


def test_splice_overlay_honours_the_preview_first_winding():
    """A grid that starts at winding 10 indexes its columns from winding 10."""
    thetas = [0.1 * step for step in range(1, 12)]
    zs = [4.0 * step for step in range(10)]
    patches = [patch_on_spiral(10.2, thetas, zs), patch_on_spiral(3.2, thetas, zs)]
    atlas = _ListPatchAtlas(patches, torch.device("cpu"))
    evaluation = evaluate_patch_satisfaction_packed(
        IdentityTransform(), torch.tensor(DR), patches, atlas, 0, 40,
        include_splicing=True)
    assert evaluation.profiles["splicing"].satisfied_patches.all()

    yxs_by_winding = get_spiral_yxs(13, torch.tensor(DR), STEP,
                                    group_by_winding=True, device="cpu")
    spiral_zs = torch.arange(0, 40, STEP, dtype=torch.float32)
    grids = []
    for winding in range(10, 13):
        yxs = yxs_by_winding[winding]
        grids.append(torch.cat([
            spiral_zs[:, None, None].expand(-1, yxs.shape[0], 1),
            yxs[None].expand(spiral_zs.shape[0], -1, 2)], dim=-1))
    num_thetas = [grid.shape[1] for grid in grids]
    combined = torch.cat(grids, dim=1)
    before = combined.clone()
    spiral_helpers._build_spliced_overlay(
        combined, num_thetas, 0, STEP, IdentityTransform(), torch.tensor(DR),
        atlas, evaluation, first_winding=10)
    changed = (combined != before).any(dim=-1)
    # Only winding 10's columns change: the winding-3 patch is below the grid
    # and must not be written into anyone else's columns.
    assert changed[:, :num_thetas[0]].any()
    assert not changed[:, num_thetas[0]:].any()


class Wobble:
    """A smooth non-identity transform, so chunked and whole-grid inverses
    are compared on real arithmetic."""
    def __init__(self):
        self.inv_sizes = []

    def __call__(self, points):
        return points - 0.2 * torch.sin(0.07 * points.flip(-1))

    def inv(self, points):
        self.inv_sizes.append(points.shape[0])
        return points + 0.2 * torch.sin(0.07 * points.flip(-1))


def test_final_mesh_matches_whole_grid_reference(tmp_path):
    """save_mesh transforms the grid chunk by chunk into a host grid and
    splices in place after writing the plain windings; every written grid
    equals the whole-grid computation (the same 65536-point transform chunks,
    ROI mask, spliced copy), and so do its half-thickness channels (spliced
    vertices measured from their spliced positions)."""
    # The overlapping patches write some cells twice; on one thread the last
    # write wins, in save_mesh and in the reference alike.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        check_final_mesh_matches_whole_grid_reference(tmp_path)
    finally:
        torch.set_num_threads(threads)


def check_final_mesh_matches_whole_grid_reference(tmp_path):
    thetas = [0.1 * step for step in range(1, 20)]
    zs = [4.0 * step for step in range(18)]
    patches = [patch_on_spiral(11.3, thetas, zs),
               patch_on_spiral(11.25, thetas[3:], zs[2:]),
               patch_on_spiral(7.2, thetas, zs)]
    atlas = _ListPatchAtlas(patches, torch.device("cpu"))
    transform = Wobble()
    dr = torch.tensor(DR)
    z_begin, z_end, margin = 0, 80, 3
    evaluation = evaluate_patch_satisfaction_packed(
        transform, dr, patches, atlas, z_begin, z_end, include_splicing=True)
    cfg = {"shell_outer_winding_idx": None, "output_step_size": STEP,
           "model_flow_bounds_z_margin": margin}
    written = {}
    channels = {}

    def capture(zyxs, path, uuid, **kwargs):
        written[uuid] = zyxs.copy()
        channels[uuid] = kwargs["channels"]

    with mock.patch.object(spiral_helpers, "save_tifxyz", side_effect=capture):
        spiral_helpers.save_mesh(
            transform, dr, patches, str(tmp_path), cfg, z_begin, z_end, 9.6,
            winding_range=(2, 13), patch_satisfaction_evaluation=evaluation,
            patch_atlas=atlas, z_direction_is_top_to_bottom=None)
    assert len(transform.inv_sizes) > 1
    assert max(transform.inv_sizes) <= 65536

    yxs_by_winding = get_spiral_yxs(13, dr, STEP, group_by_winding=True,
                                    device="cpu")
    num_thetas = [yxs.shape[0] for yxs in yxs_by_winding]
    yxs = torch.cat(yxs_by_winding)
    spiral_zs = torch.arange(z_begin - margin, z_end + margin, STEP,
                             dtype=torch.float32)
    spiral = torch.cat([spiral_zs[:, None, None].expand(-1, yxs.shape[0], 1),
                        yxs[None].expand(spiral_zs.shape[0], -1, 2)], dim=-1)
    flat = spiral.reshape(-1, 3)
    plain = torch.cat([transform.inv(flat[start:start + 65536])
                       for start in range(0, flat.shape[0], 65536)]).reshape(spiral.shape)
    plain[(plain[..., 0] < z_begin) | (plain[..., 0] >= z_end)] = -1.0
    spliced = plain.clone()
    spiral_helpers._build_spliced_overlay(
        spliced, num_thetas, z_begin - margin, STEP, transform, dr,
        atlas, evaluation)
    assert (spliced != plain).any()

    offsets = [0]
    for count in num_thetas:
        offsets.append(offsets[-1] + count)
    expected_windings = [w for w in range(2, 13) if num_thetas[w] >= 2]
    def half_reference(grid):
        return half_thickness.half_thicknesses(
            transform, flat, grid.reshape(-1, 3), dr).reshape(spiral.shape[:2] + (2,))

    half_plain, half_spliced = half_reference(plain), half_reference(spliced)
    layout = GridLayout.export(None)
    assert sorted(written) == sorted(
        [f"w{w:03d}" for w in expected_windings]
        + [f"w{w:03d}_spliced" for w in expected_windings])
    for winding in expected_windings:
        columns = slice(offsets[winding], offsets[winding + 1])
        for suffix, reference, half in (("", plain, half_plain),
                                        ("_spliced", spliced, half_spliced)):
            assert torch.equal(torch.from_numpy(written[f"w{winding:03d}{suffix}"]),
                               layout.apply(reference[:, columns]))
            for index, name in enumerate(half_thickness.CHANNELS):
                assert torch.equal(
                    torch.from_numpy(channels[f"w{winding:03d}{suffix}"][name]),
                    layout.apply(half[:, columns, index]))
    changed = (spliced != plain).any(dim=-1)
    assert not torch.equal(half_plain[changed], half_spliced[changed])


def test_batched_splice_matches_one_pass(tmp_path):
    """splice_patch_batches (the patches evaluated and spliced one batch at a
    time into a grid built first, up to the shell cap) writes exactly what
    save_mesh writes from one evaluation of all of them, and every patch's
    satisfaction results are the one pass's. The overlapping patches fall in
    different batches; on one thread the last write wins in both."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        check_batched_splice_matches_one_pass(tmp_path)
    finally:
        torch.set_num_threads(threads)


def check_batched_splice_matches_one_pass(tmp_path):
    from satisfaction_metrics import splice_patch_batches
    thetas = [0.1 * step for step in range(1, 20)]
    zs = [4.0 * step for step in range(18)]
    patches = {"a": patch_on_spiral(11.3, thetas, zs),
               "b": patch_on_spiral(11.25, thetas[3:], zs[2:]),
               "c": patch_on_spiral(7.2, thetas, zs),
               # Leaning outwards across 1.35 windings: fails the splicing profile.
               "d": patch_on_spiral(9.0, thetas, zs)}
    lean = patches["d"].zyxs[..., :1] / zs[-1]
    patches["d"].zyxs[..., 1:] *= 1 + 0.15 * lean
    transform = Wobble()
    dr = torch.tensor(DR)
    z_begin, z_end = 0, 80
    cfg = {"shell_outer_winding_idx": 14, "output_step_size": STEP,
           "model_flow_bounds_z_margin": 3}
    winding_range = (2, 13)

    def capture_into(store):
        def capture(zyxs, path, uuid, **kwargs):
            store[uuid] = (zyxs.copy(), {name: value.copy() for name, value
                                         in kwargs["channels"].items()})
        return capture

    patch_list = list(patches.values())
    atlas = _ListPatchAtlas(patch_list, torch.device("cpu"))
    evaluation = evaluate_patch_satisfaction_packed(
        transform, dr, patch_list, atlas, z_begin, z_end, include_splicing=True)
    one_pass = {}
    with mock.patch.object(spiral_helpers, "save_tifxyz", side_effect=capture_into(one_pass)):
        spiral_helpers.save_mesh(
            transform, dr, patch_list, str(tmp_path), cfg, z_begin, z_end, 9.6,
            winding_range=winding_range, patch_satisfaction_evaluation=evaluation,
            patch_atlas=atlas, z_direction_is_top_to_bottom=None)

    batches = [({"a": patches["a"]}, {"patches": 1}),
               ({}, {"patches": 0}),
               ({"b": patches["b"], "c": patches["c"], "d": patches["d"]}, {"patches": 3})]
    streamed = splice_patch_batches(batches, transform, dr, cfg, z_begin, z_end,
                                    num_windings=cfg["shell_outer_winding_idx"])
    assert streamed.patch_ids == ["a", "b", "c", "d"]
    strict, splicing = evaluation.profiles["strict"], evaluation.profiles["splicing"]
    assert torch.equal(streamed.satisfied_patches, strict.satisfied_patches)
    assert torch.equal(streamed.satisfied_areas, strict.satisfied_areas)
    assert torch.equal(streamed.total_areas, strict.total_areas)
    assert torch.equal(streamed.boundary_satisfied_patches, strict.boundary_satisfied_patches)
    assert torch.equal(streamed.splice_eligible,
                       splicing.satisfied_patches | splicing.boundary_satisfied_patches)
    assert streamed.splice_eligible.tolist() == [True, True, True, False]
    assert (streamed.patch_winding_min, streamed.patch_winding_max) == (
        evaluation.patch_winding_min, evaluation.patch_winding_max)
    batched = {}
    with mock.patch.object(spiral_helpers, "save_tifxyz", side_effect=capture_into(batched)):
        streamed.write(str(tmp_path), cfg, 9.6, winding_range=winding_range,
                       z_direction_is_top_to_bottom=None)
    assert sorted(batched) == sorted(one_pass)
    assert any(name.endswith("_spliced") for name in batched)
    for name, (zyxs, channels) in one_pass.items():
        assert np.array_equal(batched[name][0], zyxs), name
        for channel, values in channels.items():
            assert np.array_equal(batched[name][1][channel], values), (name, channel)
    differs = [name for name in one_pass if name.endswith("_spliced")
               and not np.array_equal(one_pass[name][0], one_pass[name[:-len("_spliced")]][0])]
    assert differs == ["w007_spliced", "w011_spliced"]


def test_a_cell_hit_more_than_once_takes_the_last_hit():
    """Overlapping triangles write a shared cell in triangle order: the last
    one wins, however many threads scatter them."""
    corners = torch.tensor([[0.0, 0.0], [0.0, 6.0], [6.0, 0.0]])
    count = 50
    tri_uvs = corners[None].expand(count, -1, -1).contiguous()
    tri_scrolls = torch.arange(count, dtype=torch.float32)[:, None, None].expand(-1, 3, 3).contiguous()
    grid = torch.full((8, 8, 3), -1.0)
    written = torch.zeros(64, dtype=torch.bool)
    spiral_helpers._rasterize_triangles_into_mesh(
        tri_uvs, tri_scrolls, torch.zeros(count, dtype=torch.long), grid,
        torch.tensor([0, 8]), torch.tensor([8]), written)
    hit = written.view(8, 8)
    assert hit.sum() > 10
    assert torch.allclose(grid[hit], torch.tensor(count - 1.0))
    assert (grid[~hit] == -1).all()


def test_splice_satisfied_quads_only_writes_only_the_satisfied_quads():
    """A patch 0.2 windings off the model over its lower rows and 0.6 over
    its upper ones (its target winding 11 from the centre column's median):
    with the quad fraction lowered to 0.5 the splice uses it; by default it
    writes all its quads, the upper ones nearer winding 12 than 11, and with
    splice_satisfied_quads_only only the lower ones (within the 0.495
    tolerance; the satisfied quad straddling the step reaches the upper
    rows' radius at its upper edge, z = 20)."""
    thetas = [0.1 * step for step in range(1, 12)]
    zs = [4.0 * step for step in range(10)]
    lower = patch_on_spiral(11.2, thetas, zs)
    upper = patch_on_spiral(11.6, thetas, zs)
    zyxs = torch.where(torch.tensor(zs)[:, None, None] < 18, lower.zyxs, upper.zyxs)
    patch = SimpleNamespace(zyxs=zyxs, valid_quad_mask=lower.valid_quad_mask, area=lower.area)
    patches = [patch]
    atlas = _ListPatchAtlas(patches, torch.device("cpu"))

    def offsets(overrides):
        evaluation = evaluate_patch_satisfaction_packed(
            IdentityTransform(), torch.tensor(DR), patches, atlas, 0, 40,
            include_splicing=True, splicing_overrides=overrides)
        assert evaluation.profiles["splicing"].satisfied_patches.item()
        plain = export(patches, None, atlas)
        spliced = export(patches, evaluation, atlas)
        changed = (plain[11] != spliced[11]).any(axis=-1)
        spliced_radii, _ = radii(spliced[11][changed])
        plain_radii, _ = radii(plain[11][changed])
        return (spliced_radii - plain_radii) / DR, torch.as_tensor(spliced[11][changed][:, 0])

    every, every_z = offsets({"satisfied_patch_quad_fraction": 0.5})
    satisfied, satisfied_z = offsets({"satisfied_patch_quad_fraction": 0.5,
                                      "splice_satisfied_quads_only": True})
    assert (every_z[every > 0.55] > 21).any()
    assert satisfied.max() < 0.61 and (satisfied_z[satisfied > 0.55] <= 20.01).all()
    assert satisfied_z.max() <= 20.01 and 0 < satisfied.numel() < every.numel()
