import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from satisfaction_metrics import (
    PATCH_EVALUATION_CHUNK_SIZE,
    _ListPatchAtlas,
    evaluate_patch_satisfaction_packed,
    get_patch_satisfied_areas,
    metrics_config,
)
from spiral_sampling import load_spiral_sampling


class CountingIdentityTransform:
    def __init__(self):
        self.forward_calls = 0
        self.inverse_calls = 0

    def __call__(self, points):
        self.forward_calls += 1
        return points

    def inv(self, points):
        self.inverse_calls += 1
        return points


def spiral_point(theta, winding, dr=10.0, z=0.0):
    radius = (winding + theta / (2 * math.pi)) * dr
    return torch.tensor(
        [z, math.sin(theta) * radius, math.cos(theta) * radius],
        dtype=torch.float32,
    )


def patch_from_centres(centres, mask=None):
    rows, columns = len(centres), len(centres[0])
    # This construction preserves the requested centres exactly while being
    # sufficient for satisfaction, whose geometry sample is the corner mean.
    vertices = torch.zeros((rows + 1, columns + 1, 3), dtype=torch.float32)
    for row in range(rows):
        for column in range(columns):
            vertices[row + 1, column + 1] = (
                4 * centres[row][column]
                - vertices[row, column]
                - vertices[row, column + 1]
                - vertices[row + 1, column]
            )
    valid = (torch.ones((rows, columns), dtype=torch.bool)
             if mask is None else torch.as_tensor(mask, dtype=torch.bool))
    return SimpleNamespace(
        zyxs=vertices,
        valid_quad_mask=valid,
        area=float(valid.sum()),
    )


def assert_legacy_equal(packed, legacy):
    for index in (0, 1, 2, 4):
        torch.testing.assert_close(packed[index], legacy[index])
    for index in (3, 5):
        assert len(packed[index]) == len(legacy[index])
        for actual, expected in zip(packed[index], legacy[index]):
            torch.testing.assert_close(actual, expected)


def test_native_layout_handles_ragged_boundaries_and_empty_roi():
    native = load_spiral_sampling()
    assert native is not None and hasattr(native, 'PatchSatisfactionAtlas')
    masks = [
        np.ones((2, 3), dtype=bool),
        np.array([[1, 0, 1], [1, 1, 0]], dtype=bool),
        np.ones((1, 1), dtype=bool),
    ]
    zs = [
        np.zeros((3, 4), dtype=np.float32),
        np.zeros((3, 4), dtype=np.float32),
        np.full((2, 2), 10, dtype=np.float32),
    ]
    atlas = native.PatchSatisfactionAtlas(masks, zs, -1, 1)
    layout = atlas.packed_layout()
    np.testing.assert_array_equal(layout['patch_offsets'], [0, 6, 10, 10])
    np.testing.assert_array_equal(layout['full_valid_counts'], [6, 4, 1])
    np.testing.assert_array_equal(layout['quad_shapes'], [[2, 3], [2, 3], [1, 1]])
    # Solid 2x3: every cell touches the outside. Ragged: every selected cell
    # touches either the outside or a hole.
    assert np.asarray(layout['boundary_flags']).all()
    corners = np.asarray(layout['corner_vertex_ids'])
    assert corners.shape == (10, 4)
    assert len(np.unique(corners[:6])) == 12


def test_packed_matches_reference_for_crossing_multiwrap_and_disconnected():
    centres = [
        [spiral_point(2 * math.pi - .1, 3), spiral_point(.1, 4),
         spiral_point(.2, 4), spiral_point(.3, 4)],
        [spiral_point(2 * math.pi - .2, 5), spiral_point(.2, 6),
         spiral_point(.4, 8), spiral_point(.5, 8)],
        [spiral_point(2 * math.pi - .3, 7), spiral_point(.3, 8),
         spiral_point(.6, 8), spiral_point(.7, 8)],
    ]
    patches = [
        patch_from_centres(centres),
        patch_from_centres(
            centres,
            [[True, True, False, True],
             [True, True, False, True],
             [False, False, False, True]],
        ),
    ]
    transform = CountingIdentityTransform()
    packed = get_patch_satisfied_areas(
        transform, torch.tensor(10.0), patches, -1, 1)
    # A full config mapping deliberately selects the retained reference path.
    legacy = get_patch_satisfied_areas(
        CountingIdentityTransform(), torch.tensor(10.0), patches, -1, 1,
        metrics_overrides=dict(metrics_config))
    assert_legacy_equal(packed, legacy)


def test_strict_and_splicing_share_transform_residuals():
    patch = patch_from_centres([[spiral_point(.2, 3.47)]])
    patches = [patch]
    transform = CountingIdentityTransform()
    trainable_dr = torch.tensor(10.0, requires_grad=True)
    evaluation = evaluate_patch_satisfaction_packed(
        transform, trainable_dr, patches,
        _ListPatchAtlas(patches, torch.device('cpu')),
        -1, 1, include_splicing=True)
    assert transform.forward_calls == 1
    assert transform.inverse_calls == 1
    assert not evaluation.profiles['strict'].satisfied_patches.item()
    assert evaluation.profiles['splicing'].satisfied_patches.item()


def test_90k_one_quad_patches_use_point_chunks_not_patch_calls():
    patch = patch_from_centres([[spiral_point(.2, 3)]])
    patch_count = 90_000
    patches = [patch] * patch_count
    transform = CountingIdentityTransform()
    evaluation = evaluate_patch_satisfaction_packed(
        transform, torch.tensor(10.0), patches,
        _ListPatchAtlas(patches, torch.device('cpu')),
        -1, 1, include_splicing=True)
    expected = math.ceil(patch_count / PATCH_EVALUATION_CHUNK_SIZE)
    assert evaluation.forward_batches == expected
    assert evaluation.inverse_batches == expected
    assert transform.forward_calls == expected
    assert transform.inverse_calls == expected
    assert evaluation.profiles.keys() == {'strict', 'splicing'}


@pytest.mark.parametrize('device', [
    'cpu', pytest.param('mps', marks=pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason='needs MPS'))])
def test_satisfied_fractions_are_compared_in_float64(monkeypatch, device):
    # 1 + 1e-9 is 1.0 in float32, so a float32 comparison calls this fully
    # satisfied one-quad patch satisfied, and float64 does not. On the CPU
    # the float32 precision cap stands in for MPS, which has no float64.
    import devices
    monkeypatch.setenv('FIT_SPIRAL_MAX_PRECISION_FLOAT', '32')
    devices.max_precision_bits.cache_clear()
    patch = patch_from_centres([[spiral_point(.2, 3)]])

    def strict(fraction):
        monkeypatch.setitem(metrics_config, 'satisfied_patch_quad_fraction', fraction)
        monkeypatch.setitem(metrics_config, 'boundary_satisfied_patch_quad_fraction', fraction)
        profile = evaluate_patch_satisfaction_packed(
            CountingIdentityTransform(), torch.tensor(10.0, device=device), [patch],
            _ListPatchAtlas([patch], torch.device(device)), -1, 1,
            include_splicing=False).profiles['strict']
        return bool(profile.satisfied_patches.item()), bool(profile.boundary_satisfied_patches.item())
    try:
        assert strict(1.0) == (True, True)
        assert strict(1 + 1e-9) == (False, False)
    finally:
        devices.max_precision_bits.cache_clear()


def test_out_of_memory_reruns_with_host_quads(monkeypatch):
    import satisfaction_metrics
    calls = []

    def fake(*args, quad_device, **kwargs):
        calls.append(quad_device.type)
        if quad_device.type != 'cpu':
            raise torch.OutOfMemoryError('out of memory')
        return 'evaluation'

    monkeypatch.setattr(satisfaction_metrics, '_evaluate_patch_satisfaction_packed', fake)
    result = evaluate_patch_satisfaction_packed(
        None, torch.tensor(1.0, device='meta'), [], None, 0, 1)
    assert result == 'evaluation'
    assert calls == ['meta', 'cpu']


@pytest.mark.parametrize('device', [
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='needs CUDA'))])
def test_streamed_satisfaction_matches_resident(monkeypatch, device):
    import satisfaction_metrics as sm

    # Force even a single winding to span several batches and a seam.
    chunks = sm._patch_aligned_chunks
    monkeypatch.setattr(sm, '_patch_aligned_chunks', lambda offsets: chunks(offsets, 3))
    patches = [patch_from_centres([[spiral_point(t, w) for t in (6., 6.2, 6.4, 6.6)]])
               for w in (3, 4.46, 6.25)]
    dr = torch.tensor(10., device=device)

    def evaluate(host, stream, z):
        monkeypatch.setenv('FIT_SPIRAL_DEVICE_SATISFACTION_QUADS', '0' if stream else '1')
        atlas = _ListPatchAtlas(patches, dr.device, host_geometry=host)
        return evaluate_patch_satisfaction_packed(
            CountingIdentityTransform(), dr, patches, atlas, z, z + 2)

    for z in (-1, 2):
        expected = evaluate(False, False, z)
        for host, stream in ((True, False), (False, True), (True, True)):
            actual = evaluate(host, stream, z)
            for field, value in vars(expected).items():
                if field == 'profiles':
                    for key, profile in value.items():
                        for name, ref in vars(profile).items():
                            assert torch.equal(ref, getattr(actual.profiles[key], name))
                elif torch.is_tensor(value):
                    torch.testing.assert_close(value.cpu(), getattr(actual, field).cpu(),
                                               atol=0, rtol=0, equal_nan=True)
                elif field != 'elapsed_seconds':
                    assert value == getattr(actual, field)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_streamed_preview_splice_matches_resident(monkeypatch):
    import spiral_helpers

    thetas = torch.arange(1, 12) * .1
    # Offset the rows from raster grid lines so adjacent triangles do not
    # race to write the same preview pixel along a shared horizontal edge.
    grid = torch.stack([torch.stack([spiral_point(float(t), 11.3, z=z + .37)
                                     for t in thetas]) for z in range(0, 40, 4)])
    patch = SimpleNamespace(zyxs=grid, valid_quad_mask=torch.ones(9, 10, dtype=torch.bool),
                            area=90.)
    dr = torch.tensor(10., device='cuda')
    transform = CountingIdentityTransform()
    monkeypatch.setattr(spiral_helpers, 'save_combined_tifxyz',
                        lambda grids, *args, **kwargs: grids)

    def render(host):
        monkeypatch.setenv('FIT_SPIRAL_DEVICE_SATISFACTION_QUADS', '0' if host else '1')
        atlas = _ListPatchAtlas([patch], dr.device, host_geometry=host)
        evaluation = evaluate_patch_satisfaction_packed(transform, dr, [patch], atlas, 0, 40)
        assert evaluation.profiles['splicing'].satisfied_patches.item()
        return spiral_helpers.save_combined_preview(
            transform, dr, [patch], [], '/unused',
            dict(shell_outer_winding_idx=12, output_step_size=2, model_flow_bounds_z_margin=0),
            0, 40, 9.6, lambda *_: None, surface_id='probe', z_direction_is_top_to_bottom=None,
            patch_atlas=atlas, patch_satisfaction_evaluation=evaluation)

    expected, actual = render(False), render(True)
    assert actual.keys() == expected.keys()
    for key, grid in expected.items():
        np.testing.assert_array_equal(grid, actual[key])
