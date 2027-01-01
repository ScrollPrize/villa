"""Bicubic tifxyz voxelization, including the existing output formats."""
import json
import signal
import sys
import weakref

import numpy as np
import pytest
from vc_reader import tifxyz
from vc_reader.reader import ZarrWriter, open_zarr, output_pool_stats

from vesuvius.label_processing import voxelize_objs as voxelizer


def write_surface(path, *, scale=(1, 1), mask=None, curved=False):
    row, col = np.mgrid[:5, :5].astype(np.float32)
    z = 2 + 0.25 * col**2 if curved else np.full_like(row, 2)
    xyz = np.stack((col + 2, row + 2, z), axis=-1)
    tifxyz.write(path, tifxyz.Surface(xyz, scale=scale, mask=mask), tile=16)
    return path


def sample(path, transform=None, shape=(10, 10, 10)):
    return voxelizer.process_surface(path, True, True, transform, shape)


def test_discovery_and_stable_order(tmp_path):
    b = write_surface(tmp_path / 'b')
    a = write_surface(tmp_path / 'a')
    nested = write_surface(tmp_path / 'nested' / 'c')
    assert voxelizer.find_surfaces(a) == [str(a)]
    assert voxelizer.find_surfaces(tmp_path) == [str(a), str(b)]
    assert voxelizer.find_surfaces(tmp_path, True) == [str(a), str(b), str(nested)]


def test_plane_coverage_frames_and_uv_scale(tmp_path):
    ids, normals, frames = sample(write_surface(tmp_path / 'plane', scale=(.1, .2)))
    expected = np.zeros((10, 10, 10), bool)
    expected[2, 2:7, 2:7] = True
    np.testing.assert_array_equal(ids, np.flatnonzero(expected))
    np.testing.assert_allclose(normals, np.tile([0, 0, 1], (25, 1)))
    np.testing.assert_allclose(frames, np.tile(np.eye(3), (25, 1, 1)))


def test_bicubic_positions_and_tangents_are_used(tmp_path, monkeypatch):
    path = write_surface(tmp_path / 'curved', curved=True)
    surface = tifxyz.read(path)
    calls = []

    class CheckedSurface:
        xyz, valid, shape = surface.xyz, surface.valid, surface.shape

        def points_at(self, rows, cols, **kwargs):
            assert kwargs == {'interpolation': 'bicubic', 'tangents': True}
            result = surface.points_at(rows, cols, **kwargs)
            linear, _ = surface.points_at(rows, cols, interpolation='linear')
            calls.append(np.nanmax(np.abs(result[0] - linear)))
            return result

    monkeypatch.setattr(voxelizer.tifxyz, 'read', lambda _: CheckedSurface())
    ids, normals, frames = sample(path)
    assert max(calls) > .05
    assert len(np.unique(ids // 100)) > 1
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(frames @ frames.transpose(0, 2, 1),
                               np.tile(np.eye(3), (len(ids), 1, 1)), atol=1e-6)
    # At x=4 (stored column 2), dz/dx = 1 for this quadratic patch.
    index = np.flatnonzero(ids == np.ravel_multi_index((3, 4, 4), (10, 10, 10)))[0]
    np.testing.assert_allclose(normals[index], np.array([-1, 0, 1]) / np.sqrt(2), atol=1e-6)


def test_masks_empty_and_outside_are_not_clamped(tmp_path):
    mask = np.ones((5, 5), np.uint8)
    mask[2, 2] = 0
    ids, _, _ = sample(write_surface(tmp_path / 'hole', mask=mask))
    assert np.ravel_multi_index((2, 4, 4), (10, 10, 10)) not in ids
    assert len(ids) > 0
    assert not sample(write_surface(tmp_path / 'empty', mask=np.zeros_like(mask)))[0].size
    matrix = np.eye(4, dtype=np.float32)
    matrix[0, 3] = -20
    transform = {'matrix': matrix[:3], 'perm': (0, 1, 2)}
    assert not sample(tmp_path / 'hole', transform)[0].size


def test_affine_frames_use_transformed_derivatives(tmp_path):
    path = write_surface(tmp_path / 'plane')
    # x'=x, y'=y, z'=z+x; translation is irrelevant to the directions.
    matrix = np.eye(4, dtype=np.float32)
    matrix[2, 0] = 1
    matrix[1, 3] = 1
    ids, normals, frames = sample(path, {'matrix': matrix[:3], 'perm': (0, 1, 2)})
    assert len(ids)
    np.testing.assert_allclose(normals, np.tile(np.array([-1, 0, 1]) / np.sqrt(2), (len(ids), 1)), atol=1e-6)
    np.testing.assert_allclose(frames[:, 0], np.tile(np.array([1, 0, 1]) / np.sqrt(2), (len(ids), 1)), atol=1e-6)


@pytest.mark.parametrize('workers', [1, 2])
@pytest.mark.parametrize('fmt', ['zarr', 'tifs'])
def test_cli_outputs(tmp_path, monkeypatch, workers, fmt):
    input_path = tmp_path / 'surfaces'
    write_surface(input_path / 'b')
    write_surface(input_path / 'a')
    output = tmp_path / 'labels'
    normals = tmp_path / 'normals'
    frames = tmp_path / 'frames'
    argv = ['voxelize_objs', str(input_path), '--spatial-shape', '10', '10', '10',
            '--output_path', str(output), '--format', fmt, '--num_workers', str(workers)]
    if fmt == 'zarr':
        argv += ['--output_normals', '--normals_output_path', str(normals),
                 '--output_surface_frame', '--surface_frame_output_path', str(frames),
                 '--chunk_size', '4']
    monkeypatch.setattr(sys, 'argv', argv)
    voxelizer.main()
    expected = np.zeros((10, 10, 10), np.uint16)
    expected[2, 2:7, 2:7] = 2
    if fmt == 'tifs':
        import tifffile
        files = sorted(output.glob('*.tif'))
        assert len(files) == 10
        np.testing.assert_array_equal(np.stack([tifffile.imread(p) for p in files]), expected)
    else:
        for level in range(voxelizer.PYRAMID_LEVELS):
            step = 2**level
            np.testing.assert_array_equal(open_zarr(output / str(level))[:], expected[::step, ::step, ::step])
        n = open_zarr(normals / '0')[:]
        f = open_zarr(frames / '0')[:]
        np.testing.assert_array_equal(n[expected != 0], np.tile([0, 0, 1], (25, 1)))
        np.testing.assert_array_equal(f[expected != 0], np.tile(np.eye(3), (25, 1, 1)))
        assert not np.any(n[expected == 0])


def test_label_overflow_is_rejected_before_sampling(tmp_path, monkeypatch):
    monkeypatch.setattr(voxelizer, 'find_surfaces', lambda *args: ['surface'] * 256)
    monkeypatch.setattr(sys, 'argv', ['voxelize_objs', str(tmp_path), '--spatial-shape', '2', '2', '2', '--label-dtype', 'uint8'])
    with pytest.raises(SystemExit, match='2'):
        voxelizer.main()


def assert_pyramid(root, expected):
    """Every level is the stride-2 decimation of level 0, and no stored chunk is all zero."""
    for level in range(voxelizer.PYRAMID_LEVELS):
        step = 2**level
        store = ZarrWriter.open(str(root / str(level)), auth=None)
        assert store.dtype == expected.dtype
        np.testing.assert_array_equal(open_zarr(root / str(level))[:], expected[::step, ::step, ::step])
        for index in store.stored_chunks():
            region = tuple(slice(i * c, (i + 1) * c) for i, c in zip(index, store.chunks))
            assert np.any(expected[::step, ::step, ::step][region[:3]]), (level, index)


@pytest.mark.parametrize('dtype', ['uint16', 'uint8'])
@pytest.mark.parametrize('chunk_size', [0, 4, 64])  # 64: cubic chunks larger than the volume
@pytest.mark.parametrize('workers', [1, 4])
@pytest.mark.parametrize('z', [0, 40])  # first and last slice of an odd-sized volume
def test_pyramid_stores_only_occupied_chunks(tmp_path, monkeypatch, z, workers, chunk_size, dtype):
    row, col = np.mgrid[:5, :5].astype(np.float32)
    for name, depth in (('a', z), ('b', abs(z - 6))):  # two meshes, two z bands
        xyz = np.stack((col + 2, row + 2, np.full_like(row, depth)), axis=-1)
        tifxyz.write(tmp_path / 'surfaces' / name, tifxyz.Surface(xyz, scale=(1, 1)), tile=16)
    output = tmp_path / 'labels'
    monkeypatch.setattr(sys, 'argv', [
        'voxelize_objs', str(tmp_path / 'surfaces'), '--spatial-shape', '41', '33', '21',
        '--output_path', str(output), '--num_workers', str(workers), '--chunk_size', str(chunk_size), '--label-dtype', dtype])
    voxelizer.main()
    expected = np.zeros((41, 33, 21), dtype)
    expected[z, 2:7, 2:7] = 1
    expected[abs(z - 6), 2:7, 2:7] = 2
    assert_pyramid(output, expected)
    # A rerun into the existing store must not keep anything from it.
    for level in (0, 3):
        stale = ZarrWriter.open(str(output / str(level)), auth=None)
        stale[:] = 7
    voxelizer.main()
    assert_pyramid(output, expected)


def test_chunks_too_large_for_the_native_writer_still_downsample(tmp_path, monkeypatch):
    row, col = np.mgrid[:5, :5].astype(np.float32)
    xyz = np.stack((col + 2, row + 2, np.full_like(row, 3)), axis=-1)
    tifxyz.write(tmp_path / 'surfaces' / 'a', tifxyz.Surface(xyz, scale=(1, 1)), tile=16)
    output = tmp_path / 'labels'
    monkeypatch.setattr(voxelizer, 'PYRAMID_MEMORY_BYTES', 0)
    monkeypatch.setattr(voxelizer, 'write_pyramid_level', None)
    monkeypatch.setattr(sys, 'argv', [
        'voxelize_objs', str(tmp_path / 'surfaces'), '--spatial-shape', '41', '33', '21',
        '--output_path', str(output), '--num_workers', '1', '--chunk_size', '4'])
    voxelizer.main()
    expected = np.zeros((41, 33, 21), np.uint16)
    expected[3, 2:7, 2:7] = 1
    assert_pyramid(output, expected)


def write_plane_with_gap(path, gap):
    """Two flat halves of one grid whose middle cells jump ``gap`` voxels in x."""
    row, col = np.mgrid[:20, :40].astype(np.float32)
    xyz = np.stack((col + 2 + gap * (col >= 20), row + 2, np.full_like(row, 2)), axis=-1)
    tifxyz.write(path, tifxyz.Surface(xyz), tile=16)
    return path


def test_a_few_long_edges_do_not_set_the_density_everywhere(tmp_path, capsys):
    path = write_plane_with_gap(tmp_path / 'gap', 200)
    grid = tifxyz.read(path).xyz.copy()
    blocks, stretched = voxelizer._sampling_blocks(grid, fast=True)
    samples = sum((rows * a + 1) * (cols * b + 1) for _, _, rows, cols, a, b in blocks)
    assert samples < 39 * 201 * 4 * 19 * 4 / 20
    assert stretched == 19

    shape = (5, 25, 260)
    ids, _, _ = voxelizer.process_surface(path, False, False, None, shape, fast=True)
    expected = np.zeros(shape, bool)
    expected[2, 2:22, 2:242] = True  # the cells across the gap are still covered
    np.testing.assert_array_equal(ids, np.flatnonzero(expected))
    assert '19 cells have edges over 8 times the median' in capsys.readouterr().out


def test_alike_edges_keep_one_density(tmp_path):
    grid = tifxyz.read(write_surface(tmp_path / 'curved', curved=True)).xyz.copy()
    assert len(voxelizer._sampling_blocks(grid, fast=True)[0]) == 1
    padded = np.full((80, 80, 3), np.nan, dtype=np.float32)  # mostly missing vertices, no long edge
    padded[40:40 + grid.shape[0], 40:40 + grid.shape[1]] = grid
    assert len(voxelizer._sampling_blocks(padded, fast=True)[0]) == 1


def test_a_surface_collapsed_to_a_point_keeps_its_voxel(tmp_path):
    path = tmp_path / 'point'
    tifxyz.write(path, tifxyz.Surface(np.full((3, 3, 3), 2, dtype=np.float32)), tile=16)
    ids, _, _ = voxelizer.process_surface(path, False, False, None, (5, 5, 5))
    assert ids.tolist() == [2 * 25 + 2 * 5 + 2]


@pytest.mark.parametrize('order', [(0, 1, 2), (2, 0, 1)])
@pytest.mark.parametrize('fast', [False, True])
def test_samples_that_round_into_the_volume_are_kept(tmp_path, order, fast):
    # The vertices land at z = -2, but at 70000 float32 moves some samples between them by 1/128 of a unit.
    row, col = np.mgrid[:2, :2].astype(np.float32)
    xyz = np.stack((70000 + col, 70000 + row, np.full_like(row, 70000)), axis=-1)
    tifxyz.write(tmp_path / 'a', tifxyz.Surface(xyz), tile=16)
    shift = np.float32([-8960000, -8960000, -8960002])[list(order)]
    transform = {'matrix': np.c_[128 * np.eye(3, dtype=np.float32), shift], 'perm': order}
    kept = voxelizer.process_surface(tmp_path / 'a', False, False, transform, (1, 96, 96), fast=fast)[0]
    assert len(kept) == 9


def test_samples_that_round_up_to_the_volume_edge_are_dropped():
    edge = np.nextafter(np.float32(0.5), np.float32(0))
    xyz = np.array([[edge, 2, 2], [0, 1, 1]], dtype=np.float32)
    ids, _, rows = voxelizer._nearest_in_tile(xyz, 3, 3, 1, 0, 3)
    assert ids.tolist() == [4] and rows.tolist() == [1]


def test_equal_distance_across_tile_groups_keeps_first_tile_row(tmp_path):
    xyz = np.full((66, 1026, 3), -1, dtype=np.float32)
    xyz[:2, -2:] = [[[3, 3, 3], [4, 3, 3]], [[3, 4, 3], [4, 4, 3]]]
    xyz[-2:, :2] = [3, 3, 3]
    path = tmp_path / 'wide'
    tifxyz.write(path, tifxyz.Surface(xyz), tile=16)
    ids, normals, frames = sample(path)
    index = ids.tolist().index(333)
    np.testing.assert_array_equal(normals[index], [0, 0, 1])
    np.testing.assert_array_equal(frames[index], np.eye(3))


def test_merging_in_ranges_changes_nothing(tmp_path, monkeypatch):
    path = write_plane_with_gap(tmp_path / 'gap', 200)
    whole = sample(path, shape=(5, 25, 260))
    monkeypatch.setattr(voxelizer, 'MERGE_VOXELS', 300)
    for one, other in zip(whole, sample(path, shape=(5, 25, 260))):
        np.testing.assert_array_equal(one, other)


@pytest.mark.parametrize('chunk_size', [0, 4])
def test_every_level_is_a_decimation_of_level_zero(tmp_path, monkeypatch, chunk_size):
    write_surface(tmp_path / 'in' / 'a', curved=True)
    write_surface(tmp_path / 'in' / 'b')
    outputs = [tmp_path / name for name in ('labels.zarr', 'normals.zarr', 'frames.zarr')]
    monkeypatch.setattr(sys, 'argv', [
        'voxelize', str(tmp_path / 'in'), '--spatial-shape', '9', '11', '13', '--num_workers', '2',
        '--chunk_size', str(chunk_size), '--output_normals', '--output_surface_frame',
        '--output_path', str(outputs[0]), '--normals_output_path', str(outputs[1]),
        '--surface_frame_output_path', str(outputs[2])])
    voxelizer.main()
    for output in outputs:
        previous = np.asarray(open_zarr(output / '0')[:])
        assert previous.any()
        for level in range(1, voxelizer.PYRAMID_LEVELS):
            previous = previous[::2, ::2, ::2]
            np.testing.assert_array_equal(np.asarray(open_zarr(output / str(level))[:]), previous)


@pytest.mark.parametrize('fmt', ['zarr', 'tifs'])
def test_slabs_of_slices_change_nothing(tmp_path, monkeypatch, capsys, fmt):
    row, col = np.mgrid[:12, :12].astype(np.float32)
    for index in range(2):
        xyz = np.stack((col + 2, 6 + np.sin(row) + 3 * index, 9 * row + 1), axis=-1)
        tifxyz.write(tmp_path / 'in' / str(index), tifxyz.Surface(xyz), tile=16)
    results = []
    for slab_voxels in (2**26, 60):
        monkeypatch.setattr(voxelizer, 'SLAB_VOXELS', slab_voxels)
        output = tmp_path / f'out-{slab_voxels}'
        monkeypatch.setattr(sys, 'argv', [
            'voxelize', str(tmp_path / 'in'), '--spatial-shape', '110', '15', '16', '--num_workers', '2',
            '--format', fmt, '--output_path', str(output),
            # Labels alone are painted without slabs.
            *(['--output_normals', '--normals_output_path', f'{output}-normals'] if fmt == 'zarr' else [])])
        voxelizer.main()
        results.append({path.relative_to(output).as_posix(): path.read_bytes()
                        for path in output.rglob('*') if path.is_file()})
    assert 'slabs of slices' in capsys.readouterr().out
    assert len(results[0]) > 6
    assert results[0] == results[1]


def test_tiles_outside_the_volume_are_not_sampled(tmp_path, monkeypatch):
    row, col = np.mgrid[:200, :8].astype(np.float32)
    xyz = np.stack((col + 2, np.full_like(row, 5), 10 * row), axis=-1)
    path = tmp_path / 'long'
    tifxyz.write(path, tifxyz.Surface(xyz), tile=16)
    shape = (2000, 10, 12)
    whole, _, _ = voxelizer.process_surface(path, False, False, None, shape)
    surface, calls = tifxyz.read(path), []

    class Counted:
        xyz, valid, shape = surface.xyz, surface.valid, surface.shape

        def points_at(self, rows, cols, **kwargs):
            calls.append(rows.size)
            return surface.points_at(rows, cols, **kwargs)

    monkeypatch.setattr(voxelizer.tifxyz, 'read', lambda _: Counted())
    ids, _, _ = voxelizer.process_surface(path, False, False, None, shape, z_range=(990, 1010))
    slices = whole // (shape[1] * shape[2])
    np.testing.assert_array_equal(ids, whole[(slices >= 990) & (slices < 1010)])
    assert len(calls) < 8


@pytest.mark.parametrize('chunk_size', [0, 40])
@pytest.mark.parametrize('axes', [None, 'xyz', 'zxy'])
def test_painted_labels_match_the_sampled_surfaces(tmp_path, monkeypatch, axes, chunk_size):
    """Labels alone take their own path; with normals they come from ``points_at``."""
    rng = np.random.default_rng(0)
    row, col = np.mgrid[:21, :30].astype(np.float32)
    for index in range(3):
        xyz = np.stack((9.3 * col - 20 + 40 * index, 7.7 * row + 6 * np.sin(col), 5 * np.cos(row / 3) + 4 * row), axis=-1)
        xyz += rng.normal(0, 0.4, xyz.shape)
        xyz[:, 17:, 0] += 60 * (index == 1)  # a jump
        mask = np.ones(row.shape, np.uint8)
        mask[5:8, 4 * index:4 * index + 2] = mask[20, 3] = 0
        tifxyz.write(tmp_path / 'in' / str(index), tifxyz.Surface(xyz.astype(np.float32), mask=mask), tile=16)
    argv = ['voxelize', str(tmp_path / 'in'), '--spatial-shape', '70', '150', '530', '--num_workers', '3',
            '--chunk_size', str(chunk_size)]
    if axes:
        matrix = [[1.1, 0.2, 0, 3.7], [-0.1, 0.9, 0.05, 2.3], [0.03, 0, 1.2, -4.1]]
        (tmp_path / 'affine.json').write_text(json.dumps({'transformation_matrix': matrix}))
        argv += ['--transform', str(tmp_path / 'affine.json'), '--transform-axis-order', axes]
    results = []
    for name, extra in (('painted', []), ('sampled', ['--output_normals', '--normals_output_path', str(tmp_path / 'n')])):
        monkeypatch.setattr(sys, 'argv', [*argv, '--output_path', str(tmp_path / name), *extra])
        voxelizer.main()
        results.append({path.relative_to(tmp_path / name).as_posix(): path.read_bytes()
                        for path in (tmp_path / name).rglob('*') if path.is_file()})
    assert len(results[0]) > 20
    assert results[0] == results[1]


def test_patches_of_a_surface_go_with_its_last_block(tmp_path, monkeypatch):
    row, col = np.mgrid[:40, :40].astype(np.float32)
    for index in range(4):
        xyz = np.stack((col + 5, 10 * index + 5 + np.sin(col), row + 2), axis=-1)
        tifxyz.write(tmp_path / 'in' / str(index), tifxyz.Surface(xyz), tile=16)
    alive, most, patches, load = [], [], voxelizer._patches, voxelizer._load_surface

    def counted(*args):
        window = patches(*args)
        alive.append(weakref.ref(window))
        most.append(sum(ref() is not None for ref in alive))
        return window

    def loaded(*args):
        result = load(*args)
        alive.clear()
        most.clear()
        return result

    monkeypatch.setattr(voxelizer, '_patches', counted)
    monkeypatch.setattr(voxelizer, '_load_surface', loaded)
    for chunk_size, limit in ((0, 1), (16, 4)):  # one chunk per slice, then chunks that share blocks
        monkeypatch.setattr(sys, 'argv', ['voxelize', str(tmp_path / 'in'), '--spatial-shape', '45', '50', '50', '--num_workers', '1',
                                          '--chunk_size', str(chunk_size), '--output_path', str(tmp_path / f'out{chunk_size}')])
        voxelizer.main()
        assert 0 < max(most) <= limit
    one, many = (np.asarray(open_zarr(tmp_path / name / '0')[:]) for name in ('out0', 'out16'))
    assert sorted(np.unique(one)) == [0, 1, 2, 3, 4]
    np.testing.assert_array_equal(one, many)


def test_a_single_surface_keeps_its_patches_and_read_buffers(tmp_path, monkeypatch):
    row, col = np.mgrid[:40, :40].astype(np.float32)
    tifxyz.write(tmp_path / 'in', tifxyz.Surface(np.stack((col + 5, 15 + np.sin(col), row + 2), axis=-1)), tile=16)
    calls, patches, load = [], voxelizer._patches, voxelizer._load_surface

    def loaded(*args):
        result = load(*args)
        calls.clear()
        return result

    monkeypatch.setattr(voxelizer, '_patches', lambda *args: calls.append(args[1].start) or patches(*args))
    monkeypatch.setattr(voxelizer, '_load_surface', loaded)
    monkeypatch.setattr(voxelizer, 'set_output_pool_bytes', lambda size: size or pytest.fail('one surface leaves the pool alone'))
    monkeypatch.setattr(sys, 'argv', ['voxelize', str(tmp_path / 'in'), '--spatial-shape', '45', '50', '50', '--num_workers', '1',
                                      '--chunk_size', '16', '--output_path', str(tmp_path / 'out')])
    voxelizer.main()
    assert len(calls) == 2  # once for each slab of 32 slices


def test_the_pool_of_read_buffers_is_back_after_an_export(tmp_path, monkeypatch):
    for name in 'ab':
        write_surface(tmp_path / 'in' / name)
    before, sizes, resize = output_pool_stats()['max_bytes'], [], voxelizer.set_output_pool_bytes
    monkeypatch.setattr(voxelizer, 'set_output_pool_bytes', lambda size: sizes.append(size) or resize(size))
    monkeypatch.setattr(sys, 'argv', ['voxelize', str(tmp_path / 'in'), '--spatial-shape', '10', '10', '10',
                                      '--output_path', str(tmp_path / 'out')])
    voxelizer.main()
    assert sizes == [0, before] and output_pool_stats()['max_bytes'] == before


def whole_surface(path):
    """The arguments of ``_paint`` after the label, for every cell of a surface."""
    (vertices, *geometry), blocks, _ = voxelizer._load_surface(path, None)
    patches = voxelizer._patches(vertices, *map(slice, (0, 0), vertices.shape[:2]))
    return lambda fast: (patches, (0, 0), blocks, fast, *geometry)


def test_windows_of_a_surface_have_the_slopes_of_the_whole(tmp_path):
    rng = np.random.default_rng(5)
    xyz = rng.uniform(1, 90, (30, 41, 3)).astype(np.float32)
    mask = (rng.random((30, 41)) > .2).astype(np.uint8)
    tifxyz.write(tmp_path / 'holes', tifxyz.Surface(xyz, mask=mask), tile=16)
    vertices = voxelizer._load_surface(tmp_path / 'holes', None)[0][0]
    np.testing.assert_array_equal(~np.isnan(vertices), mask[..., None].repeat(3, axis=2) > 0)
    whole = voxelizer._patches(vertices, slice(0, 30), slice(0, 41))
    for _ in range(200):
        low = rng.integers(0, (29, 40))
        high = np.minimum(low + rng.integers(2, 20, 2), (30, 41))
        rows, cols = map(slice, low, high)
        np.testing.assert_array_equal(voxelizer._patches(vertices, rows, cols), whole[rows, cols])


@pytest.mark.parametrize('rows', [8, 24, 512])
def test_loading_in_strips_keeps_steps_and_bounds(tmp_path, monkeypatch, rows):
    xyz = np.random.default_rng(6).uniform(1, 90, (50, 19, 3)).astype(np.float32)
    tifxyz.write(tmp_path / 'a', tifxyz.Surface(xyz), tile=16)
    results = []
    for size in (rows, 4096):
        monkeypatch.setattr(voxelizer, 'LOAD_ROWS', size)
        (_, _, steps, *_), blocks, boxes = voxelizer._load_surface(tmp_path / 'a', None)
        results.append((steps, blocks.tolist(), boxes.tolist()))
    assert results[0] == results[1]


def assert_every_sample_is_painted(path, xyz, mask, shape, split):
    """Paint two bricks that meet at x = ``split`` and compare with every sample of ``points_at``."""
    tifxyz.write(path, tifxyz.Surface(xyz.astype(np.float32), mask=mask), tile=16)
    arguments = whole_surface(path)(False)
    labels = np.zeros(shape, np.uint16)
    for low, brick in ((0, labels[:, :, :split]), (split, labels[:, :, split:])):
        voxelizer._paint(brick, (0, 0, low), 1, *arguments)
    ids = voxelizer.process_surface(path, False, False, None, shape)[0]
    np.testing.assert_array_equal(np.flatnonzero(labels), ids)
    return ids


def test_painting_reaches_every_voxel_of_extreme_cells(tmp_path):
    painted = 0
    for seed in range(120):
        rng = np.random.default_rng(seed)
        size = rng.integers(2, 6, 2)
        row, col = np.mgrid[:size[0], :size[1]]
        if seed % 4 == 0:  # folded and twisted at random
            xyz = rng.uniform(1, 90, (*size, 3))
        else:
            xyz = 60 + (np.stack((row, col), axis=-1) * rng.uniform(1, 25, 2)) @ rng.normal(0, 0.7, (2, 3))
            xyz[rng.integers(size[0])] += rng.uniform(-90, 90, 3) * (seed % 4 == 1)
            xyz = np.round(2 * xyz) / 2 if seed % 4 == 2 else xyz  # on the faces of the voxels
        mask = (rng.random(size) > 0.1 * (seed % 3 == 0)).astype(np.uint8)
        painted += len(assert_every_sample_is_painted(tmp_path / str(seed), xyz, mask, (70, 80, 90), 40))
    assert painted > 50000


def test_painting_reaches_where_slopes_of_opposite_corners_add_up(tmp_path):
    # The middle cell has its vertices at x = 972 and bulges to 1023.9, the first voxel of the next brick.
    x = np.full((4, 4), 972.0)
    x[1, [0, 3]] = x[3, [1, 2]] = 572
    x[3, [0, 3]] = 172
    row, col = np.mgrid[:4, :4]
    xyz = np.stack((x, 8 * row + 5, 8 * col + 5), axis=-1)
    ids = assert_every_sample_is_painted(tmp_path / 'bulge', xyz, None, (40, 40, 1100), 1024)
    assert (ids % 1100 >= 1024).any()


def test_sample_positions_round_like_the_sampled_path():
    # Beyond 2 ** 24 samples float32 merges neighbours and can pass the last vertex.
    for steps, size in ((7, 40), (1679, 10002), (200, 100001)):
        count = (size - 1) * steps + 1
        for start in (0, 256 * (count // 512), 256 * ((count - 1) // 256)):
            expected = np.arange(start, min(start + 256, count), dtype=np.float32) / steps
            np.testing.assert_array_equal([voxelizer._position(start + k, steps) for k in range(len(expected))], expected)
        firsts = voxelizer._first_samples(steps, size)
        assert firsts[-1] <= count and voxelizer._position(firsts[-1] - 1, steps) <= size - 1
        for cell in (1, size // 2, size - 2):
            assert voxelizer._position(firsts[cell] - 1, steps) < cell <= voxelizer._position(firsts[cell], steps)


def test_an_unreadable_surface_leaves_the_existing_output(tmp_path, monkeypatch):
    write_surface(tmp_path / 'in' / 'a')
    output = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', ['voxelize', str(tmp_path / 'in'), '--spatial-shape', '10', '10', '10',
                                      '--output_path', str(output)])
    voxelizer.main()
    before = {path: path.read_bytes() for path in output.rglob('*') if path.is_file()}
    (tmp_path / 'in' / 'a' / 'x.tif').write_bytes(b'broken')
    with pytest.raises(Exception):
        voxelizer.main()
    assert before == {path: path.read_bytes() for path in output.rglob('*') if path.is_file()}


@pytest.mark.parametrize('during', ['sampling', 'swap'])
def test_an_interrupted_labels_export_leaves_the_existing_output(tmp_path, monkeypatch, during):
    write_surface(tmp_path / 'in' / 'a')
    output = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', ['voxelize', str(tmp_path / 'in'), '--spatial-shape', '10', '10', '10',
                                      '--output_path', str(output), '--num_workers', '1'])
    voxelizer.main()
    before = {path: path.read_bytes() for path in output.rglob('*') if path.is_file()}

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    rename = voxelizer.Path.rename
    if during == 'sampling':
        monkeypatch.setattr(voxelizer, '_paint', interrupt)
    else:
        monkeypatch.setattr(voxelizer.Path, 'rename', lambda a, b: interrupt() if a.name == 'store' else rename(a, b))
    with pytest.raises(KeyboardInterrupt):
        voxelizer.main()
    assert before == {path: path.read_bytes() for path in output.rglob('*') if path.is_file()}
    assert sorted(path.name for path in tmp_path.iterdir()) == ['in', 'out']


def export_three_outputs(tmp_path, monkeypatch):
    """Labels, normals and frames in directories of their own, and an input that would change them all."""
    write_surface(tmp_path / 'in' / 'a')
    outputs = [tmp_path / name / 'store' for name in ('labels', 'normals', 'frames')]
    monkeypatch.setattr(sys, 'argv', [
        'voxelize', str(tmp_path / 'in'), '--spatial-shape', '10', '10', '10', '--num_workers', '1',
        '--output_path', str(outputs[0]), '--output_normals', '--normals_output_path', str(outputs[1]),
        '--output_surface_frame', '--surface_frame_output_path', str(outputs[2])])
    voxelizer.main()
    write_surface(tmp_path / 'in' / 'b', curved=True)
    return outputs


def contents(path):
    return {p.relative_to(path): p.read_bytes() for p in path.rglob('*') if p.is_file()}


@pytest.mark.parametrize('how', ['before', 'after', 'signal'])
def test_related_outputs_are_replaced_together_or_not_at_all(tmp_path, monkeypatch, how):
    outputs = export_three_outputs(tmp_path, monkeypatch)
    old = [contents(output) for output in outputs]
    rename = voxelizer.Path.rename
    kept = 0
    for stop in range(1, 20):  # interrupted at every rename in turn
        calls = 0

        def interrupted(source, target):
            nonlocal calls
            calls += 1
            if calls == stop and how == 'before':
                raise KeyboardInterrupt
            rename(source, target)
            if calls == stop:
                if how == 'after':
                    raise KeyboardInterrupt
                signal.raise_signal(signal.SIGINT)

        with monkeypatch.context() as patch:
            patch.setattr(voxelizer.Path, 'rename', interrupted)
            try:
                voxelizer.main()
            except KeyboardInterrupt:
                pass
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        if [contents(output) for output in outputs] != old:
            break
        kept += 1
        assert all(list(output.parent.iterdir()) == [output] for output in outputs)
    assert kept == 6  # three outputs put aside, three put in place
    assert all(contents(output) != before for output, before in zip(outputs, old))


def test_a_failed_cleanup_gives_interrupts_back(tmp_path, monkeypatch):
    outputs = export_three_outputs(tmp_path, monkeypatch)
    old = [contents(output) for output in outputs]

    def locked(path):
        raise PermissionError('locked')

    monkeypatch.setattr(voxelizer.Path, 'rmdir', locked)
    with pytest.raises(PermissionError):
        voxelizer.main()
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert all(contents(output) != before for output, before in zip(outputs, old))


def test_an_output_that_cannot_be_restored_is_kept_aside(tmp_path, monkeypatch, capsys):
    outputs = export_three_outputs(tmp_path, monkeypatch)
    old = [contents(output) for output in outputs]
    rename = voxelizer.Path.rename

    def locked(source, target):
        if source.name == 'store' and target == outputs[1]:  # neither the new normals nor the old ones
            raise PermissionError('locked')
        return rename(source, target)

    monkeypatch.setattr(voxelizer.Path, 'rename', locked)
    with pytest.raises(PermissionError):
        voxelizer.main()
    assert contents(outputs[0]) == old[0] and contents(outputs[2]) == old[2]
    backup, = outputs[1].parent.iterdir()
    assert contents(backup / 'store') == old[1]
    assert f'the previous {outputs[1]} is in {backup / "store"}' in capsys.readouterr().out


def test_failed_sampling_in_later_slab_preserves_outputs(tmp_path, monkeypatch):
    write_surface(tmp_path / 'in' / 'a')
    row, col = np.mgrid[:2, :2].astype(np.float32)
    xyz = np.stack((col + 2, row + 2, np.full_like(row, 40)), axis=-1)
    tifxyz.write(tmp_path / 'in' / 'b', tifxyz.Surface(xyz), tile=16)
    output = tmp_path / 'out'
    monkeypatch.setattr(voxelizer, 'SLAB_VOXELS', 1)
    monkeypatch.setattr(sys, 'argv', [
        'voxelize', str(tmp_path / 'in'), '--spatial-shape', '48', '10', '10', '--num_workers', '2',
        '--output_path', str(output / 'labels'), '--output_normals', '--normals_output_path', str(output / 'normals'),
        '--output_surface_frame', '--surface_frame_output_path', str(output / 'frames')])
    voxelizer.main()
    before = {p: p.read_bytes() for p in output.rglob('*') if p.is_file()}
    xyz[:] = [3, 3, 40]
    tifxyz.write(tmp_path / 'in' / 'c', tifxyz.Surface(xyz), tile=16)
    with pytest.raises(ValueError, match='Degenerate surface normal'):
        voxelizer.main()
    assert before == {p: p.read_bytes() for p in output.rglob('*') if p.is_file()}


def test_surfaces_outside_the_volume_are_reported(tmp_path, monkeypatch, capsys):
    write_surface(tmp_path / 'in' / 'a')
    write_surface(tmp_path / 'in' / 'b')
    for shift, expected in ((0, None), (100, 'WARNING: 2 of 2 surfaces are outside')):
        (tmp_path / 'move.json').write_text(json.dumps(
            {'transformation_matrix': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, shift]]}))
        monkeypatch.setattr(sys, 'argv', ['voxelize', str(tmp_path / 'in'), '--spatial-shape', '10', '10', '10',
                                          '--transform', str(tmp_path / 'move.json'),
                                          '--output_path', str(tmp_path / 'out')])
        voxelizer.main()
        out = capsys.readouterr().out
        assert ('WARNING' in out) == bool(expected)
        assert expected is None or expected in out and '(z, y, x) = (102, 2, 2) to (102, 6, 6)' in out


def test_fast_labels_miss_little_and_add_nothing(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    row, col = np.mgrid[:21, :30].astype(np.float32)
    xyz = np.stack((9.3 * col + 5, 7.7 * row + 6 * np.sin(col), 5 * np.cos(row / 3) + 4 * row), axis=-1)
    xyz += rng.normal(0, 0.1, xyz.shape)
    tifxyz.write(tmp_path / 'in' / 'a', tifxyz.Surface(xyz.astype(np.float32)), tile=16)
    labels = []
    for name, extra in (('exact', []), ('fast', ['--fast'])):
        monkeypatch.setattr(sys, 'argv', ['voxelize', str(tmp_path / 'in'), '--spatial-shape', '100', '170', '290',
                                          '--output_path', str(tmp_path / name), *extra])
        voxelizer.main()
        labels.append(np.asarray(open_zarr(tmp_path / name / '0')[:]) > 0)
    exact, fast = labels
    assert not (fast & ~exact).any()
    assert 0 < (exact & ~fast).sum() < 0.04 * exact.sum()


def test_fast_labels_keep_a_surface_folded_onto_a_line(tmp_path):
    xyz = np.zeros((4, 5, 3), np.float32) + np.arange(5, dtype=np.float32)[None, :, None] * 7 + 3
    tifxyz.write(tmp_path / 'line', tifxyz.Surface(xyz), tile=16)
    labels = np.zeros((40, 40, 40), np.uint16)
    voxelizer._paint(labels, (0, 0, 0), 1, *whole_surface(tmp_path / 'line')(True))
    ids = voxelizer.process_surface(tmp_path / 'line', False, False, None, labels.shape)[0]
    assert np.count_nonzero(labels) > 0.9 * len(ids)


@pytest.mark.parametrize('xyz', [
    [[(5, 2, 1), (5, 2, 1)], [(5, 2, 1), (29, 14, 9)]],
    [[(5, 5, 7), (26, 15.5, 28)], [(11, 8, 13), (14, 9.5, 16)]],
])
def test_painting_does_not_trust_the_normal_of_a_cell_on_a_line(tmp_path, xyz):
    assert_every_sample_is_painted(tmp_path / 'line', np.array(xyz), None, (32, 32, 32), 16)


def sample_whole_surface(path, shape):
    """The sampling that every output had at first: one density, from the longest edges, and the nearest sample."""
    surface = tifxyz.read(path)
    grid = np.where(surface.valid[..., None], surface.xyz, np.nan)
    axes = []
    for axis in (0, 1):
        longest = float(np.nanmax(np.linalg.norm(np.diff(grid, axis=axis), axis=-1)))
        steps = max(1, int(np.ceil(4 * longest)))
        axes.append((np.arange((grid.shape[axis] - 1) * steps + 1), steps))
    parts = []
    for rows in np.split(axes[0][0], range(256, len(axes[0][0]), 256)):
        for cols in np.split(axes[1][0], range(256, len(axes[1][0]), 256)):
            at = np.meshgrid(rows.astype(np.float32) / axes[0][1], cols.astype(np.float32) / axes[1][1], indexing='ij')
            xyz, valid, du, dv = surface.points_at(*at, interpolation='bicubic', tangents=True)
            xyz, du, dv = xyz[valid], du[valid], dv[valid]
            inside = ((xyz >= 0) & (xyz < np.array(shape[::-1]) - 0.5)).all(axis=1)
            xyz, du, dv = xyz[inside], du[inside], dv[inside]
            voxel = np.floor(xyz + 0.5).astype(np.int64)
            parts.append((np.ravel_multi_index(voxel[:, ::-1].T, shape), ((xyz - voxel) ** 2).sum(axis=1), du, dv))
    ids, distances, du, dv = map(np.concatenate, zip(*parts))
    order = np.lexsort((distances, ids))
    first = order[np.r_[True, np.diff(ids[order]) > 0]]
    normals = np.cross(du[first], dv[first])
    return ids[first], normals / np.linalg.norm(normals, axis=1, keepdims=True)


@pytest.mark.parametrize('shape_of_grid', ['gap', 'growing'])  # growing: no edge over 8 times the median
def test_optional_outputs_keep_the_sampling_of_the_whole_surface(tmp_path, monkeypatch, capsys, shape_of_grid):
    if shape_of_grid == 'gap':
        x, y = np.meshgrid(4.0 * np.arange(24) + 60 * (np.arange(24) >= 12), 4.0 * np.arange(12))
    else:
        steps = np.r_[0, np.cumsum(np.where(np.arange(39) >= 36, 12.0, 2.0))]
        x, y = np.meshgrid(steps, steps)
    shape, expected = (24, 130, 180), np.zeros((24, 130, 180), np.uint16)
    normals = np.zeros((*shape, 3), np.float32)
    for index in range(2):
        xyz = np.stack((x + 5, y + 5, 12 + 3 * np.sin(x / 9 + index) + 3 * np.cos(y / 7)), axis=-1).astype(np.float32)
        path = tmp_path / 'in' / str(index)
        tifxyz.write(path, tifxyz.Surface(xyz), tile=16)
        assert len(voxelizer._sampling_blocks(xyz, fast=True)[0]) > 1  # a surface that --fast samples otherwise
        ids, directions = sample_whole_surface(path, shape)
        expected.flat[ids] = index + 1
        normals.reshape(-1, 3)[ids] = directions

    def run(name, *extra):
        monkeypatch.setattr(sys, 'argv', ['voxelize', str(tmp_path / 'in'), '--spatial-shape', *map(str, shape),
                                          '--num_workers', '2', '--output_path', str(tmp_path / name), *extra])
        voxelizer.main()
        return capsys.readouterr().out

    import tifffile
    out = run('labels') + run('tifs', '--format', 'tifs') + run(
        'labels-2', '--output_normals', '--normals_output_path', str(tmp_path / 'normals'))
    assert 'WARNING' not in out
    for level in range(voxelizer.PYRAMID_LEVELS):
        coarse = expected[::2**level, ::2**level, ::2**level]
        for name in ('labels', 'labels-2'):
            assert np.count_nonzero(np.asarray(open_zarr(tmp_path / name / str(level))[:]) != coarse) == 0
    np.testing.assert_array_equal(np.stack([tifffile.imread(p) for p in sorted((tmp_path / 'tifs').iterdir())]), expected)
    np.testing.assert_allclose(np.asarray(open_zarr(tmp_path / 'normals' / '0')[:]), normals, atol=1e-3)

    assert 'WARNING: --fast' in run('fast', '--format', 'tifs', '--fast')
    fast = np.stack([tifffile.imread(p) for p in sorted((tmp_path / 'fast').iterdir())])
    assert 0 < np.count_nonzero(fast != expected) < 0.1 * np.count_nonzero(expected)


def test_fast_labels_can_show_the_surface_below(tmp_path, monkeypatch, capsys):
    row, col = np.mgrid[:20, :20].astype(np.float32)
    for index in range(2):
        xyz = np.stack((4 * col + 5, 4 * row + 5, 12 + 3 * np.sin(col / 4 + index) + 3 * np.cos(row / 3)), axis=-1)
        tifxyz.write(tmp_path / 'in' / str(index), tifxyz.Surface(xyz), tile=16)
    labels = []
    for name, extra in (('exact', []), ('fast', ['--fast'])):
        monkeypatch.setattr(sys, 'argv', ['voxelize', str(tmp_path / 'in'), '--spatial-shape', '24', '90', '90',
                                          '--output_path', str(tmp_path / name), *extra])
        voxelizer.main()
        assert ('WARNING: --fast' in capsys.readouterr().out) == bool(extra)
        labels.append(np.asarray(open_zarr(tmp_path / name / '0')[:]))
    exact, fast = labels
    assert ((exact == 2) & (fast == 1)).any()
    assert not ((exact == 1) & (fast == 2)).any()
