"""Bicubic tifxyz voxelization, including the existing output formats."""
import sys

import numpy as np
import pytest
from vc_reader import tifxyz
from vc_reader.reader import ZarrWriter, open_zarr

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
        '--output_path', str(output), '--num_workers', '1'])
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
    blocks, stretched, left_out = voxelizer._sampling_blocks(grid)
    samples = sum((rows * a + 1) * (cols * b + 1) for _, _, rows, cols, a, b in blocks)
    assert samples < 39 * 201 * 4 * 19 * 4 / 20
    assert (stretched, left_out) == (19, 0)

    shape = (5, 25, 260)
    ids, _, _ = voxelizer.process_surface(path, False, False, None, shape)
    expected = np.zeros(shape, bool)
    expected[2, 2:22, 2:242] = True  # the cells across the gap are still covered
    np.testing.assert_array_equal(ids, np.flatnonzero(expected))
    assert '19 cells have edges over 8 times the median' in capsys.readouterr().out

    ids, _, _ = voxelizer.process_surface(path, False, False, None, shape, max_edge=50)
    expected[2, 2:22, 22:222] = False
    np.testing.assert_array_equal(ids, np.flatnonzero(expected))


def test_alike_edges_keep_one_density(tmp_path):
    grid = tifxyz.read(write_surface(tmp_path / 'curved', curved=True)).xyz.copy()
    assert len(voxelizer._sampling_blocks(grid)[0]) == 1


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


@pytest.mark.parametrize('fmt,levels', [('zarr', 'decimated'), ('zarr', 'touched'), ('tifs', 'decimated')])
def test_slabs_of_slices_change_nothing(tmp_path, monkeypatch, capsys, fmt, levels):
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
            '--format', fmt, '--label_levels', levels, '--output_path', str(output)])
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


def test_touched_levels_keep_every_voxel_of_the_sheet(tmp_path, monkeypatch):
    row, col = np.mgrid[:12, :12].astype(np.float32)
    xyz = np.stack((col + 2, 5 + 0.3 * row, 5 * row + 1), axis=-1)
    tifxyz.write(tmp_path / 'in' / 'a', tifxyz.Surface(xyz), tile=16)
    output = tmp_path / 'out.zarr'
    monkeypatch.setattr(sys, 'argv', [
        'voxelize', str(tmp_path / 'in'), '--spatial-shape', '64', '16', '32', '--num_workers', '2',
        '--label_levels', 'touched', '--output_path', str(output)])
    voxelizer.main()
    expected = np.asarray(open_zarr(output / '0')[:])
    for level in range(1, 4):
        z, y, x = (size // 2 for size in expected.shape)
        expected = expected.reshape(z, 2, y, 2, x, 2).max(axis=(1, 3, 5))
        np.testing.assert_array_equal(np.asarray(open_zarr(output / str(level))[:]), expected)
