"""chunk_flat.py: equal-width column chunks of a flat tifxyz, channels cropped in lockstep."""
import json

import numpy as np
import pytest

from chunk_flat import chunk_flat


def write_flat(path, rows=4, cols=10, step=10.0):
    """A flat strip along x, `step` voxels per column; column 3 invalid; a half_in channel."""
    from vc_reader import tifxyz
    xyz = np.zeros((rows, cols, 3), np.float32)
    xyz[..., 0] = np.arange(cols) * step
    xyz[..., 1] = 100.0
    xyz[..., 2] = (np.arange(rows) * step)[:, None]
    xyz[:, 3] = -1
    surface = tifxyz.Surface(xyz, None, (0.1, 0.1), 'flat', None, None,
                             {'name': path.name, 'type': 'seg', 'format': 'tifxyz',
                              'flatten_fast': {'init': 'profile'}}, '')
    half = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
    tifxyz.write(path, surface, compression='none', mask=False, channels={'half_in': half})
    return xyz, half


def test_chunks_have_the_target_width_and_carry_channels_and_metadata(tmp_path):
    from vc_reader import images, tifxyz
    flat = tmp_path / 'w001-002_flat'
    xyz, half = write_flat(flat)
    # 10 columns of 10 voxels at 100 um = 1 cm; 0.3 cm chunks -> 3 chunks of 4 columns (the last 2).
    index = chunk_flat(flat, width_cm=0.3, voxel_um=100.0, log=lambda line: None)
    out = tmp_path / 'w001-002_flat_chunks'
    assert index == json.loads((out / 'chunks.json').read_text())
    assert index['column_spacing_vx'] == pytest.approx(10.0)
    assert index['chunk_width_cells'] == 4
    assert [chunk['columns'] for chunk in index['chunks']] == [[0, 4], [4, 8], [8, 10]]
    for i, (c0, c1) in enumerate([(0, 4), (4, 8), (8, 10)]):
        name = f'w001-002_flat.c{i:03d}'
        chunk = tifxyz.read(out / name)
        np.testing.assert_array_equal(np.asarray(chunk.xyz), xyz[:, c0:c1])
        np.testing.assert_array_equal(images.read(out / name / 'half_in.tif'), half[:, c0:c1])
        meta = json.loads((out / name / 'meta.json').read_text())
        assert meta['uuid'] == meta['name'] == name
        assert meta['flatten_fast'] == {'init': 'profile'}
        assert meta['chunk'] == {'source': 'w001-002_flat', 'index': i, 'columns': [c0, c1], 'of': 3}
        valid = xyz[:, c0:c1, 0] != -1
        # Quads with four valid corners, 10 x 10 voxels each.
        quads = (valid[:, :-1] & valid[:, 1:]).sum(axis=1)[:-1].sum()
        assert meta['area_vx2'] == pytest.approx(100.0 * quads)
        assert meta['area_cm2'] == pytest.approx(meta['area_vx2'] * 1e-4)
        assert meta['bbox'] == [xyz[:, c0:c1][valid].min(axis=0).tolist(),
                                xyz[:, c0:c1][valid].max(axis=0).tolist()]
    with pytest.raises(FileExistsError):
        chunk_flat(flat, width_cm=0.3, voxel_um=100.0, log=lambda line: None)


def test_voxel_size_falls_back_to_the_flat_area_then_2_4_um():
    from chunk_flat import voxel_um_of
    assert voxel_um_of({}, 3.0) == 3.0
    assert voxel_um_of({'area_vx2': 1e8, 'area_cm2': 4.0}) == pytest.approx(2.0)
    assert voxel_um_of({}) == 2.4
