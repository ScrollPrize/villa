"""Regression cases for wrongly oriented or unsupported winding decisions."""
import json
from pathlib import Path

import numpy as np
import pytest

from lasagna.local_winding_continuity import _guard_mesh
from lasagna.winding_phase_field import WindingDensity


def sheet():
    x, y = np.meshgrid(4. * np.arange(8), 4. * np.arange(8), indexing='ij')
    return np.stack((x, y, np.full_like(x, 16)), axis=-1)


def test_coherent_sheet_moves_and_partial_jump_rolls_back():
    start = sheet()
    valid = np.ones(start.shape[:2], bool)
    uniform = start + [0, 0, 4]
    applied, kept, _ = _guard_mesh(start, valid, uniform, valid, valid, start)
    np.testing.assert_array_equal(applied, uniform)
    assert kept.all()
    spike = start.copy()
    spike[3, 3, 2] += 12
    out, _, changed = _guard_mesh(start, valid, spike, valid, (spike != start).any(-1), start)
    assert not changed.any()
    np.testing.assert_array_equal(out, start)


def test_reopened_vertex_cannot_fold_through_a_neighbour():
    start = sheet()
    old_live = np.ones(start.shape[:2], bool)
    old_live[3, 3] = False
    candidate = start.copy()
    candidate[3, 3] = start[2, 3] - [1, 0, 0]
    out, live, _ = _guard_mesh(start, old_live, candidate, np.ones_like(old_live), ~old_live, start)
    assert not live[3, 3]
    np.testing.assert_array_equal(out, start)


def test_density_uses_native_spacing_and_missing_support(tmp_path):
    from vc_reader.reader import ZarrWriter
    arr = tmp_path / 'density'
    reader = ZarrWriter.create(arr, shape=(16, 16, 16), chunks=(8,8,8), dtype='uint8')
    reader[:] = np.full((16, 16, 16), 100, np.uint8)
    del reader
    # The vc-reader toolkit writes either layout; convert separations only in this fixture.
    metadata = json.loads((arr/'.zarray').read_text())
    if metadata.get('dimension_separator','.') != '/':
        for file in arr.glob('[0-9]*.*.*'):
            dirs = arr.joinpath(*file.name.split('.')); dirs.parent.mkdir(parents=True,exist_ok=True)
            file.rename(dirs)
        metadata['dimension_separator'] = '/'
        (arr/'.zarray').write_text(json.dumps(metadata))
    manifest = tmp_path / 'field.lasagna.json'
    manifest.write_text(json.dumps(dict(source_to_base=1, grad_mag_factor=.25, grad_mag_encode_scale=1000,
        groups={'grad_mag':{'channels':['grad_mag'],'zarr':arr.name,'scaledown':4}})))
    p = np.array([[32.,32.,32.]])
    q = p+[0,0,40]
    field=WindingDensity(manifest, [0,0,0], [240,240,240])
    assert field.integral(p, q)[0] == pytest.approx(1., abs=1e-6)
    (arr/'0/0/0').unlink()
    field=WindingDensity(manifest,[0,0,0],[240,240,240])
    assert np.isnan(field.integral(p,q)[0])
