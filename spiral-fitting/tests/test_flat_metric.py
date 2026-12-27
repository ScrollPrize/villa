"""flat_metric.grid_metric: named groups split by z band (band_groups)."""
import numpy as np

import flat_metric


def test_band_groups_split_named_group_by_z_band():
    H, W, step = 9, 6, 20.0
    i, j = np.mgrid[0:H, 0:W].astype(np.float32)
    x, y, z = j * step, np.zeros_like(i), 14000.0 + i * 1000.0      # rows 1000 voxels apart in z
    z = z.astype(np.float32)
    mask = np.zeros((H - 1, W - 1), bool)
    mask[:, :2] = True
    st = flat_metric.grid_metric(x, y, z, step, zband=4000.0, z0=14000.0, groups={'g': mask, 'h': ~mask},
                                 band_groups=('g',), dev='cpu')
    bands = sorted(k for k in st if k.startswith('z'))
    assert bands == ['z14000-18000', 'z18000-22000']
    split = sorted(k for k in st if k.startswith('g '))
    assert split == ['g z14000-18000', 'g z18000-22000']
    assert not any(k.startswith('h ') for k in st)
    assert sum(st[k]['cells'] for k in split) == st['g']['cells'] == int(mask.sum())
    for k in split:
        assert st[k]['cells'] == st[k.split()[1]]['cells'] * 2 // 5   # 2 of the 5 cell columns
