"""Sparse copies must keep the source pyramid's voxel and chunk grids."""
import json

import numpy as np
import pytest
from vc_reader import tifxyz
from vc_reader.reader import create_group, ome_multiscales, open_group

from vesuvius.scripts.extract_sparse_ome_zarr import extract_sparse_ome_zarr


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize(
    "factors, chunks, expected_chunks",
    [
        ((1, 2, 2), (4, 4, 4), [[2, 0, 1]]),
        ((2, 2, 2), (4, 4, 4), [[1, 0, 1]]),
        ((1, 2, 2), (2, 4, 4), [[4, 0, 1], [5, 0, 1]]),
    ],
)
def test_sparse_pyramid(tmp_path, version, factors, chunks, expected_chunks):
    source, output = tmp_path / "source", tmp_path / "output"
    root = create_group(source, version=version)
    meta = ome_multiscales(levels=2, factors=factors, scale=(2, 3, 4), unit="micrometer")
    if version == 3:
        meta.pop("version")
        root.attrs["ome"] = {"version": "0.5", "multiscales": [meta]}
    else:
        root.attrs["multiscales"] = [meta]
    shape = (11, 12, 16)
    coarse_shape = tuple((n + f - 1) // f for n, f in zip(shape, factors))
    root.create_array("0", shape=shape, chunks=(4, 4, 4), dtype=np.uint16)[:] = 1
    data = np.arange(np.prod(coarse_shape), dtype=np.uint16).reshape(coarse_shape) + 1
    root.create_array("1", shape=coarse_shape, chunks=chunks, dtype=data.dtype)[:] = data
    last_shape = tuple((n + f - 1) // f for n, f in zip(coarse_shape, factors))
    root.create_array("2", shape=last_shape, chunks=chunks, dtype=data.dtype)
    xyz = np.array([[[9, 5, 9], [10, 5, 9]], [[9, 6, 9], [10, 6, 9]]], dtype=np.float32)
    tifxyz.write(tmp_path / "surfaces" / "patch", tifxyz.Surface(xyz), tile=16)

    extract_sparse_ome_zarr(str(source), output, tmp_path / "surfaces",
                            margin_voxels=0, num_levels=2, num_workers=1)

    result = open_group(output)
    expected = np.zeros_like(data)
    expected[8 // factors[0]:, :4, 4:8] = data[8 // factors[0]:, :4, 4:8]
    np.testing.assert_array_equal(result["1"][:], expected, strict=True)
    assert result.version == version
    assert result["1"].chunks == chunks
    assert result.multiscales == [dict(meta, datasets=meta["datasets"][:2])]
    manifest = json.loads((output / "chunks.json").read_text())
    assert manifest["chunks_by_level"] == {"0": [[2, 1, 2]], "1": expected_chunks}
