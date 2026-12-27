"""save_float_tif: classic TIFF while the grid fits one, BigTIFF above; the data is the same either way."""
import numpy as np
import tifffile

import tifxyz


def test_large_grids_are_written_as_bigtiff_with_the_same_values(tmp_path):
    grid = np.random.default_rng(0).normal(size=(7, 11)).astype(np.float32)
    tifxyz.save_float_tif(str(tmp_path / 'classic.tif'), grid)
    tifxyz.save_float_tif(str(tmp_path / 'big.tif'), grid, classic_max_bytes=grid.nbytes)
    with tifffile.TiffFile(tmp_path / 'classic.tif') as classic, tifffile.TiffFile(tmp_path / 'big.tif') as big:
        assert not classic.is_bigtiff and big.is_bigtiff
        np.testing.assert_array_equal(classic.asarray(), grid)
        np.testing.assert_array_equal(big.asarray(), grid)
