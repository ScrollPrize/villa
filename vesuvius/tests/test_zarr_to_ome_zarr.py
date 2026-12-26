"""Round-trip the converter's sparse output and inspect its declared physical grid."""
import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest
from vc_reader.reader import create_group, open_zarr


@pytest.mark.parametrize("clear", [False, True])
def test_nonzero_fill_and_anisotropic_reduction(tmp_path, clear):
    source, output = tmp_path / "source", tmp_path / "output"
    data = np.zeros((8, 8, 8), np.uint8)
    data[4:] = 127
    array = create_group(str(source)).create_array("0", shape=data.shape, chunks=(4, 4, 4),
                                                   dtype=data.dtype, fill_value=127)
    array[:] = data
    script = Path(__file__).resolve().parents[1] / "src/vesuvius/scripts/zarr_to_ome_zarr.py"
    args = ["--clear-plateau", "127", "--plateau-size", "3", "--plateau-ramp", "0"] if clear else []
    subprocess.run([sys.executable, str(script), str(source / "0"), str(output), "--workers", "1",
                    "--block", "4", "--chunks", "4", "--levels", "2", "--factors", "1,2,2",
                    "--voxel-size", "2", "3", "4", *args], check=True)

    np.testing.assert_array_equal(open_zarr(str(output / "0"))[:], np.zeros_like(data) if clear else data)
    assert open_zarr(str(output / "1")).shape == (8, 4, 4)
    levels = json.loads((output / ".zattrs").read_text())["multiscales"][0]["datasets"]
    assert levels[1]["coordinateTransformations"] == [
        {"type": "scale", "scale": [2, 6, 8]}, {"type": "translation", "translation": [0, 1.5, 2]}]


@pytest.mark.parametrize("shape", [(40, 40, 40), (23, 41, 37), (5, 30, 30), (9, 9, 9)])
@pytest.mark.parametrize("size, ramp", [(1, 0), (2, 1), (3, 0), (4, 5), (9, 3), (9, 24)])
def test_clear_plateau_equals_min_max_filters(shape, size, ramp):
    ndi = pytest.importorskip("scipy.ndimage")
    script = Path(__file__).resolve().parents[1] / "src/vesuvius/scripts/zarr_to_ome_zarr.py"
    clear_plateau = runpy.run_path(str(script))["clear_plateau"]
    rng = np.random.default_rng(size * 100 + ramp)
    # No plateau, one in a corner, one inside, one against the far faces, and several at once.
    boxes = [[], [(0, 0, 0)], [(9, 11, 13)], [tuple(n - 10 for n in shape)], [(0, 20, 3), (12, 2, 25)]]
    for corners in boxes:
        data = rng.integers(0, 256, shape, np.uint8)
        for corner in corners:
            data[tuple(slice(max(c, 0), max(c, 0) + 10) for c in corner)] = 127
        core = ndi.minimum_filter((data == 127).view(np.uint8), size=size, mode="constant", cval=0)
        near = ndi.maximum_filter(core, size=2 * (size // 2 + ramp) + 1, mode="constant", cval=0) > 0
        cleared = near & (data <= 127) & (data != 0)
        expected = np.where(cleared, 0, data)

        assert clear_plateau(data, 127, size, ramp) == cleared.sum()
        np.testing.assert_array_equal(data, expected)
