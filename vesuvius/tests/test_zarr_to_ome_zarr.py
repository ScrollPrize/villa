"""Round-trip the converter's sparse output and inspect its declared physical grid."""
import json
from pathlib import Path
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
