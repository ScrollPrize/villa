"""Writing a surface into a folder that holds an older mask.tif must not mask the new one."""
import numpy as np
from PIL import Image
import pytest

import merge_concat_runs
from tifxyz import load_tifxyz, save_tifxyz


def write(writer, out):
    grid = np.arange(4 * 5 * 3, dtype=np.float32).reshape(4, 5, 3)
    if writer == "save_tifxyz":
        save_tifxyz(grid, str(out), "w010", 20, 9.6, "test")
    else:
        merge_concat_runs.save_tifxyz(grid, str(out / "w010"), 20, 9.6, "test")


@pytest.mark.parametrize("writer", ["save_tifxyz", "merge_concat_runs"])
def test_rewriting_a_surface_drops_the_old_mask(tmp_path, writer):
    write(writer, tmp_path)
    mask = np.full((4, 5), 255, np.uint8)
    mask[:2, :2] = 0
    Image.fromarray(mask).save(tmp_path / "w010" / "mask.tif")
    write(writer, tmp_path)
    loaded = load_tifxyz(str(tmp_path / "w010"))
    assert bool((loaded.zyxs != -1).all())
