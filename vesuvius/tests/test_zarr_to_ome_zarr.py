"""scripts/zarr_to_ome_zarr.py: OME metadata follows --factors, and level 0 keeps every input value."""
import json
import subprocess
import sys

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")
from vc_reader.reader import open_zarr


def _input(path, data, fill):
    array = zarr.open_array(str(path), mode="w", shape=data.shape, chunks=(8, 8, 8), dtype=data.dtype,
                            fill_value=fill, zarr_format=2)
    array[:] = data


def _convert(src, out, *args):
    subprocess.run([sys.executable, "-m", "vesuvius.scripts.zarr_to_ome_zarr", str(src), str(out),
                    "--workers", "1", "--chunks", "8", "--block", "8", *args], check=True, capture_output=True)


def test_scale_metadata_follows_factors(tmp_path):
    data = np.arange(16 * 32 * 32, dtype=np.uint16).reshape(16, 32, 32)
    _input(tmp_path / "in.zarr", data, 0)
    out = tmp_path / "out.ome.zarr"
    _convert(tmp_path / "in.zarr", out, "--levels", "3", "--factors", "1,2,2", "--voxel-size", "2", "3", "5")
    datasets = json.loads((out / ".zattrs").read_text())["multiscales"][0]["datasets"]
    for level, dataset in enumerate(datasets):
        shape = open_zarr(str(out), level=dataset["path"]).shape
        assert shape == (16, 32 // 2**level, 32 // 2**level)
        transforms = {t["type"]: t for t in dataset["coordinateTransformations"]}
        factor = np.array([1, 2**level, 2**level])
        np.testing.assert_allclose(transforms["scale"]["scale"], np.array([2, 3, 5]) * factor)
        np.testing.assert_allclose(transforms["translation"]["translation"], np.array([2, 3, 5]) * (factor - 1) / 2)


def test_zero_block_with_nonzero_fill_value(tmp_path):
    data = np.full((16, 16, 16), 3, dtype=np.uint8)
    data[:8, :8, :8] = 0
    _input(tmp_path / "in.zarr", data, 7)
    out = tmp_path / "out.ome.zarr"
    _convert(tmp_path / "in.zarr", out, "--levels", "1")
    np.testing.assert_array_equal(open_zarr(str(out), level="0")[...], data)


def test_clear_plateau_of_fill_value(tmp_path):
    _input(tmp_path / "in.zarr", np.full((16, 16, 16), 127, dtype=np.uint8), 127)
    out = tmp_path / "out.ome.zarr"
    _convert(tmp_path / "in.zarr", out, "--levels", "2", "--clear-plateau", "127")
    for level in ("0", "1"):
        assert not open_zarr(str(out), level=level)[...].any()
