"""STEP=reduce writes a local OUTPUT_PATH as given: a bare file name or ./name in the working directory, and a path with
a directory part resolved by the OS exactly as for the copy. The tests keep the result URI file in tmp_path."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import zarr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import entrypoint  # noqa: E402
import processing  # noqa: E402


def run_reduce(output_path, monkeypatch, tmp_path, cwd):
    parts = tmp_path / "partitions"
    for kind in ("pred", "count"):
        array = zarr.open(
            str(parts / f"mask_{kind}_part_000.zarr"), mode="w", shape=(8, 8), chunks=(4, 4),
            dtype=np.float32, compressor=None, zarr_format=2,
        )
        array[:] = 1.0
    monkeypatch.setattr(processing, "PARTITION_CACHE_DIR", str(tmp_path / "partition_cache"))
    result_file = tmp_path / "result_s3_url.txt"
    monkeypatch.setattr(entrypoint, "RESULT_URI_PATH", str(result_file))
    model = f"reduce_output_path_test_{os.getpid()}"
    for key, value in {"MODEL": model, "START_LAYER": "0", "END_LAYER": "4", "STEP": "reduce",
                       "ZARR_OUTPUT_DIR": str(parts), "OUTPUT_PATH": output_path}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(cwd)
    real = Path("/tmp/result_s3_url.txt")
    before = real.read_bytes() if real.exists() else None
    try:
        entrypoint.run_reduce_step(entrypoint.parse_env())
    finally:
        Path(f"/tmp/prediction_{model}_00_04.tif").unlink(missing_ok=True)
    assert (real.read_bytes() if real.exists() else None) == before, "the real workflow result file was touched"
    assert result_file.read_text(encoding="utf-8") == output_path


@pytest.mark.parametrize("output_path", ["pred.tif", "./pred.tif"])
def test_reduce_writes_output_path_relative_to_cwd(output_path, monkeypatch, tmp_path):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    run_reduce(output_path, monkeypatch, tmp_path, cwd)
    assert (cwd / "pred.tif").stat().st_size > 0


def test_reduce_creates_the_directory_the_copy_writes_to(monkeypatch, tmp_path):
    # link/.. is the parent of the link target for the OS, so the directory must be made through the same path as the copy
    cwd = tmp_path / "cwd"
    (cwd / "target" / "nested").mkdir(parents=True)
    (cwd / "link").symlink_to(cwd / "target" / "nested", target_is_directory=True)
    run_reduce("link/../new/pred.tif", monkeypatch, tmp_path, cwd)
    assert (cwd / "target" / "new" / "pred.tif").stat().st_size > 0
    assert not (cwd / "new").exists()
