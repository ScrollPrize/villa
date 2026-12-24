"""Opt-in depth validity for flat inference."""

from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
from vc_reader.reader import ZarrWriter

from vesuvius.ink_detection.inference import infer


def test_only_measured_values_reach_robust_normalization():
    x = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    valid = np.ones_like(x, dtype=np.uint8)
    valid[1, 0, 3:] = 0
    x[2, 1, 0] = np.nan
    keep = valid.astype(bool) & np.isfinite(x)
    expected = infer.normalize_flat_patch(x[keep], "tifxyz_robust")
    for fill in (0, 255, np.inf):
        x[valid == 0] = fill
        features, complete = infer.normalize_observed_patch(x, valid, "tifxyz_robust")
        np.testing.assert_array_equal(features[keep], expected)
        np.testing.assert_array_equal(complete, keep.all(axis=0))
        assert not features[~keep].any()
        assert complete[0, 0]  # Stored zero.
    valid.fill(0)
    features, complete = infer.normalize_observed_patch(x, valid, "tifxyz_robust")
    assert not features.any() and not complete.any()
    valid[0] = 2
    with pytest.raises(ValueError, match="0 or 1"):
        infer.normalize_observed_patch(x, valid, "tifxyz_robust")


@pytest.mark.parametrize("mode", ["tifxyz_robust", "divide_255"])
def test_full_support_preserves_normalization(mode):
    x = np.arange(75, dtype=np.uint8).reshape(3, 5, 5)
    features, complete = infer.normalize_observed_patch(x, np.ones_like(x), mode)
    np.testing.assert_array_equal(features, infer.normalize_flat_patch(x, mode))
    assert complete.all()


class ZeroLogits(torch.nn.Module):
    def forward(self, x):
        assert torch.isfinite(x).all()
        return x.new_zeros((len(x), 1, *x.shape[-2:]))


def _write(path, values):
    a = ZarrWriter.create(path, shape=values.shape, chunks=values.shape, dtype=values.dtype)
    a[:] = values
    return path


def _run(src, valid, output, *extra):
    args = infer.parse_args([
        str(src), "unused.pth", str(output), "--validity-zarr", str(valid),
        "--device", "cpu", "--workers", "0", "--batch-size", "4", *map(str, extra),
    ])
    config = infer.ConfiguredModel(ZeroLogits(), 16, 3, "tifxyz_robust", None)
    infer.infer_single_zarr(
        args=args, input_zarr=src, configured_model=config, device=torch.device("cpu"),
        output_tiff=output, layer_direction="reverse",
    )


@pytest.mark.parametrize("threads, workers", [(0, 0), (2, 0), (0, 1)])
def test_measured_zeros_mixed_batch_roi_and_overlap(tmp_path, threads, workers):
    data = np.zeros((5, 24, 32), dtype=np.uint8)
    src = _write(tmp_path / "source.zarr", data)
    data[1:4, :, 16:] = 1  # Exclude two outer layers and one whole tile.
    data[2, 8, 24] = 0
    valid = _write(tmp_path / "valid.zarr", data)
    mask = np.ones((24, 32), dtype=np.uint8)
    mask[9, 20] = 0
    tifffile.imwrite(tmp_path / "mask.tif", mask)
    out, support = tmp_path / "output.tif", tmp_path / "coverage.tif"
    _run(src, valid, out, "--coverage-tiff", support, "--loader-threads", threads,
         "--workers", workers, "--mask-path", tmp_path / "mask.tif", "--roi", 1, 23, 3, 31)
    expected = (data[1:4].all(0) & mask)[1:23, 3:31]
    np.testing.assert_array_equal(tifffile.imread(out), expected * 127)
    np.testing.assert_array_equal(tifffile.imread(support), expected * 255)
    assert Path(f"{out}.roi.json").read_bytes() == Path(f"{support}.roi.json").read_bytes()


def test_reject_incompatible_mask_and_output_collision(tmp_path):
    src = _write(tmp_path / "src", np.ones((3, 16, 16), dtype=np.uint8))
    out = tmp_path / "out.tif"
    for idx, (depth, dtype) in enumerate([(4, "u1"), (3, "f4")]):
        bad = _write(tmp_path / f"bad{idx}", np.ones((depth, 16, 16), dtype=dtype))
        with pytest.raises(ValueError, match="uint8 array"):
            _run(src, bad, out)
    for path in (out, src / "result.tif", tmp_path / "existing.tif"):
        if path.name == "existing.tif":
            path.write_bytes(b"keep")
        with pytest.raises(ValueError, match="separate file|outside"):
            _run(src, src, out, "--coverage-tiff", path)
    assert (tmp_path / "existing.tif").read_bytes() == b"keep"
    assert not out.exists()


@pytest.mark.parametrize("options", [
    ["--folder", "folder", "--validity-zarr", "valid"],
    ["--coverage-tiff", "a.tif"],
    ["--validity-zarr", "valid", "--direction", "both", "--coverage-tiff", "a.tif"],
])
def test_reject_ambiguous_cli(options):
    with pytest.raises(SystemExit):
        infer.parse_args(options)
