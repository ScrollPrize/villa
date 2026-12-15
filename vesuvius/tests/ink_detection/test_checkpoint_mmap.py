"""Memory-mapped checkpoint loading for inference: same values, legacy fallback, payload released."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from vesuvius.ink_detection.inference import infer_full3d_tifxyz as native
from vesuvius.ink_detection.models.checkpoint import load_checkpoint


def _payload():
    generator = torch.Generator().manual_seed(0)
    return {
        "model": {"w": torch.randn(64, 64, generator=generator)},
        "ema_model": {"w": torch.randn(64, 64, generator=generator)},
        "optimizer": {"state": {0: {"exp_avg": torch.randn(64, 64, generator=generator)}}},
        "config": {"anything": 1},
    }


@pytest.mark.parametrize("zip_format", [True, False])
def test_mapped_load_equals_a_full_load_and_reads_legacy_files(tmp_path, zip_format):
    path = tmp_path / "ckpt.pth"
    torch.save(_payload(), path, _use_new_zipfile_serialization=zip_format)
    full = load_checkpoint(path)
    mapped = load_checkpoint(path, mmap=True)
    for key in ("model", "ema_model"):
        assert torch.equal(full[key]["w"], mapped[key]["w"])
    assert torch.equal(
        full["optimizer"]["state"][0]["exp_avg"], mapped["optimizer"]["state"][0]["exp_avg"]
    )
    assert mapped["config"] == {"anything": 1}


def test_native_command_releases_the_mapped_checkpoint_after_building_the_model(monkeypatch, tmp_path):
    """Before inference starts, the mapped checkpoint is unreferenced and its file can be
    overwritten in place and deleted (both fail on Windows while a file is still mapped)."""

    checkpoint = tmp_path / "ckpt.pth"
    torch.save(_payload(), checkpoint)
    refs = {}

    def plan_from_args(args):
        payload = load_checkpoint(checkpoint, mmap=True)
        refs["tensor"] = weakref.ref(payload["optimizer"]["state"][0]["exp_avg"])
        plan = SimpleNamespace(array_shape_zyx=(2, 2, 2), chunk_shape_zyx=(2, 2, 2))
        return plan, payload, object()

    monkeypatch.setattr(native, "_plan_from_args", plan_from_args)
    monkeypatch.setattr(native, "summarize_plan", lambda plan: None)
    monkeypatch.setattr(native, "_load_native_model", lambda payload, config, args: object())

    def create_output_zarr(*args, **kwargs):
        gc.collect()
        assert refs["tensor"]() is None
        torch.save({"new": torch.zeros(1)}, checkpoint)  # a trainer saving in place
        checkpoint.unlink()
        raise SystemExit(0)  # stop before inference; only the release is under test

    monkeypatch.setattr(native, "create_output_zarr", create_output_zarr)
    args = SimpleNamespace(plan_only=False, output_zarr=tmp_path / "o.zarr", overwrite=False)
    with pytest.raises(SystemExit):
        native.run_command(args)
    assert not checkpoint.exists()
