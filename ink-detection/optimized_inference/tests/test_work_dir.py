"""Downloaded layers and model weights go under WORK_DIR, which defaults to /workspace.

Outside the container /workspace usually cannot be created (macOS has a read-only root), so a
local run must be able to point the work directory somewhere else."""

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import entrypoint  # noqa: E402


@pytest.fixture
def inference_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL", "some/model")
    monkeypatch.setenv("START_LAYER", "0")
    monkeypatch.setenv("END_LAYER", "4")
    monkeypatch.setenv("STEP", "inference")
    monkeypatch.setenv("SURFACE_VOLUME_ZARR", str(tmp_path))
    monkeypatch.delenv("WORK_DIR", raising=False)


def test_work_dir_defaults_to_workspace(inference_env):
    assert entrypoint.parse_env().work_dir == "/workspace"


def test_work_dir_comes_from_the_environment(inference_env, monkeypatch, tmp_path):
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    assert entrypoint.parse_env().work_dir == str(tmp_path / "work")


def _stand_in(monkeypatch, name, **attributes):
    """Puts a module in sys.modules for this test only. monkeypatch takes it out again."""
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_inference_step_downloads_weights_under_work_dir(inference_env, monkeypatch, tmp_path):
    class StopAfterDownload(Exception):
        pass

    seen = {}

    def fake_download(model_name, dest_dir, profiler=None):
        seen["dest_dir"] = dest_dir
        raise StopAfterDownload

    # The step imports torch, the inference module and the model before the download, so
    # stand-ins let this run without that stack (torch, TimeSformer, PyTorch Lightning).
    _stand_in(monkeypatch, "torch", nn=_stand_in(monkeypatch, "torch.nn", DataParallel=None))
    _stand_in(monkeypatch, "device_utils", select_device=lambda *args, **kwargs: None, amp_device_type=None)
    _stand_in(monkeypatch, "inference", run_inference=None, CFG=types.SimpleNamespace())
    _stand_in(monkeypatch, "model_timesformer", load_model=None)
    monkeypatch.setenv("MODEL_TYPE", "timesformer")
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(entrypoint, "download_model_weights", fake_download)
    with pytest.raises(StopAfterDownload):
        entrypoint.run_inference_step(entrypoint.parse_env())
    assert seen["dest_dir"] == str(tmp_path / "work" / "models")
    assert (tmp_path / "work" / "models").is_dir()
