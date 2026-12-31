from __future__ import annotations

import argparse
import copy
import pathlib
import pickle

import numpy as np
import pytest
import torch
from torch import nn

from vesuvius.neural_tracing.winding_models.wsm.checkpoint_io import load_torch_checkpoint


def _untrusted_reduce_target(marker_path: str) -> dict[str, int]:
    pathlib.Path(marker_path).write_text("executed", encoding="utf-8")
    return {"compromised": 1}


class _MaliciousPayload:
    def __init__(self, marker_path: str) -> None:
        self.marker_path = marker_path

    def __reduce__(self):
        return (_untrusted_reduce_target, (self.marker_path,))


class _CustomNdarraySubclass(np.ndarray):
    pass


def _build_sample_checkpoint() -> tuple[dict, nn.Module, nn.Module, torch.optim.AdamW]:
    torch.manual_seed(0)
    rng = np.random.RandomState(12345)
    base_model = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4))
    ema_model = copy.deepcopy(base_model).eval()
    opt = torch.optim.AdamW(base_model.parameters(), lr=1e-3, weight_decay=1e-2)

    x = torch.randn(3, 8)
    loss = base_model(x).square().mean()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    with torch.no_grad():
        for p_ema, p_base in zip(ema_model.parameters(), base_model.parameters()):
            p_ema.lerp_(p_base, 0.1)

    ckpt = {
        "step": 42,
        "cfg": {
            "out_dir": pathlib.PosixPath("/tmp/wsm_run"),
            "pure_path": pathlib.PurePosixPath("/tmp/wsm_index.json"),
            "cli_args": argparse.Namespace(
                lr=1e-3,
                steps=1000,
                resume_from=pathlib.PosixPath("/tmp/prev_last.pt"),
            ),
            "best_loss_f32": np.float32(0.125),
        },
        "runtime_states": [
            {"rng_state": {"numpy": rng.get_state()}},
        ],
        "model": base_model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "opt": opt.state_dict(),
    }
    return ckpt, base_model, ema_model, opt


def _assert_checkpoints_bit_identical(expected: dict, actual: dict) -> None:
    assert actual["step"] == expected["step"]
    assert actual["cfg"]["out_dir"] == expected["cfg"]["out_dir"]
    assert actual["cfg"]["pure_path"] == expected["cfg"]["pure_path"]
    assert actual["cfg"]["cli_args"] == expected["cfg"]["cli_args"]
    assert type(actual["cfg"]["best_loss_f32"]) is np.float32
    assert actual["cfg"]["best_loss_f32"] == expected["cfg"]["best_loss_f32"]

    exp_rng = expected["runtime_states"][0]["rng_state"]["numpy"]
    act_rng = actual["runtime_states"][0]["rng_state"]["numpy"]
    assert act_rng[0] == exp_rng[0]
    assert isinstance(act_rng[1], np.ndarray)
    assert act_rng[1].dtype == np.uint32
    assert act_rng[1].shape == (624,)
    assert np.array_equal(act_rng[1], exp_rng[1])
    assert act_rng[2:] == exp_rng[2:]

    for section in ("model", "ema_model"):
        assert actual[section].keys() == expected[section].keys()
        for key, exp_tensor in expected[section].items():
            assert torch.equal(actual[section][key], exp_tensor), f"Mismatch in {section}[{key!r}]"

    assert actual["opt"]["param_groups"] == expected["opt"]["param_groups"]
    assert actual["opt"]["state"].keys() == expected["opt"]["state"].keys()
    for pid, exp_state in expected["opt"]["state"].items():
        act_state = actual["opt"]["state"][pid]
        assert act_state.keys() == exp_state.keys()
        for skey, exp_val in exp_state.items():
            if isinstance(exp_val, torch.Tensor):
                assert torch.equal(act_state[skey], exp_val), f"Mismatch in opt.state[{pid}][{skey!r}]"
            else:
                assert act_state[skey] == exp_val


def test_load_zip_checkpoint_mmap_weights_only(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected, _, _, _ = _build_sample_checkpoint()
    ckpt_path = tmp_path / "zip_ckpt.pt"
    torch.save(expected, ckpt_path)

    calls: list[tuple[bool, bool]] = []
    orig_load = torch.load

    def _spy_load(*args, **kwargs):
        calls.append((bool(kwargs.get("weights_only")), bool(kwargs.get("mmap"))))
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_load)

    loaded = load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)
    assert calls == [(True, True)]
    _assert_checkpoints_bit_identical(expected, loaded)

    # Verify model, EMA model, and AdamW state dicts restore cleanly from loaded CPU tensors.
    restored_base = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4))
    restored_ema = copy.deepcopy(restored_base).eval()
    restored_opt = torch.optim.AdamW(restored_base.parameters(), lr=1e-3, weight_decay=1e-2)
    restored_base.load_state_dict(loaded["model"], strict=True)
    restored_ema.load_state_dict(loaded["ema_model"], strict=True)
    restored_opt.load_state_dict(loaded["opt"])
    for key, param in restored_base.state_dict().items():
        assert torch.equal(param, expected["model"][key])
    for key, param in restored_ema.state_dict().items():
        assert torch.equal(param, expected["ema_model"][key])


def test_load_legacy_non_zip_checkpoint_retries_without_mmap(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected, _, _, _ = _build_sample_checkpoint()
    ckpt_path = tmp_path / "legacy_ckpt.pt"
    torch.save(expected, ckpt_path, _use_new_zipfile_serialization=False)

    calls: list[tuple[bool, bool]] = []
    orig_load = torch.load

    def _spy_load(*args, **kwargs):
        calls.append((bool(kwargs.get("weights_only")), bool(kwargs.get("mmap"))))
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_load)

    loaded = load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)
    assert calls == [(True, True), (True, False)]
    _assert_checkpoints_bit_identical(expected, loaded)


@pytest.mark.parametrize("use_zip", [True, False])
def test_malicious_reduce_payload_rejected_without_execution(
    tmp_path: pathlib.Path, use_zip: bool
) -> None:
    marker = tmp_path / f"pwned_{use_zip}.txt"
    ckpt_path = tmp_path / f"malicious_{use_zip}.pt"
    payload = {
        "step": 1,
        "model": {"w": torch.ones(2, 2)},
        "exploit": _MaliciousPayload(str(marker)),
    }
    torch.save(payload, ckpt_path, _use_new_zipfile_serialization=use_zip)
    assert not marker.exists()

    with pytest.raises(pickle.UnpicklingError):
        load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)

    assert not marker.exists()


def test_numpy_object_dtype_and_subclasses_rejected(tmp_path: pathlib.Path) -> None:
    marker = tmp_path / "obj_pwned.txt"
    obj_ckpt = tmp_path / "numpy_object.pt"
    torch.save(
        {
            "step": 1,
            "arr": np.array([{"evil": 1}, _MaliciousPayload(str(marker))], dtype=object),
        },
        obj_ckpt,
    )
    assert not marker.exists()
    with pytest.raises(pickle.UnpicklingError):
        load_torch_checkpoint(obj_ckpt, map_location="cpu", mmap=True)
    assert not marker.exists()

    sub_arr = np.arange(4, dtype=np.float32).view(_CustomNdarraySubclass)
    sub_ckpt = tmp_path / "numpy_subclass.pt"
    torch.save({"step": 1, "arr": sub_arr}, sub_ckpt)
    with pytest.raises(pickle.UnpicklingError):
        load_torch_checkpoint(sub_ckpt, map_location="cpu", mmap=True)
