import torch

from vesuvius.neural_tracing.nets import models

CONFIG = {
    "model_type": "unet",
    "crop_size": [16, 16, 16],
    "in_channels": 2,
    "step_count": 1,
    "targets": {"displacement": {"out_channels": 3, "activation": "none"}},
    "model_config": {},
}


def _save(tmp_path, state):
    path = tmp_path / "ckpt.pth"
    torch.save({"model": state, "optimizer": {}, "config": CONFIG}, path)
    return path


def test_load_checkpoint_adopts_checkpoint_tensors(tmp_path):
    torch.manual_seed(0)
    reference = models.make_model(CONFIG).eval()
    path = _save(tmp_path, reference.state_dict())

    model, _, checkpoint, _ = models.load_checkpoint(path, print_fn=lambda *a: None, return_checkpoint=True)
    model.eval()

    state = checkpoint["model"]
    for name, param in model.named_parameters():
        assert not param.is_meta
        assert param.requires_grad
        assert param.data_ptr() == state[name].data_ptr()  # no random init, no copy
    assert not any(b.is_meta for b in model.buffers())
    x = torch.randn(1, 2, 16, 16, 16)
    with torch.no_grad():
        expected, actual = reference(x), model(x)
    for key in expected:
        assert torch.equal(expected[key], actual[key])


def test_load_checkpoint_missing_key_still_raises(tmp_path):
    state = models.make_model(CONFIG).state_dict()
    state.pop(next(iter(state)))
    path = _save(tmp_path, state)
    try:
        models.load_checkpoint(path, print_fn=lambda *a: None)
    except RuntimeError as exc:
        assert "Missing key" in str(exc)
    else:
        raise AssertionError("strict load accepted a checkpoint with a missing key")
