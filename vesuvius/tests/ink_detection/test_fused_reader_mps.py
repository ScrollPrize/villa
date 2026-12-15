"""Check the opt-in MPS path without a checkpoint or a scan."""

import pytest
import torch
from torch import nn

from vesuvius.ink_detection.inference.fused_reader_mps import _check_tensor, fused_reader
from vesuvius.ink_detection.inference.infer import parse_args
from vesuvius.ink_detection.inference.inference_runtime import TargetModel
from vesuvius.ink_detection.models.hybrid_3d2d import Local3DStem2DUNet

FLAG = "--fused-reader-mps"
OPTIONS = ["--device", "mps", "--no-compile"]


def test_backend_is_explicit():
    normal = parse_args(OPTIONS)
    assert not normal.fused_reader_mps and not normal.compact_reader_cpu
    assert parse_args([FLAG, *OPTIONS]).fused_reader_mps


@pytest.mark.parametrize("options", [
    ["--no-compile"],
    ["--no-compile", "--device", "cpu"],
    ["--device", "mps"],
    [*OPTIONS, "--gpus", "0"],
    [*OPTIONS, "--batch-size", "2"],
    [*OPTIONS, "--tta-mirror"],
    [*OPTIONS, "--ensemble-checkpoint", "another.pth"],
    [*OPTIONS, "--compact-reader-cpu"],
])
def test_bad_flags_stop_before_loading(options):
    with pytest.raises(SystemExit) as exc:
        parse_args([FLAG, *options])
    assert exc.value.code == 2


def reader(depth=17):
    return TargetModel(Local3DStem2DUNet(nn.Identity(), input_depth=depth)).eval()


@torch.inference_mode()
def test_rejects_other_models_and_preserves_overrides():
    for model in (nn.Identity(), reader(3), reader().train(), reader()):
        with pytest.raises(ValueError):
            with fused_reader(model):
                pytest.fail("Invalid model was accepted")
    model = reader()
    stem = model.model.depth_fusion
    original = stem.forward
    stem.forward = original
    with pytest.raises(ValueError, match="original"):
        with fused_reader(model):
            pytest.fail("Overrode an existing forward")
    assert stem.forward is original


@pytest.mark.skipif(
    not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"),
    reason="Requires MPS shader support",
)
@torch.inference_mode()
def test_mps_pool_matches_and_restores_after_error():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(407)
        model = reader()
    stem = model.model.depth_fusion
    projection = stem.attention_logits.weight
    projection.copy_(torch.linspace(-0.15, 0.2, 16).reshape_as(projection))
    model.to("mps")
    original = stem.forward
    x = torch.linspace(-1, 1, 17 * 384 * 384).reshape(1, 1, 17, 384, 384).to("mps")
    expected = stem(x).cpu()
    calls = []

    def check_attention(module, inputs, out):
        # The default projection is all zeros. Test depth and spatial indexing.
        weights = out.softmax(dim=2).cpu()
        assert not torch.equal(weights[:, :, 0], weights[:, :, -1])
        assert not torch.equal(weights[..., 0], weights[..., -1])
        calls.append(1)

    handle = stem.attention_logits.register_forward_hook(check_attention)
    try:
        with fused_reader(model):
            y = stem(x)
            other = stem(x)
            assert y.data_ptr() != other.data_ptr()
            for actual in (y, other):
                assert torch.equal(actual.cpu().view(torch.int32), expected.view(torch.int32))
            assert calls == [1, 1]
            with torch.inference_mode(False), pytest.raises(ValueError, match="inference mode"):
                stem(x)
            with torch.autocast("mps"), pytest.raises(ValueError, match="inference mode"):
                stem(x)
            stem.train()
            try:
                with pytest.raises(ValueError, match="inference mode"):
                    stem(x)
            finally:
                stem.eval()
            with pytest.raises(ValueError):
                stem(x.transpose(-1, -2))
            with pytest.raises(ValueError):
                stem(x.half())
            with pytest.raises(ValueError):
                _check_tensor(x.flatten()[1:], (x.numel() - 1,))
    finally:
        handle.remove()
    assert stem.forward == original and "forward" not in vars(stem)
    with pytest.raises(ValueError, match="contiguous"):
        with fused_reader(model):
            stem(x[:, :, :-1])
    assert stem.forward == original and "forward" not in vars(stem)
