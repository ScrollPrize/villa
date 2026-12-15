"""Tests for the optional Reader V3 CPU path. No scan or weights required."""

import pytest
import torch
from torch import nn

from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.inference import compact_reader_cpu as compact
from vesuvius.ink_detection.inference.infer import parse_args
from vesuvius.ink_detection.inference.inference_runtime import TargetModel
from vesuvius.ink_detection.models.model import make_model

from .helpers import config_mapping


def test_compact_is_opt_in():
    options = ["--device", "cpu", "--no-compile"]
    assert not parse_args(options).compact_reader_cpu
    with torch.backends.mkldnn.flags(enabled=False):
        assert parse_args([*options, "--compact-reader-cpu"]).compact_reader_cpu


@pytest.mark.skipif(not torch.backends.mkldnn.is_available(), reason="PyTorch built without oneDNN")
def test_onednn_is_rejected():
    with torch.backends.mkldnn.flags(enabled=True), pytest.raises(SystemExit):
        parse_args(["--device", "cpu", "--no-compile", "--compact-reader-cpu"])


@pytest.mark.parametrize("extra", [
    ["--no-compile"],
    ["--device", "cpu"],
    ["--device", "cpu", "--no-compile", "--batch-size", "2"],
    ["--device", "cpu", "--no-compile", "--tta-mirror"],
    ["--device", "cpu", "--no-compile", "--ensemble-checkpoint", "other.pth"],
    ["--device", "cpu", "--no-compile", "--gpus", "0"],
])
def test_incompatible_options_fail_before_model_loading(extra):
    with pytest.raises(SystemExit) as error:
        parse_args(["--compact-reader-cpu", *extra])
    assert error.value.code == 2


@pytest.mark.parametrize("dimensions", [2, 3])
@torch.inference_mode()
def test_seams_and_last_row(dimensions):
    # Small integer inputs make each sum exact even on a different CPU backend.
    if dimensions == 2:
        rows = compact.row_count((1, 32, 384, 385))
        shape = (1, 32, rows + 1, 385)
        layer = nn.Conv2d(32, 2, 3, padding=1).eval()
        run = compact.rows_2d
    else:
        _, rows = compact.block_shape((1, 16, 3, 384, 385))
        shape = (1, 16, 3, rows + 1, 385)
        layer = nn.Conv3d(16, 2, 3, padding=1).eval()
        run = compact.stripes
    layer.weight.fill_(1)
    layer.bias.fill_(0.25)
    x = torch.zeros(shape)
    x[..., 0, 0] = 4
    x[..., rows - 1, 3] = 2
    x[..., rows, 3] = -3
    x[..., -1, -1] = -11
    original = x.clone()
    assert torch.equal(run(layer, x), layer(x))
    assert torch.equal(x, original)


def make_reader():
    config = config_mapping("vesuvius_unet_3d_stem_2d", depth=3, side=64, stem_channels=16)
    config["model_config"].update(
        features_per_stage=[32, 64, 128, 256, 320, 320],
        kernel_sizes=[[3, 3]] * 6,
        strides=[[1, 1]] + [[2, 2]] * 5,
        pool_op_kernel_sizes=[[1, 1]] + [[2, 2]] * 5,
        n_blocks_per_stage=[1] * 6,
        n_conv_per_stage_decoder=[1] * 5,
    )
    return TargetModel(make_model(InkConfig.from_mapping(config))).eval()


@torch.inference_mode()
def test_model_is_restored_on_success_and_error():
    model = make_reader()
    stem = compact.layers(model)
    layers = [stem[0], stem[3], *compact.flat_layers(model).values()]
    assert len(layers) == 7
    before = [layer.forward for layer in layers]
    with compact.compact_reader(model):
        assert all("forward" in vars(layer) for layer in layers)
    assert before == [layer.forward for layer in layers]
    with pytest.raises(ValueError):
        with compact.compact_reader(model):
            layers[-1](torch.zeros(1, 63, 5, 5))
    assert before == [layer.forward for layer in layers]
    assert all("forward" not in vars(layer) for layer in layers)


@torch.inference_mode()
def test_existing_override_stays_in_place():
    model = make_reader()
    layer = list(compact.flat_layers(model).values())[-1]
    override = layer.forward
    layer.forward = override
    with pytest.raises(ValueError, match="Incompatible convolution"):
        with compact.compact_reader(model):
            pytest.fail("The custom method must not be replaced")
    assert layer.forward is override
    assert "forward" not in vars(compact.layers(model)[0])
