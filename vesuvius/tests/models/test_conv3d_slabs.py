"""Large 3x3x3 convolutions in depth slabs: same results, same parameters."""

import copy

import pytest
import torch
from torch import nn

from vesuvius.models.utilities import conv3d_slabs
from vesuvius.models.utilities.conv3d_slabs import SlabConv3d, apply_conv3d_slabs


def _net():
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv3d(2, 4, 3, padding=1),
        nn.Conv3d(4, 4, 1),  # not eligible
        nn.Conv3d(4, 4, 3, stride=2, padding=1),  # not eligible
        nn.Conv3d(4, 2, 3, padding=1, bias=False),
    ).double()


@pytest.mark.parametrize("slabs", [2, 3, 8, 32])
def test_slabbed_convs_equal_single_calls(monkeypatch, slabs):
    net = _net()
    x = torch.randn(2, 2, 17, 9, 10, dtype=torch.float64)
    want = net(x)
    monkeypatch.setattr(conv3d_slabs, "MIN_ELEMENTS", 0)
    assert apply_conv3d_slabs(net, slabs) == 2
    torch.testing.assert_close(net(x), want, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(net(x[0]), want[0], rtol=1e-10, atol=1e-10)


def test_small_inputs_take_one_call(monkeypatch):
    net = _net()
    x = torch.randn(1, 2, 17, 9, 10, dtype=torch.float64)
    want = net(x)
    apply_conv3d_slabs(net, 8)
    monkeypatch.setattr(conv3d_slabs.F, "pad", lambda *args, **kwargs: pytest.fail("a small input was split into slabs"))
    assert torch.equal(net(x), want)


def test_swap_keeps_parameters_and_state_dict():
    net = _net()
    params = [id(p) for p in net.parameters()]
    keys = list(net.state_dict())
    assert apply_conv3d_slabs(net, 8) == 2
    assert type(net[0]) is SlabConv3d and type(net[3]) is SlabConv3d
    assert type(net[1]) is nn.Conv3d and type(net[2]) is nn.Conv3d
    assert [id(p) for p in net.parameters()] == params
    assert list(net.state_dict()) == keys
    assert apply_conv3d_slabs(net, 8) == 0  # idempotent
    assert copy.deepcopy(net)[0].slabs == 8


def test_predict_flag_swaps_the_loaded_model(monkeypatch, tmp_path):
    from vesuvius.models.run import inference

    base = ["--model_path", str(tmp_path), "--input_dir", "in.zarr", "--output_dir", str(tmp_path / "out")]
    parser = inference.build_parser()
    assert parser.parse_args(base).conv3d_slabs == 0
    assert parser.parse_args([*base, "--conv3d_slabs", "8"]).conv3d_slabs == 8

    monkeypatch.setattr(inference, "load_model_for_inference",
                        lambda **kwargs: {"network": _net(), "patch_size": (8, 8, 8), "num_seg_heads": 2})
    for slabs, cls in ((0, nn.Conv3d), (1, nn.Conv3d), (8, SlabConv3d)):
        inferer = inference.Inferer(model_path=str(tmp_path), input_dir="in.zarr", output_dir=str(tmp_path / "out"),
                                    device="cpu", model_type="nnunet", conv3d_slabs=slabs)
        assert type(inferer._load_model()[0]) is cls
