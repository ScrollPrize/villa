from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vesuvius.models.build.bispectrum_bcc_wrapper import (
    BispectrumBCCDecoder,
    BispectrumBCCEncoder,
    BispectrumMultipoleInvariants3D,
    _build_orth19_sh9_basis,
)
from vesuvius.models.build.build_network_from_config import NetworkFromConfig
from vesuvius.models.training.train import BaseTrainer


def _make_mgr(
    patch_size=(16, 32, 32),
    *,
    targets=None,
    separate_decoders=True,
    enable_deep_supervision=False,
    architecture_type="bispectrum_bcc",
    checkpoint_style="outside_block",
    z_projection_mode="none",
):
    return SimpleNamespace(
        targets=targets or {"ink": {"out_channels": 2, "activation": "none"}},
        train_patch_size=patch_size,
        train_batch_size=1,
        in_channels=1,
        autoconfigure=False,
        model_name="bispectrum_bcc_test",
        enable_deep_supervision=enable_deep_supervision,
        spacing=(1.0, 1.0, 1.0),
        model_config={
            "architecture_type": architecture_type,
            "bispectrum_bcc_checkpoint_style": checkpoint_style,
            "separate_decoders": separate_decoders,
            "z_projection_mode": z_projection_mode,
        },
    )


def test_network_from_config_bispectrum_bcc_forward_shape():
    model = NetworkFromConfig(_make_mgr())
    x = torch.randn(1, 1, 16, 32, 32, requires_grad=True)
    out = model(x)

    assert set(out.keys()) == {"ink"}
    assert out["ink"].shape == (1, 2, 16, 32, 32)
    assert model.final_config["architecture_type"] == "bispectrum_bcc"
    out["ink"].pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_network_from_config_bispectrum_bcc_shared_decoder_multi_target():
    mgr = _make_mgr(
        targets={
            "ink": {"out_channels": 1, "activation": "none"},
            "surface": {"out_channels": 2, "activation": "none"},
        },
        separate_decoders=False,
    )
    model = NetworkFromConfig(mgr)
    out = model(torch.randn(1, 1, 16, 32, 32))

    assert set(out.keys()) == {"ink", "surface"}
    assert out["ink"].shape == (1, 1, 16, 32, 32)
    assert out["surface"].shape == (1, 2, 16, 32, 32)


def test_network_from_config_bispectrum_bcc_deep_supervision_multiscale():
    model = NetworkFromConfig(_make_mgr(enable_deep_supervision=True))
    out = model(torch.randn(1, 1, 16, 32, 32))

    assert isinstance(out["ink"], list)
    assert len(out["ink"]) == 4
    assert out["ink"][0].shape == (1, 2, 16, 32, 32)
    assert out["ink"][1].shape == (1, 2, 8, 16, 16)
    assert out["ink"][2].shape == (1, 2, 4, 8, 8)
    assert out["ink"][3].shape == (1, 2, 2, 4, 4)

    scales = BaseTrainer._get_deep_supervision_scales(None, model)
    assert [[16 * s[0], 32 * s[1], 32 * s[2]] for s in scales] == [list(o.shape[2:]) for o in out["ink"]]


def test_network_from_config_bispectrum_bcc_z_projection_2d_ink():
    model = NetworkFromConfig(_make_mgr(z_projection_mode="max"))
    out = model(torch.randn(1, 1, 16, 32, 32))
    assert out["ink"].shape == (1, 2, 32, 32)

    model_mlp = NetworkFromConfig(_make_mgr(z_projection_mode="learned_mlp"))
    out_mlp = model_mlp(torch.randn(1, 1, 16, 32, 32))
    assert out_mlp["ink"].shape == (1, 2, 32, 32)


def test_bispectrum_bcc_rejects_2d_patch():
    mgr = _make_mgr(patch_size=(32, 32))
    with pytest.raises(ValueError, match="3D"):
        NetworkFromConfig(mgr)


def test_bispectrum_bcc_wrapper_standalone_contract():
    enc = BispectrumBCCEncoder(input_channels=1, checkpoint_style="outside_block")
    dec = BispectrumBCCDecoder(encoder=enc, num_classes=2, deep_supervision=False)
    feats = enc(torch.randn(1, 1, 16, 32, 32))
    assert [f.shape[1] for f in feats] == enc.output_channels
    out = dec(feats)
    assert out.shape == (1, 2, 16, 32, 32)


def test_bispectrum_invariants_so2_and_zflip_symmetry():
    torch.manual_seed(0)
    _, _, sh_bank = _build_orth19_sh9_basis()
    mod = BispectrumMultipoleInvariants3D(16, sh_bank).eval()
    x = torch.randn(1, 16, 12, 12, 12)

    with torch.no_grad():
        base = mod(x)
        rot = mod(torch.rot90(x, k=1, dims=(3, 4)))
        zfl = mod(torch.flip(x, dims=(2,)))

    err_rot = (torch.rot90(base, 1, (3, 4))[:, :, 2:-2, 2:-2, 2:-2] - rot[:, :, 2:-2, 2:-2, 2:-2]).abs().max()
    err_zfl = (torch.flip(base, (2,))[:, :, 2:-2, 2:-2, 2:-2] - zfl[:, :, 2:-2, 2:-2, 2:-2]).abs().max()
    assert err_rot < 1e-5, f"rot90-xy equivariance error {err_rot}"
    assert err_zfl < 1e-5, f"z-flip equivariance error {err_zfl}"
