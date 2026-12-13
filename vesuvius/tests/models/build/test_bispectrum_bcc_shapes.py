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


def test_network_from_config_bispectrum_bcc_z_projection_2d_ink():
    model = NetworkFromConfig(_make_mgr(z_projection_mode="max"))
    out = model(torch.randn(1, 1, 16, 32, 32))

    assert out["ink"].shape == (1, 2, 32, 32)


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
    mod = BispectrumMultipoleInvariants3D(16, sh_bank)
    xs = torch.randn(1, 4, 12, 12, 12)

    def _invs(t: torch.Tensor):
        B, _, D, H, W = t.shape
        sh = torch.nn.functional.conv3d(t, mod.sh_bank, padding=1, groups=mod.cs).view(B, mod.cs, 9, D, H, W)
        gz, gy, gx = sh[:, :, 1], sh[:, :, 2], sh[:, :, 3]
        q_zz, q_x2y2, q_xy, q_xz, q_yz = sh[:, :, 4], sh[:, :, 5], sh[:, :, 6], sh[:, :, 7], sh[:, :, 8]
        g_xy2 = gx * gx + gy * gy
        e_dz = torch.sqrt(gz * gz + 1e-6)
        e_xy = torch.sqrt(g_xy2 + 1e-6)
        a_fib = torch.sqrt(q_x2y2 * q_x2y2 + q_xy * q_xy + 1e-6)
        a_tilt = torch.sqrt(q_xz * q_xz + q_yz * q_yz + 1e-6)
        g2_c, g2_s = gx * gx - gy * gy, 2.0 * gx * gy
        inv_g2 = 1.0 / (g_xy2 + 0.1)
        phi_par = (g2_c * q_x2y2 + g2_s * q_xy) * inv_g2
        phi_cross = (g2_c * q_xy - g2_s * q_x2y2) * inv_g2
        psi_crust = gz * (gx * q_xz + gy * q_yz) / (e_xy * a_tilt + 0.1)
        return (e_dz, e_xy, q_zz, a_fib, a_tilt, phi_par, phi_cross, psi_crust)

    base = _invs(xs)
    rot = _invs(torch.rot90(xs, k=1, dims=(3, 4)))
    zfl = _invs(torch.flip(xs, dims=(2,)))
    for a, b, c in zip(base, rot, zfl):
        assert (torch.rot90(a, 1, (3, 4))[:, :, 2:-2, 2:-2, 2:-2] - b[:, :, 2:-2, 2:-2, 2:-2]).abs().max() < 1e-5
        assert (torch.flip(a, (2,))[:, :, 2:-2, 2:-2, 2:-2] - c[:, :, 2:-2, 2:-2, 2:-2]).abs().max() < 1e-5
