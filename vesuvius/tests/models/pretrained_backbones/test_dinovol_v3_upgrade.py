from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import vesuvius.models.build.pretrained_backbones.dinov2 as dinov2_mod
from vesuvius.models.build.build_network_from_config import (
    NetworkFromConfig,
    checkpoint_has_pretrained_encoders,
)
from vesuvius.models.build.pretrained_backbones.dinov2 import build_dinov2_backbone
from vesuvius.models.build.pretrained_backbones.dinovol_2_builder import (
    build_dinovol_2_backbone,
    materialize_dinovol_2_backbone_config,
)


def _import_inferer():
    try:
        from vesuvius.models.run.inference import Inferer

        return Inferer
    except ModuleNotFoundError as exc:
        if exc.name != "vc_reader" and not str(exc.name).startswith("vc_reader."):
            raise
        vc_pkg = ModuleType("vc_reader")
        vc_pkg.__path__ = []
        vc_reader_mod = ModuleType("vc_reader.reader")
        vc_reader_mod.ObjectStore = object
        vc_reader_mod.ZarrWriter = object
        vc_reader_mod.ZarrGroup = object
        vc_reader_mod.open_zarr = lambda *args, **kwargs: None
        vc_reader_mod.open_node = lambda *args, **kwargs: None
        vc_transforms_mod = ModuleType("vc_reader.transforms")
        vc_pkg.reader = vc_reader_mod
        vc_pkg.transforms = vc_transforms_mod
        sys.modules["vc_reader"] = vc_pkg
        sys.modules["vc_reader.reader"] = vc_reader_mod
        sys.modules["vc_reader.transforms"] = vc_transforms_mod
        from vesuvius.models.run.inference import Inferer

        return Inferer


def _v3_ps8_96um_like_model_config(*, depth: int = 2) -> dict:
    """Mirrors scrollprize/dinovol_ps8_9.6um_101626 teacher_305k.pt architecture keys."""
    return {
        "model_type": "v3",
        "attention_type": "full",
        "attention_backend": "cudnn",
        "embedding_type": "deeper",
        "input_channels": 1,
        "embed_dim": 288,
        "depth": depth,
        "num_heads": 6,
        "patch_size": [8, 8, 8],
        "deeper_embed_stage_channels": [16, 48, 128, 192],
        "deeper_embed_stage_strides": [1, 2, 2, 2],
        "deeper_embed_depth_per_level": [1, 2, 2, 1],
        "deeper_embed_use_stem": True,
        "deeper_embed_stem_channels": 16,
        "deeper_embed_stem_type": "conv",
        "deeper_embed_final_projection": True,
        "deeper_embed_batch_chunk_size": None,
        "deeper_embed_channels_last": True,
        "global_crops_size": [32, 32, 32],
        "local_crops_size": [16, 16, 16],
        "rope_type": "mixed",
        "untie_cls_and_patch_norms": False,
        "untie_global_and_local_cls_norm": True,
        "scale_mlp": False,
        "mlp_ratio": 7.111111111111111,
        "qkv_bias": False,
        "qkv_fused": True,
        "swiglu_mlp": True,
        "init_values": 1e-5,
        "num_reg_tokens": 4,
        "grad_checkpointing": False,
        "drop_path_rate": 0.0,
    }


def _v3_ps192_8um_like_model_config(*, depth: int = 2) -> dict:
    """Mirrors scrollprize/dinovol_8um_ps192_102126 teacher_step_640000.pt architecture keys."""
    return {
        "model_type": "v3",
        "attention_type": "full",
        "attention_backend": "cudnn",
        "embedding_type": "deeper",
        "input_channels": 1,
        "embed_dim": 480,
        "depth": depth,
        "num_heads": 10,
        "patch_size": [8, 8, 8],
        "deeper_embed_stage_channels": [32, 64, 128, 256],
        "deeper_embed_stage_strides": [1, 2, 2, 2],
        "deeper_embed_depth_per_level": [1, 2, 2, 1],
        "deeper_embed_use_stem": True,
        "deeper_embed_stem_channels": 32,
        "deeper_embed_stem_type": "conv",
        "deeper_embed_final_projection": True,
        "deeper_embed_batch_chunk_size": 1,
        "deeper_embed_channels_last": True,
        "global_crops_size": [24, 24, 24],
        "local_crops_size": [16, 16, 16],
        "rope_type": "mixed",
        "untie_cls_and_patch_norms": False,
        "untie_global_and_local_cls_norm": True,
        "scale_mlp": False,
        "mlp_ratio": 7.2,
        "qkv_bias": False,
        "qkv_fused": True,
        "swiglu_mlp": True,
        "init_values": 1e-5,
        "num_reg_tokens": 4,
        "grad_checkpointing": True,
        "drop_path_rate": 0.0,
    }


def _tiny_v3_deeper_config(*, grad_checkpointing: bool = False) -> dict:
    return {
        "model_type": "v3",
        "attention_type": "full",
        "attention_backend": "cudnn",
        "embedding_type": "deeper",
        "input_channels": 1,
        "embed_dim": 48,
        "depth": 2,
        "num_heads": 4,
        "patch_size": [8, 8, 8],
        "deeper_embed_stage_channels": [8, 16, 24, 32],
        "deeper_embed_stage_strides": [1, 2, 2, 2],
        "deeper_embed_depth_per_level": [1, 1, 1, 1],
        "deeper_embed_use_stem": True,
        "deeper_embed_stem_channels": 8,
        "deeper_embed_stem_type": "conv",
        "deeper_embed_final_projection": True,
        "deeper_embed_channels_last": True,
        "global_crops_size": [24, 24, 24],
        "local_crops_size": [16, 16, 16],
        "rope_type": "mixed",
        "untie_cls_and_patch_norms": False,
        "untie_global_and_local_cls_norm": True,
        "scale_mlp": False,
        "mlp_ratio": 2.0,
        "qkv_bias": False,
        "qkv_fused": True,
        "swiglu_mlp": True,
        "init_values": 1e-5,
        "num_reg_tokens": 2,
        "grad_checkpointing": grad_checkpointing,
        "drop_path_rate": 0.0,
    }


def _write_v3_ssl_checkpoint(path: Path, model_cfg: dict) -> None:
    backbone = build_dinovol_2_backbone(model_cfg)
    teacher_state = {f"backbone.{k}": v.detach().cpu() for k, v in backbone.state_dict().items()}
    torch.save(
        {
            "teacher": teacher_state,
            "config": {"model": model_cfg},
            "step": 305000,
        },
        path,
    )


def test_dinovol_v3_exact_hf_specs_and_dynamic_spatial_shapes(tmp_path: Path):
    for name, cfg in (
        ("ps8_96um", _v3_ps8_96um_like_model_config(depth=2)),
        ("ps192_8um", _v3_ps192_8um_like_model_config(depth=2)),
    ):
        ckpt_path = tmp_path / f"{name}.pt"
        _write_v3_ssl_checkpoint(ckpt_path, cfg)

        wrapper = build_dinov2_backbone(
            str(ckpt_path),
            input_channels=1,
            input_shape=(16, 16, 16),
        )
        assert wrapper.backbone.down_projection.padding_mode == "zeros"
        assert wrapper.backbone.local_cls_norm is not None
        assert wrapper.backbone.cls_norm is None
        assert wrapper.output_channels == [cfg["embed_dim"]]
        assert wrapper.strides == [(8, 8, 8)]

        for spatial in ((16, 16, 16), (16, 24, 16)):
            x = torch.randn(2, 1, *spatial)
            feats = wrapper(x)
            assert len(feats) == 1
            assert feats[0].shape == (2, cfg["embed_dim"], *(s // 8 for s in spatial))
            assert torch.isfinite(feats[0]).all()


def test_legacy_v1_v2_defaults_and_reflect_padding_preserved():
    v1_backbone = build_dinovol_2_backbone(
        {
            "embedding_type": "deeper",
            "global_crops_size": [16, 16, 16],
            "patch_size": [8, 8, 8],
            "embed_dim": 48,
            "depth": 2,
            "num_heads": 4,
        }
    )
    assert v1_backbone.down_projection.padding_mode == "reflect"
    assert v1_backbone.cls_norm is None
    assert v1_backbone.local_cls_norm is None
    assert v1_backbone.dynamic_img_size is False

    v2_mat = materialize_dinovol_2_backbone_config(
        {
            "model_type": "v2",
            "global_crops_size": [16, 16, 16],
            "patch_size": [8, 8, 8],
            "embed_dim": 48,
            "depth": 2,
            "num_heads": 4,
        }
    )
    assert v2_mat["qkv_fused"] is True
    assert v2_mat["qkv_bias"] is True
    assert v2_mat["scale_mlp"] is True
    assert v2_mat["deeper_embed_padding_mode"] == "reflect"
    assert v2_mat["rope_type"] == "mixed"


def test_untied_norm_warm_starts_from_shared_norm_when_missing():
    cfg = _tiny_v3_deeper_config()
    src = build_dinovol_2_backbone(cfg)
    state = src.state_dict()
    for key in [k for k in state if k.startswith("local_cls_norm.")]:
        state.pop(key)

    dst = build_dinovol_2_backbone(cfg)
    dst.load_pretrained_weights(state, unchunk=True)
    assert torch.equal(dst.local_cls_norm.weight, dst.norm.weight)
    assert torch.equal(dst.local_cls_norm.bias, dst.norm.bias)


def test_offline_checkpoint_reload_and_hf_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    Inferer = _import_inferer()
    ssl_ckpt = tmp_path / "ephemeral_ssl_v3.pt"
    cfg = _tiny_v3_deeper_config()
    _write_v3_ssl_checkpoint(ssl_ckpt, cfg)

    monkeypatch.setattr(dinov2_mod, "hf_hub_download", lambda repo_id, filename: str(ssl_ckpt))
    for alias in (
        "dinovol_ps8_9.6um_101626",
        "dinovol_8um_ps192_102126",
        "scrollprize/dinovol_ps8_9.6um_101626",
        "hf://scrollprize/dinovol_8um_ps192_102126",
    ):
        built = build_dinov2_backbone(alias, input_channels=1, input_shape=(24, 24, 24))
        assert built.embed_dim == 48

    mgr = SimpleNamespace(
        targets={"ink": {"out_channels": 2, "activation": "none"}},
        train_patch_size=(24, 24, 24),
        train_batch_size=1,
        in_channels=1,
        autoconfigure=False,
        model_name="offline_v3_ink",
        enable_deep_supervision=False,
        spacing=(1.0, 1.0, 1.0),
        model_config={
            "pretrained_backbone": "dinovol_ps8_9.6um_101626",
            "pretrained_decoder_type": "primus_patch_decode",
            "freeze_encoder": True,
        },
    )
    net = NetworkFromConfig(mgr)
    net.eval()

    serialized_cfg = json.loads(json.dumps(net.final_config))
    assert tuple(serialized_cfg["patch_size"]) == (24, 24, 24)
    assert serialized_cfg["backbone_model_config"]["model_type"] == "v3"

    downstream_pth = tmp_path / "trained_ink_v3.pth"
    torch.save(
        {
            "model_config": net.final_config,
            "model": net.state_dict(),
            "normalization_scheme": "robust",
        },
        downstream_pth,
    )

    test_input = torch.randn(1, 1, 24, 24, 24)
    with torch.no_grad():
        expected_out = net(test_input)["ink"]

    ssl_ckpt.unlink()
    assert not ssl_ckpt.exists()

    def _forbid_hf(*args, **kwargs):
        raise RuntimeError("Offline evaluation must not call hf_hub_download")

    monkeypatch.setattr(dinov2_mod, "hf_hub_download", _forbid_hf)

    dummy_zarr = tmp_path / "dummy_in.zarr"
    dummy_zarr.mkdir()
    inferer = Inferer(
        model_path=str(downstream_pth),
        input_dir=str(dummy_zarr),
        output_dir=str(tmp_path / "out"),
        device="cpu",
        do_tta=False,
    )
    model_info = inferer._load_train_py_model(downstream_pth)
    assert tuple(model_info["patch_size"]) == (24, 24, 24)
    assert inferer.model_normalization_scheme == "robust"

    reloaded_net = model_info["network"].eval()
    with torch.no_grad():
        actual_out = reloaded_net(test_input)["ink"]
    assert torch.allclose(expected_out, actual_out, atol=1e-6, rtol=1e-6)


def test_reusing_saved_config_for_fresh_run_loads_ssl_weights_and_fails_if_ssl_missing(
    tmp_path: Path,
):
    ssl_ckpt = tmp_path / "ssl_v3.pt"
    _write_v3_ssl_checkpoint(ssl_ckpt, _tiny_v3_deeper_config())

    mgr = SimpleNamespace(
        targets={"ink": {"out_channels": 2, "activation": "none"}},
        train_patch_size=(16, 16, 16),
        train_batch_size=1,
        in_channels=1,
        autoconfigure=False,
        model_name="fresh_v3_ink",
        enable_deep_supervision=False,
        spacing=(1.0, 1.0, 1.0),
        model_config={
            "pretrained_backbone": str(ssl_ckpt),
            "pretrained_decoder_type": "primus_patch_decode",
            "freeze_encoder": True,
        },
    )
    net = NetworkFromConfig(mgr)
    assert checkpoint_has_pretrained_encoders(net.state_dict(), net.final_config) is True

    decoder_only = {k: v for k, v in net.state_dict().items() if not k.startswith("shared_encoder.")}
    assert checkpoint_has_pretrained_encoders(decoder_only, net.final_config) is False

    # Reusing final_config for a fresh training run must still load SSL weights and fail if SSL is gone.
    ssl_ckpt.unlink()
    fresh_mgr = SimpleNamespace(
        targets=mgr.targets,
        train_patch_size=mgr.train_patch_size,
        train_batch_size=1,
        in_channels=1,
        autoconfigure=False,
        model_name="fresh_v3_ink_missing_ssl",
        enable_deep_supervision=False,
        spacing=(1.0, 1.0, 1.0),
        model_config=dict(net.final_config),
    )
    with pytest.raises(FileNotFoundError, match="Local Dinovol checkpoint not found"):
        NetworkFromConfig(fresh_mgr)
