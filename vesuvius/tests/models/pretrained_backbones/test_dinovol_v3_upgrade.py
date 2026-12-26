from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import vesuvius.models.build.pretrained_backbones.dinov2 as dinov2_mod
from vesuvius.models.build.build_network_from_config import NetworkFromConfig
from vesuvius.models.build.pretrained_backbones import (
    CnnSkipDinov2Decoder,
    Dinov2Backbone,
    PointDenseHead,
    build_dinov2_backbone,
    build_dinov2_decoder,
    load_dinovol_dense_head,
    sample_grid_points,
)
from vesuvius.models.build.pretrained_backbones.dinovol_2_builder import (
    build_dinovol_2_backbone,
    materialize_dinovol_2_backbone_config,
)
from vesuvius.models.build.pretrained_backbones.patch_encode_decode import PatchEmbedDeeper
from vesuvius.models.run.inference import Inferer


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
        "dense_head": {
            "enabled": True,
            "hidden_dim": 256,
            "out_dim": 64,
            "ink_dim": 32,
            "region_dim": 128,
        },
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
        "dense_head": {
            "enabled": True,
            "hidden_dim": 384,
            "out_dim": 64,
            "ink_dim": 32,
            "region_dim": 128,
        },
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
        "dense_head": {
            "enabled": True,
            "hidden_dim": 64,
            "out_dim": 32,
            "ink_dim": 16,
            "region_dim": 32,
        },
    }


def _write_v3_ssl_checkpoint(path: Path, model_cfg: dict, *, include_dense_head: bool = True) -> None:
    backbone = build_dinovol_2_backbone(model_cfg)
    teacher_state = {f"backbone.{k}": v.detach().cpu() for k, v in backbone.state_dict().items()}
    if include_dense_head and model_cfg.get("dense_head", {}).get("enabled"):
        dense_cfg = model_cfg["dense_head"]
        dense_head = PointDenseHead(
            token_dim=backbone.embed_dim,
            skip_channels=backbone.down_projection.skip_channels,
            hidden_dim=dense_cfg["hidden_dim"],
            out_dim=dense_cfg["out_dim"],
            ink_dim=dense_cfg["ink_dim"],
        )
        for k, v in dense_head.state_dict().items():
            teacher_state[f"dense_head.{k}"] = v.detach().cpu()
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
        _write_v3_ssl_checkpoint(ckpt_path, cfg, include_dense_head=True)

        wrapper = build_dinov2_backbone(
            str(ckpt_path),
            input_channels=1,
            input_shape=(16, 16, 16),
            return_skips=True,
        )
        assert wrapper.backbone.down_projection.padding_mode == "zeros"
        assert wrapper.backbone.local_cls_norm is not None
        assert wrapper.backbone.cls_norm is None

        expected_skips = cfg["deeper_embed_stage_channels"][:-1]
        assert wrapper.output_channels == [*expected_skips, cfg["embed_dim"]]
        assert wrapper.strides == [(1, 1, 1), (2, 2, 2), (2, 2, 2), (2, 2, 2)]

        # Verify arbitrary patch-aligned 3D shapes (different from global_crops_size) work cleanly.
        for spatial in ((16, 16, 16), (16, 24, 16)):
            x = torch.randn(2, 1, *spatial)
            feats = wrapper(x)
            assert len(feats) == 4
            assert feats[0].shape == (2, expected_skips[0], *spatial)
            assert feats[1].shape == (2, expected_skips[1], *(s // 2 for s in spatial))
            assert feats[2].shape == (2, expected_skips[2], *(s // 4 for s in spatial))
            assert feats[3].shape == (2, cfg["embed_dim"], *(s // 8 for s in spatial))


def test_legacy_v1_v2_defaults_and_reflect_padding_preserved():
    v1_backbone = build_dinovol_2_backbone(
        {
            "embedding_type": "deeper",
            "global_crops_size": [16, 16, 16],
            "patch_size": [8, 8, 8],
            "embed_dim": 48,
            "depth": 1,
            "num_heads": 4,
        }
    )
    assert v1_backbone.down_projection.padding_mode == "reflect"
    assert v1_backbone.rope_embed is not None
    assert v1_backbone.blocks[0].attn.q_proj is not None
    assert v1_backbone.blocks[0].attn.q_proj.bias is not None

    v2_backbone = build_dinovol_2_backbone(
        {
            "model_type": "v2",
            "embedding_type": "deeper",
            "global_crops_size": [16, 16, 16],
            "patch_size": [8, 8, 8],
            "embed_dim": 48,
            "depth": 1,
            "num_heads": 4,
        }
    )
    assert v2_backbone.down_projection.padding_mode == "reflect"
    assert v2_backbone.use_per_block_rope is True
    assert v2_backbone.blocks[0].attn.qkv is not None
    assert v2_backbone.blocks[0].attn.q_bias is not None

    # Verify patch_halo works even when final_projection=False (nn.Identity).
    embed_no_proj = PatchEmbedDeeper(
        patch_size=(8, 8, 8),
        input_channels=1,
        embed_dim=32,
        stage_channels=(8, 16, 32),
        stage_strides=(2, 2, 2),
        final_projection=False,
        padding_mode="zeros",
    )
    halo = embed_no_proj.patch_halo()
    assert len(halo) == 3 and all(h >= 0 for h in halo)

    # Regression: v1 and v2 deeper backbones MUST enforce target spatial shape
    # (rejecting inputs that differ from global_crops_size / local_crops_size), whereas v3 allows dynamic sizes.
    for legacy_bb in (v1_backbone, v2_backbone):
        legacy_bb.eval()
        with torch.no_grad():
            ok_out = legacy_bb.forward_features(torch.randn(1, 1, 16, 16, 16))
            assert ok_out["x_norm_patchtokens"].shape == (1, 8, 48)
        with pytest.raises(ValueError, match="unexpected input shape"):
            legacy_bb.forward_features(torch.randn(1, 1, 32, 32, 32))
        with pytest.raises(ValueError, match="unexpected input shape"):
            legacy_bb.forward_features(torch.randn(1, 1, 24, 16, 16), view_kind="local")


def test_untied_norm_warm_starts_from_shared_norm_when_missing():
    cfg = _tiny_v3_deeper_config()
    cfg["untie_cls_and_patch_norms"] = True
    backbone = build_dinovol_2_backbone(cfg)
    state = backbone.state_dict()
    state["norm.weight"].fill_(2.5)
    state["norm.bias"].fill_(-0.75)
    for key in list(state):
        if key.startswith(("cls_norm.", "local_cls_norm.")):
            state.pop(key)

    fresh = build_dinovol_2_backbone(cfg)
    fresh.load_pretrained_weights(state)
    assert torch.allclose(fresh.cls_norm.weight, torch.full_like(fresh.cls_norm.weight, 2.5))
    assert torch.allclose(fresh.local_cls_norm.bias, torch.full_like(fresh.local_cls_norm.bias, -0.75))


def test_cnn_skip_dinov2_decoder_frozen_encoder_backward_and_modes(tmp_path: Path):
    ckpt_path = tmp_path / "tiny_v3.pt"
    _write_v3_ssl_checkpoint(ckpt_path, _tiny_v3_deeper_config(grad_checkpointing=True))

    mgr = SimpleNamespace(
        targets={"ink": {"out_channels": 2, "activation": "none"}},
        train_patch_size=(16, 16, 16),
        train_batch_size=2,
        in_channels=1,
        autoconfigure=False,
        model_name="v3_cnn_skip_ink",
        enable_deep_supervision=False,
        spacing=(1.0, 1.0, 1.0),
        model_config={
            "pretrained_backbone": str(ckpt_path),
            "pretrained_decoder_type": "vesuvius_decoder",
            "pretrained_decoder_blocks": 1,
            "freeze_encoder": True,
        },
    )
    net = NetworkFromConfig(mgr)
    net.train()

    # Frozen encoder must stay in eval() with grad_checkpointing disabled.
    assert not net.shared_encoder.training
    assert net.shared_encoder.backbone.grad_checkpointing is False

    decoder = net.task_decoders["ink"]
    assert isinstance(decoder, CnnSkipDinov2Decoder)
    # Unused intermediate DS heads must be frozen when deep_supervision=False.
    assert len(decoder.decoder.seg_layers) == 3
    for aux_head in decoder.decoder.seg_layers[:-1]:
        assert all(not p.requires_grad for p in aux_head.parameters())
    assert all(p.requires_grad for p in decoder.decoder.seg_layers[-1].parameters())

    x = torch.randn(2, 1, 16, 16, 16)
    out = net(x)["ink"]
    assert out.shape == (2, 2, 16, 16, 16)

    loss = out.square().mean()
    loss.backward()

    assert all(p.grad is None for p in net.shared_encoder.parameters())
    assert all(
        p.grad is None
        for head in decoder.decoder.seg_layers[:-1]
        for p in head.parameters()
    )
    assert decoder.decoder.seg_layers[-1].weight.grad is not None
    assert torch.isfinite(decoder.decoder.seg_layers[-1].weight.grad).all()
    assert decoder.decoder.stages[0].blocks[0].conv1.conv.weight.grad is not None

    # Toggling deep_supervision=True unfreezes intermediate seg_layers and emits multi-scale list.
    decoder.deep_supervision = True
    assert all(
        p.requires_grad
        for head in decoder.decoder.seg_layers[:-1]
        for p in head.parameters()
    )
    ds_feats = net.shared_encoder(x)
    ds_out = decoder(ds_feats)
    assert isinstance(ds_out, list) and len(ds_out) == 3
    assert ds_out[0].shape == (2, 2, 16, 16, 16)

    # Skip ablation mode ("none") zeroes CNN skips while preserving output shape.
    zero_skip_dec = build_dinov2_decoder(
        "cnn_skip", net.shared_encoder, 2, n_conv_per_stage=1, skips="none"
    )
    assert zero_skip_dec(ds_feats).shape == (2, 2, 16, 16, 16)


def test_cnn_skip_rejects_non_deeper_or_stride_mismatch():
    default_backbone = build_dinovol_2_backbone(
        {
            "model_type": "v3",
            "embedding_type": "default",
            "global_crops_size": [16, 16, 16],
            "patch_size": [8, 8, 8],
            "embed_dim": 48,
            "depth": 1,
            "num_heads": 4,
        }
    )
    with pytest.raises(ValueError, match="deeper CNN embedding"):
        Dinov2Backbone(default_backbone, return_skips=True)

    stride2_first = build_dinovol_2_backbone(
        {
            "model_type": "v3",
            "embedding_type": "deeper",
            "global_crops_size": [16, 16, 16],
            "patch_size": [8, 8, 8],
            "deeper_embed_stage_channels": [8, 16, 32],
            "deeper_embed_stage_strides": [2, 2, 2],
            "deeper_embed_depth_per_level": [1, 1, 1],
            "embed_dim": 48,
            "depth": 1,
            "num_heads": 4,
        }
    )
    with pytest.raises(ValueError, match="full-resolution skip"):
        Dinov2Backbone(stride2_first, return_skips=True)

    wrapped_no_skips = Dinov2Backbone(default_backbone, return_skips=False)
    with pytest.raises(ValueError, match="return_skips=True"):
        CnnSkipDinov2Decoder(wrapped_no_skips, num_classes=2)


def test_point_dense_head_strict_load_chunked_parity_and_edge_cases(tmp_path: Path):
    ckpt_path = tmp_path / "v3_with_dense.pt"
    cfg = _tiny_v3_deeper_config()
    _write_v3_ssl_checkpoint(ckpt_path, cfg, include_dense_head=True)

    wrapper = build_dinov2_backbone(
        str(ckpt_path),
        input_channels=1,
        input_shape=(16, 16, 16),
        return_skips=True,
    )
    wrapper.eval()
    dense_head = load_dinovol_dense_head(ckpt_path, wrapper).eval()
    # Also test loading without passing backbone explicitly (config/state inference path).
    dense_head_inferred = load_dinovol_dense_head(ckpt_path, None).eval()
    for p1, p2 in zip(dense_head.parameters(), dense_head_inferred.parameters()):
        assert torch.equal(p1, p2)

    torch.manual_seed(0)
    image = torch.randn(2, 1, 16, 16, 16)
    # Include interior fractional points AND out-of-bounds negative/overflow coordinates.
    coords = torch.empty(2, 500, 3).uniform_(-2.0, 18.0)

    with torch.no_grad():
        raw_feats = wrapper.backbone.forward_features(image)
        token_grid = raw_feats["x_norm_patchtokens"].reshape(2, 2, 2, 2, cfg["embed_dim"])
        skips = raw_feats["embed_skips"]

        full_out = dense_head.forward_points(token_grid, skips, coords, (16, 16, 16))
        chunked_out = dense_head.forward_points_chunked(
            token_grid,
            skips,
            coords,
            (16, 16, 16),
            point_chunk_size=113,  # prime chunk size to exercise partial trailing chunk
            include_tokens=True,
        )
        convenience_out = dense_head.forward_backbone_points_chunked(
            wrapper,
            image,
            coords,
            point_chunk_size=113,
            include_tokens=True,
        )

    for key in ("dense", "ink", "tokens"):
        assert torch.allclose(full_out[key], chunked_out[key], atol=1e-6, rtol=1e-6)
        assert torch.allclose(full_out[key], convenience_out[key], atol=1e-6, rtol=1e-6)

    assert chunked_out["dense"].shape == (2, 500, 32)
    assert chunked_out["ink"].shape == (2, 500, 16)
    assert torch.allclose(chunked_out["dense"].norm(dim=-1), torch.ones(2, 500), atol=1e-5)
    assert torch.allclose(chunked_out["ink"].norm(dim=-1), torch.ones(2, 500), atol=1e-5)

    # Edge case: P=0 empty point set.
    empty_coords = torch.empty((2, 0, 3), dtype=torch.float32)
    empty_out = dense_head.forward_points_chunked(
        token_grid, skips, empty_coords, (16, 16, 16), point_chunk_size=64
    )
    assert empty_out["dense"].shape == (2, 0, 32)
    assert empty_out["ink"].shape == (2, 0, 16)
    assert empty_out["tokens"].shape == (2, 0, cfg["embed_dim"])

    # Edge cases: invalid chunk size and mismatched batch size.
    with pytest.raises(ValueError, match="point_chunk_size must be positive"):
        dense_head.forward_points_chunked(
            token_grid, skips, coords, (16, 16, 16), point_chunk_size=0
        )
    with pytest.raises(ValueError, match="Batch size mismatch"):
        sample_grid_points(token_grid, torch.zeros(3, 10, 3), (16, 16, 16))


def test_offline_checkpoint_reload_and_hf_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ssl_ckpt = tmp_path / "ephemeral_ssl_v3.pt"
    cfg = _tiny_v3_deeper_config()
    _write_v3_ssl_checkpoint(ssl_ckpt, cfg, include_dense_head=False)

    # Verify HF registry aliases resolve without network when hf_hub_download points to local file.
    monkeypatch.setattr(dinov2_mod, "hf_hub_download", lambda repo_id, filename: str(ssl_ckpt))
    for alias in (
        "dinovol_ps8_9.6um_101626",
        "dinovol_8um_ps192_102126",
        "scrollprize/dinovol_ps8_9.6um_101626",
        "hf://scrollprize/dinovol_8um_ps192_102126",
    ):
        built = build_dinov2_backbone(alias, input_channels=1, input_shape=(24, 24, 24), return_skips=True)
        assert built.embed_dim == 48

    # Build downstream NetworkFromConfig from local SSL checkpoint with custom 24^3 patch_size.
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
            "pretrained_backbone": str(ssl_ckpt),
            "pretrained_decoder_type": "vesuvius_decoder",
            "pretrained_decoder_blocks": 1,
            "freeze_encoder": True,
        },
    )
    net = NetworkFromConfig(mgr)
    net.eval()

    # Ensure final_config is 100% JSON-serializable and preserves patch_size + backbone_model_config.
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

    # Delete original SSL .pt AND forbid any Hugging Face network calls!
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


def test_ink_detection_checkpoint_payload_offline_reload_and_deep_supervision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from vesuvius.ink_detection.config import TrainingConfig, resolve_training_mapping
    from vesuvius.ink_detection.models.model import make_model
    from vesuvius.ink_detection.training.deep_supervision import deep_supervision_weights
    from vesuvius.ink_detection.training.dynamic_labels import load_frozen_ink_model
    from vesuvius.ink_detection.training.train import build_training_checkpoint_payload
    from vesuvius.models.training.train import BaseTrainer

    ssl_ckpt = tmp_path / "ssl_v3.pt"
    _write_v3_ssl_checkpoint(ssl_ckpt, _tiny_v3_deeper_config(), include_dense_head=False)

    authored = {
        "mode": "full_3d",
        "model_type": "vesuvius_unet",
        "enable_deep_supervision": True,
        "model_config": {
            "pretrained_backbone": str(ssl_ckpt),
            "pretrained_decoder_type": "vesuvius_decoder",
            "pretrained_decoder_blocks": 1,
            "freeze_encoder": True,
        },
        "targets": {"ink": {"out_channels": 1, "activation": "none"}},
        "patch_size": [16, 16, 16],
        "patch_overlap": 0.5,
        "patch_min_labeled_coverage": 0.01,
        "datasets": [{"segments_path": "/tmp/unused_seg", "volume_scale": 0}],
        "batch_size": 1,
        "num_iterations": 2,
        "out_dir": str(tmp_path / "out"),
        "seed": 0,
    }
    tcfg = TrainingConfig.from_mapping(resolve_training_mapping(authored))
    model = make_model(tcfg.ink)

    # Verify deep supervision wiring works for BOTH ink_detection and BaseTrainer.
    dec = model.task_decoders["ink"]
    assert len(dec.stages) == 3
    ds_weights = deep_supervision_weights(len(dec.stages))
    assert ds_weights is not None and len(ds_weights) == 3

    dummy_trainer = BaseTrainer.__new__(BaseTrainer)
    ds_scales = dummy_trainer._get_deep_supervision_scales(model)
    assert ds_scales == [[1.0, 1.0, 1.0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]]

    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    accel = SimpleNamespace(
        unwrap_model=lambda m: m,
        get_state_dict=lambda m: m.state_dict(),
    )
    payload = build_training_checkpoint_payload(
        accelerator=accel,
        model=model,
        optimizer=opt,
        scheduler=sched,
        config=tcfg,
        step=0,
        optimizer_step=1,
        ema_model=None,
        wandb_module=None,
    )
    assert payload["config"]["model_config"]["backbone_model_config"]["model_type"] == "v3"
    saved_ckpt = tmp_path / "ink_det_ckpt.pth"
    torch.save(payload, saved_ckpt)

    x = torch.randn(1, 1, 16, 16, 16)
    model.eval()
    with torch.no_grad():
        expected = model(x)["ink"][0]

    # Remove original SSL checkpoint and forbid HF network downloads.
    ssl_ckpt.unlink()
    monkeypatch.setattr(
        dinov2_mod,
        "hf_hub_download",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("unexpected HF call")),
    )

    reloaded_ink = load_frozen_ink_model(saved_ckpt, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        actual_ink = reloaded_ink(x)["ink"][0]
    assert torch.allclose(expected, actual_ink, atol=1e-6, rtol=1e-6)

    # Also verify Inferer loads the ink_detection checkpoint offline and selects robust_mad default.
    dummy_zarr = tmp_path / "dummy.zarr"
    dummy_zarr.mkdir()
    inferer = Inferer(
        model_path=str(saved_ckpt),
        input_dir=str(dummy_zarr),
        output_dir=str(tmp_path / "pred_out"),
        device="cpu",
        do_tta=False,
    )
    info = inferer._load_train_py_model(saved_ckpt)
    assert inferer.model_normalization_scheme == "robust_mad"
    with torch.no_grad():
        actual_inferer = info["network"].eval()(x)["ink"]
    assert torch.allclose(expected, actual_inferer, atol=1e-6, rtol=1e-6)


def test_v3_axial_rope_default_axial_attention_and_ddp_grad_hygiene(tmp_path: Path):
    # 1. Omitting rope_type on v3 must default to axial RoPE (matching dinovol_2.model.model).
    v3_default_rope = build_dinovol_2_backbone(
        {
            "model_type": "v3",
            "embed_dim": 48,
            "depth": 2,
            "num_heads": 4,
            "patch_size": [8, 8, 8],
            "global_crops_size": [16, 16, 16],
        }
    )
    assert v3_default_rope.use_per_block_rope is False
    assert v3_default_rope.rope_embed is not None

    # 2. v3 axial attention must construct and run cleanly.
    axial_cfg = _tiny_v3_deeper_config()
    axial_cfg["attention_type"] = "axial"
    axial_cfg["attention_backend"] = "math"
    axial_bb = build_dinovol_2_backbone(axial_cfg)
    assert len(axial_bb.blocks[0].axial_attns) == 2
    x = torch.randn(2, 1, 16, 16, 16)
    axial_out = axial_bb.forward_features(x)
    assert axial_out["x_norm_patchtokens"].shape == (2, 8, 48)

    # 3. Frozen Dinov2Backbone.train(True) must keep inner backbone in eval() (no stochastic DropPath).
    cfg = _tiny_v3_deeper_config()
    cfg.pop("drop_path_rate", None)  # uses v3 default drop_path_rate=0.3
    bb_frozen = build_dinovol_2_backbone(cfg)
    enc_frozen = Dinov2Backbone(bb_frozen, return_skips=True)
    enc_frozen.requires_grad_(False)
    enc_frozen.train(True)
    assert not enc_frozen.backbone.training
    torch.manual_seed(0)
    y1 = enc_frozen(x)[-1]
    y2 = enc_frozen(x)[-1]
    assert torch.equal(y1, y2)

    # 4. Unfrozen Dinov2Backbone must leave zero requires_grad=True parameters with grad=None (DDP-safe),
    # and run cleanly under bf16 autocast and aot_eager compilation.
    bb_unfrozen = build_dinovol_2_backbone(_tiny_v3_deeper_config())
    enc_unfrozen = Dinov2Backbone(bb_unfrozen, return_skips=True)
    dec = CnnSkipDinov2Decoder(enc_unfrozen, num_classes=1, n_conv_per_stage=1)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        pred_amp = dec(enc_unfrozen(x))
    assert pred_amp.dtype == torch.bfloat16 and torch.isfinite(pred_amp).all()
    pred_amp.float().sum().backward()
    unused_grad_params = [
        name for name, p in enc_unfrozen.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert unused_grad_params == []

    enc_unfrozen.eval()
    dec.eval()
    compiled = torch.compile(lambda inp: dec(enc_unfrozen(inp)), backend="aot_eager")
    with torch.no_grad():
        assert torch.allclose(compiled(x), dec(enc_unfrozen(x)), atol=1e-5, rtol=1e-5)

    # 5. load_dinovol_dense_head must also support pretrain_8_9um's object_losses.head config layout.
    dense_head_orig = PointDenseHead(token_dim=48, skip_channels=(8, 16, 24), hidden_dim=64, out_dim=32, ink_dim=16)
    obj_loss_ckpt = tmp_path / "obj_loss_schema.pt"
    torch.save(
        {
            "teacher": {f"dense_head.{k}": v for k, v in dense_head_orig.state_dict().items()},
            "config": {
                "model": {"embed_dim": 48, "deeper_embed_stage_channels": [8, 16, 24, 32]},
                "object_losses": {"enabled": True, "head": {"hidden_dim": 64, "out_dim": 32, "ink_dim": 16}},
            },
        },
        obj_loss_ckpt,
    )
    loaded_head = load_dinovol_dense_head(obj_loss_ckpt)
    assert (loaded_head.hidden_dim, loaded_head.out_dim, loaded_head.ink_dim) == (64, 32, 16)


def test_reusing_saved_config_for_fresh_run_loads_ssl_weights_and_fails_if_ssl_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Copying saved model_config (with backbone_model_config) into a new run must still load SSL weights."""
    from vesuvius.ink_detection.config import TrainingConfig, resolve_training_mapping
    from vesuvius.ink_detection.models.model import make_model
    from vesuvius.ink_detection.training.train import build_training_checkpoint_payload
    from vesuvius.models.utilities.load_checkpoint import load_checkpoint as load_trainer_checkpoint

    ssl_48 = tmp_path / "ssl_48.pt"
    cfg_48 = _tiny_v3_deeper_config()
    torch.manual_seed(11)
    _write_v3_ssl_checkpoint(ssl_48, cfg_48, include_dense_head=False)
    w_ref_48 = torch.load(ssl_48, weights_only=False)["teacher"]["backbone.blocks.0.attn.qkv.weight"]

    def _mgr(mc: dict) -> SimpleNamespace:
        return SimpleNamespace(
            targets={"ink": {"out_channels": 2, "activation": "none"}},
            train_patch_size=(24, 24, 24),
            train_batch_size=1,
            in_channels=1,
            autoconfigure=False,
            model_name="reuse_test",
            enable_deep_supervision=False,
            spacing=(1.0, 1.0, 1.0),
            model_config=mc,
            optimizer="adamw",
            initial_lr=1e-4,
            weight_decay=1e-2,
            max_epoch=10,
        )

    base_cfg = {
        "pretrained_backbone": str(ssl_48),
        "pretrained_decoder_type": "vesuvius_decoder",
        "pretrained_decoder_blocks": 1,
        "freeze_encoder": True,
    }
    net1 = NetworkFromConfig(_mgr(dict(base_cfg)))
    saved_final_cfg = json.loads(json.dumps(net1.final_config))
    assert "backbone_model_config" in saved_final_cfg

    # 1. Fresh NetworkFromConfig built from reused saved config MUST load SSL weights, not random init!
    torch.manual_seed(999)
    reuse_cfg = dict(base_cfg)
    reuse_cfg["backbone_model_config"] = saved_final_cfg["backbone_model_config"]
    net2 = NetworkFromConfig(_mgr(reuse_cfg))
    w2 = net2.shared_encoder.backbone.blocks[0].attn.qkv.weight
    assert torch.equal(w2, w_ref_48)
    assert not any(p.requires_grad for p in net2.shared_encoder.parameters())

    # 2. Same check via ink_detection make_model() when copying payload["config"] into a new training run.
    authored = {
        "mode": "full_3d",
        "model_type": "vesuvius_unet",
        "model_config": dict(base_cfg),
        "targets": {"ink": {"out_channels": 1, "activation": "none"}},
        "patch_size": [16, 16, 16],
        "patch_overlap": 0.5,
        "patch_min_labeled_coverage": 0.01,
        "datasets": [{"segments_path": "/tmp/unused_seg", "volume_scale": 0}],
        "batch_size": 1,
        "num_iterations": 2,
        "out_dir": str(tmp_path / "ink_out"),
        "seed": 0,
    }
    tcfg1 = TrainingConfig.from_mapping(resolve_training_mapping(authored))
    ink_m1 = make_model(tcfg1.ink)
    opt = torch.optim.SGD([p for p in ink_m1.parameters() if p.requires_grad], lr=0.01)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    payload = build_training_checkpoint_payload(
        accelerator=SimpleNamespace(unwrap_model=lambda m: m, get_state_dict=lambda m: m.state_dict()),
        model=ink_m1,
        optimizer=opt,
        scheduler=sched,
        config=tcfg1,
        step=0,
        optimizer_step=1,
        ema_model=None,
        wandb_module=None,
    )
    copied_authored = json.loads(json.dumps(payload["config"]))
    copied_authored.update(
        {
            "datasets": [{"segments_path": "/tmp/unused_seg", "volume_scale": 0}],
            "num_iterations": 2,
            "out_dir": str(tmp_path / "ink_out_2"),
            "seed": 1,
        }
    )
    tcfg2 = TrainingConfig.from_mapping(resolve_training_mapping(copied_authored))
    torch.manual_seed(777)
    ink_m2 = make_model(tcfg2.ink)  # default load_pretrained_backbone=True
    assert torch.equal(ink_m2.shared_encoder.backbone.blocks[0].attn.qkv.weight, w_ref_48)

    # 3. Switching pretrained_backbone to a different SSL checkpoint (dim=72) while leaving stale
    # backbone_model_config (dim=48) in the copied config must load the new 72-dim SSL checkpoint cleanly!
    ssl_72 = tmp_path / "ssl_72.pt"
    cfg_72 = _tiny_v3_deeper_config()
    cfg_72["embed_dim"] = 72
    cfg_72["num_heads"] = 6
    torch.manual_seed(22)
    _write_v3_ssl_checkpoint(ssl_72, cfg_72, include_dense_head=False)
    w_ref_72 = torch.load(ssl_72, weights_only=False)["teacher"]["backbone.blocks.0.attn.qkv.weight"]

    switched_cfg = dict(reuse_cfg)
    switched_cfg["pretrained_backbone"] = str(ssl_72)  # stale 48-dim backbone_model_config still present
    net_switched = NetworkFromConfig(_mgr(switched_cfg))
    assert net_switched.shared_encoder.embed_dim == 72
    assert torch.equal(net_switched.shared_encoder.backbone.blocks[0].attn.qkv.weight, w_ref_72)

    # 4. Save downstream trainer checkpoint, delete ssl_48, and verify:
    #    - Fresh NetworkFromConfig raises FileNotFoundError (never silently trains on random frozen weights!)
    #    - Explicit reload path (load_checkpoint / load_pretrained_backbone=False) succeeds 100% offline!
    from vesuvius.models.training.optimizers import create_optimizer

    trainer_ckpt = tmp_path / "trainer_saved.pth"
    net1_opt = create_optimizer(
        {"name": "adamw", "learning_rate": 1e-4, "weight_decay": 1e-2}, net1
    )
    net1_sched = torch.optim.lr_scheduler.PolynomialLR(net1_opt, total_iters=10)
    torch.save(
        {
            "model_config": saved_final_cfg,
            "model": net1.state_dict(),
            "optimizer": net1_opt.state_dict(),
            "scheduler": net1_sched.state_dict(),
            "epoch": 2,
        },
        trainer_ckpt,
    )
    ssl_48.unlink()
    with pytest.raises(FileNotFoundError):
        NetworkFromConfig(_mgr(reuse_cfg))
    with pytest.raises(FileNotFoundError):
        make_model(tcfg2.ink)

    monkeypatch.setattr(
        dinov2_mod,
        "hf_hub_download",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline reload must not call HF")),
    )
    placeholder_net = NetworkFromConfig(_mgr(reuse_cfg), load_pretrained_backbone=False)
    placeholder_opt = torch.optim.AdamW([p for p in placeholder_net.parameters() if p.requires_grad], lr=1e-4)
    rebuilt_net, _, _, start_epoch, loaded = load_trainer_checkpoint(
        checkpoint_path=str(trainer_ckpt),
        model=placeholder_net,
        optimizer=placeholder_opt,
        scheduler=None,
        mgr=_mgr(reuse_cfg),
        device=torch.device("cpu"),
        load_weights_only=False,
    )
    assert loaded is True and start_epoch == 3
    assert torch.equal(rebuilt_net.shared_encoder.backbone.blocks[0].attn.qkv.weight, w_ref_48)

    # 5. Offline resume from authored configs (which do NOT embed backbone_model_config)
    #    in ink_detection, BaseTrainer._build_model, load_nnunet_model, and napari_trainer,
    #    plus _orig_mod.module.* wrapper stripping and decoder-only checkpoint safety.
    from vesuvius.ink_detection.training.train import (
        resolve_ink_config_for_checkpoint_reload,
        stage_training_request,
    )
    from vesuvius.models.build.build_network_from_config import (
        checkpoint_has_pretrained_encoders,
        skip_pretrained_backbone_loading,
    )
    from vesuvius.models.training.train import BaseTrainer
    from vesuvius.utils.models.load_nnunet_model import load_model_from_checkpoint

    ink_saved_pth = tmp_path / "ink_saved_step1.pth"
    torch.save(payload, ink_saved_pth)

    resume_json = tmp_path / "authored_resume.json"
    authored_resume = dict(authored)
    authored_resume["checkpoint"] = str(ink_saved_pth)
    assert "backbone_model_config" not in authored_resume["model_config"]
    resume_json.write_text(json.dumps(authored_resume), encoding="utf-8")

    resume_req = stage_training_request(resume_json)
    hydrated_ink, skip_load = resolve_ink_config_for_checkpoint_reload(
        resume_req.config.ink, resume_req.checkpoint
    )
    assert skip_load is True
    with skip_pretrained_backbone_loading(enabled=skip_load):
        resumed_ink_model = make_model(hydrated_ink)
    resumed_ink_model.load_state_dict(resume_req.checkpoint["model"])
    assert torch.equal(
        resumed_ink_model.shared_encoder.backbone.blocks[0].attn.qkv.weight, w_ref_48
    )

    # Decoder-only checkpoint (missing shared_encoder.*) must NOT skip SSL weight loading.
    decoder_only_ckpt = {
        "model": {
            k: v
            for k, v in payload["model"].items()
            if not k.startswith("shared_encoder.")
        },
        "config": payload["config"],
    }
    _, skip_decoder_only = resolve_ink_config_for_checkpoint_reload(
        resume_req.config.ink, decoder_only_ckpt
    )
    assert skip_decoder_only is False
    assert (
        checkpoint_has_pretrained_encoders(
            {"_orig_mod.module.shared_encoder.backbone.norm.weight": torch.ones(1)},
            {"pretrained_backbone": str(ssl_48)},
        )
        is True
    )

    # BaseTrainer._build_model offline resume with authored config (no backbone_model_config in mgr).
    bt = BaseTrainer.__new__(BaseTrainer)
    bt.mgr = _mgr(dict(base_cfg))
    bt.mgr.checkpoint_path = str(trainer_ckpt)
    bt_model = bt._build_model()
    assert "backbone_model_config" not in bt.mgr.model_config
    assert bt_model.shared_encoder.embed_dim == 48

    # load_nnunet_model.load_model_from_checkpoint offline reload.
    nnunet_loaded, _ = load_model_from_checkpoint(str(trainer_ckpt), device="cpu")
    assert torch.equal(
        nnunet_loaded.shared_encoder.backbone.blocks[0].attn.qkv.weight, w_ref_48
    )

    # load_checkpoint with _orig_mod.module.* compiled-DDP keys offline.
    compiled_ddp_ckpt = tmp_path / "compiled_ddp_trainer.pth"
    torch.save(
        {
            "model_config": saved_final_cfg,
            "model": {f"_orig_mod.module.{k}": v for k, v in net1.state_dict().items()},
            "optimizer": net1_opt.state_dict(),
            "scheduler": net1_sched.state_dict(),
            "epoch": 4,
        },
        compiled_ddp_ckpt,
    )
    rebuilt_cddp, _, _, cddp_epoch, cddp_loaded = load_trainer_checkpoint(
        checkpoint_path=str(compiled_ddp_ckpt),
        model=placeholder_net,
        optimizer=placeholder_opt,
        scheduler=None,
        mgr=_mgr(reuse_cfg),
        device=torch.device("cpu"),
        load_weights_only=False,
    )
    assert cddp_loaded is True and cddp_epoch == 5
    assert torch.equal(
        rebuilt_cddp.shared_encoder.backbone.blocks[0].attn.qkv.weight, w_ref_48
    )


def test_attention_backend_overrides_and_env_switch_without_skipping_ssl_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify disabling/switching cuDNN SDPA via backbone_overrides or VESUVIUS_SDPA_BACKEND."""
    from torch.nn.attention import SDPBackend

    ssl_ckpt = tmp_path / "ssl_cudnn.pt"
    cfg = _tiny_v3_deeper_config()
    assert cfg["attention_backend"] == "cudnn"
    torch.manual_seed(33)
    _write_v3_ssl_checkpoint(ssl_ckpt, cfg, include_dense_head=False)
    w_ref = torch.load(ssl_ckpt, weights_only=False)["teacher"]["backbone.blocks.0.attn.qkv.weight"]

    def _make_mgr(mc: dict) -> SimpleNamespace:
        return SimpleNamespace(
            targets={"ink": {"out_channels": 1, "activation": "none"}},
            train_patch_size=(16, 16, 16),
            train_batch_size=1,
            in_channels=1,
            autoconfigure=False,
            model_name="sdpa_override_test",
            enable_deep_supervision=False,
            spacing=(1.0, 1.0, 1.0),
            model_config=mc,
        )

    # 1. Config-level backbone_overrides: {"attention_backend": None} disables cuDNN priority AND loads SSL weights.
    monkeypatch.delenv("VESUVIUS_SDPA_BACKEND", raising=False)
    net_null = NetworkFromConfig(
        _make_mgr(
            {
                "pretrained_backbone": str(ssl_ckpt),
                "pretrained_decoder_type": "vesuvius_decoder",
                "pretrained_decoder_blocks": 1,
                "freeze_encoder": True,
                "backbone_overrides": {"attention_backend": None},
            }
        )
    )
    attn_null = net_null.shared_encoder.backbone.blocks[0].attn
    assert attn_null.attention_backend is None
    assert attn_null.attention_priority is None
    assert net_null.final_config["backbone_model_config"]["attention_backend"] is None
    assert torch.equal(attn_null.qkv.weight, w_ref)

    # 2. Top-level convenience model_config["attention_backend"] = "math" prioritizes MATH first.
    net_math = NetworkFromConfig(
        _make_mgr(
            {
                "pretrained_backbone": str(ssl_ckpt),
                "pretrained_decoder_type": "vesuvius_decoder",
                "pretrained_decoder_blocks": 1,
                "attention_backend": "math",
            }
        )
    )
    attn_math = net_math.shared_encoder.backbone.blocks[0].attn
    assert attn_math.attention_backend == "math"
    assert attn_math.attention_priority[0] == SDPBackend.MATH
    assert torch.equal(attn_math.qkv.weight, w_ref)

    # 3. Environment variable VESUVIUS_SDPA_BACKEND overrides even saved "cudnn" checkpoints at runtime,
    #    without mutating the serialized backbone_model_config!
    monkeypatch.setenv("VESUVIUS_SDPA_BACKEND", "none")
    net_env = NetworkFromConfig(
        _make_mgr(
            {
                "pretrained_backbone": str(ssl_ckpt),
                "pretrained_decoder_type": "vesuvius_decoder",
                "pretrained_decoder_blocks": 1,
            }
        )
    )
    attn_env = net_env.shared_encoder.backbone.blocks[0].attn
    assert attn_env.attention_backend is None
    assert attn_env.attention_priority is None
    assert net_env.final_config["backbone_model_config"]["attention_backend"] == "cudnn"
    assert torch.equal(attn_env.qkv.weight, w_ref)

    monkeypatch.setenv("VESUVIUS_SDPA_BACKEND", "flash")
    bb_flash = build_dinovol_2_backbone(cfg)
    assert bb_flash.blocks[0].attn.attention_priority == [
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.MATH,
    ]
    from vesuvius.models.build.pretrained_backbones.dinovol_2_eva import attention_priority

    assert attention_priority(None) is None

    # Dedicated no_cudnn kill-switch completely excludes SDPBackend.CUDNN_ATTENTION while keeping Flash/Efficient/Math.
    monkeypatch.setenv("VESUVIUS_SDPA_BACKEND", "no_cudnn")
    bb_no_cudnn = build_dinovol_2_backbone(cfg)
    assert bb_no_cudnn.blocks[0].attn.attention_backend == "no_cudnn"
    assert bb_no_cudnn.blocks[0].attn.attention_priority == [
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]
    assert SDPBackend.CUDNN_ATTENTION not in bb_no_cudnn.blocks[0].attn.attention_priority
    with torch.no_grad():
        out_no_cudnn = bb_no_cudnn.forward_features(torch.randn(1, 1, 16, 16, 16))
    assert torch.isfinite(out_no_cudnn["x_norm_patchtokens"]).all()

    # 4. Reject unknown override keys or invalid backend names explicitly.
    monkeypatch.setenv("VESUVIUS_SDPA_BACKEND", "invalid_backend")
    with pytest.raises(ValueError, match="attention_backend"):
        build_dinovol_2_backbone(cfg)

    monkeypatch.delenv("VESUVIUS_SDPA_BACKEND", raising=False)
    with pytest.raises(ValueError, match="Unsupported backbone_overrides"):
        build_dinov2_backbone(
            str(ssl_ckpt),
            input_channels=1,
            input_shape=(16, 16, 16),
            backbone_overrides={"embed_dim": 999},
        )


def test_cnn_skip_dense_fpn_ps192_384_rope_overrides_and_offline_inferer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from vesuvius.models.build.pretrained_backbones import CnnSkipDenseFpnDinov2Decoder
    from vesuvius.models.utils import InitWeights_He

    cfg = _v3_ps192_8um_like_model_config(depth=2)
    cfg["rope_kwargs"] = {
        "base": 100.0,
        "normalize_coords": "separate",
        "rescale_coords": 2.5,
        "jitter_coords": 1.5,
        "shift_coords": 1.0,
    }
    ssl_ckpt = tmp_path / "ps192_teacher_640k.pt"
    _write_v3_ssl_checkpoint(ssl_ckpt, cfg, include_dense_head=True)
    ssl_raw = torch.load(ssl_ckpt, map_location="cpu", weights_only=False)["teacher"]

    mgr = SimpleNamespace(
        targets={"ink": {"out_channels": 2, "activation": "none"}},
        train_patch_size=(16, 16, 16),
        train_batch_size=1,
        in_channels=1,
        autoconfigure=False,
        model_name="ps192_dense_fpn_ink",
        enable_deep_supervision=False,
        spacing=(1.0, 1.0, 1.0),
        model_config={
            "pretrained_backbone": str(ssl_ckpt),
            "pretrained_decoder_type": "cnn_skip_dense_fpn",
            "pretrained_decoder_blocks": 1,
            "freeze_encoder": False,
            "separate_decoders": True,
            "backbone_overrides": {
                "deeper_embed_batch_chunk_size": None,
                "grad_checkpointing": True,
                "drop_path_rate": 0.10,
                "rope_rescale_coords": None,
                "rope_jitter_coords": None,
                "rope_shift_coords": 0.5,
            },
        },
    )
    net = NetworkFromConfig(mgr)
    # Apply He init across the network to ensure _skip_weight_init protects PointDenseHead too!
    net.apply(InitWeights_He(1e-2))

    dec = net.task_decoders["ink"]
    assert isinstance(dec, CnnSkipDenseFpnDinov2Decoder)
    assert dec.dense_head.hidden_dim == 384
    assert dec.dense_head.out_dim == 64
    assert dec.dense_head.ink_dim == 32
    assert dec.dense_head.fpn_dim == 64
    assert dec.s4_fuse[0].in_channels == 128 + 64 + 32 + 64  # 288 -> 128
    assert dec.s4_fuse[0].out_channels == 128

    # Verify pretrained dense_head teacher weights survived InitWeights_He intact
    assert torch.equal(dec.dense_head.ink_proj.weight, ssl_raw["dense_head.ink_proj.weight"])
    assert torch.equal(dec.dense_head.fpn_in.weight, ssl_raw["dense_head.fpn_in.weight"])

    # Verify RoPE overrides neutralized pretraining SSL 2.5x rescale & 1.5x jitter while keeping shift=0.5
    rope0 = net.shared_encoder.backbone.blocks[0].rope_embed
    assert rope0.rescale_coords is None
    assert rope0.jitter_coords is None
    assert rope0.shift_coords == pytest.approx(0.5)
    assert net.shared_encoder.backbone.deeper_embed_batch_chunk_size is None
    assert net.shared_encoder.backbone.grad_checkpointing is True

    # Verify serialized backbone_model_config carries dense_head_config(hidden_dim=384)
    bmc = net.final_config["backbone_model_config"]
    assert bmc["dense_head_config"] == {
        "hidden_dim": 384,
        "out_dim": 64,
        "ink_dim": 32,
        "fpn_dim": 64,
    }

    # Verify stride-4 hook & full unfrozen backward leaves ZERO trainable parameters with grad=None
    captured_s4: list[torch.Tensor] = []
    hook_handle = dec.s4_hook_point.register_forward_hook(
        lambda _m, _inp, out: captured_s4.append(out)
    )
    net.train()
    x = torch.randn(2, 1, 16, 16, 16)
    out = net(x)["ink"]
    hook_handle.remove()
    assert out.shape == (2, 2, 16, 16, 16)
    assert len(captured_s4) == 1 and captured_s4[0].shape == (2, 128, 4, 4, 4)
    (out.square().mean() + 0.1 * captured_s4[0].square().mean()).backward()

    missing_grads = [
        name for name, p in net.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert missing_grads == []

    # Export offline Inferer checkpoint with bf16 config, delete SSL file, and verify HF_HUB_OFFLINE=1 reload
    net.eval()
    with torch.no_grad():
        ref_eval = net(x)["ink"]

    export_cfg = dict(net.final_config)
    export_cfg["load_pretrained_backbone_weights"] = False
    ckpt_infer = tmp_path / "ckpt_ink_only_ps192.pth"
    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "model_config": export_cfg,
            "normalization_scheme": "robust_mad",
            "config": {"mixed_precision": "bf16"},
        },
        ckpt_infer,
    )
    ssl_ckpt.unlink()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        dinov2_mod,
        "hf_hub_download",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hf_hub_download forbidden offline")),
    )

    dummy_inferer = object.__new__(Inferer)
    dummy_inferer.device = torch.device("cpu")
    dummy_inferer.verbose = False
    dummy_inferer.is_multi_task = False
    dummy_inferer.amp_dtype = "auto"

    info = dummy_inferer._load_train_py_model(ckpt_infer)
    assert dummy_inferer._autocast_enabled is True
    assert dummy_inferer._autocast_dtype == torch.bfloat16
    assert dummy_inferer.model_normalization_scheme == "robust_mad"
    reloaded = info["network"].eval()
    assert reloaded.task_decoders["ink"].dense_head.hidden_dim == 384
    with torch.no_grad():
        got_eval = reloaded(x)["ink"]
    assert torch.allclose(ref_eval, got_eval, atol=1e-6, rtol=1e-6)

    # Also verify min_period + max_period RoPE configs do not collide with default base=100.0
    period_cfg = dict(_tiny_v3_deeper_config(grad_checkpointing=False))
    period_cfg["rope_kwargs"] = {
        "min_period": 1.0,
        "max_period": 100.0,
        "normalize_coords": "separate",
        "rescale_coords": None,
    }
    bb_periods = build_dinovol_2_backbone(period_cfg)
    assert bb_periods.blocks[0].rope_embed.base is None
    assert bb_periods.blocks[0].rope_embed.min_period == pytest.approx(1.0)
    assert bb_periods.blocks[0].rope_embed.max_period == pytest.approx(100.0)


def test_dinovol_v3_inferer_end_to_end_offline_with_ink_detection_robust_mad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import numpy as np
    from vc_reader.reader import ZarrWriter, open_zarr
    from vesuvius.models.run.finalize_outputs import FinalizeConfig

    ssl_ckpt = tmp_path / "ssl_v3_e2e.pt"
    _write_v3_ssl_checkpoint(ssl_ckpt, _tiny_v3_deeper_config(), include_dense_head=False)
    mgr = SimpleNamespace(
        targets={"ink": {"out_channels": 1, "activation": "none"}},
        train_patch_size=(16, 16, 16),
        train_batch_size=1,
        in_channels=1,
        autoconfigure=False,
        model_name="v3_e2e_ink",
        enable_deep_supervision=False,
        spacing=(1.0, 1.0, 1.0),
        model_config={
            "pretrained_backbone": str(ssl_ckpt),
            "pretrained_decoder_type": "vesuvius_decoder",
            "pretrained_decoder_blocks": 1,
            "freeze_encoder": True,
        },
    )
    net = NetworkFromConfig(mgr).eval()
    ink_ckpt = tmp_path / "v3_e2e_ink.pth"
    torch.save(
        {
            "model": net.state_dict(),
            "config": {
                "mode": "full_3d",
                "model_type": "vesuvius_unet",
                "mixed_precision": "bf16",
                "patch_size": [16, 16, 16],
                "batch_size": 1,
                "in_channels": 1,
                "autoconfigure": False,
                "freeze_encoder": True,
                "enable_deep_supervision": False,
                "image_normalization": {"mode": "robust_mad", "percentile_lower": 1.0, "percentile_upper": 99.0},
                "targets": {"ink": {"out_channels": 1, "activation": "none"}},
                "model_config": {
                    "pretrained_backbone": str(ssl_ckpt),
                    "pretrained_decoder_type": "vesuvius_decoder",
                    "pretrained_decoder_blocks": 1,
                    "backbone_model_config": net.final_config["backbone_model_config"],
                },
            },
        },
        ink_ckpt,
    )
    ssl_ckpt.unlink()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        dinov2_mod,
        "hf_hub_download",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("hf_hub_download forbidden offline")),
    )

    vol_path = tmp_path / "vol.zarr"
    rng = np.random.default_rng(7)
    arr = ZarrWriter.create(vol_path, shape=(16, 16, 16), chunks=(16, 16, 16), dtype="u1")
    arr[:] = rng.integers(30, 220, size=(16, 16, 16), dtype=np.uint8)

    blended_out = tmp_path / "blended.zarr"
    inferer = Inferer(
        model_path=str(ink_ckpt),
        input_dir=str(vol_path),
        output_dir=str(tmp_path / "work"),
        do_tta=False,
        overlap=0.5,
        batch_size=1,
        device="cpu",
        num_dataloader_workers=0,
        in_memory_blend={
            "output_path": str(blended_out),
            "run_id": None,
            "wait_timeout": 30,
            "sigma_scale": 8.0,
            "chunk_size": (16, 16, 16),
            "compression_level": 1,
            "finalize_config": FinalizeConfig(mode="binary", threshold=None),
        },
    )
    result_path, coords_path = inferer.infer()
    assert result_path == str(blended_out)
    assert coords_path is None
    assert inferer.model_normalization_scheme == "robust_mad"
    assert inferer._autocast_dtype is torch.bfloat16
    out = np.asarray(open_zarr(blended_out)[:])
    assert out.shape == (1, 16, 16, 16)
    assert np.isfinite(out).all()

