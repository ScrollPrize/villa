"""Tests for Hybrid 3D-Swin Depth Stem + Mid-Stage Shifted-Window 2D U-Net."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from vesuvius.ink_detection.config import (
    InkConfig,
    TrainingConfig,
    resolve_training_mapping,
)
from vesuvius.ink_detection.inference.infer import configure_single_model
from vesuvius.ink_detection.models.model import make_model


from .helpers import config_mapping


def _sample_swin_mapping() -> dict:
    cfg = config_mapping("vesuvius_swin_3d_stem_2d", depth=17)
    cfg["patch_size"] = [17, 128, 128]
    cfg["model_config"] = {
        "autoconfigure": True,
        "basic_encoder_block": "BasicBlockD",
        "basic_decoder_block": "ConvBlock",
        "stem_channels": 16,
        "z_projection_mode": "none",
    }
    return cfg


def test_swin_3d2d_forward_shapes_and_gradients() -> None:
    cfg = InkConfig.from_mapping(_sample_swin_mapping())
    model = make_model(cfg)

    # Standard patch shape in train mode
    model.train()
    x = torch.randn(2, 1, 17, 128, 128)
    out = model(x)
    assert isinstance(out, dict) and "ink" in out
    logits = out["ink"]
    assert logits.shape == (2, 1, 128, 128)

    loss = logits.pow(2).mean()
    loss.backward()

    swin3d_grad = model.depth_fusion.swin_w.qkv.weight.grad
    swin3d_scale_grad = model.depth_fusion.swin_out_scale.grad
    swin2d_grad = model.swin_skip_refiner.stage_blocks["2"][0].qkv.weight.grad
    assert swin3d_grad is not None and torch.isfinite(swin3d_grad).all() and swin3d_grad.abs().max() > 0
    assert swin3d_scale_grad is not None and torch.isfinite(swin3d_scale_grad).all()
    assert swin2d_grad is not None and torch.isfinite(swin2d_grad).all() and swin2d_grad.abs().max() > 0

    # Non-multiple-of-4 stem test + 32-divisible encoder shape triggering Swin2D window padding (s3=12x20)
    model.eval()
    x_stem_odd = torch.randn(1, 1, 17, 95, 103)
    x_odd = torch.randn(1, 1, 17, 96, 160)
    with torch.no_grad():
        f_stem_odd = model.depth_fusion(x_stem_odd)
        out_odd = model(x_odd)["ink"]
    assert f_stem_odd.shape == (1, 32, 95, 103)
    assert out_odd.shape == (1, 1, 96, 160)
    assert torch.isfinite(f_stem_odd).all()
    assert torch.isfinite(out_odd).all()


def test_swin_3d2d_checkpoint_reload_roundtrip(tmp_path: Path) -> None:
    raw_cfg = _sample_swin_mapping()
    cfg = InkConfig.from_mapping(raw_cfg)
    model = make_model(cfg).eval()

    ckpt_path = tmp_path / "swin_test.pth"
    torch.save(
        {
            "config": raw_cfg,
            "model": model.state_dict(),
        },
        ckpt_path,
    )

    configured = configure_single_model(ckpt_path, amp_dtype="default")
    x = torch.randn(1, 1, 17, 128, 128)
    with torch.no_grad():
        ref = model(x)["ink"]
        reloaded = configured.model(x)
    assert reloaded.shape == (1, 1, 128, 128)
    assert torch.allclose(ref, reloaded, atol=1e-5)


def test_shipped_aligned21_swin_3d2d_config_loads_and_matches_corpus() -> None:
    configs_dir = Path(__file__).parents[2] / "src/vesuvius/ink_detection/configs"
    authored = json.loads((configs_dir / "aligned21_swin_3d2d.json").read_text(encoding="utf-8"))
    prior = json.loads((configs_dir / "aligned21_fixed_scroll_prior.json").read_text(encoding="utf-8"))

    training = TrainingConfig.from_mapping(resolve_training_mapping(authored))
    sampling = training.ink.data.sampling
    assert training.ink.model.model_type == "vesuvius_swin_3d_stem_2d"
    assert training.num_iterations == 156250
    assert training.save_iterations == (156250,)
    assert training.batch_size == 32
    assert training.grad_acc_steps == 2
    assert sum(sampling.fixed_batch_quotas.values()) == training.batch_size == 32

    train_reps = {
        (
            seg,
            src["sampling_scroll"],
            src["sampling_physical_segment_keys"][seg],
            src["sampling_representation_keys"][seg],
        )
        for src in authored["datasets"]
        for seg in src["segments"]
    }
    prior_reps = {
        (row["segment"], row["scroll"], row["physical_segment_key"], row["representation_key"])
        for row in prior["representations"]
    }
    assert len(train_reps) == 29
    assert train_reps == prior_reps
