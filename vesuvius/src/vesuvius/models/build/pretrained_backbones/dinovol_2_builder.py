from typing import Any, Mapping, Optional, Tuple

import torch
from torch import nn

from .dinovol_2_eva import Eva, EvaWithChunking, normalize_attention_backend
from .rope import MixedRopePositionEmbedding, RopePositionEmbedding


_BACKBONE_DEFAULTS = {
    "attention_backend": None,
    "input_channels": 1,
    "global_crops_size": (256, 256, 256),
    "local_crops_size": None,
    "embed_dim": 864,
    "patch_size": (16, 16, 16),
    "embedding_type": "default",
    "deeper_embed_patch_chunk_size": None,
    "deeper_embed_batch_chunk_size": 1,
    "deeper_embed_stage_channels": None,
    "deeper_embed_stage_strides": None,
    "deeper_embed_stem_channels": None,
    "deeper_embed_stem_type": None,
    "deeper_embed_depth_per_level": None,
    "deeper_embed_use_stem": True,
    "deeper_embed_final_projection": True,
    "deeper_embed_channels_last": False,
    "deeper_embed_padding_mode": "reflect",
    "depth": 24,
    "num_heads": 16,
    "qkv_bias": True,
    "qkv_fused": False,
    "qk_norm": False,
    "mlp_ratio": 8.0 / 3.0,
    "swiglu_mlp": True,
    "scale_mlp": True,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.0,
    "drop_path_uniform": False,
    "init_values": None,
    "class_token": True,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "dynamic_img_size": False,
    "num_reg_tokens": 4,
    "untie_cls_and_patch_norms": False,
    "untie_global_and_local_cls_norm": False,
    "grad_checkpointing": False,
    "block_chunks": 0,
}
_BACKBONE_DEFAULTS_V2 = {
    **_BACKBONE_DEFAULTS,
    "qkv_fused": True,
    "drop_path_rate": 0.3,
    "init_values": 1e-5,
}
_BACKBONE_DEFAULTS_V3 = {
    **_BACKBONE_DEFAULTS_V2,
    "qkv_bias": False,
    # Effective SwiGLU width: DINOv3's ffn_ratio=3 includes a 2/3 adjustment.
    "mlp_ratio": 2.0,
    "scale_mlp": False,
    "dynamic_img_size": True,
    "untie_global_and_local_cls_norm": True,
    "deeper_embed_padding_mode": "zeros",
}
_ROPE_KWARG_CONFIG_KEYS = {
    "base": "rope_base",
    "min_period": "rope_min_period",
    "max_period": "rope_max_period",
    "normalize_coords": "rope_normalize_coords",
    "shift_coords": "rope_shift_coords",
    "jitter_coords": "rope_jitter_coords",
    "rescale_coords": "rope_rescale_coords",
    "dtype": "rope_dtype",
}
_ROPE_KWARG_DEFAULTS = {
    "base": 100.0,
    "normalize_coords": "separate",
    "rescale_coords": 2.0,
}
_ROPE_KWARG_FALLBACK_KEYS = {
    "base": "pos_embed_rope_base",
    "min_period": "pos_embed_rope_min_period",
    "max_period": "pos_embed_rope_max_period",
    "normalize_coords": "pos_embed_rope_normalize_coords",
    "shift_coords": "pos_embed_rope_shift_coords",
    "jitter_coords": "pos_embed_rope_jitter_coords",
    "rescale_coords": "pos_embed_rope_rescale_coords",
    "dtype": "pos_embed_rope_dtype",
}
_ROPE_DTYPE_ALIASES = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}
_ROPE_IMPL_ALIASES = {
    "axial": RopePositionEmbedding,
    "default": RopePositionEmbedding,
    "mixed": MixedRopePositionEmbedding,
    "mixed_learnable": MixedRopePositionEmbedding,
}


def _resolve_backbone_defaults(config: Mapping[str, Any]) -> Mapping[str, Any]:
    model_type = config.get("model_type")
    if isinstance(model_type, str):
        normalized = model_type.strip().lower()
        if normalized == "v3":
            return _BACKBONE_DEFAULTS_V3
        if normalized == "v2":
            return _BACKBONE_DEFAULTS_V2
    return _BACKBONE_DEFAULTS


def _resolve_default_rope_type(config: Mapping[str, Any]) -> str:
    model_type = config.get("model_type")
    if isinstance(model_type, str) and model_type.strip().lower() in {"v2", "v3"}:
        return "mixed"
    return "axial"


def _as_3tuple(value: int | Tuple[int, int, int]) -> Tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, value)
    result = tuple(int(v) for v in value)
    if len(result) != 3:
        raise ValueError(f"expected 3 values and got {len(result)}: {result}")
    return result


def _config_value(
    config: Mapping[str, Any],
    key: str,
    default: Any,
    *,
    fallback_key: Optional[str] = None,
) -> Any:
    if key in config:
        return config[key]
    if fallback_key is not None and fallback_key in config:
        return config[fallback_key]
    return default


def _resolve_rope_dtype(value: Any) -> Any:
    if value is None or isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _ROPE_DTYPE_ALIASES:
            return _ROPE_DTYPE_ALIASES[normalized]
    raise ValueError(f"unsupported rope dtype value: {value!r}")


def _resolve_rope_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    rope_kwargs = dict(config.get("rope_kwargs") or {})
    for rope_key, config_key in _ROPE_KWARG_CONFIG_KEYS.items():
        if rope_key in rope_kwargs:
            continue
        fallback_key = _ROPE_KWARG_FALLBACK_KEYS[rope_key]
        if config_key in config or fallback_key in config:
            rope_kwargs[rope_key] = _config_value(config, config_key, None, fallback_key=fallback_key)

    for rope_key, default_value in _ROPE_KWARG_DEFAULTS.items():
        if rope_key == "base" and (
            rope_kwargs.get("min_period") is not None or rope_kwargs.get("max_period") is not None
        ):
            rope_kwargs.setdefault("base", None)
            continue
        rope_kwargs.setdefault(rope_key, default_value)

    if "dtype" in rope_kwargs:
        rope_kwargs["dtype"] = _resolve_rope_dtype(rope_kwargs["dtype"])

    return rope_kwargs


def _resolve_rope_impl(
    config: Mapping[str, Any],
    rope_kwargs: Mapping[str, Any],
) -> tuple[type[nn.Module], dict[str, Any]]:
    resolved_kwargs = dict(rope_kwargs)
    rope_type = _config_value(config, "rope_type", None, fallback_key="pos_embed_rope_type")
    if rope_type is None:
        rope_type = resolved_kwargs.pop("type", resolved_kwargs.pop("rope_type", _resolve_default_rope_type(config)))

    if isinstance(rope_type, str):
        normalized = rope_type.strip().lower()
        if normalized not in _ROPE_IMPL_ALIASES:
            raise ValueError(
                f"unsupported rope_type={rope_type!r}; expected one of {sorted(_ROPE_IMPL_ALIASES)}"
            )
        return _ROPE_IMPL_ALIASES[normalized], resolved_kwargs

    if isinstance(rope_type, type) and issubclass(rope_type, nn.Module):
        return rope_type, resolved_kwargs

    raise ValueError(f"unsupported rope_type value: {rope_type!r}")


_DTYPE_TO_NAME = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
}


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, torch.dtype):
        if value not in _DTYPE_TO_NAME:
            raise ValueError(f"unsupported rope dtype for serialization: {value!r}")
        return _DTYPE_TO_NAME[value]
    if isinstance(value, (tuple, list)):
        return [_to_json_safe(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    return value


def materialize_dinovol_2_backbone_config(config: Mapping[str, Any]) -> dict[str, Any]:
    backbone_defaults = _resolve_backbone_defaults(config)
    backbone_config = {key: config.get(key, default) for key, default in backbone_defaults.items()}
    backbone_config["attention_backend"] = normalize_attention_backend(backbone_config.get("attention_backend"))
    if "num_reg_tokens" not in config and "num_register_tokens" in config:
        backbone_config["num_reg_tokens"] = int(config["num_register_tokens"])

    rope_kwargs = _resolve_rope_kwargs(config)
    rope_impl, rope_kwargs = _resolve_rope_impl(config, rope_kwargs)
    rope_type = next(
        (name for name, impl_cls in _ROPE_IMPL_ALIASES.items() if impl_cls is rope_impl),
        None,
    )
    if rope_type is None:
        raise ValueError(f"cannot serialize custom rope_impl={rope_impl!r}")

    global_crops_size = _as_3tuple(backbone_config["global_crops_size"])
    local_crop_value = backbone_config["local_crops_size"] or global_crops_size
    local_crops_size = _as_3tuple(local_crop_value)

    materialized = dict(backbone_config)
    materialized.update(
        {
            "global_crops_size": list(global_crops_size),
            "local_crops_size": list(local_crops_size),
            "patch_size": list(_as_3tuple(backbone_config["patch_size"])),
            "rope_type": rope_type,
            "rope_kwargs": _to_json_safe(dict(rope_kwargs)),
        }
    )
    if "model_type" in config and config["model_type"] is not None:
        materialized["model_type"] = str(config["model_type"])
    return _to_json_safe(materialized)


def build_dinovol_2_backbone(config: Mapping[str, Any]) -> Eva:
    attention_type = config.get("attention_type", "full")
    if attention_type is not None and str(attention_type).strip().lower() != "full":
        raise ValueError(f"Unsupported attention_type={attention_type!r}; expected 'full'")
    backbone_defaults = _resolve_backbone_defaults(config)
    backbone_config = {key: config.get(key, default) for key, default in backbone_defaults.items()}
    backbone_config["attention_backend"] = normalize_attention_backend(backbone_config.get("attention_backend"))
    if "num_reg_tokens" not in config and "num_register_tokens" in config:
        backbone_config["num_reg_tokens"] = int(config["num_register_tokens"])

    rope_kwargs = _resolve_rope_kwargs(config)
    rope_impl, rope_kwargs = _resolve_rope_impl(config, rope_kwargs)

    global_crops_size = _as_3tuple(backbone_config["global_crops_size"])
    local_crop_value = backbone_config["local_crops_size"] or global_crops_size
    local_crops_size = _as_3tuple(local_crop_value)

    block_chunks = int(backbone_config["block_chunks"])
    backbone_cls = EvaWithChunking if block_chunks > 0 else Eva
    kwargs = dict(backbone_config)
    kwargs.update(
        {
            "global_crops_size": global_crops_size,
            "local_crops_size": local_crops_size,
            "patch_size": _as_3tuple(backbone_config["patch_size"]),
            "rope_impl": rope_impl,
            "rope_kwargs": dict(rope_kwargs),
        }
    )
    kwargs.pop("block_chunks")
    if backbone_cls is EvaWithChunking:
        kwargs["block_chunks"] = block_chunks
    return backbone_cls(**kwargs)
