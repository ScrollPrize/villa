from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Any

import numpy as np
import torch
import vc_reader

try:
    from lasagna.input_level import (
        DEFAULT_INPUT_CONNECTIONS,
        DEFAULT_READ_AHEAD_TILES,
        InputLevel,
        split_level_location,
    )
except ImportError:  # pragma: no cover - supports PYTHONPATH=lasagna style runs.
    from input_level import (
        DEFAULT_INPUT_CONNECTIONS,
        DEFAULT_READ_AHEAD_TILES,
        InputLevel,
        split_level_location,
    )

try:
    from lasagna.tiled_predict3d import (
        DEFAULT_FLUSH_WORKERS, DEFAULT_ACCUMULATOR_WORKERS,
        DEFAULT_INPUT_CACHE_BYTES,
        DEFAULT_INPUT_IO_THREADS,
        DEFAULT_OME_COMPRESSOR,
        OME_COMPRESSOR_CHOICES,
        DEFAULT_PREFETCH_TILES_PER_GPU,
        build_product_omezarr_pyramids,
        create_product_omezarr_groups,
        _cleanup_predict3d_temp_files,
        _crop_xyzwhd_bounds,
        _ds_index,
        run_tiled_inference_3d,
        resolve_inference_devices,
        OmeZarrOutputAdapter,
        write_lasagna_product_manifest,
    )
except ImportError:  # pragma: no cover - supports PYTHONPATH=lasagna style runs.
    from tiled_predict3d import (
        DEFAULT_FLUSH_WORKERS, DEFAULT_ACCUMULATOR_WORKERS,
        DEFAULT_INPUT_CACHE_BYTES,
        DEFAULT_INPUT_IO_THREADS,
        DEFAULT_OME_COMPRESSOR,
        OME_COMPRESSOR_CHOICES,
        DEFAULT_PREFETCH_TILES_PER_GPU,
        build_product_omezarr_pyramids,
        create_product_omezarr_groups,
        _cleanup_predict3d_temp_files,
        _crop_xyzwhd_bounds,
        _ds_index,
        run_tiled_inference_3d,
        resolve_inference_devices,
        OmeZarrOutputAdapter,
        write_lasagna_product_manifest,
    )

from vesuvius.neural_tracing.fiber_trace_3d.inference_adapter import (
    FiberTrace3DPredictAdapter,
)

try:
    from lasagna.tiled_predict3d import _resolve_base_shape
except ImportError:  # pragma: no cover
    from tiled_predict3d import _resolve_base_shape


def _load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must contain a JSON object")
    config.setdefault("_config_dir", str(config_path.parent))
    return config


def _checkpoint_config_for_inference(
    checkpoint: str | Path | None,
    legacy_config_path: str | Path | None,
) -> tuple[dict[str, Any], str]:
    payload: Any = None
    if checkpoint is not None:
        payload = torch.load(str(checkpoint), map_location="cpu", mmap=True, weights_only=True)
    embedded = payload.get("config") if isinstance(payload, dict) else None
    if isinstance(embedded, dict):
        config = dict(embedded)
        config.setdefault("_config_dir", str(Path(checkpoint).resolve().parent))
        return config, "checkpoint"
    if legacy_config_path is None:
        raise ValueError(
            "checkpoint does not contain an embedded config; pass a legacy config JSON "
            "as the positional argument"
        )
    return _load_config(legacy_config_path), "legacy-file"


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_provenance(path: str | Path | None, config: dict[str, Any]) -> dict[str, Any]:
    if path is None:
        return {
            "name": None, "sha256": None, "step": None,
            "metric_name": None, "metric_value": None,
        }
    payload = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
    top = payload if isinstance(payload, dict) else {}
    model = config.get("model_3d", config.get("model", {}))
    def scalar(value: Any) -> Any:
        item = getattr(value, "item", None)
        return item() if callable(item) else value
    return {
        "name": Path(path).name,
        "sha256": _sha256(path),
        "step": scalar(top.get("step")),
        "metric_name": top.get("metric_name"),
        "metric_value": scalar(top.get("metric")),
        "architecture": model.get("architecture") if isinstance(model, dict) else None,
        "output_schema": {
            **({"annotations": config["annotations"]}
               if config.get("annotations") else {}),
            **{key: model[key] for key in (
                "output_channels", "direction_branch_count", "conditioned_decoder_enabled",
                "output_stride",
            ) if isinstance(model, dict) and key in model},
        },
    }


def _repository_state() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[5]
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, check=True, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ).stdout)
        return {"revision": revision, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}


def _tile_size_from_config(config: dict[str, Any], explicit_tile_size: int | None) -> int:
    if explicit_tile_size is not None:
        tile_size = int(explicit_tile_size)
    else:
        shape = config.get("patch_shape_zyx", config.get("crop_size"))
        if shape is None:
            raise ValueError("pass --tile-size or set patch_shape_zyx in the config")
        shape_tuple = tuple(int(v) for v in shape)
        if len(shape_tuple) != 3 or len(set(shape_tuple)) != 1:
            raise ValueError(
                "fiber tiled inference currently requires cubic tiles; "
                f"pass --tile-size explicitly for patch_shape_zyx={shape_tuple}"
            )
        tile_size = shape_tuple[0]
    if tile_size <= 0:
        raise ValueError("tile_size must be > 0")
    return tile_size


def _level_from_scaledown(scaledown: int) -> int:
    sd = int(scaledown)
    if sd <= 0 or sd & (sd - 1):
        raise ValueError(f"scaledown must be an exact positive power of two, got {sd}")
    return sd.bit_length() - 1


def _storage_ds_end(value: int, scaledown: int) -> int:
    """Map a positive exclusive input bound to a ceil-sized storage bound."""
    value_i = max(0, int(value))
    scaledown_i = max(1, int(scaledown))
    return (value_i + scaledown_i - 1) // scaledown_i


def _input_scaledown_from_base(
    base_shape_zyx: tuple[int, int, int], input_shape_zyx: tuple[int, int, int]
) -> int:
    """Find one isotropic pyramid factor, accepting ceil-divided edge shapes."""
    matches = [
        1 << power
        for power in range(31)
        if all((int(base) + (1 << power) - 1) // (1 << power) == int(actual)
               for base, actual in zip(base_shape_zyx, input_shape_zyx))
    ]
    if len(matches) != 1:
        raise ValueError(
            "input shape is not one unambiguous isotropic power-of-two pyramid "
            f"level of base shape: base={base_shape_zyx}, input={input_shape_zyx}"
        )
    return matches[0]


def _resolve_inference_device(device: str | None) -> torch.device:
    requested = "auto" if device is None else str(device).strip().lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def _resolve_auto_inference_devices(
    *,
    device: str | None,
    devices: str | tuple[str, ...] | None,
    inference_precision: str,
) -> tuple[torch.device, ...]:
    """Resolve --device/--devices; without CUDA, auto picks MPS before CPU.

    MPS runs fp32 only (bf16/fp16 autocast is CPU/CUDA-only here), so an explicit
    --inference-precision bf16 or fp16 keeps the previous cuda-else-cpu order. A
    bf16 checkpoint policy with --inference-precision auto runs fp32 on MPS.
    """
    explicit_low_precision = str(inference_precision).strip().lower() in {"bf16", "fp16"}
    return resolve_inference_devices(
        device=device, devices=devices, auto_mps=not explicit_low_precision,
    )


def _checkpoint_mixed_precision_policy(checkpoint: str | Path | None) -> Any:
    if checkpoint is None:
        return None
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        return None
    config = payload.get("config")
    if not isinstance(config, dict):
        return None
    training = config.get("training")
    if not isinstance(training, dict):
        return None
    return training.get("mixed_precision")


def _resolve_inference_precision(
    requested: str,
    *,
    checkpoint: str | Path | None,
    devices: tuple[torch.device, ...],
    validate_devices: bool = True,
) -> tuple[str, str]:
    from vesuvius.neural_tracing.fiber_trace_3d.train import (
        _mixed_precision_config_from_training,
        _normalize_mixed_precision_mode,
    )

    request = str(requested).strip().lower()
    derived = request == "auto"
    source = "cli"
    if derived:
        raw = _checkpoint_mixed_precision_policy(checkpoint)
        source = "checkpoint"
        if raw is None:
            return "off", "checkpoint-missing"
        try:
            mode = _normalize_mixed_precision_mode(raw)
        except ValueError as exc:
            print(f"[fiber_trace_3d:infer] WARNING: invalid checkpoint mixed precision ({exc}); using fp32", flush=True)
            return "off", "checkpoint-invalid"
        if mode == "auto":
            print(
                "[fiber_trace_3d:infer] WARNING: checkpoint mixed_precision='auto' does not record "
                "the historically resolved dtype; using fp32",
                flush=True,
            )
            return "off", "checkpoint-ambiguous"
    else:
        mode = _normalize_mixed_precision_mode(request)

    if mode == "auto":
        mode = "off"
    if not validate_devices:
        # Live demand inference establishes numerical/cache identity before it
        # has (or needs) a GPU grant. The gated worker validates this resolved
        # policy against its authorized device before constructing the model.
        return mode, source
    try:
        for selected in devices:
            if selected.type == "cuda":
                with torch.cuda.device(selected):
                    _mixed_precision_config_from_training({"mixed_precision": mode}, selected)
            else:
                _mixed_precision_config_from_training({"mixed_precision": mode}, selected)
    except ValueError as exc:
        if not derived:
            raise
        print(
            f"[fiber_trace_3d:infer] WARNING: checkpoint precision {mode!r} is unsupported "
            f"on selected devices ({exc}); using fp32",
            flush=True,
        )
        return "off", "checkpoint-unsupported"
    return mode, source


def _select_and_expand_crop(
    *,
    input_shape_zyx: tuple[int, int, int],
    crop_xyzwhd_base: tuple[int, int, int, int, int, int] | None,
    input_scaledown_from_base: int,
    output_scaledown_from_input: int,
    ome_chunk: int,
) -> tuple[
    tuple[int, int, int, int, int, int],
    tuple[int, int, int, int, int, int],
    tuple[int, int, int],
]:
    if crop_xyzwhd_base is None:
        crop_input = None
    else:
        bx, by, bz, bw, bh, bd = (int(v) for v in crop_xyzwhd_base)
        input_sd = max(1, int(input_scaledown_from_base))
        crop_input = (
            bx // input_sd,
            by // input_sd,
            bz // input_sd,
            max(1, bw // input_sd),
            max(1, bh // input_sd),
            max(1, bd // input_sd),
        )

    z0, z1, y0, y1, x0, x1 = _crop_xyzwhd_bounds(
        shape_zyx=input_shape_zyx,
        crop_xyzwhd=crop_input,
    )
    nz, ny, nx = z1 - z0, y1 - y0, x1 - x0
    if nz <= 0 or ny <= 0 or nx <= 0:
        raise ValueError(
            f"empty crop: x=[{x0},{x1}) y=[{y0},{y1}) z=[{z0},{z1}) "
            f"in shape={input_shape_zyx}"
        )

    sd = max(1, int(output_scaledown_from_input))
    oc = max(1, int(ome_chunk))
    full_out_shape = tuple(_storage_ds_end(size, sd) for size in input_shape_zyx)

    oz0 = (_ds_index(z0, sd) // oc) * oc
    oy0 = (_ds_index(y0, sd) // oc) * oc
    ox0 = (_ds_index(x0, sd) // oc) * oc
    oz1 = min(
        full_out_shape[0],
        ((_storage_ds_end(z1, sd) + oc - 1) // oc) * oc,
    )
    oy1 = min(
        full_out_shape[1],
        ((_storage_ds_end(y1, sd) + oc - 1) // oc) * oc,
    )
    ox1 = min(
        full_out_shape[2],
        ((_storage_ds_end(x1, sd) + oc - 1) // oc) * oc,
    )

    z0 = max(0, min(z0, oz0 * sd))
    y0 = max(0, min(y0, oy0 * sd))
    x0 = max(0, min(x0, ox0 * sd))
    z1 = max(z1, min(input_shape_zyx[0], oz1 * sd))
    y1 = max(y1, min(input_shape_zyx[1], oy1 * sd))
    x1 = max(x1, min(input_shape_zyx[2], ox1 * sd))

    oz0 = (_ds_index(z0, sd) // oc) * oc
    oy0 = (_ds_index(y0, sd) // oc) * oc
    ox0 = (_ds_index(x0, sd) // oc) * oc
    oz1 = min(
        full_out_shape[0],
        ((_storage_ds_end(z1, sd) + oc - 1) // oc) * oc,
    )
    oy1 = min(
        full_out_shape[1],
        ((_storage_ds_end(y1, sd) + oc - 1) // oc) * oc,
    )
    ox1 = min(
        full_out_shape[2],
        ((_storage_ds_end(x1, sd) + oc - 1) // oc) * oc,
    )

    return (
        (z0, z1, y0, y1, x0, x1),
        (oz0, oy0, ox0, oz1, oy1, ox1),
        full_out_shape,
    )


# Each output store records the tiling its chunks were predicted with, because
# resume reuses every stored chunk and inference.json is shared by the directory.
TILING_ATTR = "fiber_inference_tiling"


def _store_has_chunks(store: Path) -> bool:
    """Whether a local Zarr v2 store holds any chunk (metadata files start with '.')."""
    return any(
        not name.startswith(".") for _dirpath, _dirs, files in os.walk(store) for name in files
    )


def _refuse_other_tiling(
    stores: list[Path], tiling: dict[str, int], adopt_unrecorded: bool = False,
) -> None:
    """Refuse stores holding chunks predicted with another or an unrecorded tiling.

    Stores without chunks (such as after an interruption during setup) are adopted,
    as are stores without a recorded tiling when the caller vouches for them.
    """
    def describe(value: object) -> str:
        return " ".join(f"{k}={v}" for k, v in value.items()) if isinstance(value, dict) else repr(value)

    for store in stores:
        try:
            recorded = json.loads((store / ".zattrs").read_text()).get(TILING_ATTR)
        except (OSError, ValueError, AttributeError):
            recorded = None
        if recorded == tiling or (recorded is None and adopt_unrecorded) or not _store_has_chunks(store):
            continue
        if recorded is None:
            raise ValueError(
                f"{store} holds prediction chunks but records no tiling (written before tilings "
                "were recorded), so they cannot be reused safely; pass --adopt-unrecorded-tiling "
                "if they were predicted with this tiling, or use a new output path or remove the store."
            )
        raise ValueError(
            f"{store} holds prediction chunks from tiling {describe(recorded)}, but this run "
            f"uses {describe(tiling)}; rerun with the recorded tiling to resume, or use a new "
            "output path or remove the store."
        )


def run_fiber_trace_3d_inference(
    *,
    config_path: str | Path | None = None,
    input_path: str,
    output_path: str | Path,
    checkpoint: str | Path | None,
    device: str | None = None,
    devices: str | tuple[str, ...] | None = None,
    crop_xyzwhd: tuple[int, int, int, int, int, int] | None = None,
    tile_size: int | None = None,
    overlap: int | None = None,
    border: int = 16,
    inference_scaledown_power: int | None = None,
    base_ref: str | None = None,
    base_scale: int | None = None,
    levels: int = 5,
    ome_chunk: int = 64,
    ome_compressor: str | None = DEFAULT_OME_COMPRESSOR,
    pyramid_workers: int = 0,
    recurrent_steps: int | None = None,
    prefetch_workers: int = 0,
    slots_per_gpu: int = 2,
    flush_workers: int = DEFAULT_FLUSH_WORKERS,
    accumulator_workers: int = DEFAULT_ACCUMULATOR_WORKERS,
    prefetch_tiles_per_gpu: int = DEFAULT_PREFETCH_TILES_PER_GPU,
    input_cache_gib: float = DEFAULT_INPUT_CACHE_BYTES / float(1 << 30),
    input_io_threads: int = DEFAULT_INPUT_IO_THREADS,
    input_disk_cache_dir: str | Path | None = None,
    input_disk_cache_gib: float | None = None,
    input_connections: int = DEFAULT_INPUT_CONNECTIONS,
    read_ahead_tiles: int = DEFAULT_READ_AHEAD_TILES,
    profile_pipeline: bool = False,
    inference_precision: str = "auto",
    product_accumulator_dtype: str = "float16",
    output_format: str = "compact",
    blank_invalid: bool = False,
    width_uint8_base: bool = True,
    adopt_unrecorded_tiling: bool = False,
    provenance_context_path: str | Path | None = None,
) -> None:
    if int(input_connections) <= 0:
        raise ValueError("input_connections must be a positive integer")
    if int(read_ahead_tiles) <= 0:
        raise ValueError("read_ahead_tiles must be > 0")
    if input_disk_cache_gib is not None and (
        not math.isfinite(float(input_disk_cache_gib)) or float(input_disk_cache_gib) <= 0
    ):
        raise ValueError("input_disk_cache_gib must be finite and > 0")
    if int(flush_workers) < 0:
        raise ValueError("flush_workers must be >= 0")
    if int(accumulator_workers) < 0:
        raise ValueError("accumulator_workers must be >= 0")
    if not math.isfinite(float(input_cache_gib)) or float(input_cache_gib) < 0:
        raise ValueError("input_cache_gib must be finite and >= 0")
    if int(prefetch_tiles_per_gpu) <= 0 or int(input_io_threads) <= 0:
        raise ValueError("prefetch_tiles_per_gpu and input_io_threads must be > 0")
    min_overlap = 2 * max(0, int(border))
    overlap = max(16, min_overlap) if overlap is None else int(overlap)
    if overlap < min_overlap:
        # Tiles discard `border` voxels on every side, so a smaller overlap leaves
        # gaps between tile cores that are written as presence 0.
        raise ValueError(f"overlap={overlap} must be >= 2 * border={border}")
    config, config_source = _checkpoint_config_for_inference(checkpoint, config_path)
    tile_size_i = _tile_size_from_config(config, tile_size)
    if overlap >= tile_size_i:
        raise ValueError(f"overlap={overlap} must be < tile_size={tile_size_i}")
    output_manifest = Path(output_path)
    from lasagna.compact_zarr import CompactOutputAdapter, resolve_output
    output_manifest, output_format = resolve_output(output_manifest, output_format)
    output_dir = output_manifest.parent
    provenance_path = output_dir / "inference.json"
    json_stem = output_manifest.name.removesuffix(".lasagna.json").removesuffix(".zarr")
    if not json_stem:
        raise ValueError("output .lasagna.json path must have a non-empty stem")

    input_level = InputLevel(
        str(input_path),
        cache_dir=None if input_disk_cache_dir is None else str(input_disk_cache_dir),
        cache_max_bytes=(
            None if input_disk_cache_gib is None else int(float(input_disk_cache_gib) * (1 << 30))
        ),
        memory_cache=int(float(input_cache_gib) * (1 << 30)),
        threads=int(input_io_threads),
        connections=int(input_connections),
        read_ahead_tiles=int(read_ahead_tiles),
    )
    a_in = input_level.reader
    input_shape = tuple(input_level.shape)

    base_shape_zyx = _resolve_base_shape(input_path, base_ref, base_scale)
    if base_shape_zyx is None:
        raise ValueError(
            "cannot determine base_shape_zyx. Pass --base-ref or use an input "
            "inside an OME-Zarr group with level 0 metadata."
        )
    input_sd = _input_scaledown_from_base(base_shape_zyx, input_shape)
    from .inference_adapter import _model_cfg_from_raw
    native_stride = int(_model_cfg_from_raw(config).get("output_stride", 1))
    native_power = _level_from_scaledown(native_stride)
    power = native_power if inference_scaledown_power is None else int(inference_scaledown_power)
    if power < 0 or power > 30:
        raise ValueError(f"inference_scaledown_power must be in [0, 30], got {power}")
    output_sd_input = 1 << power
    if output_sd_input < native_stride:
        raise ValueError("requested output resolution is finer than the model's native output stride")
    effective_output_sd = input_sd * output_sd_input
    output_level = _level_from_scaledown(effective_output_sd)
    n_levels = max(int(levels), output_level + 2)

    crop_slices, output_region, full_output_shape = _select_and_expand_crop(
        input_shape_zyx=input_shape,
        crop_xyzwhd_base=crop_xyzwhd,
        input_scaledown_from_base=input_sd,
        output_scaledown_from_input=output_sd_input,
        ome_chunk=ome_chunk,
    )
    z0, z1, y0, y1, x0, x1 = crop_slices
    oz0, oy0, ox0, oz1, oy1, ox1 = output_region

    resolved_devices = _resolve_auto_inference_devices(
        device=device, devices=devices, inference_precision=inference_precision,
    )
    torch_device = resolved_devices[0]

    from lasagna.cooperative_inference import enabled as cooperative_enabled
    precision_mode, precision_source = _resolve_inference_precision(
        inference_precision, checkpoint=checkpoint, devices=resolved_devices,
        validate_devices=not cooperative_enabled(resolved_devices),
    )
    config = dict(config)
    effective_training = dict(config.get("training", {}))
    effective_training["mixed_precision"] = precision_mode
    config["training"] = effective_training
    print(
        f"[fiber_trace_3d:infer] inference_precision="
        f"{'fp32' if precision_mode == 'off' else precision_mode} source={precision_source}",
        flush=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    removed = _cleanup_predict3d_temp_files(output_dir, f"{json_stem}_")
    if removed > 0:
        print(
            f"[fiber_trace_3d:infer] removed {removed} stale temp path(s) from {output_dir}",
            flush=True,
        )

    from .annotations import AnnotationConfig
    annotation_heads = AnnotationConfig.from_mapping(config).names
    predict_adapter = FiberTrace3DPredictAdapter(
        config,
        checkpoint=checkpoint,
        level=output_level,
        scaledown=effective_output_sd,
        inference_scaledown=output_sd_input,
        chunk_size=int(ome_chunk),
        product_prefix=json_stem,
        zarr_path_prefix=output_dir / json_stem,
        recurrent_steps=recurrent_steps,
        width_uint8_base=width_uint8_base,
        input_to_base=input_sd,
        emit_width="width" in annotation_heads,
        emit_normals="normal" in annotation_heads,
    )
    if ome_compressor == "vc-delta3d" and any(np.dtype(p.dtype) != np.uint8 for p in predict_adapter.output_products):
        raise ValueError("vc-delta3d stores uint8 output only; float32 widths need --ome-compressor blosc-zstd")
    # Stored chunks are reused as complete, so a store's chunks must come from this tiling.
    tiling = {
        "tile_size": int(tile_size_i), "overlap": int(overlap), "border": int(border),
        "input_scaledown": int(input_sd), "output_scaledown": int(output_sd_input),
        "ome_chunk": int(ome_chunk),
    }
    if output_format == "compact":
        tiled_stores = [output_manifest]
    else:
        tiled_stores = sorted({Path(OmeZarrOutputAdapter.channel_path(channel))
                               for product in predict_adapter.output_products
                               for channel in product.channels})
    _refuse_other_tiling(tiled_stores, tiling, adopt_unrecorded_tiling)
    if output_format == "compact":
        from lasagna.lasagna_volume import VALIDITY_BY_CHUNKS
        from vc_reader.reader import create_group
        products = predict_adapter.output_products
        output_adapter = CompactOutputAdapter(root=output_manifest, products=products, n_levels=n_levels,
            validity_channel=VALIDITY_BY_CHUNKS, blank_invalid=blank_invalid)
        output_adapter.prepare(base_shape_zyx=base_shape_zyx, ome_chunk=int(ome_chunk),
            ome_compressor=ome_compressor, crop=crop_xyzwhd,
            provenance="../inference.json", extra_fields={"width_encoding": "uint8-base-voxels" if width_uint8_base else "float32-input-voxels"})
        create_group(output_manifest).attrs[TILING_ATTR] = tiling
    else:
        output_adapter = OmeZarrOutputAdapter(
            products=predict_adapter.output_products,
            n_levels=n_levels,
        )
        output_adapter.blank_invalid = blank_invalid
        channel_groups = create_product_omezarr_groups(
            products=predict_adapter.output_products,
            base_shape_zyx=base_shape_zyx,
            n_levels=n_levels,
            ome_chunk=int(ome_chunk),
            ome_compressor=ome_compressor,
        )
        for group in channel_groups.values():
            group.attrs[TILING_ATTR] = tiling
        write_lasagna_product_manifest(
            output_path=output_manifest,
            products=predict_adapter.output_products,
            base_shape_zyx=base_shape_zyx,
            crop_xyzwhd_base=crop_xyzwhd,
            provenance_json="inference.json",
        )
        from lasagna.lasagna_volume import VALIDITY_BY_CHUNKS, LasagnaVolume
        manifest = LasagnaVolume.load(output_manifest)
        manifest.validity_channel = VALIDITY_BY_CHUNKS
        manifest.extra_fields.update(width_encoding="uint8-base-voxels" if width_uint8_base else "float32-input-voxels",
                                     blank_invalid=blank_invalid)
        manifest.save()

    try:
        from inference_provenance import (
            atomic_write as write_provenance,
            base_document,
            code_commit,
            finalize_document,
            json_digest,
            load_context,
        )
    except ImportError:  # pragma: no cover - monorepo package import mode.
        from lasagna.inference_provenance import (
            atomic_write as write_provenance,
            base_document,
            code_commit,
            finalize_document,
            json_digest,
            load_context,
        )
    provenance_context = load_context(provenance_context_path)
    provenance = base_document(
        artifact_kind="fiber3d-prediction",
        context=provenance_context,
    )
    context_source = provenance_context.get("source", {})
    requested_group = (
        context_source.get("requested_group")
        if isinstance(context_source, dict) else None
    )
    if requested_group is None:
        _group_location, input_level_index = split_level_location(input_path)
        requested_group = (
            input_level_index
            if input_level_index is not None
            else _level_from_scaledown(input_sd)
        )
    context_model = provenance_context.get("model", {})
    atlas_model_id = context_model.get("atlas_model_id") if isinstance(context_model, dict) else None
    checkpoint_provenance = _checkpoint_provenance(checkpoint, config)
    checkpoint_provenance.update(
        config_source=config_source,
        config_sha256=json_digest(config),
    )
    provenance.update({
        "source_scale": {
            "requested_group": int(requested_group),
            "observed_input_shape_zyx": list(input_shape),
            "base_shape_zyx": list(base_shape_zyx),
            "source_to_base_factor": int(input_sd),
        },
        "inference": {
            "code_commit": code_commit(Path(__file__)),
            "scaledown_power": power,
            "scaledown_factor_from_input": output_sd_input,
            "native_output_stride": native_stride,
            "additional_downsample_factor": output_sd_input // native_stride,
            "effective_base_factor": effective_output_sd,
            "produced_levels": list(range(output_level, n_levels)),
            "crop_xyzwhd_base": list(crop_xyzwhd) if crop_xyzwhd is not None else None,
            "tile_size": tile_size_i,
            "border": int(border),
            "overlap": int(overlap),
            "ome_chunk": int(ome_chunk),
            "ome_compressor_requested": ome_compressor,
            "precision": precision_mode,
            "product_accumulator_dtype": str(product_accumulator_dtype),
            "recurrent_steps": predict_adapter.recurrent_steps,
            "input": {
                "location": str(input_path),
                "remote": bool(input_level.remote),
                "disk_cache_dir": None if input_disk_cache_dir is None else str(input_disk_cache_dir),
                "disk_cache_gib": None if input_disk_cache_gib is None else float(input_disk_cache_gib),
                "connections": int(input_connections),
                "read_ahead_tiles": int(read_ahead_tiles),
            },
        },
        "checkpoint": checkpoint_provenance,
        "atlas_model_identity": {
            "model_id": atlas_model_id,
            "source": "trusted-checkpoint-metadata" if atlas_model_id else "unresolved",
        },
        "repository": _repository_state(),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "vc_reader": vc_reader.__version__,
            "cuda": torch.version.cuda,
        },
        "manifest": output_manifest.name,
        "output_format": output_format,
        "blank_invalid": bool(blank_invalid),
        "width_encoding": "uint8-base-voxels" if width_uint8_base else "float32-input-voxels",
    })
    write_provenance(provenance_path, provenance)

    print(
        f"[fiber_trace_3d:infer] input={input_path} shape={input_shape} "
        f"input_sd={input_sd} base_shape={base_shape_zyx}",
        flush=True,
    )
    print(
        f"[fiber_trace_3d:infer] crop_zyx=({z0},{z1},{y0},{y1},{x0},{x1}) "
        f"output_region_zyx=({oz0},{oy0},{ox0},{oz1},{oy1},{ox1}) "
        f"inference_scaledown_power={power} inference_factor={output_sd_input} "
        f"effective_base_factor={effective_output_sd} "
        f"level={output_level} products={len(predict_adapter.output_products)} "
        f"devices={','.join(str(value) for value in resolved_devices)}",
        flush=True,
    )

    t0 = time.time()
    model = None
    try:
        if len(resolved_devices) == 1 and not cooperative_enabled(resolved_devices):
            print(
                f"[fiber_trace_3d:infer] loading checkpoint={checkpoint} device={torch_device}",
                flush=True,
            )
            model = predict_adapter.load_model(device=torch_device)
            print("[fiber_trace_3d:infer] model loaded; starting tiled inference", flush=True)
        else:
            print("[fiber_trace_3d:infer] starting persistent multi-GPU workers", flush=True)
        progress = {
            "t0": time.time(),
            "finalized_base_z": int(oz0 * effective_output_sd),
            "finalized_base_z_total": int(oz1 * effective_output_sd),
        }
        run_tiled_inference_3d(
            model,
            a_in,
            crop_slices=crop_slices,
            device=torch_device,
            model_adapter=predict_adapter,
            output_adapter=output_adapter,
            products=predict_adapter.output_products,
			output_regions_zyx={p.name: output_region for p in predict_adapter.output_products},
			full_output_shapes_zyx={p.name: full_output_shape for p in predict_adapter.output_products},
			output_scaledown_base={p.name: effective_output_sd for p in predict_adapter.output_products},
            tile_size=tile_size_i,
            overlap=int(overlap),
            border=int(border),
            tmp_dir=str(output_dir),
            progress=progress,
            temp_prefix=f"{json_stem}_",
            devices=resolved_devices,
            prefetch_workers=int(prefetch_workers),
            slots_per_gpu=int(slots_per_gpu),
            flush_workers=int(flush_workers),
            prefetch_tiles_per_gpu=int(prefetch_tiles_per_gpu),
            profile_pipeline=bool(profile_pipeline),
            product_accumulator_dtype=str(product_accumulator_dtype),
            accumulator_workers=int(accumulator_workers),
            input_level=input_level,
        )
        input_level.close()
        provenance["inference"]["input"]["final_stats"] = input_level.snapshot()
        write_provenance(provenance_path, provenance)
        del model
        if torch_device.type == "cuda":
            torch.cuda.empty_cache()

        if output_format == "compact":
            output_adapter.build_pyramids(workers=int(pyramid_workers))
        else:
            build_product_omezarr_pyramids(
                products=predict_adapter.output_products,
                n_levels=n_levels,
                ome_chunk=int(ome_chunk),
                crop_zyx=output_region,
                workers=int(pyramid_workers),
            )
        removed_finish = _cleanup_predict3d_temp_files(
            output_dir,
            f"{json_stem}_",
            remove_current_process=True,
        )
        if removed_finish > 0:
            print(
                f"[fiber_trace_3d:infer] removed {removed_finish} temp path(s) on finish",
                flush=True,
            )
        finalize_document(
            provenance, path=provenance_path, status="completed",
            manifest_path=output_manifest,
        )
        print(
            f"[fiber_trace_3d:infer] done output={output_manifest} "
            f"elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
    except BaseException as error:
        input_level.close()
        provenance["inference"]["input"]["final_stats"] = input_level.snapshot()
        finalize_document(
            provenance, path=provenance_path,
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            manifest_path=output_manifest,
            error=type(error).__name__,
        )
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run shared tiled 3D inference for fiber trace models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "config", nargs="?", default=None,
        help="Legacy Fiber config JSON; omitted when the checkpoint embeds config.",
    )
    parser.add_argument("--input", required=True, help="Input zarr array (3D ZYX).")
    parser.add_argument("--output", required=True, help="Output compact .zarr store (legacy sidecars remain resumable).")
    parser.add_argument("--output-format", choices=("compact", "legacy"), default="compact")
    parser.add_argument("--blank-invalid", action=argparse.BooleanOptionalAction, default=False,
                        help="Zero other Fiber channels wherever quantized presence is zero (off: store every prediction; validity is chunk existence).")
    parser.add_argument("--width-uint8-base", action=argparse.BooleanOptionalAction, default=True,
                        help="Export width rounded/clamped to uint8 base-volume voxels.")
    parser.add_argument("--checkpoint", required=True, help="Fiber trace 3D model checkpoint (.pt).")
    parser.add_argument("--tile-size", type=int, default=None, help="Inference tile cube size.")
    parser.add_argument("--overlap", type=int,
                        help="Tile overlap in input voxels (default: max(16, 2 * border)); "
                             "must be at least twice the border and smaller than the tile size.")
    parser.add_argument("--border", type=int, default=16, help="Hard discard border at tile edges.")
    parser.add_argument("--adopt-unrecorded-tiling", action="store_true",
                        help="Resume output stores that record no tiling as if predicted with this tiling; "
                             "only for chunks you know were.")
    parser.add_argument(
        "--inference-scaledown-power", type=int, default=None,
        help="Total power-of-two output reduction relative to input, including model stride. "
             "Default: native model output, without additional downsampling.",
    )
    parser.add_argument(
        "--crop",
        "--crop-xyzwhd",
        dest="crop_xyzwhd",
        type=int,
        nargs=6,
        default=None,
        metavar=("X", "Y", "Z", "W", "H", "D"),
        help="Crop in base coordinates: x y z w h d.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help='Device: "auto" selects CUDA when available, otherwise MPS (fp32) on Apple '
        'silicon, otherwise CPU. An explicit --inference-precision bf16/fp16 skips MPS.',
    )
    parser.add_argument(
        "--devices",
        default=None,
        help='Multi-GPU selection: "all" or comma-separated CUDA devices.',
    )
    parser.add_argument(
        "--prefetch-workers", type=int, default=0,
        help="CPU/Zarr tile reader threads; 0 chooses a bounded automatic count.",
    )
    parser.add_argument(
        "--slots-per-gpu", type=int, default=2,
        help="Bounded shared-memory input/result slots per GPU.",
    )
    parser.add_argument(
        "--flush-workers", type=int, default=DEFAULT_FLUSH_WORKERS,
        help="Spawned OME-Zarr flush processes (default: min(CPU count, 64)); 0 uses the synchronous baseline.",
    )
    parser.add_argument(
        "--prefetch-tiles-per-gpu", type=int, default=DEFAULT_PREFETCH_TILES_PER_GPU,
        help="Bounded input read-ahead tiles per selected GPU (default: 4).",
    )
    parser.add_argument(
        "--input-cache-gib", type=float, default=DEFAULT_INPUT_CACHE_BYTES / float(1 << 30),
        help="Input reader memory cache budget in GiB (default: 4).",
    )
    parser.add_argument(
        "--input-io-threads", type=int, default=DEFAULT_INPUT_IO_THREADS,
        help="Input reader threads (default: 16).",
    )
    parser.add_argument(
        "--profile-pipeline", action="store_true",
        help="Print detailed loader, CPU preparation, CUDA, transfer, and coordinator stage timings.",
    )
    parser.add_argument(
        "--inference-precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto",
        help="Model autocast precision; auto uses checkpoint training metadata (default: auto).",
    )
    parser.add_argument(
        "--product-accumulator-dtype", choices=("float16", "float32"), default="float16",
        help="Raw product ring dtype; float16 halves product backing (default: float16).",
    )
    parser.add_argument(
        "--accumulator-workers", type=int, default=DEFAULT_ACCUMULATOR_WORKERS,
        help="Spawned chunk accumulation processes (default: min(CPU count, 32)); 0 is synchronous.",
    )
    parser.add_argument(
        "--input-disk-cache-dir", default=None,
        help="vc_reader disk cache for a remote --input; chunks are kept decoded there across runs.",
    )
    parser.add_argument(
        "--input-disk-cache-gib", type=float, default=None,
        help="Bound on the input disk cache in GiB; past it the least recently used chunks are removed.",
    )
    parser.add_argument(
        "--input-connections", type=int, default=DEFAULT_INPUT_CONNECTIONS,
        help=f"Parallel remote input reads (default: {DEFAULT_INPUT_CONNECTIONS}).",
    )
    parser.add_argument(
        "--read-ahead-tiles", type=int, default=DEFAULT_READ_AHEAD_TILES,
        help=f"Tiles of a remote input read ahead into the caches (default: {DEFAULT_READ_AHEAD_TILES}).",
    )
    parser.add_argument(
        "--base-ref",
        default=None,
        help="Reference zarr for base shape. With --base-scale N, base = ref_shape * 2^N.",
    )
    parser.add_argument("--base-scale", type=int, default=None, help="Downsample exponent for --base-ref.")
    parser.add_argument(
        "--levels",
        type=int,
        default=5,
        help="Number of OME-Zarr levels to create.",
    )
    parser.add_argument("--ome-chunk", type=int, default=64, help="Output OME-Zarr chunk size.")
    parser.add_argument(
        "--ome-compressor", choices=OME_COMPRESSOR_CHOICES, default=DEFAULT_OME_COMPRESSOR,
        help="Compressor for newly created output arrays; existing arrays retain their codec.",
    )
    parser.add_argument(
        "--pyramid-workers",
        type=int,
        default=0,
        help="Workers for OME-Zarr pyramid construction. 0 uses the helper default.",
    )
    parser.add_argument(
        "--recurrent-steps",
        type=int,
        default=None,
        help="Conditioned recurrent inference steps; each step is stored as one option.",
    )
    parser.add_argument(
        "--provenance-context", default=None,
        help="Manager-provided portable source/model context JSON.",
    )
    args = parser.parse_args(argv)
    if int(args.input_connections) <= 0:
        parser.error("--input-connections must be a positive integer")
    if int(args.read_ahead_tiles) <= 0:
        parser.error("--read-ahead-tiles must be > 0")
    if args.input_disk_cache_gib is not None and (
        not math.isfinite(float(args.input_disk_cache_gib)) or float(args.input_disk_cache_gib) <= 0
    ):
        parser.error("--input-disk-cache-gib must be finite and > 0")
    if int(args.flush_workers) < 0:
        parser.error("--flush-workers must be >= 0")
    if int(args.accumulator_workers) < 0:
        parser.error("--accumulator-workers must be >= 0")
    if int(args.prefetch_tiles_per_gpu) <= 0:
        parser.error("--prefetch-tiles-per-gpu must be > 0")
    if not math.isfinite(float(args.input_cache_gib)) or float(args.input_cache_gib) < 0:
        parser.error("--input-cache-gib must be finite and >= 0")
    if int(args.input_io_threads) <= 0:
        parser.error("--input-io-threads must be > 0")

    run_fiber_trace_3d_inference(
        config_path=args.config,
        input_path=str(args.input),
        output_path=args.output,
        checkpoint=args.checkpoint,
        output_format=args.output_format,
        blank_invalid=args.blank_invalid,
        width_uint8_base=args.width_uint8_base,
        adopt_unrecorded_tiling=args.adopt_unrecorded_tiling,
        device=args.device,
        devices=args.devices,
        crop_xyzwhd=tuple(int(v) for v in args.crop_xyzwhd) if args.crop_xyzwhd else None,
        tile_size=args.tile_size,
        overlap=args.overlap,
        border=int(args.border),
        inference_scaledown_power=args.inference_scaledown_power,
        base_ref=args.base_ref,
        base_scale=args.base_scale,
        levels=int(args.levels),
        ome_chunk=int(args.ome_chunk),
        ome_compressor=args.ome_compressor,
        pyramid_workers=int(args.pyramid_workers),
        recurrent_steps=args.recurrent_steps,
        prefetch_workers=int(args.prefetch_workers),
        slots_per_gpu=int(args.slots_per_gpu),
        flush_workers=int(args.flush_workers),
        accumulator_workers=int(args.accumulator_workers),
        prefetch_tiles_per_gpu=int(args.prefetch_tiles_per_gpu),
        input_cache_gib=float(args.input_cache_gib),
        input_io_threads=int(args.input_io_threads),
        profile_pipeline=bool(args.profile_pipeline),
        inference_precision=str(args.inference_precision),
        product_accumulator_dtype=str(args.product_accumulator_dtype),
        input_disk_cache_dir=args.input_disk_cache_dir,
        input_disk_cache_gib=(
            None if args.input_disk_cache_gib is None else float(args.input_disk_cache_gib)
        ),
        input_connections=int(args.input_connections),
        read_ahead_tiles=int(args.read_ahead_tiles),
        provenance_context_path=args.provenance_context,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
