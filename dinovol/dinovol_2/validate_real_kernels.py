"""Validate DINOVOL's optional CUDA kernels on one real volume and save the fixture.

The validator:

1. loads a DINOVOL *teacher* checkpoint and its embedded model/dataset config;
2. checks that every cached Zarr chunk required by four overlapping 192³ crops
   exists in the given cached volume level directory;
3. reads those four crops (ZYX origins ``start`` + ``(0,0,0)``, ``(128,128,128)``,
   ``(32,17,23)``, ``(147,157,139)``), applies the checkpoint's normalization
   (BF16 autocast, no gradient scaling) and encodes masked and unmasked views
   with the teacher backbone and iBOT head;
4. compares cross-view interpolation, Sinkhorn prototype scales, the masked
   iBOT loss, and feature / classifier-weight gradients between the PyTorch
   reference and the Triton kernels; and
5. saves the encoded fixture to ``--features`` so ``bench_kernels`` can
   benchmark both backends on identical real features without I/O or backbone
   time.

Recheck a saved fixture without the checkpoint or volume::

    python -m dinovol_2.validate_real_kernels --reuse --features fixture.pt

This is an operator validation, not a full training throughput or
downstream-quality measurement.  CUDA is required.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _CHECKOUT_ROOT = Path(__file__).resolve().parents[1]
    if str(_CHECKOUT_ROOT) not in sys.path:
        sys.path.insert(0, str(_CHECKOUT_ROOT))

import numpy as np
import torch

CROP_SIZE = 192
CROP_OFFSETS = ((0, 0, 0), (128, 128, 128), (32, 17, 23), (147, 157, 139))
MASK_RATIO = 0.4
TEACHER_TEMP = 0.07
STUDENT_TEMP = 0.1


# --------------------------------------------------------------------------- #


def _model_config(checkpoint: dict) -> dict:
    from dinovol_2.training.config import as_legacy_config

    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise SystemExit("checkpoint does not contain a saved config dictionary")
    model_config = as_legacy_config(config, legacy_checkpoint=True).get("model")
    if not isinstance(model_config, dict):
        raise SystemExit("checkpoint config does not contain a model configuration")
    return model_config


def _dataset_config(checkpoint: dict) -> dict:
    from dinovol_2.training.config import as_legacy_config

    config = checkpoint.get("config")
    if not isinstance(config, dict):
        return {}
    dataset_config = as_legacy_config(config, legacy_checkpoint=True).get("dataset")
    return dataset_config if isinstance(dataset_config, dict) else {}


def _load_teacher(checkpoint_path: str, device: torch.device):
    from dinovol_2.model.model import DinoVitStudentTeacher, _upgrade_weight_norm_state_dict_keys
    from dinovol_2.training.checkpoint import method_state

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = _model_config(checkpoint)
    dataset_config = _dataset_config(checkpoint)
    model = DinoVitStudentTeacher(model_config)
    state = method_state(checkpoint)
    teacher_state = state.get("teacher") if isinstance(state, dict) else None
    if not isinstance(teacher_state, dict):
        raise SystemExit(f"{checkpoint_path}: checkpoint has no teacher branch")
    teacher_state = _upgrade_weight_norm_state_dict_keys(teacher_state)
    missing, unexpected = model.teacher.load_state_dict(teacher_state, strict=False)
    missing = [key for key in missing if key not in ("dense_head.ink_proj.weight",)]
    if missing:
        print(f"warning: teacher checkpoint is missing {len(missing)} parameters "
              f"(first: {missing[:3]})", file=sys.stderr)
    if unexpected:
        print(f"warning: teacher checkpoint has {len(unexpected)} unexpected parameters "
              f"(first: {unexpected[:3]})", file=sys.stderr)
    model = model.to(device).eval()
    for parameter in model.teacher.parameters():
        parameter.requires_grad_(False)
    return model, dataset_config


def _required_chunks(volume_dir: Path, origins: Sequence[tuple[int, int, int]],
                     crop: int = CROP_SIZE) -> int:
    """Check that every Zarr chunk touched by the crops exists; return the count."""
    metadata_path = volume_dir / ".zarray"
    if not metadata_path.is_file():
        raise SystemExit(f"no .zarray in {volume_dir}")
    meta = json.loads(metadata_path.read_text())
    shape = tuple(int(v) for v in meta["shape"])
    chunks = tuple(int(v) for v in meta.get("chunks", shape))
    separator = meta.get("dimension_separator") or "."
    needed: set[tuple[int, int, int]] = set()
    for origin in origins:
        for axis in range(3):
            if origin[axis] + crop > shape[axis] or origin[axis] < 0:
                raise SystemExit(f"crop origin {origin} + {crop} exceeds shape {shape}")
        ranges = [range(origin[axis] // chunks[axis], (origin[axis] + crop - 1) // chunks[axis] + 1)
                  for axis in range(3)]
        for iz in ranges[0]:
            for iy in ranges[1]:
                for ix in ranges[2]:
                    needed.add((iz, iy, ix))
    missing = []
    for index in sorted(needed):
        key = separator.join(str(v) for v in index)
        if not (volume_dir / key).is_file():
            missing.append(key)
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(needed)} required cached chunks are missing in {volume_dir} "
            f"(first: {missing[:3]})"
        )
    return len(needed)


def _read_crops(volume: str, origins: Sequence[tuple[int, int, int]], crop: int) -> np.ndarray:
    from dinovol_2.dataset.volume_reader import open_volume

    with open_volume(volume, None) as array:
        crops = [np.asarray(array[z:z + crop, y:y + crop, x:x + crop]) for z, y, x in origins]
    return np.stack(crops)


def _token_coordinates(mask_indices: torch.Tensor, token_shape: tuple[int, int, int],
                       patch: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    """Input-voxel coordinates at the centers of the selected (flattened) tokens."""
    d, h, w = token_shape
    index = mask_indices.to(device)
    iz = index // (h * w)
    iy = (index // w) % h
    ix = index % w
    pz, py, px = patch
    z = (iz.float() + 0.5) * pz - 0.5
    y = (iy.float() + 0.5) * py - 0.5
    x = (ix.float() + 0.5) * px - 0.5
    return torch.stack([z, y, x], dim=-1).float()


def build_fixture(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    if not args.checkpoint or not args.volume or args.start is None:
        raise SystemExit("--checkpoint, --volume and --start Z Y X are required unless --reuse is given")
    if args.features is None:
        raise SystemExit("--features PATH is required to save the fixture")
    volume_dir = Path(args.volume)
    _required_chunks(volume_dir, [
        tuple(int(start) + offset) for start, offset in zip(args.start, CROP_OFFSETS)
    ])

    model, dataset_config = _load_teacher(args.checkpoint, device)
    crops = _read_crops(args.volume, [
        tuple(int(start) + offset) for start, offset in zip(args.start, CROP_OFFSETS)
    ], CROP_SIZE)
    images = torch.from_numpy(crops).unsqueeze(1).to(device)
    scheme = str(dataset_config.get("normalization_scheme", "robust")).strip().lower()
    intensity_properties = dataset_config.get("intensity_properties")

    from dinovol_2.dataset.cuda_pipeline import normalize_batch

    normalized = normalize_batch(images, scheme, device=str(device), intensity_properties=intensity_properties)

    teacher = model.teacher
    patch = tuple(int(v) for v in getattr(teacher["backbone"], "patch_size", (16, 16, 16)))
    autocast = torch.autocast(device.type, dtype=torch.bfloat16)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)

    with torch.no_grad(), autocast:
        outputs = model._forward_branch(teacher, normalized, project_cls_tokens=False, project_patch_tokens=False)
        patch_tokens = outputs["patch_tokens"]                     # [views, tokens, C]
        views, n_tokens, channels = patch_tokens.shape
        token_shape = (CROP_SIZE // patch[0], CROP_SIZE // patch[1], CROP_SIZE // patch[2])
        if math.prod(token_shape) != n_tokens:
            raise SystemExit(f"token count {n_tokens} does not match token grid {token_shape} for patch {patch}")
        head = teacher["ibot_head"]
        n_masked = max(1, round(n_tokens * MASK_RATIO))
        unmasked_view, masked_view = 0, 1
        mask_indices = torch.randperm(n_tokens, generator=generator)[:n_masked].to(device)

        unmasked_tokens = patch_tokens[unmasked_view]              # [tokens, C]
        masked_tokens = patch_tokens[masked_view].index_select(0, mask_indices)  # [n_masked, C]
        teacher_features = head(masked_tokens, apply_last_layer=False).to(torch.bfloat16).contiguous()
        teacher_weight = head.last_layer.weight.detach().to(torch.bfloat16).contiguous()
        grid = unmasked_tokens.reshape(1, *token_shape, channels).float().contiguous()
        coordinates = _token_coordinates(mask_indices.cpu(), token_shape, patch, device).reshape(1, n_masked, 3)

    fixture: dict[str, Any] = {
        "student_features": teacher_features.clone().contiguous(),
        "student_weight": teacher_weight.clone().contiguous(),
        "teacher_features": teacher_features.contiguous(),
        "teacher_weight": teacher_weight.contiguous(),
        "masks_weight": torch.full((n_masked,), 1.0 / n_masked, dtype=torch.float32),
        "normalizer": 1,
        "grid": grid,
        "coordinates": coordinates.contiguous(),
        "input_shape": (CROP_SIZE, CROP_SIZE, CROP_SIZE),
        "indices": torch.arange(n_masked, dtype=torch.long),
        "source_rows": torch.tensor([0], dtype=torch.long),
        "origins": [tuple(int(start) + offset) for start, offset in zip(args.start, CROP_OFFSETS)],
        "checkpoint": str(args.checkpoint),
        "volume": str(args.volume),
        "normalization_scheme": scheme,
        "patch_size": patch,
        "token_grid": token_shape,
        "masked_tokens": int(n_masked),
        "features_channels": int(channels),
        "prototypes": int(teacher_weight.shape[0]),
    }
    torch.save(fixture, args.features)
    print(f"saved fixture: {args.features} "
          f"(patches {grid.shape[:4]}, rows {n_masked}, channels {channels}, prototypes {teacher_weight.shape[0]})")
    return fixture


# --------------------------------------------------------------------------- #


def _move(fixture: dict[str, Any], device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    moved = {}
    for key, value in fixture.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    for key in ("student_features", "student_weight", "teacher_features", "teacher_weight"):
        moved[key] = moved[key].to(dtype=dtype).contiguous()
    moved["masks_weight"] = moved["masks_weight"].to(torch.float32).contiguous()
    moved["grid"] = moved["grid"].to(torch.float32).contiguous()
    moved["coordinates"] = moved["coordinates"].to(torch.float32).contiguous()
    return moved


def _differences(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    a, e = actual.detach().float(), expected.detach().float()
    diff = (a - e).abs()
    denominator = e.norm().clamp(min=1e-30)
    return {"max_abs": float(diff.max().item()) if diff.numel() else 0.0,
            "rel_l2": float(((a - e).norm() / denominator).item())}


def validate_fixture(fixture: dict[str, Any], device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    data = _move(fixture, device, dtype)
    results: dict[str, Any] = {}
    triton_ok = False
    try:
        from dinovol_2.ops import selected_interpolation

        triton_ok = selected_interpolation.available() and device.type == "cuda"
    except Exception:  # noqa: BLE001
        triton_ok = False

    # 1. Cross-view interpolation.
    from dinovol_2.ops.point_embeddings import sample_selected_grid_points

    expected_interp = sample_selected_grid_points(
        data["grid"], data["coordinates"], data["input_shape"], data["indices"], data["source_rows"], use_triton=False)
    if triton_ok:
        from dinovol_2.ops.selected_interpolation import sample_selected

        actual_interp = sample_selected(
            data["grid"], data["coordinates"], data["input_shape"], data["indices"], data["source_rows"])
        results["interpolation (triton vs torch)"] = _differences(actual_interp, expected_interp)
    else:
        results["interpolation (triton vs torch)"] = {"status": "Triton unavailable"}

    # 2. Sinkhorn prototype scales, loss and gradients.
    from dinovol_2.loss.ibot_patch_loss import iBOTPatchLoss

    prototypes = int(data["teacher_weight"].shape[0])
    chunk_size = args_chunk_size(fixture)
    n_rows = int(data["student_features"].shape[0])
    n_masked_tensor = torch.tensor([n_rows], device=device, dtype=torch.long)
    student_masks_flat = torch.ones((int(data.get("normalizer", 1)), 1), device=device, dtype=torch.bool)

    def run(backend: str):
        module = iBOTPatchLoss(
            prototypes, student_temp=STUDENT_TEMP, masked_loss_chunk_size=chunk_size,
            kernel_backend="triton" if backend == "triton" else "torch",
        ).to(device)
        features = data["student_features"].detach().clone().requires_grad_(True)
        weight = data["student_weight"].detach().clone().requires_grad_(True)
        autocast = torch.autocast(device.type, dtype=dtype)
        with autocast:
            with torch.no_grad():
                log_scales = module.sinkhorn_knopp_prototype_scales(
                    data["teacher_features"], data["teacher_weight"], TEACHER_TEMP, n_masked_tensor)
            loss = module.forward_masked_from_features(
                features, weight, data["teacher_features"], data["teacher_weight"], log_scales,
                TEACHER_TEMP, student_masks_flat=student_masks_flat, masks_weight=data["masks_weight"])
        loss.backward()
        return {"log_scales": log_scales.detach(), "loss": loss.detach(),
                "d_features": features.grad.detach(), "d_weight": weight.grad.detach()}

    reference = run("torch")
    if triton_ok and dtype in (torch.float16, torch.bfloat16):
        tiled = run("triton")
        results["sinkhorn scales (triton vs torch)"] = _differences(tiled["log_scales"], reference["log_scales"])
        results["loss (triton vs torch)"] = _differences(tiled["loss"], reference["loss"])
        results["feature gradient (triton vs torch)"] = _differences(tiled["d_features"], reference["d_features"])
        results["classifier gradient (triton vs torch)"] = _differences(tiled["d_weight"], reference["d_weight"])
    else:
        results["ibot (triton vs torch)"] = {"status": "Triton unavailable or dtype not half precision"}
    results["reference_loss"] = float(reference["loss"].item())
    return results


def args_chunk_size(fixture: dict[str, Any]) -> int:
    return int(fixture.get("chunk_size", 4096))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="validate_real_kernels", description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default=None, help="DINOVOL teacher checkpoint (.pt).")
    parser.add_argument("--volume", default=None,
                        help="Cached Zarr level directory (…/volume.zarr/0) to read 192³ crops from.")
    parser.add_argument("--start", nargs=3, type=int, default=None, metavar=("Z", "Y", "X"),
                        help="ZYX origin of the first 192³ crop.")
    parser.add_argument("--features", default=None, help="Fixture path to write (or to load with --reuse).")
    parser.add_argument("--reuse", action="store_true",
                        help="Load an existing --features fixture instead of reading the checkpoint and volume.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for validate_real_kernels and no CUDA device is available.")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]

    if args.reuse:
        if not args.features:
            raise SystemExit("--reuse needs --features PATH")
        fixture = torch.load(args.features, map_location="cpu", weights_only=False)
    else:
        fixture = build_fixture(args, device)

    results = validate_fixture(fixture, device, dtype)
    print(f"reference loss: {results.pop('reference_loss'):.6f}")
    for name, value in results.items():
        if "status" in value:
            print(f"{name}: {value['status']}")
        else:
            print(f"{name}: max|Δ|={value['max_abs']:.3e} rel L2={value['rel_l2']:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
