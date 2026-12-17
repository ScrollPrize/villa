"""Sparse native-volume inference planned from tifxyz occupancy."""

from __future__ import annotations

import importlib.metadata
import itertools
import logging
import math
import platform
import shutil
import tempfile
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import urlparse

import numpy as np
from vc_reader.reader import (
    ZarrWriter,
    create_group,
    ome_multiscales,
    write_pyramid_level,
)
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from vc_reader import tifxyz

from vesuvius.ink_detection.data.geometry import (
    SURFACE_MASK_MAX_DISTANCE_LEVEL0_VOXELS,
    StoredResolutionIndex,
    native_tifxyz_pyramid_params,
    native_volume_downsample_factor,
    project_surface_distance,
    select_flat_pixels_via_stored_resolution,
)
from vesuvius.ink_detection.data.normalization import normalize_image
from vesuvius.ink_detection.inference import resume_journal
from vesuvius.ink_detection.inference.inference_runtime import (
    DEVICE_CHOICES,
    TargetModel,
    flip_spatial,
    iter_mirror_axes,
    parse_gpu_ids,
    prepare_model_for_inference,
    resolve_amp_dtype,
)
from vesuvius.ink_detection.models.checkpoint import (
    config_from_checkpoint,
    load_checkpoint,
    load_model_state,
)
from vesuvius.ink_detection.models.model import make_model
from vesuvius.ink_detection.volume_io import (
    open_volume,
    read_bbox_with_padding,
    read_bboxes_with_padding,
)
from vesuvius.utils.cli import HyphenUnderscoreParser


LOGGER = logging.getLogger("vesuvius.ink_detection.inference.infer_full3d_tifxyz")
DEFAULT_LEVELS = 6
DEFAULT_OVERLAP = 0.5
DEFAULT_PREFETCH_FACTOR = 2
ARRAY_DIMENSIONS = ["z", "y", "x"]


@dataclass(frozen=True, order=True)
class ChunkId:
    """Integer ZYX identity of one storage chunk."""

    z: int
    y: int
    x: int


@dataclass(frozen=True, order=True)
class PatchSpec:
    """Inclusive top-left-front ZYX start of one inference patch."""

    z0: int
    y0: int
    x0: int


@dataclass(frozen=True)
class NativePlan:
    """Immutable occupied-chunk plan in ZYX array coordinates."""

    volume_path: str
    array_shape_zyx: tuple[int, int, int]
    chunk_shape_zyx: tuple[int, int, int]
    occupied_chunks: frozenset[ChunkId]
    expanded_chunks: frozenset[ChunkId]
    target_chunks: frozenset[ChunkId]
    patches: tuple[PatchSpec, ...]
    contribution_counts: dict[ChunkId, int]
    patch_size_zyx: tuple[int, int, int]
    stride_zyx: tuple[int, int, int]


@dataclass(frozen=True)
class NativeModelBundle:
    """Prepared native model and its execution-device metadata."""

    model: Any
    device: Any
    amp_dtype: Any


def parse_args(argv: Sequence[str] | None = None):
    """Parse the native inference command line."""

    parser = HyphenUnderscoreParser(
        description=(
            "Run native full-3D ink inference over tifxyz-occupied chunks and "
            "write a sparse six-level uint8 OME-Zarr."
        )
    )
    parser.add_argument("tifxyz_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_zarr", type=Path)
    parser.add_argument("--resolution", default="0")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Journal finished chunks so that rerunning the same command after an "
            "interruption continues where it stopped. Starts a new output when none "
            "exists; refuses an output made with different inputs or settings."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--num-workers", "--workers", dest="num_workers", type=int, default=4
    )
    parser.add_argument("--prefetch-factor", type=int, default=DEFAULT_PREFETCH_FACTOR)
    parser.add_argument("--downsample-workers", type=int, default=1)
    parser.add_argument("--overlap", type=float, default=DEFAULT_OVERLAP)
    parser.add_argument("--chunk-halo", type=int, default=1)
    parser.add_argument(
        "--write-region", choices=("expanded", "occupied"), default="expanded"
    )
    parser.add_argument(
        "--blend-mode", choices=("gaussian", "constant"), default="gaussian"
    )
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tta-batch-size", type=int, default=None)
    parser.add_argument(
        "--amp-dtype", choices=("auto", "default", "fp16", "bf16"), default="auto"
    )
    parser.add_argument("--compile-mode", default="reduce-overhead")
    parser.add_argument("--no-compile", dest="compile_model", action="store_false")
    parser.set_defaults(compile_model=True)
    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default="auto",
        help="Device for the model. auto picks CUDA, then MPS, then CPU; --gpus implies CUDA.",
    )
    parser.add_argument("--gpus", default=None)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--max-target-chunks", type=int, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--cache-max-gb", type=float, default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    checks = (
        (
            not (args.resume and args.overwrite),
            "--resume and --overwrite cannot be combined",
        ),
        (
            not (args.resume and args.compile_model),
            "--resume requires --no-compile",
        ),
        (args.batch_size > 0, "--batch-size must be positive"),
        (args.num_workers >= 0, "--num-workers must be >= 0"),
        (args.prefetch_factor > 0, "--prefetch-factor must be positive"),
        (args.downsample_workers > 0, "--downsample-workers must be positive"),
        (
            args.tta_batch_size is None or args.tta_batch_size > 0,
            "--tta-batch-size must be positive",
        ),
    )
    for valid, message in checks:
        if not valid:
            parser.error(message)
    try:
        args.gpu_ids = parse_gpu_ids(args.gpus)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def is_url_like(path: str | Path) -> bool:
    """Return whether a source has both a URL scheme and network location."""

    parsed = urlparse(str(path))
    return bool(parsed.scheme and parsed.netloc)


def read_volume_source(tifxyz_dir: Path) -> str:
    """Resolve a non-URL volume source relative only to the tifxyz directory."""

    source_path = Path(tifxyz_dir) / "volume_source.txt"
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing volume_source.txt in {tifxyz_dir}")
    source = source_path.read_text(encoding="utf-8").strip()
    if not source:
        raise ValueError(f"volume_source.txt is empty: {source_path}")
    expanded = Path(source).expanduser()
    if not is_url_like(source) and not expanded.is_absolute():
        source = str((Path(tifxyz_dir) / expanded).resolve())
    return source


def read_tifxyz_points(
    tifxyz_dir: Path, *, native_coordinate_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read level-0 XYZ TIFF coordinates and return scaled arrays plus validity."""

    scale = float(native_coordinate_scale)
    if scale <= 0.0:
        raise ValueError(f"native_coordinate_scale must be positive, got {scale}")
    surface = tifxyz.read(tifxyz_dir, mask=False)
    x, y, z = surface.xyz[..., 0], surface.xyz[..., 1], surface.xyz[..., 2]
    valid = surface.valid
    if scale != 1.0:
        x, y, z = x * scale, y * scale, z * scale
    return x, y, z, valid


def _validate_zyx_shape(name: str, values: Sequence[int]) -> tuple[int, int, int]:
    values = tuple(int(value) for value in values)
    if len(values) != 3 or any(value <= 0 for value in values):
        raise ValueError(f"{name} must contain three positive integers, got {values}")
    return values


def chunk_grid_shape(
    array_shape_zyx: Sequence[int], chunk_shape_zyx: Sequence[int]
) -> tuple[int, int, int]:
    """Return ceil-divided ZYX chunk-grid dimensions."""

    array_shape_zyx = _validate_zyx_shape("array_shape_zyx", array_shape_zyx)
    chunk_shape_zyx = _validate_zyx_shape("chunk_shape_zyx", chunk_shape_zyx)
    return tuple(
        int(math.ceil(int(size) / int(chunk)))
        for size, chunk in zip(array_shape_zyx, chunk_shape_zyx)
    )


def tifxyz_occupied_chunks(
    *,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
    array_shape_zyx: tuple[int, int, int],
    chunk_shape_zyx: tuple[int, int, int],
) -> set[ChunkId]:
    """Map finite, in-bounds tifxyz positions to occupied ZYX chunks."""

    if not np.any(valid):
        raise ValueError("No finite non-negative tifxyz points were found")
    indices_zyx = np.stack(
        [np.floor(z[valid]), np.floor(y[valid]), np.floor(x[valid])], axis=1
    ).astype(np.int64, copy=False)
    shape = np.asarray(array_shape_zyx, dtype=np.int64)
    in_bounds = ((indices_zyx >= 0) & (indices_zyx < shape)).all(axis=1)
    if not np.any(in_bounds):
        raise ValueError(f"No tifxyz points fall inside input volume shape {array_shape_zyx}")
    chunk_indices = indices_zyx[in_bounds] // np.asarray(chunk_shape_zyx)
    return {ChunkId(*(int(value) for value in row)) for row in np.unique(chunk_indices, axis=0)}


def expand_chunks(
    chunk_ids: Iterable[ChunkId],
    *,
    radius: int,
    grid_shape_zyx: tuple[int, int, int],
) -> set[ChunkId]:
    """Expand chunk identities by a clipped Chebyshev-radius halo."""

    source = set(chunk_ids)
    if int(radius) <= 0:
        return source
    expanded = set()
    for chunk in source:
        for offsets in itertools.product(range(-radius, radius + 1), repeat=3):
            values = tuple(
                value + offset
                for value, offset in zip((chunk.z, chunk.y, chunk.x), offsets)
            )
            if all(0 <= values[axis] < grid_shape_zyx[axis] for axis in range(3)):
                expanded.add(ChunkId(*values))
    return expanded


def chunk_bounds(
    chunk: ChunkId,
    *,
    chunk_shape_zyx: tuple[int, int, int],
    array_shape_zyx: tuple[int, int, int],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return half-open ZYX array bounds for one chunk."""

    coordinates = (chunk.z, chunk.y, chunk.x)
    starts = tuple(coordinates[axis] * chunk_shape_zyx[axis] for axis in range(3))
    stops = tuple(
        min(array_shape_zyx[axis], starts[axis] + chunk_shape_zyx[axis])
        for axis in range(3)
    )
    return starts, stops


def chunks_overlapping_box(
    starts: tuple[int, int, int],
    stops: tuple[int, int, int],
    *,
    chunk_shape_zyx: tuple[int, int, int],
    array_shape_zyx: tuple[int, int, int],
):
    """Yield chunks intersecting a half-open ZYX box after volume clipping."""

    clipped_starts = tuple(max(0, int(value)) for value in starts)
    clipped_stops = tuple(
        min(array_shape_zyx[axis], int(stops[axis])) for axis in range(3)
    )
    if any(stop <= start for start, stop in zip(clipped_starts, clipped_stops)):
        return
    ranges = [
        range(
            clipped_starts[axis] // chunk_shape_zyx[axis],
            (clipped_stops[axis] - 1) // chunk_shape_zyx[axis] + 1,
        )
        for axis in range(3)
    ]
    for values in itertools.product(*ranges):
        yield ChunkId(*values)


def _global_patch_starts_for_interval(
    *,
    interval_start: int,
    interval_stop: int,
    volume_length: int,
    patch_size: int,
    stride: int,
) -> list[int]:
    max_start = max(0, int(volume_length) - int(patch_size))
    first = max(0, ((int(interval_start) - int(patch_size) + 1) // int(stride)) * int(stride))
    starts = []
    start = first
    while start <= max_start and start < interval_stop:
        if start + patch_size > interval_start:
            starts.append(start)
        start += stride
    if interval_stop > max_start and max_start + patch_size > interval_start:
        starts.append(max_start)
    return sorted(set(starts))


def build_patch_plan_for_chunks(
    *,
    target_chunks: Iterable[ChunkId],
    array_shape_zyx: tuple[int, int, int],
    chunk_shape_zyx: tuple[int, int, int],
    patch_size_zyx: tuple[int, int, int],
    stride_zyx: tuple[int, int, int],
) -> list[PatchSpec]:
    """Return sorted global-grid patches covering every target chunk."""

    patches = set()
    for chunk in target_chunks:
        starts, stops = chunk_bounds(
            chunk,
            chunk_shape_zyx=chunk_shape_zyx,
            array_shape_zyx=array_shape_zyx,
        )
        per_axis = [
            _global_patch_starts_for_interval(
                interval_start=starts[axis],
                interval_stop=stops[axis],
                volume_length=array_shape_zyx[axis],
                patch_size=patch_size_zyx[axis],
                stride=stride_zyx[axis],
            )
            for axis in range(3)
        ]
        patches.update(PatchSpec(*values) for values in itertools.product(*per_axis))
    return sorted(patches)


def compute_chunk_contribution_counts(
    patches: Sequence[PatchSpec],
    *,
    target_chunks: set[ChunkId],
    array_shape_zyx: tuple[int, int, int],
    chunk_shape_zyx: tuple[int, int, int],
    patch_size_zyx: tuple[int, int, int],
) -> dict[ChunkId, int]:
    """Count planned patch intersections for each written chunk."""

    counts = {chunk: 0 for chunk in target_chunks}
    for patch in patches:
        starts = (patch.z0, patch.y0, patch.x0)
        stops = tuple(starts[axis] + patch_size_zyx[axis] for axis in range(3))
        for chunk in chunks_overlapping_box(
            starts,
            stops,
            chunk_shape_zyx=chunk_shape_zyx,
            array_shape_zyx=array_shape_zyx,
        ):
            if chunk in counts:
                counts[chunk] += 1
    return {chunk: count for chunk, count in counts.items() if count > 0}


def build_native_plan(
    *,
    volume_path: str,
    array_shape_zyx: tuple[int, int, int],
    chunk_shape_zyx: tuple[int, int, int],
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
    patch_size_zyx: tuple[int, int, int],
    overlap: float,
    chunk_halo: int,
    write_region: str,
    max_target_chunks: int | None,
) -> NativePlan:
    """Build a complete occupied-chunk and overlapping-patch plan in ZYX."""

    array_shape_zyx = _validate_zyx_shape("array_shape_zyx", array_shape_zyx)
    chunk_shape_zyx = _validate_zyx_shape("chunk_shape_zyx", chunk_shape_zyx)
    patch_size_zyx = _validate_zyx_shape("patch_size_zyx", patch_size_zyx)
    if not 0.0 <= float(overlap) < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    if int(chunk_halo) < 0:
        raise ValueError(f"chunk_halo must be non-negative, got {chunk_halo}")
    if max_target_chunks is not None and int(max_target_chunks) <= 0:
        raise ValueError(
            f"max_target_chunks must be positive, got {max_target_chunks}"
        )
    occupied = tifxyz_occupied_chunks(
        x=x,
        y=y,
        z=z,
        valid=valid,
        array_shape_zyx=array_shape_zyx,
        chunk_shape_zyx=chunk_shape_zyx,
    )
    expanded = expand_chunks(
        occupied,
        radius=chunk_halo,
        grid_shape_zyx=chunk_grid_shape(array_shape_zyx, chunk_shape_zyx),
    )
    if write_region not in {"expanded", "occupied"}:
        raise ValueError(f"write_region must be 'expanded' or 'occupied', got {write_region!r}")
    target = set(expanded if write_region == "expanded" else occupied)
    if max_target_chunks is not None and len(target) > max_target_chunks:
        target = set(sorted(target)[:max_target_chunks])
    stride = tuple(
        max(1, int(round(size * (1.0 - float(overlap)))))
        for size in patch_size_zyx
    )
    patches = build_patch_plan_for_chunks(
        target_chunks=target,
        array_shape_zyx=array_shape_zyx,
        chunk_shape_zyx=chunk_shape_zyx,
        patch_size_zyx=patch_size_zyx,
        stride_zyx=stride,
    )
    counts = compute_chunk_contribution_counts(
        patches,
        target_chunks=target,
        array_shape_zyx=array_shape_zyx,
        chunk_shape_zyx=chunk_shape_zyx,
        patch_size_zyx=patch_size_zyx,
    )
    missing = target - set(counts)
    if missing:
        raise RuntimeError(f"Patch plan failed to cover {len(missing)} target chunks")
    return NativePlan(
        volume_path=str(volume_path),
        array_shape_zyx=array_shape_zyx,
        chunk_shape_zyx=chunk_shape_zyx,
        occupied_chunks=frozenset(occupied),
        expanded_chunks=frozenset(expanded),
        target_chunks=frozenset(target),
        patches=tuple(patches),
        contribution_counts=counts,
        patch_size_zyx=patch_size_zyx,
        stride_zyx=stride,
    )


def create_importance_map(
    patch_size_zyx: tuple[int, int, int], *, mode: str, sigma_scale: float = 0.125
) -> np.ndarray:
    """Return positive float32 constant or Gaussian ZYX blend weights."""

    if mode == "constant":
        return np.ones(patch_size_zyx, dtype=np.float32)
    if mode != "gaussian":
        raise ValueError(f"Unsupported blend mode {mode!r}")
    axes = []
    for size in patch_size_zyx:
        sigma = max(float(size) * float(sigma_scale), 1e-6)
        coordinate = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
        axes.append(np.exp(-0.5 * (coordinate / sigma) ** 2).astype(np.float32))
    weight = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    weight /= max(float(weight.max()), np.finfo(np.float32).eps)
    return np.clip(weight, np.finfo(np.float32).eps, None).astype(np.float32)


def tta_variants(enabled: bool) -> list[tuple[int, ...]]:
    """Return the identity or all eight ZYX mirror combinations."""

    return [()] if not enabled else iter_mirror_axes((0, 1, 2))


def logits_to_probabilities(
    logits,
    *,
    patch_size_zyx: tuple[int, int, int],
):
    """Resize one-channel BCZYX logits and return sigmoid probabilities."""

    if logits.ndim != 5:
        raise ValueError(f"Expected logits [B,C,Z,Y,X], got {tuple(logits.shape)}")
    if tuple(logits.shape[-3:]) != patch_size_zyx:
        # Same resize as native training (train.prepare_loss_inputs), e.g. for
        # the output of a model_config.input_pad_depth_to padded input.
        logits = F.interpolate(
            logits.float(), size=patch_size_zyx, mode="trilinear", align_corners=True
        )
    return logits.float().sigmoid()


def predict_batch(
    model,
    images,
    *,
    variants: Sequence[tuple[int, ...]],
    tta_batch_size: int | None,
    patch_size_zyx: tuple[int, int, int],
):
    """Average restored mirror predictions for one BCZYX image batch."""

    variants = list(variants)
    if not variants:
        raise RuntimeError("Mirror TTA produced no variants")
    if len(variants) == 1:
        return logits_to_probabilities(
            model(images),
            patch_size_zyx=patch_size_zyx,
        )
    maximum = len(variants) if tta_batch_size is None else min(tta_batch_size, len(variants))
    probability_sum = None
    batch_size = int(images.shape[0])
    for start in range(0, len(variants), maximum):
        group = variants[start : start + maximum]
        augmented = torch.cat([flip_spatial(images, axes) for axes in group], dim=0)
        probabilities = logits_to_probabilities(
            model(augmented),
            patch_size_zyx=patch_size_zyx,
        ).reshape(len(group), batch_size, -1, *patch_size_zyx)
        for index, axes in enumerate(group):
            restored = flip_spatial(probabilities[index], axes)
            probability_sum = restored if probability_sum is None else probability_sum + restored
    return probability_sum / float(len(variants))


class ChunkAccumulator3D:
    """Flush each target chunk after its final overlapping patch contribution."""

    def __init__(
        self,
        *,
        output,
        target_chunks: set[ChunkId],
        contribution_counts: dict[ChunkId, int],
        chunk_shape_zyx: tuple[int, int, int],
        on_flush: Callable[[ChunkId, np.ndarray], None] | None = None,
    ) -> None:
        self.output = output
        self.target_chunks = set(target_chunks)
        self.contribution_counts = dict(contribution_counts)
        self.chunk_shape_zyx = chunk_shape_zyx
        self.on_flush = on_flush
        self.array_shape_zyx = tuple(int(value) for value in output.shape)
        self.seen_counts: dict[ChunkId, int] = {}
        self.buffers: dict[ChunkId, tuple[np.ndarray, np.ndarray]] = {}

    def _bounds(self, chunk: ChunkId):
        return chunk_bounds(
            chunk,
            chunk_shape_zyx=self.chunk_shape_zyx,
            array_shape_zyx=self.array_shape_zyx,
        )

    def _buffers(self, chunk: ChunkId):
        if chunk not in self.buffers:
            starts, stops = self._bounds(chunk)
            shape = tuple(stops[axis] - starts[axis] for axis in range(3))
            self.buffers[chunk] = (
                np.zeros(shape, dtype=np.float32),
                np.zeros(shape, dtype=np.float32),
            )
        return self.buffers[chunk]

    def add_patch(
        self,
        *,
        patch_start_zyx: tuple[int, int, int],
        probabilities: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        patch_stop = tuple(
            patch_start_zyx[axis] + probabilities.shape[axis] for axis in range(3)
        )
        for chunk in chunks_overlapping_box(
            patch_start_zyx,
            patch_stop,
            chunk_shape_zyx=self.chunk_shape_zyx,
            array_shape_zyx=self.array_shape_zyx,
        ):
            if chunk not in self.target_chunks:
                continue
            chunk_start, chunk_stop = self._bounds(chunk)
            intersection_start = tuple(
                max(patch_start_zyx[axis], chunk_start[axis]) for axis in range(3)
            )
            intersection_stop = tuple(
                min(patch_stop[axis], chunk_stop[axis]) for axis in range(3)
            )
            patch_slices = tuple(
                slice(
                    intersection_start[axis] - patch_start_zyx[axis],
                    intersection_stop[axis] - patch_start_zyx[axis],
                )
                for axis in range(3)
            )
            chunk_slices = tuple(
                slice(
                    intersection_start[axis] - chunk_start[axis],
                    intersection_stop[axis] - chunk_start[axis],
                )
                for axis in range(3)
            )
            probability_buffer, weight_buffer = self._buffers(chunk)
            weight_view = weights[patch_slices]
            probability_buffer[chunk_slices] += probabilities[patch_slices] * weight_view
            weight_buffer[chunk_slices] += weight_view
            seen = self.seen_counts.get(chunk, 0) + 1
            if seen >= self.contribution_counts[chunk]:
                self._flush(chunk)
            else:
                self.seen_counts[chunk] = seen

    def _flush(self, chunk: ChunkId) -> None:
        probability, weight = self.buffers.pop(chunk)
        self.seen_counts.pop(chunk, None)
        np.divide(probability, weight, out=probability, where=weight > 1e-6)
        np.clip(probability, 0.0, 1.0, out=probability)
        encoded = np.rint(probability * 255.0).astype(np.uint8)
        starts, stops = self._bounds(chunk)
        self.output[
            starts[0] : stops[0], starts[1] : stops[1], starts[2] : stops[2]
        ] = encoded
        if self.on_flush is not None:
            self.on_flush(chunk, encoded)

    def flush_remaining(self) -> None:
        for chunk in list(self.buffers):
            self._flush(chunk)


def pyramid_shapes(
    shape_zyx: tuple[int, int, int], levels: int = DEFAULT_LEVELS
) -> list[tuple[int, int, int]]:
    """Return ceil-halved ZYX shapes for each pyramid level."""

    shapes = []
    current = shape_zyx
    for _ in range(levels):
        shapes.append(current)
        current = tuple((value + 1) // 2 for value in current)
    return shapes


def create_output_zarr(
    output_path: Path,
    *,
    shape_zyx: tuple[int, int, int],
    chunks_zyx: tuple[int, int, int],
    levels: int = DEFAULT_LEVELS,
    overwrite: bool = False,
):
    """Create a six-level local Zarr-v2 OME prediction pyramid."""

    output_path = Path(output_path)
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {output_path}")
        if output_path.is_dir():
            shutil.rmtree(output_path)
        else:
            output_path.unlink()
    group = create_group(
        output_path,
        attrs={"multiscales": [ome_multiscales(name=output_path.stem, levels=levels - 1)]},
        overwrite=True,
        auth=None,
    )
    arrays = []
    for level, shape in enumerate(pyramid_shapes(shape_zyx, levels)):
        chunks = tuple(min(chunks_zyx[axis], shape[axis]) for axis in range(3))
        array = group.create_array(
            str(level),
            shape=shape,
            chunks=chunks,
            dtype=np.uint8,
            cname="zstd",
            level=3,
            shuffle=2,
            separator="/",
            fill_value=0,
            skip_empty=True,
        )
        array.attrs["_ARRAY_DIMENSIONS"] = ARRAY_DIMENSIONS
        arrays.append(array)
    return arrays


def build_downsample_levels(
    arrays, *, level0_written_chunks: set[ChunkId], workers: int = 1
) -> None:
    """Write the lower pyramid levels over the box of the written level-0 chunks."""

    if not level0_written_chunks:
        return
    bounds = [
        chunk_bounds(chunk, chunk_shape_zyx=tuple(arrays[0].chunks), array_shape_zyx=tuple(arrays[0].shape))
        for chunk in level0_written_chunks
    ]
    starts = [min(start[axis] for start, _ in bounds) for axis in range(3)]
    stops = [max(stop[axis] for _, stop in bounds) for axis in range(3)]
    root = Path(arrays[0].path).parent
    for level in range(1, len(arrays)):
        starts = [value // 2 for value in starts]
        stops = [(value + 1) // 2 for value in stops]
        chunks = arrays[level].chunks
        write_pyramid_level(
            root,
            level,
            threads=max(1, workers),
            chunk_range=(
                [start // size for start, size in zip(starts, chunks)],
                [-(-stop // size) for stop, size in zip(stops, chunks)],
            ),
        )


class NativePatchDataset(Dataset):
    """Lazy, spawn-safe reader for planned native ZYX patches."""

    def __init__(
        self,
        *,
        tifxyz_dir: Path,
        volume_path: str,
        resolution: str,
        patches: Sequence[PatchSpec],
        patch_size_zyx: tuple[int, int, int],
        config,
        cache_dir=None,
        cache_max_gb=None,
    ) -> None:
        self.tifxyz_dir = Path(tifxyz_dir)
        self.volume_path = str(volume_path)
        self.resolution = str(resolution)
        self.patches = tuple(patches)
        self.patch_size_zyx = tuple(int(value) for value in patch_size_zyx)
        self.mode = str(config.data.mode)
        self.normalization = config.data.normalization
        self.cache_dir = cache_dir
        self.cache_max_gb = cache_max_gb
        (
            self.flat_grid_stride,
            self.native_coordinate_scale,
            self.coarse_native_pad,
        ) = native_tifxyz_pyramid_params(int(self.resolution))
        self._volume = None
        self._tifxyz = None
        self._coarse_positions = None
        self._coarse_valid = None
        self._coarse_index = None

    def __len__(self) -> int:
        return len(self.patches)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_volume"] = None
        state["_tifxyz"] = None
        state["_coarse_positions"] = None
        state["_coarse_valid"] = None
        state["_coarse_index"] = None
        return state

    def _ensure_volume(self):
        if self._volume is None:
            self._volume = _open_shared_volume(
                self.volume_path,
                self.resolution,
                cache_dir=self.cache_dir,
                cache_max_gb=self.cache_max_gb,
            )
        return self._volume

    def _ensure_tifxyz(self):
        if self._tifxyz is None:
            self._tifxyz = tifxyz.read(self.tifxyz_dir, mask=False)
        return self._tifxyz

    def _ensure_coarse_positions(self):
        if self._coarse_positions is None or self._coarse_valid is None:
            surface = self._ensure_tifxyz()
            self._coarse_positions = surface.xyz[..., ::-1]
            self._coarse_valid = surface.valid
        return self._coarse_positions, self._coarse_valid

    def _ensure_coarse_index(self):
        if self._coarse_index is None:
            positions, valid = self._ensure_coarse_positions()
            self._coarse_index = StoredResolutionIndex(
                positions, valid, native_coordinate_scale=self.native_coordinate_scale
            )
        return self._coarse_index

    def _surface_mask(self, bbox_zyx) -> np.ndarray:
        coarse_positions, coarse_valid = self._ensure_coarse_positions()
        selection = select_flat_pixels_via_stored_resolution(
            self._ensure_tifxyz(),
            bbox_zyx,
            coarse_native_pad=self.coarse_native_pad,
            coarse_positions_zyx=coarse_positions,
            coarse_valid=coarse_valid,
            native_coordinate_scale=self.native_coordinate_scale,
            flat_grid_stride=self.flat_grid_stride,
            required=False,
            coarse_index=self._ensure_coarse_index(),
        )
        if selection is None:
            return np.zeros(self.patch_size_zyx, dtype=np.float32)
        _, positions, valid = selection
        return project_surface_distance(
            positions,
            valid,
            bbox_zyx,
            max_distance_voxels=(
                SURFACE_MASK_MAX_DISTANCE_LEVEL0_VOXELS
                / float(self.flat_grid_stride)
            ),
        )

    def _bbox(self, patch: PatchSpec) -> tuple[int, ...]:
        starts = (int(patch.z0), int(patch.y0), int(patch.x0))
        stops = tuple(
            starts[axis] + self.patch_size_zyx[axis] for axis in range(3)
        )
        return (*starts, *stops)

    def __getitem__(self, index: int):
        bbox = self._bbox(self.patches[int(index)])
        crop, valid_slices = read_bbox_with_padding(
            self._ensure_volume(), bbox, fill_value=0
        )
        return self._sample(bbox, crop, valid_slices)

    def __getitems__(self, indices: Sequence[int]):
        """Share remote chunk reads across the batch using vc_reader."""
        if not is_url_like(self.volume_path):
            return [self[index] for index in indices]
        if not indices:
            return []
        bboxes = [self._bbox(self.patches[int(index)]) for index in indices]
        crops = read_bboxes_with_padding(self._ensure_volume(), bboxes, fill_value=0)
        return [
            self._sample(bbox, crop, valid_slices)
            for bbox, (crop, valid_slices) in zip(bboxes, crops)
        ]

    def _sample(self, bbox, crop: np.ndarray, valid_slices):
        starts = bbox[:3]
        crop = crop.astype(np.float32, copy=False)
        if valid_slices is not None:
            crop[valid_slices] = normalize_image(
                crop[valid_slices], self.normalization
            )
        channels = [crop]
        if self.mode == "full_3d_single_wrap":
            channels.append(self._surface_mask(bbox))
        image = torch.from_numpy(
            np.ascontiguousarray(np.stack(channels, axis=0))
        ).float()
        return image, torch.tensor(starts, dtype=torch.int64)


def select_native_inference_weights(
    payload: Mapping[str, Any], *, source: str | Path = "<memory>"
) -> tuple[str, Mapping[str, Any]]:
    """Choose native inference weights using EMA-then-model priority."""

    for name in ("ema_model", "model"):
        state = payload.get(name)
        if isinstance(state, Mapping):
            return name, state
    raise ValueError(f"Checkpoint {str(source)!r} is missing model weights")


def _load_native_model(payload, config, args) -> NativeModelBundle:
    """Build a native target model from checkpoint configuration and weights."""

    _, state = select_native_inference_weights(
        payload, source=args.checkpoint
    )
    base_model = make_model(config)
    load_model_state(base_model, state)
    model = TargetModel(
        base_model.eval(),
        input_pad_depth_to=config.model.input_pad_depth_to,
    ).eval()
    model, device = prepare_model_for_inference(
        model,
        gpu_ids=args.gpu_ids,
        device_type=args.device,
        compile_model=bool(args.compile_model),
        compile_mode=str(args.compile_mode),
    )
    return NativeModelBundle(
        model=model,
        device=device,
        amp_dtype=resolve_amp_dtype(args.amp_dtype, payload, args.checkpoint),
    )


def run_native_inference(
    *,
    args,
    bundle: NativeModelBundle,
    dataset,
    plan: NativePlan,
    output,
    importance_map: np.ndarray,
    target_chunks: Iterable[ChunkId] | None = None,
    on_flush: Callable[[ChunkId, np.ndarray], None] | None = None,
) -> None:
    """Execute native patch loading, prediction, and chunk accumulation.

    ``target_chunks`` restricts writing to a subset of the plan's chunks (a resumed run);
    every such chunk keeps its planned contribution count, so the dataset must hold every
    planned patch that overlaps it.
    """

    effective_batch_size = _effective_batch_size(args)
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": effective_batch_size,
        "shuffle": False,
        "num_workers": int(args.num_workers),
        "pin_memory": bundle.device.type == "cuda",
        "drop_last": False,
    }
    if int(args.num_workers) > 0:
        loader_kwargs.update(
            persistent_workers=True,
            prefetch_factor=int(args.prefetch_factor),
            multiprocessing_context="spawn",
        )
    loader = DataLoader(**loader_kwargs)
    targets = set(plan.target_chunks if target_chunks is None else target_chunks)
    accumulator = ChunkAccumulator3D(
        output=output,
        target_chunks=targets,
        contribution_counts={
            chunk: plan.contribution_counts[chunk] for chunk in targets
        },
        chunk_shape_zyx=plan.chunk_shape_zyx,
        on_flush=on_flush,
    )
    autocast = (
        torch.autocast(
            device_type="cuda", enabled=True, dtype=bundle.amp_dtype
        )
        if bundle.device.type == "cuda"
        else nullcontext()
    )
    variants = tta_variants(bool(args.tta))
    with torch.inference_mode(), autocast:
        for images, metadata in loader:
            # Only CUDA gets non_blocking: on torch 2.11/2.12 an MPS copy can
            # read this host batch after it is freed (pytorch/pytorch#189690).
            images = images.to(
                bundle.device, non_blocking=bundle.device.type == "cuda"
            )
            probabilities = predict_batch(
                bundle.model,
                images,
                variants=variants,
                tta_batch_size=args.tta_batch_size,
                patch_size_zyx=plan.patch_size_zyx,
            )
            probability_values = probabilities[:, 0].cpu().numpy()
            metadata_values = metadata.cpu().numpy()
            for index in range(probability_values.shape[0]):
                accumulator.add_patch(
                    patch_start_zyx=tuple(
                        int(value) for value in metadata_values[index]
                    ),
                    probabilities=probability_values[index],
                    weights=importance_map,
                )
    accumulator.flush_remaining()


def _open_shared_volume(
    path: str,
    resolution: str,
    *,
    cache_dir,
    cache_max_gb,
):
    return open_volume(
        path,
        int(resolution),
        cache_dir=cache_dir,
        cache_max_gb=cache_max_gb,
        root_array_is_requested_level=True,
    )


def _load_checkpoint_config(checkpoint_path: Path):
    payload = load_checkpoint(checkpoint_path)
    return payload, config_from_checkpoint(payload, source=checkpoint_path)


def _plan_from_args(args):
    payload, config = _load_checkpoint_config(args.checkpoint)
    if config.data.mode not in {"full_3d", "full_3d_single_wrap"}:
        raise ValueError(
            "infer_full3d_tifxyz requires mode 'full_3d' or "
            f"'full_3d_single_wrap', got {config.data.mode!r}"
        )
    downsample_factor = native_volume_downsample_factor(int(args.resolution))
    volume_path = read_volume_source(args.tifxyz_dir)
    volume = _open_shared_volume(
        volume_path,
        args.resolution,
        cache_dir=args.cache_dir,
        cache_max_gb=args.cache_max_gb,
    )
    shape = tuple(int(value) for value in volume.shape)
    chunks = tuple(int(value) for value in (volume.chunks or volume.shape))
    if len(shape) != 3 or len(chunks) != 3:
        raise ValueError(f"Expected a 3D ZYX input array, got shape={shape}, chunks={chunks}")
    scale = 1.0 / float(downsample_factor)
    x, y, z, valid = read_tifxyz_points(
        args.tifxyz_dir, native_coordinate_scale=scale
    )
    plan = build_native_plan(
        volume_path=volume_path,
        array_shape_zyx=shape,
        chunk_shape_zyx=chunks,
        x=x,
        y=y,
        z=z,
        valid=valid,
        patch_size_zyx=config.model.crop_size,
        overlap=args.overlap,
        chunk_halo=args.chunk_halo,
        write_region=args.write_region,
        max_target_chunks=args.max_target_chunks,
    )
    return plan, payload, config


def summarize_plan(plan: NativePlan) -> None:
    """Log the volume, chunk, stride, and inference-patch plan counts."""

    LOGGER.info("Input volume: %s", plan.volume_path)
    LOGGER.info("Input shape=%s chunks=%s", plan.array_shape_zyx, plan.chunk_shape_zyx)
    LOGGER.info(
        "Patch size=%s stride=%s occupied_chunks=%d expanded_chunks=%d "
        "target_chunks=%d inference_patches=%d",
        plan.patch_size_zyx,
        plan.stride_zyx,
        len(plan.occupied_chunks),
        len(plan.expanded_chunks),
        len(plan.target_chunks),
        len(plan.patches),
    )


def _effective_batch_size(args) -> int:
    return int(args.batch_size) * max(1, len(args.gpu_ids))


# Arguments that cannot change a single output value. Every other argument, including any
# added later, is part of the resume fingerprint, so a changed setting refuses to resume.
RESUME_EXECUTION_ONLY_ARGS = frozenset(
    {
        "output_zarr",
        "overwrite",
        "resume",
        "plan_only",
        "num_workers",
        "prefetch_factor",
        "downsample_workers",
        "cache_dir",
        "cache_max_gb",
        "log_level",
    }
)


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _without_credentials(source: str) -> str:
    """``source`` without URL userinfo, query or fragment, which can hold access tokens."""

    if not is_url_like(source):
        return source
    parsed = urlparse(source)
    return parsed._replace(
        netloc=parsed.netloc.rpartition("@")[2], query="", fragment=""
    ).geturl()


def resume_fingerprint(args, plan: NativePlan) -> dict[str, dict[str, Any]]:
    """Inputs (by content), output-defining settings, and the plan of a native run."""

    settings = {
        name: _json_value(value)
        for name, value in sorted(vars(args).items())
        if name not in RESUME_EXECUTION_ONLY_ARGS
        and name not in {"checkpoint", "tifxyz_dir"}
    }
    volume = _open_shared_volume(
        plan.volume_path,
        args.resolution,
        cache_dir=args.cache_dir,
        cache_max_gb=args.cache_max_gb,
    )
    # The CT volume is too large to hash. Hashing the raw input of the first, middle and
    # last planned patches detects a volume replaced at the same path, not a local edit.
    samples = sorted({0, len(plan.patches) // 2, len(plan.patches) - 1})
    sample_digests = []
    for index in samples:
        patch = plan.patches[index]
        starts = (patch.z0, patch.y0, patch.x0)
        stops = tuple(start + size for start, size in zip(starts, plan.patch_size_zyx))
        crop, _ = read_bbox_with_padding(volume, (*starts, *stops), fill_value=0)
        sample_digests.append(
            resume_journal.sha256_bytes(np.ascontiguousarray(crop).tobytes())
        )
    return {
        "inputs": {
            "checkpoint_sha256": resume_journal.sha256_file(Path(args.checkpoint)),
            "tifxyz_sha256": {
                name: resume_journal.sha256_file(path)
                for name in ("x.tif", "y.tif", "z.tif", "meta.json")
                if (path := Path(args.tifxyz_dir) / name).is_file()
            },
            "volume_path": _without_credentials(plan.volume_path),
            "volume_dtype": str(np.dtype(volume.dtype)),
            "volume_sample_sha256": resume_journal.canonical_digest(sample_digests),
        },
        "settings": settings,
        "plan": {
            "array_shape_zyx": list(plan.array_shape_zyx),
            "chunk_shape_zyx": list(plan.chunk_shape_zyx),
            "patch_size_zyx": list(plan.patch_size_zyx),
            "stride_zyx": list(plan.stride_zyx),
            "target_chunks": len(plan.target_chunks),
            "target_chunks_sha256": resume_journal.canonical_digest(
                [[c.z, c.y, c.x] for c in sorted(plan.target_chunks)]
            ),
            "patches": len(plan.patches),
            "patches_sha256": resume_journal.canonical_digest(
                [[p.z0, p.y0, p.x0] for p in plan.patches]
            ),
        },
    }


def _runtime_record(bundle: NativeModelBundle, gpu_ids) -> dict[str, Any]:
    """Everything outside the arguments that can change a predicted value."""

    device = bundle.device
    if device.type == "cuda":
        accelerator = ", ".join(
            torch.cuda.get_device_name(gpu) for gpu in (gpu_ids or [device])
        )
    else:
        accelerator = platform.processor() or platform.machine()
    try:
        vc_reader_version = importlib.metadata.version("vc_reader")
    except importlib.metadata.PackageNotFoundError:
        vc_reader_version = None
    # The inference code itself, one entry per source file, so a refusal names the file.
    package = Path(__file__).resolve().parents[2]  # .../vesuvius
    code = {}
    for subpackage in ("ink_detection", "models"):
        code.update(
            {
                f"code:{subpackage}/{name}": digest
                for name, digest in resume_journal.sha256_tree(
                    package / subpackage
                ).items()
                if name.endswith(".py")
            }
        )
    return {
        **code,
        "device": str(device.type),
        "amp_dtype": str(bundle.amp_dtype),
        "accelerator": accelerator,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "numpy": np.__version__,
        "vc_reader": vc_reader_version,
    }


def open_output_zarr(
    output_path: Path,
    *,
    shape_zyx: tuple[int, int, int],
    chunks_zyx: tuple[int, int, int],
    levels: int = DEFAULT_LEVELS,
):
    """Open an existing prediction pyramid for writing, checking its geometry."""

    arrays = []
    for level, shape in enumerate(pyramid_shapes(shape_zyx, levels)):
        array = ZarrWriter.open(Path(output_path) / str(level), skip_empty=True)
        chunks = tuple(min(chunks_zyx[axis], shape[axis]) for axis in range(3))
        if tuple(array.shape) != tuple(shape) or tuple(array.chunks) != chunks:
            raise resume_journal.ResumeRefused(
                f"{output_path} level {level} has shape {array.shape} chunks "
                f"{array.chunks}; this run needs shape {shape} chunks {chunks}"
            )
        arrays.append(array)
    return arrays


def _chunk_digest(encoded: np.ndarray) -> str:
    return resume_journal.sha256_bytes(np.ascontiguousarray(encoded).tobytes())


def verify_journalled_chunks(
    level0, plan: NativePlan, journalled: Mapping[tuple[int, int, int], str]
) -> tuple[set[ChunkId], set[ChunkId]]:
    """Split journalled target chunks into (verified, damaged) by re-hashing stored data."""

    verified, damaged = set(), set()
    for key, digest in journalled.items():
        chunk = ChunkId(*key)
        if chunk not in plan.target_chunks:
            continue
        starts, stops = chunk_bounds(
            chunk,
            chunk_shape_zyx=plan.chunk_shape_zyx,
            array_shape_zyx=plan.array_shape_zyx,
        )
        try:
            stored = level0[
                starts[0] : stops[0], starts[1] : stops[1], starts[2] : stops[2]
            ]
            ok = _chunk_digest(np.asarray(stored, dtype=np.uint8)) == digest
        except Exception as exc:  # an unreadable chunk is recomputed, never trusted
            LOGGER.warning("Resume: chunk %s is unreadable (%s)", key, exc)
            ok = False
        (verified if ok else damaged).add(chunk)
    return verified, damaged


def resume_patch_subset(
    plan: NativePlan, remaining: set[ChunkId], effective_batch_size: int
) -> list[PatchSpec]:
    """Planned patches needed for ``remaining`` chunks, in whole original batches.

    Keeping the original batch boundaries means every recomputed patch is predicted in
    the same batch, and every remaining chunk receives the same contributions in the same
    order, as in an uninterrupted run.
    """

    if not remaining:
        return []
    size = max(1, int(effective_batch_size))
    subset = []
    for start in range(0, len(plan.patches), size):
        batch = plan.patches[start : start + size]
        if any(
            chunk in remaining
            for patch in batch
            for chunk in chunks_overlapping_box(
                (patch.z0, patch.y0, patch.x0),
                tuple(
                    origin + extent
                    for origin, extent in zip(
                        (patch.z0, patch.y0, patch.x0), plan.patch_size_zyx
                    )
                ),
                chunk_shape_zyx=plan.chunk_shape_zyx,
                array_shape_zyx=plan.array_shape_zyx,
            )
        ):
            subset.extend(batch)
    return subset


def _refuse_on_fingerprint_change(header, fingerprint, output_path) -> None:
    if header.get("format") != resume_journal.JOURNAL_FORMAT:
        raise resume_journal.ResumeRefused(
            f"{output_path}: unsupported resume journal format {header.get('format')!r}"
        )
    differences = []
    for section in ("inputs", "settings", "plan"):
        recorded = header.get(section)
        differences += [
            f"{section}.{line}"
            for line in resume_journal.describe_differences(
                recorded if isinstance(recorded, dict) else {}, fingerprint[section]
            )
        ]
    if differences:
        raise resume_journal.ResumeRefused(
            f"Refusing to resume {output_path}: it was made with different inputs or "
            "settings. Nothing was changed. Differences (recorded -> requested):\n  "
            + "\n  ".join(differences)
            + "\nRerun with the original command, or use --overwrite to start again."
        )


def _run_patches(args, bundle, config, plan, output, patches, targets, on_flush):
    dataset = NativePatchDataset(
        tifxyz_dir=args.tifxyz_dir,
        volume_path=plan.volume_path,
        resolution=args.resolution,
        patches=tuple(patches),
        patch_size_zyx=plan.patch_size_zyx,
        config=config,
        cache_dir=args.cache_dir,
        cache_max_gb=args.cache_max_gb,
    )
    run_native_inference(
        args=args,
        bundle=bundle,
        dataset=dataset,
        plan=plan,
        output=output,
        importance_map=create_importance_map(
            plan.patch_size_zyx, mode=args.blend_mode
        ),
        target_chunks=targets,
        on_flush=on_flush,
    )


def _resume_lock_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.name + ".resume.lock")


def _refuse_unless_empty(output_path: Path, journal_path: Path) -> None:
    """Allow restarting an output whose journal header is unreadable only if it is empty."""

    if not journal_path.exists():
        raise resume_journal.ResumeRefused(
            f"Refusing to resume {output_path}: it has no resume journal (it was not "
            "started with --resume). Nothing was changed. Use --overwrite to replace it."
        )
    lines = [line for line in journal_path.read_bytes().splitlines() if line.strip()]
    try:
        level0 = output_path / "0"
        stored = ZarrWriter.open(level0).stored_chunks() if level0.exists() else []
    except Exception:  # an unreadable level 0 cannot be proven empty
        stored = [None]
    if len(lines) > 1 or stored:
        raise resume_journal.ResumeRefused(
            f"Refusing to resume {output_path}: its resume journal header is unreadable "
            "but the output already holds predictions. Nothing was changed. Inspect "
            f"{journal_path}, or use --overwrite to replace the output."
        )
    # The header is written before any chunk is computed, so a lone unreadable header
    # with an empty level 0 means the previous run stopped before predicting anything.
    LOGGER.info("Resume: %s holds no predictions yet; starting it again", output_path)


def run_resumable(args, plan: NativePlan, payload, config) -> int:
    """Start or continue a journalled run of ``plan`` into ``args.output_zarr``."""

    output_path = Path(args.output_zarr)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with resume_journal.exclusive_lock(_resume_lock_path(output_path)):
        return _run_resumable_locked(args, plan, payload, config, output_path)


def _run_resumable_locked(args, plan, payload, config, output_path: Path) -> int:
    journal_path = output_path / resume_journal.JOURNAL_NAME
    fingerprint = resume_fingerprint(args, plan)
    state = resume_journal.read_journal(journal_path)

    if output_path.exists() and state.header is None:
        _refuse_unless_empty(output_path, journal_path)

    if state.header is None:
        bundle = _load_native_model(payload, config, args)
        # An output published without its journal would be refused as a plain run's.
        staging = Path(
            tempfile.mkdtemp(prefix=f".{output_path.name}.", dir=output_path.parent)
        )
        try:
            staged = staging / output_path.name
            create_output_zarr(
                staged,
                shape_zyx=plan.array_shape_zyx,
                chunks_zyx=plan.chunk_shape_zyx,
            )
            resume_journal.JournalWriter.create(
                staged / resume_journal.JOURNAL_NAME,
                {
                    "format": resume_journal.JOURNAL_FORMAT,
                    **fingerprint,
                    "runtime": _runtime_record(bundle, args.gpu_ids),
                },
            ).close()
            if output_path.exists():
                shutil.rmtree(output_path)
            staged.rename(output_path)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        arrays = open_output_zarr(
            output_path,
            shape_zyx=plan.array_shape_zyx,
            chunks_zyx=plan.chunk_shape_zyx,
        )
        writer = resume_journal.JournalWriter(journal_path)
        remaining = set(plan.target_chunks)
        patches = list(plan.patches)
        LOGGER.info("Resume journal started: %s", journal_path)
    else:
        _refuse_on_fingerprint_change(state.header, fingerprint, output_path)
        arrays = open_output_zarr(
            output_path,
            shape_zyx=plan.array_shape_zyx,
            chunks_zyx=plan.chunk_shape_zyx,
        )
        verified, damaged = verify_journalled_chunks(arrays[0], plan, state.chunks)
        remaining = set(plan.target_chunks) - verified
        stored = {ChunkId(*key) for key in arrays[0].stored_chunks()}
        unjournalled = (stored & remaining) - damaged
        patches = resume_patch_subset(plan, remaining, _effective_batch_size(args))
        LOGGER.info(
            "Resume: %d/%d chunks verified, %d damaged, %d written but not journalled, "
            "%d torn journal lines; recomputing %d chunks from %d of %d patches",
            len(verified),
            len(plan.target_chunks),
            len(damaged),
            len(unjournalled),
            state.torn_lines,
            len(remaining),
            len(patches),
            len(plan.patches),
        )
        if not remaining:
            LOGGER.info(
                "Resume: every level-0 chunk of %s is verified; re-deriving the lower "
                "levels from it",
                output_path,
            )
        else:
            bundle = _load_native_model(payload, config, args)
            runtime = _runtime_record(bundle, args.gpu_ids)
            recorded = state.header.get("runtime")
            changes = resume_journal.describe_differences(
                recorded if isinstance(recorded, dict) else {}, runtime
            )
            if changes:
                raise resume_journal.ResumeRefused(
                    f"Refusing to resume {output_path}: the software or hardware changed "
                    "since it was started, so new chunks could differ from the existing "
                    "ones. Nothing was changed. Differences (recorded -> now):\n  "
                    + "\n  ".join(changes)
                    + "\nRestore the original environment, or use --overwrite to start again."
                )
        # Unverified level-0 chunks are rewritten whole, and the lower levels (not
        # journalled) are always rebuilt from the verified level 0. A skip-empty write of
        # an all-zero chunk discards any stored key, so no stale chunk can survive either.
        writer = resume_journal.JournalWriter(journal_path)

    try:
        if remaining:
            _run_patches(
                args,
                bundle,
                config,
                plan,
                arrays[0],
                patches,
                remaining,
                lambda chunk, encoded: writer.chunk(
                    (chunk.z, chunk.y, chunk.x), _chunk_digest(encoded)
                ),
            )
        build_downsample_levels(
            arrays,
            level0_written_chunks=set(plan.target_chunks),
            workers=args.downsample_workers,
        )
        writer.levels_done()
    finally:
        writer.close()
    return 0


def run_command(args) -> int:
    """Plan occupied work, then execute model and output lifecycles."""

    plan, payload, config = _plan_from_args(args)
    summarize_plan(plan)
    if args.plan_only:
        return 0
    if getattr(args, "resume", False):
        return run_resumable(args, plan, payload, config)
    bundle = _load_native_model(payload, config, args)
    output_path = Path(args.output_zarr)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # The existence check must be under the lock, or a resumable run started after it
    # could be deleted.
    with resume_journal.exclusive_lock(_resume_lock_path(output_path)):
        arrays = create_output_zarr(
            output_path,
            shape_zyx=plan.array_shape_zyx,
            chunks_zyx=plan.chunk_shape_zyx,
            overwrite=args.overwrite,
        )
    _run_patches(
        args, bundle, config, plan, arrays[0], plan.patches, None, None
    )
    build_downsample_levels(
        arrays,
        level0_written_chunks=set(plan.target_chunks),
        workers=args.downsample_workers,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the native full-3D inference command."""

    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper()),
        format="[%(asctime)s] %(levelname)s %(message)s",
    )
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    try:
        return run_command(args)
    except resume_journal.ResumeRefused as exc:
        LOGGER.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
