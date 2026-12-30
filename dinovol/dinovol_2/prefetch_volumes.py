"""Fill DINOVOL's volume cache ahead of training, in the layout training reads.

Runs the steps described in the DINOVOL README ("prefetch the configured volume
levels"):

1. Every configured occupancy level (``data.dataset.occupancy_level``) of every
   selected volume is cached first, unfiltered.
2. The training-level volume stores (and, with ``--labels`` / ``--scope labels``,
   the surface / fiber label stores of each dataset) are then selected against
   those cached occupancy levels, read in bounded z-slabs, and fetched:

   * A training chunk is selected when the coarse occupancy cells it covers
     (with a one-coarse-voxel margin, ``--mask-padding``) hold any nonzero
     value.  A skipped chunk is never recorded as absent, so training can still
     fetch it when the coarse mask missed a fine feature.
   * Label stores follow the occupancy mask of their volume.  The mask level is
     the volume-pyramid level whose voxel grid matches the store's array
     (``volume_scale + surface_level`` for surface predictions,
     ``volume_scale + log2(fiber_factor)`` for fiber predictions).
   * Configs without an occupancy level (or ``--no-mask-filter``) fetch every
     chunk position of the training levels.

Downloads go through ``vc_reader``'s ``prefill_chunks`` with a configurable
connection limit (``--connections``) and batch size (``--batch-chunks``).
Progress counts planned chunk positions, including cache hits and cached
absent-chunk markers; GET and byte counters refer to the current level.
Interrupting and rerunning the same command resumes: chunks already in the cache
are reused.

``--compress-cache`` stores new 3D uint8/uint16 caches with vc_reader's
lossless ``vc-delta3d`` codec (training reads them automatically).  Existing
stores keep their recorded codec; the option never converts an existing store.

``--dry-run`` reads metadata only, reports unfiltered chunk counts and dense
sizes, and writes nothing to the cache.

Direct execution from this directory also works::

    python prefetch_volumes.py --config configs/pretrain_8_9um_heads32768.json \\
        --connections 32 --compress-cache

It imports the checkout this file belongs to even when another copy of the
package is installed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

# Direct execution (``python dinovol_2/prefetch_volumes.py``) puts dinovol_2/,
# not the checkout root, on sys.path: make ``dinovol_2`` and its sibling
# ``vc_reader`` resolve to this checkout.
if __package__ in (None, ""):
    _CHECKOUT_ROOT = Path(__file__).resolve().parents[1]
    if str(_CHECKOUT_ROOT) not in sys.path:
        sys.path.insert(0, str(_CHECKOUT_ROOT))

from dinovol_2.dataset.volume_reader import open_volume
from vc_reader._reader import CacheCancellation

__all__ = [
    "LevelSource",
    "LevelPlan",
    "LogProgress",
    "PrefetchError",
    "PrefetchCancelled",
    "configured_levels",
    "staged_sources",
    "inspect_level",
    "select_mask_chunks",
    "prefetch_level",
    "main",
]

SCOPES = ("all", "occupancy", "training", "labels")
REMOTE_PREFIXES = ("s3://", "http://", "https://")
DEFAULT_BATCH_CHUNKS = 512
DEFAULT_CONNECTIONS = 16
DEFAULT_LOG_INTERVAL = 30.0
DEFAULT_MASK_PADDING = 1
DEFAULT_SLAB_BYTES = 64 << 20


class PrefetchError(RuntimeError):
    """A prefetch could not finish (a chunk failed to download or be written)."""


class PrefetchCancelled(PrefetchError):
    """A prefetch was interrupted before it completed; finished chunks stay cached."""


# --------------------------------------------------------------------------- #
# Sources


@dataclass(frozen=True)
class LevelSource:
    """One remote array level to cache and the occupancy mask that selects its chunks.

    ``path``/``level`` name the array to fetch.  ``mask_path``/``mask_level``
    name the occupancy mask that decides which chunk positions to fetch:
    ``mask_path`` is a configured volume URL and ``mask_level`` is the volume
    pyramid level whose voxel grid matches this store's array.  A training
    volume store is masked by the coarse occupancy level of the same volume; a
    surface or fiber label store is masked the same way (by its volume).
    """

    path: str
    level: int
    mask_path: str | None = None
    mask_level: int | None = None
    cache_dir: str | None = None
    sample_id: str = ""
    kind: str = "volume"  # "occupancy", "volume" or "label"
    label: str = ""  # "", "surface", "presence", "nx", "ny"
    auth: Any = None
    s3_storage_options: Any = None

    @property
    def description(self) -> str:
        if self.kind == "label" and self.label:
            return f"{self.sample_id} {self.label} L{self.level}"
        return f"{self.sample_id} L{self.level}"

    def open(
        self,
        *,
        cache_writes: bool = True,
        offline: bool = False,
        compress_cache: bool = True,
        connections: int = 1,
        threads: int = 1,
    ):
        """Open this array level through vc_reader with the configured cache."""
        return open_volume(
            self.path,
            self.level,
            self.auth,
            self.s3_storage_options,
            cache_dir=self.cache_dir,
            connections=connections,
            cache_writes=cache_writes,
            compress_cache=compress_cache,
            offline=offline,
            threads=threads,
        )


def _is_remote(path: Any) -> bool:
    return isinstance(path, str) and path.startswith(REMOTE_PREFIXES)


def _dataset_config(config: dict) -> dict:
    """The ``data.dataset`` mapping from a training config, or a dataset mapping itself."""
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    data = config.get("data")
    if isinstance(data, dict) and isinstance(data.get("dataset"), dict):
        return data["dataset"]
    if isinstance(config.get("dataset"), dict):
        return config["dataset"]
    if isinstance(config.get("datasets"), list):
        return config
    raise ValueError("config has no data.dataset mapping")


def _level_shift(factor: int) -> int:
    """log2 of a positive power-of-two factor."""
    if factor < 1:
        raise ValueError(f"factor must be positive, got {factor}")
    shift = int(factor).bit_length() - 1
    if (1 << shift) != int(factor):
        raise ValueError(f"factor must be a power of two, got {factor}")
    return shift


def configured_levels(
    config: dict,
    *,
    scope: str = "all",
    samples: Sequence[str] | None = None,
    cache_dir: str | None = None,
    labels: bool = False,
) -> list[LevelSource]:
    """The remote array levels the config uses, deduplicated and in prefetch order.

    Order: occupancy levels of every selected volume first, then the training
    volume stores, then (``labels=True`` or ``scope='labels'``) each dataset's
    surface and fiber label stores.  ``scope`` limits the result to
    ``occupancy`` levels, ``training`` stores, ``labels`` stores, or ``all``.
    Local (non-remote) paths are skipped: they are not downloaded.  ``samples``
    keeps only datasets with those ``sample_id`` values; an unknown id raises
    ``ValueError``.  ``cache_dir`` overrides ``data.dataset.volume_cache_dir``.
    """
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {', '.join(SCOPES)}, got {scope!r}")
    dataset_config = _dataset_config(config)
    datasets = list(dataset_config.get("datasets") or [])

    if samples is not None:
        if isinstance(samples, str):
            samples = [samples]
        selected = list(samples)
        known = {str(dataset.get("sample_id")) for dataset in datasets}
        unknown = [sample for sample in selected if sample not in known]
        if unknown:
            raise ValueError(
                f"Unknown sample id(s): {', '.join(map(str, unknown))}. "
                f"Configured: {', '.join(sorted(known))}"
            )
        wanted = set(selected)
        datasets = [dataset for dataset in datasets if str(dataset.get("sample_id")) in wanted]

    cache_root = cache_dir if cache_dir is not None else dataset_config.get("volume_cache_dir")
    occupancy_level = dataset_config.get("occupancy_level")
    occupancy_level = None if occupancy_level is None else int(occupancy_level)
    s3_storage_options = dataset_config.get("s3_storage_options")
    auth = dataset_config.get("volume_auth")

    want_occupancy = scope in ("all", "occupancy")
    want_training = scope in ("all", "training")
    want_labels = scope == "labels" or (labels and scope in ("all", "training"))

    sources: list[LevelSource] = []
    seen: set[tuple[str, int]] = set()

    def add(source: LevelSource) -> None:
        key = (source.path, source.level)
        if key in seen:
            return
        seen.add(key)
        sources.append(source)

    for dataset in datasets:
        volume_path = dataset.get("volume_path")
        if not _is_remote(volume_path):
            continue
        volume_path = str(volume_path)
        sample_id = str(dataset.get("sample_id") or volume_path)
        volume_scale = int(dataset["volume_scale"])

        if want_occupancy and occupancy_level is not None:
            add(LevelSource(
                path=volume_path, level=occupancy_level, mask_path=None, mask_level=None,
                cache_dir=cache_root, sample_id=sample_id, kind="occupancy",
                auth=auth, s3_storage_options=s3_storage_options,
            ))

        if want_training:
            add(LevelSource(
                path=volume_path, level=volume_scale, mask_path=volume_path, mask_level=volume_scale,
                cache_dir=cache_root, sample_id=sample_id, kind="volume",
                auth=auth, s3_storage_options=s3_storage_options,
            ))

        if want_labels:
            surface_path = dataset.get("surface_path")
            if _is_remote(surface_path):
                surface_level = int(dataset.get("surface_level", 0))
                add(LevelSource(
                    path=str(surface_path), level=surface_level,
                    mask_path=volume_path, mask_level=volume_scale + surface_level,
                    cache_dir=cache_root, sample_id=sample_id, kind="label", label="surface",
                    auth=auth, s3_storage_options=s3_storage_options,
                ))
            fiber_paths = (
                dataset.get("fiber_presence_path"), dataset.get("fiber_nx_path"), dataset.get("fiber_ny_path"),
            )
            if any(fiber_paths):
                if not all(_is_remote(path) for path in fiber_paths):
                    raise ValueError(
                        f"dataset {sample_id}: fiber_presence_path, fiber_nx_path and fiber_ny_path "
                        "must all be remote URLs to prefetch fiber labels"
                    )
                fiber_level = int(dataset.get("fiber_level", 0))
                fiber_factor = int(dataset.get("fiber_factor", 1))
                fiber_mask_level = volume_scale + _level_shift(fiber_factor)
                for name, path in zip(("presence", "nx", "ny"), fiber_paths):
                    add(LevelSource(
                        path=str(path), level=fiber_level,
                        mask_path=volume_path, mask_level=fiber_mask_level,
                        cache_dir=cache_root, sample_id=sample_id, kind="label", label=name,
                        auth=auth, s3_storage_options=s3_storage_options,
                    ))

    return sources


def staged_sources(
    config: dict,
    *,
    scope: str = "all",
    labels: bool = False,
    mask_filter: bool = True,
    samples: Sequence[str] | None = None,
    cache_dir: str | None = None,
) -> tuple[list[LevelSource], list[LevelSource]]:
    """Split :func:`configured_levels` into ``(coarse, fine)`` prefetch stages.

    ``coarse`` holds the occupancy levels that have to be cached first so the
    mask filter can read them; it is empty when ``mask_filter`` is false or the
    config has no occupancy level.  ``fine`` holds the stores whose chunks are
    selected against those masks (volume stores, plus label stores when
    ``labels=True`` or ``scope='labels'``).  With ``scope='training'`` the
    coarse occupancy prerequisites are kept only while filtering is enabled;
    ``scope='occupancy'`` places everything in ``coarse``.
    """
    levels = configured_levels(config, scope=scope, samples=samples, cache_dir=cache_dir, labels=labels)
    occupancy = [source for source in levels if source.kind == "occupancy"]
    stores = [source for source in levels if source.kind != "occupancy"]
    if scope == "occupancy":
        return occupancy, []
    if scope in ("training", "labels") and mask_filter:
        # These scopes leave out occupancy stores above, but their mask filter
        # still needs the coarse occupancy levels of the selected stores cached first.
        masks = {source.mask_path for source in stores}
        occupancy = [source for source in configured_levels(config, scope="occupancy", samples=samples,
                                                             cache_dir=cache_dir) if source.path in masks]
    coarse = occupancy if (scope == "all" or mask_filter) else []
    return coarse, stores


# --------------------------------------------------------------------------- #
# Plans


class LevelPlan:
    """Chunk-grid plan for one array level.

    ``source`` is the :class:`LevelSource` (or a test double with ``level``,
    ``mask_level`` and ``open``).  ``shape`` and ``chunks`` are the array's
    ZYX shape and chunk size, ``itemsize`` its bytes per voxel.  ``selected``
    is a boolean array of shape :attr:`grid` once :func:`select_mask_chunks`
    restricts the plan; until then every chunk position is planned.
    """

    def __init__(self, source: Any, shape: Sequence[int], chunks: Sequence[int], itemsize: int = 1):
        self.source = source
        self.shape = tuple(int(v) for v in shape)
        self.chunks = tuple(int(v) for v in chunks)
        if len(self.shape) != 3 or len(self.chunks) != 3:
            raise ValueError(f"expected 3-D shape and chunks, got {self.shape} and {self.chunks}")
        if any(d < 0 for d in self.shape) or any(c < 1 for c in self.chunks):
            raise ValueError(f"invalid shape {self.shape} or chunks {self.chunks}")
        self.itemsize = int(itemsize)
        self.grid = tuple((d + c - 1) // c for d, c in zip(self.shape, self.chunks))
        self.selected: np.ndarray | None = None

    @property
    def total(self) -> int:
        """All chunk positions of the array level."""
        return int(math.prod(self.grid))

    @property
    def count(self) -> int:
        """Planned chunk positions: selected ones after filtering, else all."""
        if self.selected is None:
            return self.total
        return int(self.selected.sum())

    @property
    def description(self) -> str:
        return getattr(self.source, "description", None) or f"L{getattr(self.source, 'level', '?')}"

    def dense_bytes(self) -> int:
        """Dense, uncompressed size of the level in bytes."""
        return int(math.prod(self.shape)) * self.itemsize

    def index_of(self, linear: int) -> tuple[int, int, int]:
        """Chunk-grid index of the ``linear``-th position in C order."""
        index = []
        for size in reversed(self.grid):
            index.append(linear % size)
            linear //= size
        return tuple(int(v) for v in reversed(index))  # type: ignore[return-value]

    def _positions(self) -> Iterator[tuple[int, int, int]]:
        if self.selected is None:
            return (tuple(int(v) for v in index) for index in np.ndindex(self.grid))
        return (tuple(int(v) for v in index) for index in zip(*np.nonzero(self.selected)))

    def indices(self) -> Iterator[tuple[int, int, int]]:
        """Chunk-grid indices of the planned positions, in C order."""
        return self._positions()

    def regions(self) -> Iterator[tuple[tuple[int, int, int], tuple[int, int, int]]]:
        """``(start, size)`` voxel region of each planned chunk, clipped to the array."""
        for index in self._positions():
            start = tuple(i * c for i, c in zip(index, self.chunks))
            size = tuple(min(c, d - s) for c, d, s in zip(self.chunks, self.shape, start))
            yield start, size  # type: ignore[misc]

    def __repr__(self) -> str:
        return (f"LevelPlan({self.description!r}, shape={self.shape}, chunks={self.chunks}, "
                f"count={self.count}/{self.total})")


def inspect_level(source: LevelSource | LevelPlan) -> LevelPlan:
    """Read only the array's metadata and return its unfiltered :class:`LevelPlan`.

    Opening with ``cache_writes=False`` fetches remote metadata (``.zarray``)
    through the cache when present but stores no chunks and creates no cache
    directory.
    """
    if isinstance(source, LevelPlan):
        return LevelPlan(source.source, source.shape, source.chunks, source.itemsize)
    with source.open(cache_writes=False) as array:
        shape = tuple(int(v) for v in array.shape)
        chunks = tuple(int(v) for v in array.chunks)
        dtype = getattr(array, "dtype", None)
        itemsize = int(np.dtype(dtype).itemsize) if dtype is not None else 1
    return LevelPlan(source, shape, chunks, itemsize)


def _chunk_ranges(grid_axis: int, chunk: int, dim: int, mask_length: int, factor: int, padding: int):
    """Coarse-mask cell range ``[lo, hi)`` covered by each chunk along one axis."""
    lo = np.empty(grid_axis, dtype=np.intp)
    hi = np.empty(grid_axis, dtype=np.intp)
    for i in range(grid_axis):
        low = i * chunk // factor - padding
        high = (min((i + 1) * chunk, dim) + factor - 1) // factor + padding
        low = min(max(0, low), mask_length)
        high = min(max(low, min(high, mask_length)), mask_length)
        lo[i] = low
        hi[i] = high
    return lo, hi


def select_mask_chunks(
    fine: LevelPlan,
    coarse: LevelPlan,
    *,
    padding: int = DEFAULT_MASK_PADDING,
    slab_bytes: int | None = None,
) -> LevelPlan:
    """Mark the ``fine`` chunk positions that overlap a nonzero coarse mask.

    The coarse mask is ``coarse.source``'s array, read offline from the cache
    just populated (``open(cache_writes=False, offline=True)``) in bounded
    z-slabs of about ``slab_bytes`` bytes.  A fine chunk at grid index ``i``
    (chunk size ``c``, level shape ``d``) covers coarse cells

        lo = max(0, i * c // factor - padding)
        hi = min(m, ceil(min((i + 1) * c, d) / factor) + padding)

    on each axis, where ``m`` is the coarse mask length and
    ``factor = 2 ** (coarse.source.level - fine.source.mask_level)`` is how many
    fine-grid voxels one coarse cell spans.  The chunk is selected when any
    mask value in that box is nonzero.  Chunks outside the selection are never
    written to the cache (not even as absent), so training can still fetch them.
    """
    mask_level = getattr(fine.source, "mask_level", None)
    if mask_level is None:
        mask_level = getattr(fine.source, "level")
    factor = 2 ** (int(coarse.source.level) - int(mask_level))
    if factor < 1:
        raise ValueError(
            f"mask level {coarse.source.level} is finer than {fine.description} (mask level {mask_level})"
        )
    if slab_bytes is None:
        slab_bytes = DEFAULT_SLAB_BYTES

    selected = np.zeros(fine.grid, dtype=bool)
    with coarse.source.open(cache_writes=False, offline=True) as mask_array:
        mask_shape = tuple(int(v) for v in mask_array.shape)
        dtype = getattr(mask_array, "dtype", None)
        itemsize = int(np.dtype(dtype).itemsize) if dtype is not None else 1
        if len(mask_shape) != 3:
            raise ValueError(f"coarse mask must be 3-D, got shape {mask_shape}")
        if selected.size == 0:
            fine.selected = selected
            return fine

        y_lo, y_hi = _chunk_ranges(fine.grid[1], fine.chunks[1], fine.shape[1], mask_shape[1], factor, padding)
        x_lo, x_hi = _chunk_ranges(fine.grid[2], fine.chunks[2], fine.shape[2], mask_shape[2], factor, padding)
        z_lo, z_hi = _chunk_ranges(fine.grid[0], fine.chunks[0], fine.shape[0], mask_shape[0], factor, padding)

        plane_bytes = max(1, mask_shape[1] * mask_shape[2] * itemsize)
        rows_per_slab = max(1, int(slab_bytes) // plane_bytes)
        z_rows = np.arange(fine.grid[0], dtype=np.intp)
        for z0 in range(0, mask_shape[0], rows_per_slab):
            z1 = min(mask_shape[0], z0 + rows_per_slab)
            slab = np.asarray(mask_array[z0:z1])
            if slab.size == 0:
                continue
            nonzero = slab != 0
            if not nonzero.any():
                continue
            overlapping = z_rows[(z_lo < z1) & (z_hi > z0)]
            for local_row in np.nonzero(nonzero.any(axis=(1, 2)))[0]:
                z = int(z0 + local_row)
                targets = overlapping[(z_lo[overlapping] <= z) & (z < z_hi[overlapping])]
                if targets.size == 0:
                    continue
                # Integral image of this z row over (y, x): any-nonzero query per chunk box.
                row = nonzero[int(local_row)]
                integral = np.zeros((mask_shape[1] + 1, mask_shape[2] + 1), dtype=np.int32)
                integral[1:, 1:] = row.cumsum(axis=1, dtype=np.int32).cumsum(axis=0, dtype=np.int32)
                hit = (
                    integral[np.ix_(y_hi, x_hi)]
                    - integral[np.ix_(y_lo, x_hi)]
                    - integral[np.ix_(y_hi, x_lo)]
                    + integral[np.ix_(y_lo, x_lo)]
                ) > 0
                if not hit.any():
                    continue
                for iz in targets:
                    selected[int(iz)] |= hit
    fine.selected = selected
    return fine


# --------------------------------------------------------------------------- #
# Progress and logging


def _human_bytes(count: float) -> str:
    value = float(count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024 or unit == "TiB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TiB"


def _write_log(log, line: str) -> None:
    if log is None:
        return
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log.write(f"[{stamp}] {line}\n")
    log.flush()


class LogProgress:
    """Line-oriented progress output without carriage returns or terminal escapes.

    Prints one plain line to stdout on the first update, at most once per
    ``interval`` seconds, and on completion (or when closed before completion).
    ``set_postfix(**fields)`` adds ``key=value`` pairs to later lines.  With
    ``log`` (an open text file) the same lines are appended with timestamps.
    """

    def __init__(self, total: int, desc: str = "", unit: str = "chunk", interval: float = DEFAULT_LOG_INTERVAL,
                 log=None, stream=None):
        self.total = int(total)
        self.done = 0
        self.desc = str(desc)
        self.unit = str(unit)
        self.interval = float(interval)
        self._log = log
        self._stream = stream
        self._started: float | None = None
        self._last: float | None = None
        self._postfix: dict[str, Any] = {}
        self._closed = False

    def __enter__(self) -> "LogProgress":
        return self

    def __exit__(self, *exc_info) -> bool:
        self.close()
        return False

    def set_postfix(self, **fields: Any) -> None:
        self._postfix = dict(fields)

    def format(self) -> str:
        percent = (100.0 * self.done / self.total) if self.total else 100.0
        now = time.monotonic()
        elapsed = max(0.0, now - self._started) if self._started is not None else 0.0
        parts = [f"{self.desc}: {self.done}/{self.total} {self.unit} ({percent:.1f}%)"]
        if elapsed > 0:
            rate = self.done / elapsed
            remaining = max(0, self.total - self.done)
            eta = f"{remaining / rate:.0f}s" if rate > 0 else "?"
            parts.append(f"{rate:.2f} {self.unit}/s ETA {eta}")
        for key, value in self._postfix.items():
            parts.append(f"{key}={value}")
        return " ".join(parts)

    def _emit(self) -> None:
        line = self.format()
        stream = self._stream if self._stream is not None else sys.stdout
        print(line, file=stream, flush=True)
        _write_log(self._log, line)

    def update(self, n: int = 1) -> None:
        now = time.monotonic()
        if self._started is None:
            self._started = now
        if n:
            self.done = max(0, min(self.total, self.done + int(n)))
        due = (
            self._last is None
            or (now - self._last) >= self.interval
            or self.done >= self.total
        )
        if due:
            self._last = now
            self._emit()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._last is None or self.done < self.total:
            self._emit()


def _status_name(status: Any) -> str:
    name = getattr(status, "name", None)
    if isinstance(name, str) and name:
        return name
    text = str(status)
    for candidate in ("Completed", "Cancelled", "Failed"):
        if candidate in text:
            return candidate
    value = getattr(status, "value", None)
    if isinstance(value, int):
        return {0: "Completed", 1: "Cancelled", 2: "Failed"}.get(value, text)
    return text.rsplit(".", 1)[-1]


# --------------------------------------------------------------------------- #
# Prefetching


def prefetch_level(
    plan: LevelPlan,
    *,
    connections: int = DEFAULT_CONNECTIONS,
    batch_chunks: int = DEFAULT_BATCH_CHUNKS,
    compress_cache: bool = False,
    log_interval: float = DEFAULT_LOG_INTERVAL,
    log=None,
    desc: str | None = None,
    cancel: Any = None,
) -> dict[str, int]:
    """Fetch the plan's chunk positions into the disk cache through vc_reader.

    Opens the level with ``cache_writes=True`` and calls
    ``prefill_chunks`` on consecutive batches of ``batch_chunks`` chunk-grid
    indices with at most ``connections`` requests in flight.  New 3D stores are
    written with the lossless vc-delta3d codec when ``compress_cache`` is set;
    existing stores keep their format.  Cached chunks are not requested again,
    so rerunning after an interruption resumes where it stopped.

    Returns counters for this level: ``chunks`` (planned positions resolved,
    including cache hits and absent chunks), ``GETs``, ``fetched_bytes``,
    ``data``, ``empty`` and ``errors``.  Raises :class:`PrefetchError` when
    vc_reader reports a failure (failed downloads or cache writes); chunks that
    did succeed stay cached.
    """
    total = plan.count
    stats = {"chunks": 0, "GETs": 0, "fetched_bytes": 0, "data": 0, "empty": 0, "errors": 0}
    desc = desc or plan.description
    batch_chunks = max(1, int(batch_chunks))
    connections = max(1, int(connections))

    if total == 0:
        print(f"{desc}: no chunk positions planned", flush=True)
        return stats

    if cancel is None:
        cancel = CacheCancellation()
    interrupted = False

    def on_sigint(*_):
        nonlocal interrupted
        interrupted = True
        cancel.cancel()

    with plan.source.open(cache_writes=True, compress_cache=bool(compress_cache),
                          connections=connections, threads=connections) as array:
        before = array.stats() if hasattr(array, "stats") else {}
        bytes_before = int(before.get("remote_bytes", 0)) if isinstance(before, dict) else 0
        corrupt_before = int(before.get("corrupt", 0)) if isinstance(before, dict) else 0
        with LogProgress(total=total, desc=desc, unit="chunk", interval=log_interval, log=log) as progress:
            unique = plan.indices()
            while True:
                batch = list(itertools.islice(unique, batch_chunks))
                if not batch:
                    break
                reported = 0

                def on_progress(resolved, _batch_total):
                    nonlocal reported
                    step = int(resolved) - reported
                    reported = int(resolved)
                    if step > 0:
                        progress.update(step)

                # A KeyboardInterrupt raised inside the native progress callback would
                # turn into a chunk failure: Ctrl-C cancels the prefill instead.
                previous = signal.signal(signal.SIGINT, on_sigint)
                try:
                    result = array.prefill_chunks(
                        [[int(v) for v in index] for index in batch], cancel=cancel, progress=on_progress
                    )
                finally:
                    signal.signal(signal.SIGINT, previous)

                if reported < result.resolved_chunks:
                    progress.update(result.resolved_chunks - reported)

                stats["chunks"] += int(result.resolved_chunks)
                stats["GETs"] += int(result.fetched_chunks)
                stats["data"] += int(result.data_chunks)
                stats["empty"] += int(result.empty_chunks)
                stats["errors"] += int(result.error_chunks)

                after = array.stats() if hasattr(array, "stats") else {}
                fetched_bytes = max(0, int(after.get("remote_bytes", 0)) - bytes_before) if isinstance(after, dict) else 0
                stats["fetched_bytes"] = fetched_bytes
                progress.set_postfix(GETs=stats["GETs"], fetched=_human_bytes(fetched_bytes))
                if stats["chunks"] >= total or stats["errors"]:
                    progress.update(0)

                if interrupted:
                    raise PrefetchCancelled(f"{desc}: interrupted after {stats['chunks']} chunks")
                status = _status_name(result.status)
                if (status == "Failed" or stats["errors"]
                        or (status not in ("Completed", "Cancelled") and result.message != "completed")):
                    raise PrefetchError(f"{desc}: {result.message}")
                if status == "Cancelled":
                    raise PrefetchCancelled(f"{desc}: cancelled after {stats['chunks']} chunks")
                # An undecodable source chunk reads as empty but is neither cached nor marked
                # absent; a damaged cache entry is refetched. Only the cache can tell them apart.
                if isinstance(after, dict) and int(after.get("corrupt", 0)) > corrupt_before:
                    corrupt_before = int(after["corrupt"])
                    with plan.source.open(cache_writes=False, offline=True) as cached:
                        check = cached.prefill_chunks([[int(v) for v in index] for index in batch])
                    if _status_name(check.status) != "Completed":
                        raise PrefetchError(f"{desc}: chunk did not decode: {after.get('last_corrupt_chunk', '')}")
    return stats


# --------------------------------------------------------------------------- #
# Command line


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="prefetch_volumes",
        description="Cache configured DINOVOL volume levels ahead of training.",
    )
    parser.add_argument("--config", required=True, help="DINOVOL training config JSON (uses data.dataset).")
    parser.add_argument("--scope", choices=SCOPES, default="all",
                        help="'all': occupancy + training stores; 'occupancy': coarse levels only; "
                             "'training': training stores (with coarse prerequisites when filtering); "
                             "'labels': surface/fiber label stores only. Default: all.")
    parser.add_argument("--labels", action="store_true",
                        help="Also prefetch the configured surface and fiber label stores.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Read metadata only; report unfiltered counts and dense sizes; write nothing.")
    parser.add_argument("--no-mask-filter", action="store_true",
                        help="Fetch every chunk position instead of selecting by the occupancy mask.")
    parser.add_argument("--mask-padding", type=int, default=DEFAULT_MASK_PADDING,
                        help="Extra coarse-mask cells kept on each side of a selected chunk (default: 1).")
    parser.add_argument("--connections", type=int, default=DEFAULT_CONNECTIONS,
                        help="Maximum concurrent downloads (default: 16).")
    parser.add_argument("--batch-chunks", type=int, default=DEFAULT_BATCH_CHUNKS,
                        help="Chunk positions submitted per prefill call (default: 512).")
    parser.add_argument("--compress-cache", action="store_true",
                        help="Store new caches with the lossless vc-delta3d codec (existing stores keep theirs).")
    parser.add_argument("--cache-dir", default=None,
                        help="Cache root, overriding data.dataset.volume_cache_dir (the directory above s3/).")
    parser.add_argument("--sample-id", action="append", default=None,
                        help="Prefetch only this dataset's sample_id. Repeatable.")
    parser.add_argument("--log-file", default=None,
                        help="Append plain progress lines (with timestamps) and the exit status to this file.")
    parser.add_argument("--log-interval", type=float, default=DEFAULT_LOG_INTERVAL,
                        help="Seconds between progress lines (default: 30).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset_config = _dataset_config(config)

    if args.log_file:
        Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
    log = open(args.log_file, "a", encoding="utf-8") if args.log_file else None
    status = 1
    try:
        labels = bool(args.labels or args.scope == "labels")
        mask_filter = not args.no_mask_filter
        samples = args.sample_id or None
        cache_dir = args.cache_dir
        if cache_dir is None and dataset_config.get("volume_cache_dir") is None:
            raise ValueError(
                "No cache directory: set data.dataset.volume_cache_dir in the config or pass --cache-dir"
            )
        _write_log(
            log,
            f"prefetch_volumes config={args.config} scope={args.scope} "
            f"samples={','.join(samples) if samples else 'all'} connections={args.connections} "
            f"compress_cache={bool(args.compress_cache)} mask_filter={mask_filter} "
            f"mask_padding={args.mask_padding} batch_chunks={args.batch_chunks} dry_run={bool(args.dry_run)}",
        )

        coarse_sources, fine_sources = staged_sources(
            config, scope=args.scope, labels=labels, mask_filter=mask_filter,
            samples=samples, cache_dir=cache_dir,
        )
        coarse_plans = [inspect_level(source) for source in coarse_sources]
        fine_plans = [inspect_level(source) for source in fine_sources]

        if args.dry_run:
            for plan in coarse_plans + fine_plans:
                line = (f"{plan.description}: {plan.total} chunk positions, "
                        f"dense {_human_bytes(plan.dense_bytes())}")
                print(line, flush=True)
                _write_log(log, line)
            total = sum(plan.total for plan in coarse_plans + fine_plans)
            line = f"Dry run: {total} chunk positions (metadata only; no cache written)"
            print(line, flush=True)
            _write_log(log, line)
            status = 0
            return status

        total_chunks = 0
        for plan in coarse_plans:
            stats = prefetch_level(
                plan, connections=args.connections, batch_chunks=args.batch_chunks,
                compress_cache=args.compress_cache, log_interval=args.log_interval, log=log,
            )
            total_chunks += stats["chunks"]

        coarse_by_path: dict[str, LevelPlan] = {}
        for plan in coarse_plans:
            coarse_by_path.setdefault(str(plan.source.path), plan)

        for plan in fine_plans:
            mask_plan = None
            if mask_filter and plan.source.mask_path is not None:
                mask_plan = coarse_by_path.get(str(plan.source.mask_path))
            if mask_plan is not None:
                select_mask_chunks(plan, mask_plan, padding=args.mask_padding)
                selected, positions = plan.count, plan.total
                line = (f"{plan.description}: selected {selected} / {positions} chunks; "
                        f"skipped {positions - selected}")
                print(line, flush=True)
                _write_log(log, line)
            stats = prefetch_level(
                plan, connections=args.connections, batch_chunks=args.batch_chunks,
                compress_cache=args.compress_cache, log_interval=args.log_interval, log=log,
            )
            total_chunks += stats["chunks"]

        line = f"Complete: {total_chunks} chunk positions"
        print(line, flush=True)
        _write_log(log, line)
        status = 0
        return status
    except (PrefetchCancelled, KeyboardInterrupt) as exc:
        print(f"Interrupted: {exc}", file=sys.stderr)
        _write_log(log, f"Interrupted: {exc}")
        status = 130
        return status
    except (PrefetchError, ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        _write_log(log, f"Error: {exc}")
        return 1
    finally:
        _write_log(log, f"Prefetch exited with status {status}")
        if log is not None:
            log.close()


if __name__ == "__main__":
    sys.exit(main())
