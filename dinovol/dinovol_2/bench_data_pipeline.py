"""Seeded benchmark of DINOVOL's CUDA data pipeline on the local partial volume cache.

Only data delivery is timed: no model or optimizer is built or run.  Two steps,
both run from ``dinovol/``::

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    .venv/bin/python -m dinovol_2.bench_data_pipeline --prepare
    .venv/bin/python -m dinovol_2.bench_data_pipeline --warmup 48 --batches 120 --tag run1 --profile

The default config is ``dinovol_2/configs/pretrain_8_9um_heads32768.json``;
the cache is ``<volume_cache_dir>/s3/vesuvius-challenge-open-data``.

``--prepare`` inventories the cached files locally (without reading voxels),
samples source-window origins only from complete chunk neighborhoods and rejects
empty chunk files.  Missing occupancy masks and mesh/surface/fiber label
sources are excluded from this benchmark; unlabeled object points and
cross-view token targets remain enabled.  The exact inventory, resolved
configuration, batch latencies and an optional CUDA profiler trace are written
to ``perf_results/cuda_pipeline/``, one JSON/JSON-trace per ``--tag``.

Warmup batches and profiling are excluded from the throughput numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _CHECKOUT_ROOT = Path(__file__).resolve().parents[1]
    if str(_CHECKOUT_ROOT) not in sys.path:
        sys.path.insert(0, str(_CHECKOUT_ROOT))

import torch

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "pretrain_8_9um_heads32768.json"
PUBLIC_BUCKET_PREFIX = "s3://vesuvius-challenge-open-data/"
CACHE_BUCKET_DIR = Path("s3") / "vesuvius-challenge-open-data"
OUTPUT_DIR = Path("perf_results") / "cuda_pipeline"
LABEL_KEYS = ("surface_path", "surface_level", "fiber_presence_path", "fiber_nx_path", "fiber_ny_path",
              "fiber_level", "fiber_factor", "meshes", "mesh_cache_path", "mesh_cache_dir",
              "metadata_path", "point_collections")


def _config_digest(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _load_config(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _volume_relative(volume_path: str) -> str:
    if volume_path.startswith(PUBLIC_BUCKET_PREFIX):
        return volume_path[len(PUBLIC_BUCKET_PREFIX):].strip("/")
    raise SystemExit(f"volume path is not in the public bucket: {volume_path}")


def _cache_root(dataset_config: dict) -> Path:
    root = dataset_config.get("volume_cache_dir")
    if not root:
        raise SystemExit("data.dataset.volume_cache_dir is not set")
    return Path(root) / CACHE_BUCKET_DIR


def _chunk_files(level_dir: Path) -> tuple[dict, list[tuple[int, int, int]]]:
    """Read a cached zarr level's metadata and present (non-empty) chunk indices."""
    metadata_path = level_dir / ".zarray"
    if not metadata_path.is_file():
        return {}, []
    metadata = json.loads(metadata_path.read_text())
    separator = metadata.get("dimension_separator") or "."
    pattern = re.compile(r"^\d+$")
    dotted = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
    present: list[tuple[int, int, int]] = []
    for root, _dirs, files in os.walk(level_dir):
        for name in files:
            if name.startswith(".") or name.endswith(".missing"):
                continue
            path = Path(root) / name
            if path.stat().st_size == 0:
                continue
            if separator == "/" and "." not in name and pattern.match(name):
                parts = path.relative_to(level_dir).parts
                if len(parts) == 3 and all(pattern.match(part) for part in parts):
                    present.append(tuple(int(part) for part in parts))
            elif separator != "/":
                match = dotted.match(name)
                if match:
                    present.append(tuple(int(group) for group in match.groups()))
            else:
                match = dotted.match(name)
                if match:
                    present.append(tuple(int(group) for group in match.groups()))
    return metadata, sorted(set(present))


def _inventory_volume(entry: dict, cache_root: Path, rng: random.Random, max_origins: int) -> dict:
    relative = _volume_relative(str(entry["volume_path"]))
    scale = int(entry["volume_scale"])
    level_dir = cache_root / relative / str(scale)
    metadata, present = _chunk_files(level_dir)
    info: dict[str, Any] = {
        "sample_id": entry.get("sample_id"),
        "volume_path": entry["volume_path"],
        "volume_scale": scale,
        "level_dir": str(level_dir),
        "present": bool(metadata),
    }
    if not metadata:
        return info
    shape = tuple(int(v) for v in metadata["shape"])
    chunks = tuple(int(v) for v in metadata.get("chunks", shape))
    grid = tuple((d + c - 1) // c for d, c in zip(shape, chunks))
    total = math.prod(grid)
    origins = [tuple(int(i) * c for i, c in zip(index, chunks)) for index in present]
    complete = len(present) >= total
    info.update({
        "shape": list(shape), "chunks": list(chunks), "grid": list(grid), "total_chunks": total,
        "cached_chunks": len(present), "complete": bool(complete),
        "nonzero_chunks": len(present),
    })
    # Sample complete chunk neighborhoods (chunk-aligned source origins).
    if len(origins) > max_origins:
        origins = rng.sample(origins, max_origins)
    info["origins"] = [list(origin) for origin in sorted(origins)]

    occupancy_level = entry.get("occupancy_level")
    if occupancy_level is not None:
        occ_meta, occ_present = _chunk_files(cache_root / relative / str(int(occupancy_level)))
        occ_grid = ([math.ceil(d / c) for d, c in zip(occ_meta["shape"], occ_meta.get("chunks", occ_meta["shape"]))]
                    if occ_meta else [])
        info["occupancy"] = {
            "level": int(occupancy_level), "present": bool(occ_meta), "cached_chunks": len(occ_present),
            "total_chunks": math.prod(occ_grid) if occ_grid else 0,
            "complete": bool(occ_meta) and occ_grid and len(occ_present) >= math.prod(occ_grid),
        }
    return info


def prepare(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    dataset_config = dict(config["data"]["dataset"])
    dataset_config["occupancy_level"] = dataset_config.get("occupancy_level")
    cache_root = _cache_root(dataset_config)
    rng = random.Random(args.seed)

    entries = []
    for entry in dataset_config.get("datasets", []):
        entry = dict(entry)
        if dataset_config.get("occupancy_level") is not None:
            entry.setdefault("occupancy_level", dataset_config["occupancy_level"])
        entries.append(_inventory_volume(entry, cache_root, rng, args.max_origins))

    output_dir = Path(args.out_dir) if args.out_dir else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "config": str(args.config),
        "config_digest": _config_digest(config),
        "cache_root": str(cache_root),
        "datasets": entries,
    }
    (output_dir / "inventory.json").write_text(json.dumps(inventory, indent=2))

    # The dataset config this benchmark runs: label sources are excluded, and
    # occupancy masks / object masks are dropped when the cache does not hold
    # every occupancy chunk.  Unlabeled object points and cross-view token
    # targets stay enabled.
    bench_dataset = _benchmark_dataset_config(config, entries)
    (output_dir / "resolved_dataset_config.json").write_text(json.dumps(bench_dataset, indent=2))
    usable = [e for e in entries if e.get("present") and e.get("origins")]
    print(f"inventory: {len(usable)}/{len(entries)} volumes with cached chunks -> {output_dir / 'inventory.json'}")
    for entry in entries:
        print(f"  {entry.get('sample_id')}: level {entry.get('volume_scale')} "
              f"cached {entry.get('cached_chunks', 0)}/{entry.get('total_chunks', 0)} chunks, "
              f"origins {len(entry.get('origins', []))}")
    print(f"wrote {output_dir / 'resolved_dataset_config.json'}")
    return 0


def _benchmark_dataset_config(config: dict, entries: list[dict] | None = None) -> dict:
    """Dataset config for the pipeline benchmark: no label sources, usable occupancy only."""
    dataset_config = json.loads(json.dumps(config["data"]["dataset"]))
    usable = {entry.get("sample_id"): entry for entry in (entries or [])}
    keep = []
    for entry in dataset_config.get("datasets", []):
        cleaned = {key: value for key, value in entry.items() if key not in LABEL_KEYS}
        info = usable.get(entry.get("sample_id"))
        if info is not None and not (info.get("present") and info.get("origins")):
            continue
        keep.append(cleaned)
    dataset_config["datasets"] = keep
    dataset_config["volume_cache_writes"] = False
    if dataset_config.get("occupancy_level") is not None and entries:
        occupancy_complete = all(info.get("occupancy", {}).get("complete") for info in entries
                                 if info.get("present"))
        if not occupancy_complete:
            dataset_config["occupancy_level"] = None
            dataset_config.pop("object_mask", None)
    return dataset_config


def _collate_fn(dataset, patch_size: Sequence[int], config: dict):
    from dinovol_2.methods.dino_data import build_dino_ibot_collate_fn

    mask_ratio = config.get("method", {}).get("mask_ratio_min_max", (0.1, 0.5))
    return build_dino_ibot_collate_fn({
        "global_crop_size": dataset.global_crop_size,
        "patch_size": tuple(int(v) for v in patch_size),
        "mask_ratio_min_max": tuple(float(v) for v in mask_ratio),
        "mask_sample_probability": float(config.get("method", {}).get("mask_sample_probability", 0.5)),
        "dtype": torch.float32,
    })


def run(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    output_dir = Path(args.out_dir) if args.out_dir else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for bench_data_pipeline and no CUDA device is available.")

    dataset_config = None
    resolved = output_dir / "resolved_dataset_config.json"
    if resolved.is_file():
        dataset_config = json.loads(resolved.read_text())
    if dataset_config is None:
        dataset_config = _benchmark_dataset_config(config)

    from dinovol_2.dataset.cuda_pipeline import BatchDataLoader, BatchProcessor
    from dinovol_2.dataset.ssl_zarr_dataset import SSLZarrDataset

    data_config = config.get("data", {})
    batch_size = int(args.batch_size or data_config.get("batch_size", 2))
    num_workers = int(args.num_workers if args.num_workers is not None else data_config.get("num_workers", 0))
    dataset = SSLZarrDataset(dataset_config, do_augmentations=True)
    patch_size = config.get("backbone", {}).get("patch_size", (16, 16, 16))
    processor = BatchProcessor(dataset_config, _collate_fn(dataset, patch_size, config), device=device)
    loader_kwargs: dict[str, Any] = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers)
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = int(data_config.get("prefetch_factor", 2))
        loader_kwargs["persistent_workers"] = bool(data_config.get("persistent_workers", False))
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = BatchDataLoader(dataset, device=device, processor=processor, generator=generator, **loader_kwargs)
    if num_workers > 0:  # deterministic worker seeds, matching the trainer's per-rank generator draw
        torch.manual_seed(args.seed)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    warmup, total_batches = max(0, args.warmup), max(1, args.batches)
    latencies: list[float] = []
    iterator = iter(loader)
    for index in range(warmup + total_batches):
        sync()
        start = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        sync()
        elapsed = (time.perf_counter() - start) * 1000.0
        if index >= warmup:
            latencies.append(elapsed)

    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else None
    trace_path = None
    if args.profile:
        trace_path = output_dir / f"trace-{args.tag}.json"
        activities = [torch.profiler.ProfilerActivity.CPU]
        sort_by = "self_cpu_time_total"
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
            sort_by = "self_cuda_time_total"
        with torch.profiler.profile(activities=activities) as prof:
            batch = next(iter(loader))
            sync()
        print(prof.key_averages().table(sort_by=sort_by, row_limit=15))
        try:
            prof.export_chrome_trace(str(trace_path))
        except Exception as exc:  # noqa: BLE001
            print(f"warning: could not export trace: {exc}", file=sys.stderr)
            trace_path = None

    total_seconds = sum(latencies) / 1000.0
    result = {
        "tag": args.tag,
        "created": datetime.now().isoformat(timespec="seconds"),
        "config": str(args.config),
        "config_digest": _config_digest(config),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "warmup_batches": warmup,
        "batches": len(latencies),
        "latencies_ms": latencies,
        "mean_ms": statistics.fmean(latencies),
        "median_ms": statistics.median(latencies),
        "min_ms": min(latencies),
        "max_ms": max(latencies),
        "batches_per_s": len(latencies) / total_seconds if total_seconds > 0 else None,
        "samples_per_s": (len(latencies) * batch_size) / total_seconds if total_seconds > 0 else None,
        "peak_allocated_mib": peak_mib,
        "trace": str(trace_path) if trace_path else None,
        "batch_keys": sorted(k for k in batch.keys()) if isinstance(batch, dict) else None,
    }
    result_path = output_dir / f"{args.tag}.json"
    result_path.write_text(json.dumps(result, indent=2))
    print(f"{args.tag}: {len(latencies)} batches, mean {result['mean_ms']:.2f} ms, "
          f"median {result['median_ms']:.2f} ms, min–max {result['min_ms']:.2f}–{result['max_ms']:.2f} ms, "
          f"{result['samples_per_s']:.2f} samples/s -> {result_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench_data_pipeline", description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--prepare", action="store_true", help="Inventory the local cache; write no benchmark.")
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--tag", default="run1")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-origins", type=int, default=512)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    if args.prepare:
        return prepare(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
