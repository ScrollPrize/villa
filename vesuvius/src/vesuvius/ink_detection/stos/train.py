from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import socket
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from vesuvius.ink_detection.stos.data import (
    PAPYRUS_THRESHOLD,
    PinnedCropStager,
    ScrollSpec,
    ScribbleCropDataset,
    SharedChunkStore,
    SharedVolumeSpec,
    check_labels_inside,
    collate_crops,
    load_labels,
    load_manifest,
    preload_volume_chunks,
    prepare_batch_on_device,
    try_open_raw_zarr,
)
from vesuvius.ink_detection.volume_io import open_volume
from vesuvius.ink_detection.stos.model import (
    decayed_parameters,
    ink_loss,
    load_checkpoint,
    sample_field_batch,
    save_checkpoint,
    stos,
    stos_config,
    teacher_copy,
    update_ema,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--volume", type=str, default=None)
    parser.add_argument("--labels", type=str, default=None)
    parser.add_argument("--scroll", type=str, default=None)
    parser.add_argument("--resolution", type=int, default=0)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--cache-max-gb", type=float, default=None)
    parser.add_argument("--auth-json", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--net", choices=("residual", "plain"), default="residual")
    parser.add_argument("--stem", choices=("strided", "unet"), default="strided")
    parser.add_argument("--norm", choices=("spacing", "plain"), default="spacing")
    parser.add_argument("--widths", type=int, nargs=6, default=[16, 32, 64, 128, 160, 160])
    parser.add_argument("--field-width", type=int, default=48)
    parser.add_argument("--field-stride", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--attention", type=int, default=0)
    parser.add_argument("--standardization", choices=("none", "view"), default="none")
    parser.add_argument("--ink-head", choices=("prototypes", "linear"), default="prototypes")
    parser.add_argument("--view-side", type=int, default=128)
    parser.add_argument("--max-queries", type=int, default=4096)
    parser.add_argument("--tube-radius", type=float, default=1.0)
    parser.add_argument("--papyrus-threshold", type=float, default=PAPYRUS_THRESHOLD)
    parser.add_argument("--ink-anchor-share", type=float, default=0.50)
    parser.add_argument("--ink-loss-share", type=float, default=0.50)
    parser.add_argument("--updates", type=int, default=120_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--parts", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--preload-ram", action="store_true")
    parser.add_argument("--preload-max-gb", type=float, default=None)
    parser.add_argument("--preload-threads", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--final-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup", type=int, default=5000)
    parser.add_argument("--cooldown-from", type=int, default=100_000)
    parser.add_argument("--cooldown-updates", type=int, default=20_000)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--weight-decay", type=float, default=0.04)
    parser.add_argument("--ema-momentum", type=float, default=0.994)
    parser.add_argument("--clip-norm", type=float, default=float("inf"))
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def resolve_specs(args: argparse.Namespace) -> list[ScrollSpec]:
    if args.manifest is not None:
        return load_manifest(args.manifest)
    if args.volume is None or args.labels is None:
        raise ValueError("pass either --manifest or both --volume and --labels")
    return [
        ScrollSpec(
            name=args.scroll or Path(args.volume).stem,
            volume=args.volume,
            labels=args.labels,
            scroll=args.scroll,
            resolution=args.resolution,
            cache_dir=args.cache_dir,
            cache_max_gb=args.cache_max_gb,
        )
    ]


def schedule_lr(update: int, args: argparse.Namespace) -> float:
    if args.warmup > 0 and update < args.warmup:
        return args.learning_rate * (update + 1) / args.warmup
    if args.cooldown_updates <= 0 or update < args.cooldown_from:
        return args.learning_rate
    progress = min((update - args.cooldown_from) / args.cooldown_updates, 1.0)
    return args.final_learning_rate + (args.learning_rate - args.final_learning_rate) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_optimizer(student: stos, args: argparse.Namespace, *, fused: bool = False) -> torch.optim.Optimizer:
    shrunk = decayed_parameters(student)
    shrunk_ids = {id(p) for p in shrunk}
    kept = [p for p in student.parameters() if id(p) not in shrunk_ids]
    return torch.optim.AdamW(
        [{"params": shrunk}, {"params": kept, "weight_decay": 0.0}],
        lr=args.learning_rate,
        betas=(0.9, args.beta2),
        weight_decay=args.weight_decay,
        fused=fused,
    )


def preload_shared_volumes(
    specs: list[ScrollSpec],
    args: argparse.Namespace,
    *,
    view_side: int,
    local_rank: int,
    world_size: int,
) -> tuple[list[SharedChunkStore], list[SharedVolumeSpec]]:
    stores: list[SharedChunkStore] = []
    local_specs: list[SharedVolumeSpec] | None = None
    failure: Exception | None = None
    if local_rank == 0:
        remaining_gb = args.preload_max_gb
        local_specs = []
        try:
            for spec in specs:
                t0 = time.time()
                volume = try_open_raw_zarr(spec.volume, spec.resolution)
                if volume is None:
                    volume = open_volume(
                        spec.volume,
                        spec.resolution,
                        auth_json_path=args.auth_json,
                        cache_dir=spec.cache_dir,
                        cache_max_gb=spec.cache_max_gb,
                    )
                label_set = load_labels(spec.labels, scroll=spec.scroll, tube_radius=args.tube_radius, resolution=spec.resolution)
                check_labels_inside(spec, volume.shape, label_set.points_zyx_N3)
                store = preload_volume_chunks(
                    volume,
                    label_set.points_zyx_N3,
                    view_side=view_side,
                    max_gb=remaining_gb,
                    threads=args.preload_threads,
                )
                stores.append(store)
                local_specs.append(store.spec)
                if remaining_gb is not None:
                    remaining_gb = max(0.0, remaining_gb - store.nbytes / 1e9)
                print(
                    json.dumps(
                        {
                            "preload": spec.name,
                            "chunks": int(len(store.spec.coords_K3)),
                            "gb": round(store.nbytes / 1e9, 3),
                            "seconds": round(time.time() - t0, 2),
                        }
                    ),
                    flush=True,
                )
        except BaseException as exc:
            for store in stores:
                store.close(unlink=True)
            if world_size == 1 or not isinstance(exc, Exception):
                raise
            failure = exc  # raised after the gather so peers do not wait in it
    if world_size == 1:
        assert local_specs is not None
        return stores, local_specs
    host = socket.gethostname()
    gathered: list[tuple[str, int, list[SharedVolumeSpec] | None, str | None] | None] = [None] * world_size
    dist.all_gather_object(gathered, (host, local_rank, local_specs, None if failure is None else repr(failure)))
    if failure is not None:
        raise failure
    for item in gathered:
        if item is not None and item[3] is not None:
            raise RuntimeError(f"preload failed on {item[0]!r}: {item[3]}")
    for item in gathered:
        if item is not None and item[0] == host and item[1] == 0 and item[2] is not None:
            return stores, item[2]
    raise RuntimeError(f"no local_rank=0 preloaded shared volumes on host {host!r}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.batch_size < 1 or args.parts < 1:
        raise ValueError("batch_size and parts must be positive")
    if args.resume is not None and args.init_from is not None:
        raise ValueError("pass at most one of --resume and --init-from")
    if args.papyrus_threshold < 0.0 or not math.isfinite(args.papyrus_threshold):
        raise ValueError(f"papyrus_threshold {args.papyrus_threshold}: expected finite non-negative float")
    specs = resolve_specs(args)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device is not None:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    if world_size > 1:
        if device.type == "cuda":
            try:
                dist.init_process_group(backend="nccl", device_id=device)
            except TypeError:
                dist.init_process_group(backend="nccl")
        else:
            dist.init_process_group(backend="gloo")
    stores: list[SharedChunkStore] = []
    stager: PinnedCropStager | None = None
    batches = None
    try:
        leads = rank == 0
        if leads:
            args.run.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(args.seed)
        config = stos_config(
            net=args.net,
            widths=tuple(args.widths),
            stem=args.stem,
            norm=args.norm,
            field_width=args.field_width,
            field_stride=args.field_stride,
            attention=args.attention,
            standardization=args.standardization,
            ink_head=args.ink_head,
            view_side=args.view_side,
        )

        first_update = 0
        use_fused = device.type == "cuda"
        if args.resume is not None:
            student, ckpt = load_checkpoint(args.resume, weights="student", device=device)
            teacher, _ = load_checkpoint(args.resume, weights="teacher", device=device)
            teacher.requires_grad_(False)
            config = student.config
            optimizer = build_optimizer(student, args, fused=use_fused)
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            first_update = int(ckpt.get("update", 0))
        elif args.init_from is not None:
            student, _ = load_checkpoint(args.init_from, weights="teacher", device=device)
            teacher = teacher_copy(student)
            config = student.config
            optimizer = build_optimizer(student, args, fused=use_fused)
        else:
            student = stos(config).to(device)
            teacher = teacher_copy(student)
            optimizer = build_optimizer(student, args, fused=use_fused)

        if leads:
            (args.run / "settings.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")

        shared_volumes: list[SharedVolumeSpec] | None = None
        if args.preload_ram:
            stores, shared_volumes = preload_shared_volumes(
                specs,
                args,
                view_side=config.view_side,
                local_rank=local_rank,
                world_size=world_size,
            )
            stager = PinnedCropStager(
                shared_volumes,
                pin_memory=(device.type == "cuda"),
                threads=min(args.batch_size, 8),
            )
        else:
            raw_vols = [try_open_raw_zarr(spec.volume, spec.resolution) for spec in specs]
            if all(v is not None for v in raw_vols):
                stager = PinnedCropStager(
                    [v for v in raw_vols if v is not None],
                    pin_memory=(device.type == "cuda"),
                    threads=min(args.batch_size, 8),
                )

        train_module: torch.nn.Module = student
        if args.compile:
            train_module = torch.compile(train_module, dynamic=False)
        if world_size > 1:
            train_module = DistributedDataParallel(
                train_module,
                device_ids=[local_rank] if device.type == "cuda" else None,
                gradient_as_bucket_view=True,
            )

        dataset = ScribbleCropDataset(
            specs,
            view_side=config.view_side,
            field_stride=config.field_stride,
            max_queries=args.max_queries,
            tube_radius=args.tube_radius,
            papyrus_threshold=args.papyrus_threshold,
            ink_anchor_share=args.ink_anchor_share,
            ink_loss_share=args.ink_loss_share,
            augment=True,
            seed=args.seed,
            rank=rank,
            world_size=world_size,
            auth_json_path=args.auth_json,
            shared_volumes=shared_volumes,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.workers,
            collate_fn=collate_crops,
            pin_memory=(device.type == "cuda"),
        )
        batches = iter(loader)

        use_autocast = device.type == "cuda" and args.precision == "bfloat16"
        aug_seed = args.seed + 100_003 * rank + 7919
        dev_aug_gen = torch.Generator(device=device).manual_seed(aug_seed)
        prep_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

        def _prefetch_batch() -> dict:
            raw_batch = next(batches)
            if prep_stream is None:
                return prepare_batch_on_device(
                    raw_batch,
                    device=device,
                    view_side=config.view_side,
                    augment=True,
                    device_generator=dev_aug_gen,
                    stager=stager,
                )
            with torch.cuda.stream(prep_stream):
                return prepare_batch_on_device(
                    raw_batch,
                    device=device,
                    view_side=config.view_side,
                    augment=True,
                    device_generator=dev_aug_gen,
                    stager=stager,
                )

        def _take_ready(ready_batch: dict) -> dict:
            if prep_stream is not None:
                main_stream = torch.cuda.current_stream(device)
                main_stream.wait_stream(prep_stream)
                for key in ("ct_VDHW", "valid_VDHW", "voxel_VQ3", "ink_VQ", "weight_VQ"):
                    ready_batch[key].record_stream(main_stream)
            return ready_batch

        started = time.time()
        log_path = args.run / "log.jsonl" if leads else Path(os.devnull)
        total_parts_left = max(0, args.updates - first_update) * args.parts
        pending_batch = _prefetch_batch() if total_parts_left > 0 else None

        with log_path.open("a", encoding="utf-8") as log_file:
            for update in range(first_update, args.updates):
                should_log = (update + 1) % args.log_every == 0 or update + 1 == args.updates
                lr = schedule_lr(update, args)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                loss_accum = torch.zeros((), device=device, dtype=torch.float32) if should_log else None
                total_queries = 0
                for part_idx in range(args.parts):
                    assert pending_batch is not None
                    batch = _take_ready(pending_batch)
                    total_parts_left -= 1
                    ct_VDHW = batch["ct_VDHW"]
                    valid_VDHW = batch["valid_VDHW"]
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                        field_VCDHW = train_module(ct_VDHW, valid_VDHW)
                        features_VQC = sample_field_batch(field_VCDHW, batch["voxel_VQ3"], config.field_stride)
                        loss = (
                            ink_loss(
                                student.ink,
                                features_VQC.flatten(0, 1),
                                batch["ink_VQ"].flatten(0, 1),
                                batch["weight_VQ"].flatten(0, 1),
                            )
                            / args.parts
                        )
                    total_queries += batch["queries"]
                    loss.backward()
                    if loss_accum is not None:
                        loss_accum.add_(loss.detach().float())
                    if part_idx + 1 < args.parts:
                        pending_batch = _prefetch_batch()

                if math.isfinite(args.clip_norm):
                    grad_norm_t = torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip_norm)
                elif should_log:
                    grads = [p.grad.detach() for p in student.parameters() if p.grad is not None]
                    grad_norm_t = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
                else:
                    grad_norm_t = None

                optimizer.step()
                update_ema(teacher, student, momentum=args.ema_momentum)
                pending_batch = _prefetch_batch() if total_parts_left > 0 else None

                if should_log and loss_accum is not None and world_size > 1:
                    dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)

                if leads and should_log:
                    record = {
                        "update": update + 1,
                        "loss": float(loss_accum.item()) if loss_accum is not None else 0.0,
                        "queries": total_queries,
                        "grad_norm": float(grad_norm_t.item()) if grad_norm_t is not None else 0.0,
                        "lr": lr,
                        "seconds": round(time.time() - started, 2),
                    }
                    log_file.write(json.dumps(record) + "\n")
                    log_file.flush()
                    print(json.dumps(record), flush=True)
                if leads and ((update + 1) % args.checkpoint_every == 0 or update + 1 == args.updates):
                    save_checkpoint(
                        args.run / f"checkpoint-{update + 1}.pt",
                        student,
                        teacher,
                        optimizer,
                        update + 1,
                    )
    finally:
        if batches is not None:
            del batches
        if stager is not None:
            stager.close()
        if world_size > 1:
            dist.barrier()
        for store in stores:
            store.close(unlink=True)
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
