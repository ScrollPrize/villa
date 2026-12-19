"""Train the lightweight winding model from scratch, on one GPU or several (DDP).

    python -m vesuvius.neural_tracing.winding_models.atlas_lite.train --config <config.json> [--resume <ckpt>]
    python -m torch.distributed.run --nproc_per_node=N -m vesuvius.neural_tracing.winding_models.atlas_lite.train --config ...

With N processes each one trains on `batch` cubes per step (N * batch in total) and validates its share of the
validation cubes; gradients are averaged across processes and rank 0 writes the run folder.

The run folder (`out` in the config) gets `train.log`, `log.jsonl` (one validation row per line),
`resolved_config.json`, `vis_train/`, `vis_val/`, `ckpt_NNNNNN.pt`, `last.pt` and `best.pt`: the same layout and
validation metrics as the atlas_surface trainer, whose dataset, validation and figures this trainer calls.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset

from vesuvius.neural_tracing.winding_models.atlas_lite.losses import lite_loss
from vesuvius.neural_tracing.winding_models.atlas_lite.distill import distill_loss, load_teacher, teacher_outputs
from vesuvius.neural_tracing.winding_models.atlas_lite.model import build_lite_model
from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import collate_v9_batch
from vesuvius.neural_tracing.winding_models.atlas_surface.train import (
    SELECTION_VERSION,
    _log_train_batch_audit,
    _save_checkpoint,
    _v9_worker_init_fn,
    _validation_line,
    broadcast_model_state_ddp,
    build_train_dataset,
    build_val_dataset,
    compute_best_selection_score,
    load_v9_config,
    run_validation,
    update_ema_model,
)

# Settings of this trainer; every other key (data, batch, steps, validation, EMA, seed) is an atlas_surface key.
LITE_DEFAULTS = {
    "lite_arch": "unet",            # "unet" (AtlasLiteModel), "vit" (AtlasLiteViT) or "v9_simple" (v9_simple.py)
    "lite_v9_ckpt": "",             # v9_simple: the atlas_surface checkpoint whose trunk, decoder, band and Q heads are kept
    "lite_ramp_init": "pyramid",    # v9_simple: "pyramid" (ramp starts from the removed 1/8 phase head) or "fresh"
    "lite_pretrained_lr_scale": 1.0,  # learning rate of weights the model reports as pretrained, relative to lite_lr; 0 freezes them
    "lite_vit_dim": 384,            # vit: token width
    "lite_vit_blocks": 6,           # vit: transformer blocks
    "lite_width": 16,               # channels at full resolution, doubled per level
    "lite_depth": 2,                # residual blocks per level
    "lite_bottleneck_blocks": 4,    # attention blocks at 1/16 resolution
    "lite_heads": 8,
    "lite_detail_max": 0.5,         # bound of the full-resolution phase detail, wraps
    "lite_lr": 3.0e-4,
    "lite_weight_decay": 1.0e-4,
    "lite_warmup_steps": 300,
    "lite_lr_decay_steps": 4000,    # cosine to 5% over the last N steps
    "lite_grad_clip": 1.0,
    "lite_compile": True,
    "lite_dataloader_start_method": "",   # "" = library default
    "lite_ddp_backend": "nccl",     # "gloo" lets several processes share one GPU (single-GPU smoke test of DDP)
    "snap_gate": 1.0,               # wraps; see `snap_scale`
    "label_weight": 1.0,            # weight of the label losses; 0 = distillation only (they are still reported)
    "lite_init": "",                # atlas_lite checkpoint whose EMA weights start the run (a new run, not a resume)
    "distill_ckpt": "",             # atlas_surface checkpoint to distill from (see distill.py); "" = no teacher
    "distill_weight": 1.0,
    "distill_teacher_chunk": 2,     # cubes per teacher forward; must divide `batch`
    "distill_direction": "teacher",  # which way the student's phase must increase: "teacher", "frame" or "free" (distill.py)
    "distill_grad_weight": 0.0,     # weight of d_grad, the teacher's phase differences between neighbouring cells
    "smooth_weight": 0.1,
    "smooth_ceiling": 0.02,         # wraps/vx^2
    "fiber_band_weight": 0.25,
    "background_weight": 0.15,
}
LOG_KEYS = ("band", "fib_band", "orient", "known", "apart", "iso", "fib_iso", "snap", "fib_snap", "slope", "smooth")


def load_lite_config(cfg_path: Path, *, resume: str = "") -> dict:
    cfg = load_v9_config(cfg_path, resume=resume, extra_defaults=LITE_DEFAULTS)
    if int(cfg["accum"]) != 1 or int(cfg["multiview_every_n_batches"]) != 0:
        raise ValueError("atlas_lite needs accum=1 and multiview_every_n_batches=0")
    if cfg["warm_start"]:
        raise ValueError("atlas_lite does not read warm_start: use lite_init or resume")
    if cfg["distill_ckpt"] and int(cfg["batch"]) % int(cfg["distill_teacher_chunk"]) != 0:
        raise ValueError("distill_teacher_chunk must divide batch")
    if float(cfg["label_weight"]) <= 0 and not cfg["distill_ckpt"]:
        raise ValueError("label_weight 0 needs distill_ckpt: there would be nothing to train on")
    return cfg


def parameter_groups(model: torch.nn.Module, pretrained_lr_scale: float) -> list[dict]:
    """Optimizer groups, each with `lr_scale` (its learning rate relative to the schedule's). Weights the model lists in
    `pretrained_parameters()` get `pretrained_lr_scale`; at 0 they are frozen and left out."""
    pretrained = list(model.pretrained_parameters()) if hasattr(model, "pretrained_parameters") else []
    ids = {id(p) for p in pretrained}
    for p in pretrained:
        p.requires_grad_(pretrained_lr_scale > 0)
    groups = [{"params": [p for p in model.parameters() if id(p) not in ids and p.requires_grad], "lr_scale": 1.0}]
    if pretrained and pretrained_lr_scale > 0:
        groups.append({"params": pretrained, "lr_scale": float(pretrained_lr_scale)})
    return groups


def model_kwargs(cfg: dict) -> dict:
    if cfg["lite_arch"] == "v9_simple":
        if not cfg["lite_v9_ckpt"]:
            raise ValueError("lite_arch 'v9_simple' needs lite_v9_ckpt")
        return {
            "arch": "v9_simple",
            "ckpt": str(cfg["lite_v9_ckpt"]),
            "detail_max": float(cfg["lite_detail_max"]),
            "ramp_init": str(cfg["lite_ramp_init"]),
        }
    if cfg["lite_arch"] == "vit":
        return {
            "arch": "vit",
            "width": int(cfg["lite_width"]),
            "dim": int(cfg["lite_vit_dim"]),
            "blocks": int(cfg["lite_vit_blocks"]),
            "heads": int(cfg["lite_heads"]),
            "detail_max": float(cfg["lite_detail_max"]),
            "side": int(cfg["side"]),
            "ct_norm": str(cfg["ct_norm"]),
        }
    if cfg["lite_arch"] != "unet":
        raise ValueError(f"lite_arch must be 'unet', 'vit' or 'v9_simple', got {cfg['lite_arch']!r}")
    return {
        "width": int(cfg["lite_width"]),
        "depth": int(cfg["lite_depth"]),
        "bottleneck_blocks": int(cfg["lite_bottleneck_blocks"]),
        "heads": int(cfg["lite_heads"]),
        "detail_max": float(cfg["lite_detail_max"]),
        "side": int(cfg["side"]),
        "ct_norm": str(cfg["ct_norm"]),
    }


def lr_scale(step: int, total: int, warmup: int, decay: int) -> float:
    """Linear warmup, constant, then cosine to 5% over the last `decay` steps."""
    scale = min(1.0, step / max(1, warmup))
    start = total - decay
    if decay > 0 and step > start:
        scale *= 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - start) / decay))
    return scale


def snap_scale(known_err: float, gate: float) -> float:
    """Weight of the integer-snap terms: 0 while the known-wrap error (wraps) is at `gate` or above, 1 at zero error.

    "Each sheet on its nearest integer" pulls a sheet to whichever integer is closest, right or wrong, so the terms
    are trusted only as far as the sheets with known wrap numbers are already on their integers.
    """
    return min(1.0, max(0.0, 1.0 - known_err / gate))


def _all_reduce_sum(values: torch.Tensor, device: torch.device, is_ddp: bool) -> torch.Tensor:
    """Sum a small CPU tensor over all processes (identity on one process)."""
    if not is_ddp:
        return values
    on_device = values.to(device)
    dist.all_reduce(on_device, op=dist.ReduceOp.SUM)
    return on_device.cpu()


def _check_processes_agree(model: torch.nn.Module, device: torch.device) -> None:
    """Raise if the processes' weights have drifted apart (they start equal and apply the same averaged gradients)."""
    total = torch.stack([p.detach().double().sum() for p in model.parameters()]).sum().reshape(1).to(device)
    lo, hi = total.clone(), total.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    if float(hi - lo) > 1e-6 * max(1.0, float(hi.abs())):
        raise RuntimeError(f"model weights differ across processes: parameter sums span {float(lo)} .. {float(hi)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()
    cfg = load_lite_config(args.config, resume=args.resume)

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp, is_main = world_size > 1, rank == 0
    if is_ddp:
        dist.init_process_group(backend=str(cfg["lite_ddp_backend"]), timeout=datetime.timedelta(minutes=30))
        device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0')) % torch.cuda.device_count()}")
        # Collectives on Python objects (the validation records) use the process's current device, so it has to be
        # this process's own GPU: left at the default, every process uses GPU 0 and the gather never returns.
        torch.cuda.set_device(device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    on_cuda = device.type == "cuda"

    out_dir = Path(cfg["out"])
    log_file = None
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        log_file = (out_dir / "train.log").open("a")

    def log(msg: str) -> None:
        if log_file is None:
            return
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    torch.manual_seed(int(cfg["seed"]))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    model = build_lite_model(**model_kwargs(cfg)).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        parameter_groups(model, float(cfg["lite_pretrained_lr_scale"])),
        lr=float(cfg["lite_lr"]), weight_decay=float(cfg["lite_weight_decay"]), fused=on_cuda,
    )
    start_step, best_score, known_err = 0, 999.0, float("nan")
    if cfg["resume"]:
        ck = torch.load(cfg["resume"], map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema_model"])
        opt.load_state_dict(ck["opt"])
        start_step, best_score, known_err = int(ck["step"]), float(ck["best_score"]), float(ck["known_err"])
    elif cfg["lite_init"]:
        ck = torch.load(cfg["lite_init"], map_location="cpu", weights_only=False)
        if ck["lite"] != model_kwargs(cfg):
            raise ValueError(f"lite_init was built with {ck['lite']}, this run asks for {model_kwargs(cfg)}")
        model.load_state_dict(ck["ema_model"])
        ema.load_state_dict(ck["ema_model"])
        log(f"weights from {cfg['lite_init']} (EMA, step {ck['step']})")
    if is_ddp:
        broadcast_model_state_ddp(model)
        broadcast_model_state_ddp(ema)
    if is_main:
        (out_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    n_weights = sum(p.numel() for p in model.parameters())
    log(f"run {out_dir} | {n_weights / 1e6:.2f}M weights {model_kwargs(cfg)} | start step {start_step} | "
        f"{world_size} process(es) x batch {cfg['batch']}")

    # Compiled copies run the fixed-size training and validation batches; figures and checkpoints use the plain modules.
    use_compile = bool(cfg["lite_compile"]) and on_cuda
    model_c = torch.compile(model) if use_compile else model
    ema_c = torch.compile(ema) if use_compile else ema
    train_model = DistributedDataParallel(model_c, device_ids=[device.index]) if is_ddp else model_c
    teacher_c = None
    label_weight, distill_weight = float(cfg["label_weight"]), float(cfg["distill_weight"])
    if cfg["distill_ckpt"]:
        teacher, teacher_step = load_teacher(cfg["distill_ckpt"], device)
        teacher_c = torch.compile(teacher) if use_compile else teacher
        log(f"teacher {cfg['distill_ckpt']} (EMA, step {teacher_step}) | distill weight {distill_weight} label weight {label_weight}")

    batch_size, total_steps = int(cfg["batch"]), int(cfg["steps"])
    index_data = json.loads(Path(cfg["index_path"]).read_bytes())
    mp_ctx = str(cfg["lite_dataloader_start_method"]) or None
    workers = int(cfg["workers"])
    train_loader = DataLoader(
        build_train_dataset(cfg, index_data, start_step=start_step, rank=rank),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=on_cuda,
        drop_last=True,
        collate_fn=collate_v9_batch,
        persistent_workers=workers > 0,
        prefetch_factor=int(cfg["prefetch_factor"]) if workers > 0 else None,
        worker_init_fn=_v9_worker_init_fn if workers > 0 else None,
        multiprocessing_context=mp_ctx if workers > 0 else None,
    )
    # Each process validates a contiguous share of the cubes; rank 0 has the first ones, which the figures show.
    val_full = build_val_dataset(cfg, index_data)
    n_val = min(len(val_full), int(cfg["val_batches"]) * batch_size)
    share, extra = divmod(n_val, world_size)
    val_lo = rank * share + min(rank, extra)
    val_hi = val_lo + share + (1 if rank < extra else 0)
    val_workers = int(cfg["val_workers"])
    log(f"stage: loading validation cubes {val_lo}..{val_hi} of {n_val}")
    t_stage = time.time()
    val_batches = list(DataLoader(
        Subset(val_full, list(range(val_lo, val_hi))),
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_workers,
        collate_fn=collate_v9_batch,
        worker_init_fn=_v9_worker_init_fn if val_workers > 0 else None,
        multiprocessing_context=mp_ctx if val_workers > 0 else None,
    ))
    log(f"stage done: {len(val_batches)} validation batches in {time.time() - t_stage:.0f}s")

    def payload(step: int) -> dict:
        return {
            "step": step, "arch": "lite", "lite": model_kwargs(cfg), "cfg": cfg,
            "model": model.state_dict(), "ema_model": ema.state_dict(), "opt": opt.state_dict(),
            "best_score": best_score, "known_err": known_err, "selection_version": SELECTION_VERSION,
        }

    def validate(step: int) -> None:
        nonlocal best_score
        t_val = time.time()
        if is_ddp:
            _check_processes_agree(model, device)
            _check_processes_agree(ema, device)
        vm = run_validation(
            ema, val_batches, device, out_dir, step,
            max_batches=len(val_batches), n_vis_cubes=int(cfg["n_vis_cubes"]),
            ema_compiled=ema_c if use_compile else None, compiled_batch_sizes=(batch_size,) if use_compile else (),
            is_ddp=is_ddp, is_main=is_main,
        )
        model.train()
        if not is_main:
            return
        score = compute_best_selection_score(vm, SELECTION_VERSION)
        log(_validation_line(f"{step:06d}", vm, score, SELECTION_VERSION) + f" ({time.time() - t_val:.0f}s)")
        with (out_dir / "log.jsonl").open("a") as f:
            row = {"kind": "val", "selection_version": SELECTION_VERSION, "step": step, "sel_score": score, **vm}
            f.write(json.dumps(row) + "\n")
        if score < best_score:
            best_score = score
            _save_checkpoint(out_dir / "best.pt", payload(step))

    if bool(cfg["val_on_start"]) and start_step == 0:
        validate(0)

    keys: list[str] = []            # metric names, fixed at the first step so every process sums the same vector
    acc = torch.zeros(0)            # row 0: sums of finite values, row 1: how many
    stream = iter(train_loader)
    t_start = t_log = time.time()
    data_t = 0.0
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    for step in range(start_step + 1, total_steps + 1):
        t_data = time.time()
        batch = next(stream)
        data_t += time.time() - t_data
        lr = float(cfg["lite_lr"]) * lr_scale(step, total_steps, int(cfg["lite_warmup_steps"]), int(cfg["lite_lr_decay_steps"]))
        for group in opt.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        snap = 0.0 if math.isnan(known_err) else snap_scale(known_err, float(cfg["snap_gate"]))

        ct = batch["ct"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=on_cuda):
            out = train_model(ct)
            target = None if teacher_c is None else teacher_outputs(teacher_c, ct, chunk=int(cfg["distill_teacher_chunk"]))
        with torch.set_grad_enabled(label_weight > 0):      # at weight 0 the label losses are measured, not trained on
            label_loss, m = lite_loss(
                out, batch, device,
                snap_scale=snap,
                slope_weight=float(cfg["phase_int_slope_weight"]),
                slope_floor=float(cfg["phase_int_slope_floor"]),
                smooth_weight=float(cfg["smooth_weight"]),
                smooth_ceiling=float(cfg["smooth_ceiling"]),
                fiber_band_weight=float(cfg["fiber_band_weight"]),
                orient_weight=float(cfg["orient_loss_weight"]),
                pseudo_weight=float(cfg["pseudo_loss_weight"]),
                background_weight=float(cfg["background_weight"]),
            )
        loss = label_weight * label_loss if label_weight > 0 else torch.zeros((), device=device)
        if target is not None:
            d_loss, d_metrics = distill_loss(
                out, target, direction=str(cfg["distill_direction"]), grad_weight=float(cfg["distill_grad_weight"])
            )
            loss = loss + distill_weight * d_loss
            m.update(d_metrics)
        if not torch.isfinite(loss):
            if is_main:
                _save_checkpoint(out_dir / "nonfinite.pt", payload(step))
            raise RuntimeError(f"non-finite loss at step {step} (rank {rank}): { {k: float(v) for k, v in m.items()} }")
        opt.zero_grad(set_to_none=True)
        loss.backward()             # under DDP this averages the gradients over the processes
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["lite_grad_clip"]))
        opt.step()
        update_ema_model(ema, model, step, max_decay=float(cfg["ema"]))

        m = {k: float(v) for k, v in m.items()}
        m.update(loss=float(loss.detach()), gn=float(grad_norm))
        # The snap gate follows the known-wrap error over all processes, so every process uses the same scale.
        known = _all_reduce_sum(
            torch.tensor([m["known_mae"] * m["n_cert"] if m["n_cert"] > 0 else 0.0, m["n_cert"]], dtype=torch.float64),
            device, is_ddp,
        )
        if known[1] > 0:
            step_err = float(known[0] / known[1])
            known_err = step_err if math.isnan(known_err) else 0.98 * known_err + 0.02 * step_err
        if not keys:
            keys = sorted(m)
            acc = torch.zeros(2, len(keys), dtype=torch.float64)
        values = torch.tensor([m[k] for k in keys], dtype=torch.float64)
        finite = torch.isfinite(values)
        acc[0] += torch.where(finite, values, 0.0)
        acc[1] += finite

        is_last = step == total_steps
        is_val = step % int(cfg["val_every"]) == 0 or is_last
        if is_main and (step == start_step + 1 or is_val):
            _log_train_batch_audit(model, ema, batch, device, out_dir / "vis_train", step)
        if step % int(cfg["log_every"]) == 0 or is_last:
            n_steps = int(acc[1, keys.index("loss")])
            total = _all_reduce_sum(acc, device, is_ddp)
            g = {k: float(total[0, i] / total[1, i]) if total[1, i] > 0 else float("nan") for i, k in enumerate(keys)}
            dt = time.time() - t_log
            rate = n_steps / dt
            vram = torch.cuda.max_memory_allocated() / 2**30 if on_cuda else 0.0
            log(
                f"[IT {step:6d}] loss={g['loss']:.4f} " + " ".join(f"{k}={g[k]:.4f}" for k in LOG_KEYS)
                + f" | known_mae={g['known_mae']:.3f} iso_mae={g['iso_mae']:.3f} snap_mae={g['snap_mae']:.3f}"
                f" fib_iso_mae={g['fib_iso_mae']:.3f} fib_snap_mae={g['fib_snap_mae']:.3f} flat={g['flat']:.3%} d2={g['d2']:.4f}"
                f" detail_rms={g['detail_rms']:.3f} ramp_std={g['ramp_std']:.2f}"
                + ("" if teacher_c is None else f" | d_band={g['d_band']:.4f} d_q={g['d_q']:.4f} d_phi={g['d_phi']:.4f}"
                   f" d_grad={g['d_grad']:.4f} d_phi_mae={g['d_phi_mae']:.3f} d_band_iou={g['d_band_iou']:.3f} d_flip={g['d_flip']:.3f}")
                + f" | n_cert={g['n_cert']:.1f} n_uncert={g['n_uncert']:.1f} n_pairs={g['n_pairs']:.1f}"
                f" | gn={g['gn']:.2f} snap_scale={snap:.2f} lr={lr:.2e}"
                f" | {rate:.2f} it/s ({rate * batch_size * world_size:.2f} crops/s) data {data_t / dt:.0%} vram {vram:.1f}G"
                f" | step {step}/{total_steps} elapsed {(time.time() - t_start) / 60:.1f}m"
                f" eta {(total_steps - step) / max(rate, 1e-9) / 60:.0f}m"
            )
            acc.zero_()
            t_log = time.time()
            data_t = 0.0
        if is_val:
            validate(step)
        if is_main and (is_val or step % int(cfg["ckpt_every"]) == 0):
            _save_checkpoint(out_dir / "last.pt", payload(step))
            if step % int(cfg["ckpt_every"]) == 0:
                _save_checkpoint(out_dir / f"ckpt_{step:06d}.pt", payload(step))
        if is_val or step % int(cfg["ckpt_every"]) == 0:
            t_log = time.time()
    log("DONE")
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
