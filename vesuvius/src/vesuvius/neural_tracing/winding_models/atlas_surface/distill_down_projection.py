"""Standalone DDP distillation of SlimPatchEmbed3d (`slim_v2`) against a trained PatchEmbedDeeper teacher.

Runs ONLY the teacher's frozen `down_projection` (no ViT, no decoder) and trains `SlimPatchEmbed3d`
to match both fine `192³` (`tokens_24`, `skip0`, `skip1`, `skip2`) and coarse 2× `context_ct` (`tokens_24`)
representations across the real training dataset + native GPU CT augmentations.

At completion, transplants the distilled EMA weights into a copy of the teacher checkpoint (`distilled_init.pt`)
with `cfg["down_projection_arch"] = "slim_v2"` so `train.py` can warm-start end-to-end fine-tuning directly.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from vesuvius.neural_tracing.winding_models.atlas_surface.ct_augmentation import NativeCTAugment
from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import collate_v9_batch
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    BACKBONE,
    SlimPatchEmbed3d,
    build_v9_model,
    normalize_ct,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.train import (
    build_train_dataset,
    load_v9_config,
)
from vesuvius.neural_tracing.winding_models.kernels.channel_norm import patch_fast_channel_norm


def _feature_distill_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    *,
    cos_weight: float = 0.0,
) -> tuple[torch.Tensor, float, float]:
    """Scale-invariant normalized MSE + optional channel-wise cosine distance.

    Returns `(loss, rel_l2, mean_cos)`.
    """
    s = student.float()
    t = teacher.float()
    diff = s - t
    diff_sq = diff.square().mean()
    t_sq = t.square().mean().clamp_min(1e-6)
    rel_mse = diff_sq / t_sq
    rel_l2 = float(torch.sqrt(rel_mse.detach()).item())
    if cos_weight > 0.0:
        # Channel-wise cosine similarity across (B, C, D, H, W)
        cos = torch.nn.functional.cosine_similarity(s, t, dim=1, eps=1e-6).mean()
        loss = rel_mse + cos_weight * (1.0 - cos)
        mean_cos = float(cos.detach().item())
    else:
        loss = rel_mse
        mean_cos = float("nan")
    return loss, rel_l2, mean_cos


def transplant_slim_checkpoint(
    teacher_ckpt_path: Path,
    student_dp_state: dict[str, torch.Tensor],
    out_path: Path,
) -> None:
    """Replace `backbone.down_projection.*` in teacher EMA with distilled SlimPatchEmbed3d weights."""
    ck = torch.load(teacher_ckpt_path, map_location="cpu", weights_only=False)
    src_sd = ck.get("ema_model") or ck.get("model")
    if src_sd is None:
        raise KeyError(f"Checkpoint {teacher_ckpt_path} has neither 'ema_model' nor 'model'")
    new_sd = {k: v.clone() for k, v in src_sd.items() if not k.startswith("backbone.down_projection.")}
    for k, v in student_dp_state.items():
        new_sd[f"backbone.down_projection.{k}"] = v.detach().cpu().clone()
    new_cfg = copy.deepcopy(ck["cfg"])
    new_cfg["down_projection_arch"] = "slim_v2"
    new_cfg["triton_stem_grad"] = False
    new_cfg["triton_encoder_grad"] = False
    # Verify strict load on CPU before writing so we never emit a broken checkpoint.
    check_model = build_v9_model(dict(new_cfg, phase_snap_triton=False), init_backbone="none", grad_checkpointing=False)
    check_model.load_state_dict(new_sd, strict=True)
    del check_model
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": 0,
            "cfg": new_cfg,
            "ema_model": new_sd,
            "model": new_sd,
            "distilled_from": str(teacher_ckpt_path),
        },
        tmp,
    )
    os.replace(tmp, out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill SlimPatchEmbed3d from a trained Atlas v15 checkpoint")
    ap.add_argument("--teacher-ckpt", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True, help="Dataset/aug config JSON (e.g. coarse_pyramid config)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=2, help="Per-GPU batch size (each item yields fine + coarse = 2 vols)")
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--min-lr", type=float, default=2.0e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=202640)
    args = ap.parse_args()

    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        world = dist.get_world_size()
    else:
        rank, local_rank, world = 0, 0, 1
    is_main = rank == 0

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed + rank)

    # Clear warm_start before load_v9_config so Stage 1 can read Stage 2's config before distilled_init.pt exists.
    raw_cfg = json.loads(args.config.read_text())
    raw_cfg["warm_start"] = ""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(raw_cfg, tf)
        tmp_cfg_path = Path(tf.name)
    try:
        cfg = load_v9_config(tmp_cfg_path)
    finally:
        tmp_cfg_path.unlink(missing_ok=True)
    # Strip unnecessary sampling overhead (no Siamese pairs, minimal surface points) while keeping exact CT + context_ct.
    cfg = dict(cfg)
    cfg["batch"] = args.batch
    cfg["accum"] = 1
    cfg["steps"] = args.steps + 32
    cfg["siamese_overlap_weight"] = 0.0
    cfg["coarse_siamese_weight"] = 0.0
    cfg["neighbor_batch_prob"] = 0.0
    cfg["points_per_sheet"] = 16
    cfg["quad_backend"] = "cpu"
    cfg["seed"] = args.seed
    ct_norm = str(cfg["ct_norm"])

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[DISTILL] teacher={args.teacher_ckpt} steps={args.steps} world={world} "
            f"batch={args.batch}/gpu ({args.batch * world * 2} vols/step) lr={args.lr} ct_norm={ct_norm}",
            flush=True,
        )

    # Load ONLY teacher's down_projection weights, then drop the rest of the 1.7 GB checkpoint immediately.
    ck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    teacher_cfg = ck["cfg"]
    teacher_full = build_v9_model(
        dict(teacher_cfg, phase_snap_triton=False, triton_encoder_grad=False, triton_stem_grad=False),
        init_backbone="none",
        grad_checkpointing=False,
    )
    teacher_full.load_state_dict(ck.get("ema_model") or ck["model"], strict=True)
    teacher_dp = teacher_full.backbone.down_projection.to(device=device).eval()
    teacher_dp.requires_grad_(False)
    del teacher_full, ck
    torch.cuda.empty_cache()

    student_dp = SlimPatchEmbed3d(
        input_channels=int(BACKBONE["input_channels"]),
        embed_dim=int(BACKBONE["embed_dim"]),
        channels_last=True,
        norm_backend="auto",
    )
    patch_fast_channel_norm(student_dp)
    student_dp = student_dp.to(device=device)
    ema_dp = copy.deepcopy(student_dp).eval()
    ema_dp.requires_grad_(False)

    if is_main:
        t_params = sum(p.numel() for p in teacher_dp.parameters())
        s_params = sum(p.numel() for p in student_dp.parameters())
        print(f"[DISTILL] teacher_dp={t_params/1e6:.2f}M params -> student_dp(slim_v2)={s_params/1e6:.2f}M params", flush=True)

    ddp_student = DDP(student_dp, device_ids=[local_rank], output_device=local_rank) if is_ddp else student_dp

    index_data = json.loads(Path(cfg["index_path"]).read_text())
    train_ds = build_train_dataset(cfg, index_data, start_step=0, rank=rank)
    augment_ct = NativeCTAugment(cfg["native_ct_aug"]) if cfg.get("native_ct_aug") else None
    loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=2 if args.workers > 0 else None,
        collate_fn=collate_v9_batch,
    )
    data_iter = iter(loader)

    opt = torch.optim.AdamW(ddp_student.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))

    def get_lr(step: int) -> float:
        if step < args.warmup:
            return args.lr * float(step + 1) / float(max(1, args.warmup))
        prog = float(step - args.warmup) / float(max(1, args.steps - args.warmup))
        prog = min(max(prog, 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    t_win = time.monotonic()
    acc = {"loss": 0.0, "tok_f": 0.0, "cos_f": 0.0, "tok_c": 0.0, "cos_c": 0.0, "s2": 0.0, "s1": 0.0, "s0": 0.0}
    n_acc = 0

    for step in range(1, args.steps + 1):
        lr = get_lr(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr

        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        if augment_ct is not None:
            augment_ct(batch, device)

        ct_fine = batch["ct"].to(device, non_blocking=True)
        ct_coarse = batch["context_ct"].to(device, non_blocking=True)
        x_fine = normalize_ct(ct_fine, mode=ct_norm)
        x_coarse = normalize_ct(ct_coarse, mode=ct_norm)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_tok_f, t_skips = teacher_dp(x_fine, return_skips=True)
            t_tok_c = teacher_dp(x_coarse, return_skips=False)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_tok_f, s_skips = ddp_student(x_fine, return_skips=True)
            s_tok_c = ddp_student(x_coarse, return_skips=False)

            l_tf, r_tf, c_tf = _feature_distill_loss(s_tok_f, t_tok_f, cos_weight=0.5)
            l_tc, r_tc, c_tc = _feature_distill_loss(s_tok_c, t_tok_c, cos_weight=0.5)
            l_s2, r_s2, _ = _feature_distill_loss(s_skips[2], t_skips[2], cos_weight=0.0)
            l_s1, r_s1, _ = _feature_distill_loss(s_skips[1], t_skips[1], cos_weight=0.0)
            l_s0, r_s0, _ = _feature_distill_loss(s_skips[0], t_skips[0], cos_weight=0.0)
            loss = 2.0 * l_tf + 2.0 * l_tc + 0.5 * l_s2 + 0.5 * l_s1 + 0.25 * l_s0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(ddp_student.parameters(), 5.0)
        opt.step()

        with torch.no_grad():
            decay = min(args.ema, (1.0 + step) / (10.0 + step))
            for ep, sp in zip(ema_dp.parameters(), student_dp.parameters()):
                ep.mul_(decay).add_(sp, alpha=1.0 - decay)

        acc["loss"] += float(loss.detach().item())
        acc["tok_f"] += r_tf
        acc["cos_f"] += c_tf
        acc["tok_c"] += r_tc
        acc["cos_c"] += c_tc
        acc["s2"] += r_s2
        acc["s1"] += r_s1
        acc["s0"] += r_s0
        n_acc += 1

        if step % args.log_every == 0 or step == args.steps:
            stats = torch.tensor(
                [acc[k] / n_acc for k in ("loss", "tok_f", "cos_f", "tok_c", "cos_c", "s2", "s1", "s0")],
                device=device,
            )
            if is_ddp:
                dist.all_reduce(stats, op=dist.ReduceOp.AVG)
            if is_main:
                dt = max(time.monotonic() - t_win, 1e-6)
                vps = (n_acc * args.batch * world * 2) / dt
                vram = torch.cuda.max_memory_allocated(device) / 1024**3
                vals = stats.tolist()
                print(
                    f"[DIST {step:5d}/{args.steps}] lr={lr:.2e} loss={vals[0]:.4f} | "
                    f"tok_f(rel={vals[1]:.4f},cos={vals[2]:.4f}) tok_c(rel={vals[3]:.4f},cos={vals[4]:.4f}) | "
                    f"skips(s2={vals[5]:.4f},s1={vals[6]:.4f},s0={vals[7]:.4f}) | "
                    f"{vps:.1f} vols/s vram={vram:.1f}G",
                    flush=True,
                )
            for k in acc:
                acc[k] = 0.0
            n_acc = 0
            t_win = time.monotonic()

        if is_main and (step % args.save_every == 0 or step == args.steps):
            dp_path = args.out_dir / f"slim_dp_{step:05d}.pt"
            torch.save({"step": step, "ema_dp": ema_dp.state_dict(), "student_dp": student_dp.state_dict()}, dp_path)

    if is_ddp:
        dist.barrier()

    if is_main:
        out_init = args.out_dir / "distilled_init.pt"
        print(f"[DISTILL] Transplanting EMA slim_v2 into {out_init} ...", flush=True)
        transplant_slim_checkpoint(args.teacher_ckpt, ema_dp.state_dict(), out_init)
        print(f"[DISTILL] Done! Saved verified strict checkpoint to {out_init}", flush=True)

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
