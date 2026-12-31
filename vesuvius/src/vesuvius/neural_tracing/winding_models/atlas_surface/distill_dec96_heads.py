"""Standalone DDP distillation of 96³ pixel-shuffle heads + thin 192³ SheetSnapHead from a full-192³ teacher.

Initializes a `decoder_96_only=True` student trunk (e.g. `SlimPatchEmbed3d` + 14-block ViT + 24³/48³/96³ decoder)
from a warm-start checkpoint, freezes the entire trunk, and distills ONLY the four fine heads:
  - `heads.band`   (PixelShuffle3dBandHead: 96³ -> 2×2×2 shuffle -> 192³ + 16-ch skip0/CT residual)
  - `heads.Q`      (96³ ConvGNSiLUConv3d -> trilinear 192³)
  - `heads.phasor` (PooledPhasorHead on 96³ y_96)
  - `heads.snap`   (SheetSnapHead(from_96=True): 2×2×2 pixel-shuffled y_96 + skip0 + CT -> 192³ dilated Triton convs)

against a frozen full-192³ teacher checkpoint (`ema_model`), then writes a verified strict checkpoint
`distilled_dec96_init.pt` ready for end-to-end `train.py` fine-tuning.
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
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .ct_augmentation import NativeCTAugment
from .dataset import collate_v9_batch
from .model import (
    build_v9_model,
    trilinear_upsample_3d,
)
from .train import (
    build_train_dataset,
    load_v9_config,
)


class _TrainableDec96Heads(nn.Module):
    """Wraps only the four trainable dec96 fine heads for lightweight DDP synchronization."""

    def __init__(self, heads: nn.ModuleDict):
        super().__init__()
        self.band = heads["band"]
        self.Q = heads["Q"]
        self.phasor = heads["phasor"]
        self.snap = heads["snap"]

    def forward(
        self,
        y_96: torch.Tensor,
        skip0: torch.Tensor,
        x_dec: torch.Tensor,
        ct: torch.Tensor,
        base_192: torch.Tensor,
        base_96: torch.Tensor,
        pre_snap: torch.Tensor,
        bp_phasor: torch.Tensor,
        bp_snap: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d, h, w = x_dec.shape[2:]
        s_band = self.band(y_96, skip0, x_dec).float()
        s_Q = trilinear_upsample_3d(self.Q(y_96).float(), (d, h, w))
        s_phasor = self.phasor(y_96, x_dec, ct, base_192, base_96, bp_phasor)
        s_snap = self.snap(y_96, pre_snap, bp_snap, skip0=skip0, ct_std=x_dec)
        return s_band, s_Q, s_phasor, s_snap


def build_student_from_trunk(
    trunk_ckpt_path: Path,
    target_cfg: dict,
) -> tuple[nn.Module, dict]:
    """Build a `decoder_96_only=True` student and copy all shape-matching weights from `trunk_ckpt_path`."""
    ck = torch.load(trunk_ckpt_path, map_location="cpu", weights_only=False)
    src_sd = ck.get("ema_model") or ck["model"]
    student_cfg = copy.deepcopy(target_cfg)
    student_cfg["decoder_96_only"] = True
    student = build_v9_model(
        dict(student_cfg, triton_encoder_grad=False, triton_stem_grad=False),
        init_backbone="none",
        grad_checkpointing=False,
    )
    dst_sd = student.state_dict()
    merged = {}
    copied, reinit = 0, 0
    for k, v in dst_sd.items():
        if k in src_sd and tuple(src_sd[k].shape) == tuple(v.shape):
            merged[k] = src_sd[k].clone()
            copied += 1
        else:
            merged[k] = v
            reinit += 1
    student.load_state_dict(merged, strict=True)
    return student, {"copied_tensors": copied, "reinit_tensors": reinit, "cfg": student_cfg}


def save_distilled_dec96_checkpoint(
    student_model: nn.Module,
    ema_heads: _TrainableDec96Heads,
    student_cfg: dict,
    out_path: Path,
    *,
    teacher_ckpt: str,
    trunk_ckpt: str,
) -> None:
    """Save full strict student checkpoint with EMA-distilled dec96 heads."""
    sd = {k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()}
    for name in ("band", "Q", "phasor", "snap"):
        sub = getattr(ema_heads, name).state_dict()
        for k, v in sub.items():
            sd[f"heads.{name}.{k}"] = v.detach().cpu().clone()

    # Verify strict load on CPU before atomic write.
    verify_cfg = dict(student_cfg, phase_snap_triton=False, triton_encoder_grad=False, triton_stem_grad=False)
    check = build_v9_model(verify_cfg, init_backbone="none", grad_checkpointing=False)
    check.load_state_dict(sd, strict=True)
    del check

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": 0,
            "cfg": student_cfg,
            "ema_model": sd,
            "model": sd,
            "distilled_from_teacher": teacher_ckpt,
            "distilled_from_trunk": trunk_ckpt,
        },
        tmp,
    )
    os.replace(tmp, out_path)


def _masked_mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x * w).sum() / w.sum().clamp_min(1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill dec96 pixel-shuffle + snap heads from full-192³ teacher")
    ap.add_argument("--teacher-ckpt", type=Path, required=True)
    ap.add_argument("--trunk-ckpt", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--min-lr", type=float, default=2.0e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=202650)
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

    raw_cfg = json.loads(args.config.read_text())
    raw_cfg["warm_start"] = ""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(raw_cfg, tf)
        tmp_cfg_path = Path(tf.name)
    try:
        cfg = load_v9_config(tmp_cfg_path)
    finally:
        tmp_cfg_path.unlink(missing_ok=True)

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

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[DIST-DEC96] teacher={args.teacher_ckpt} trunk={args.trunk_ckpt} "
            f"steps={args.steps} world={world} batch={args.batch}/gpu lr={args.lr}",
            flush=True,
        )

    # 1) Frozen full-192³ teacher
    t_ck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    teacher = build_v9_model(
        dict(t_ck["cfg"], triton_encoder_grad=False, triton_stem_grad=False),
        init_backbone="none",
        grad_checkpointing=False,
    )
    teacher.load_state_dict(t_ck.get("ema_model") or t_ck["model"], strict=True)
    teacher = teacher.to(device=device).eval()
    teacher.enable_channels_last_3d()
    teacher.requires_grad_(False)
    del t_ck

    # 2) Student with frozen SlimPatchEmbed3d + ViT + 96³ decoder and trainable dec96 heads
    student, info = build_student_from_trunk(args.trunk_ckpt, cfg)
    student = student.to(device=device).eval()
    student.enable_channels_last_3d()
    student.requires_grad_(False)

    heads_mod = _TrainableDec96Heads(student.heads).to(device=device)
    heads_mod.requires_grad_(True)
    heads_mod.train()
    ema_heads = copy.deepcopy(heads_mod).eval()
    ema_heads.requires_grad_(False)

    if is_main:
        n_train = sum(p.numel() for p in heads_mod.parameters())
        print(
            f"[DIST-DEC96] trunk copied={info['copied_tensors']} reinit={info['reinit_tensors']} | "
            f"trainable heads={n_train/1e6:.2f}M params",
            flush=True,
        )

    ddp_heads = DDP(heads_mod, device_ids=[local_rank], output_device=local_rank) if is_ddp else heads_mod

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

    opt = torch.optim.AdamW(ddp_heads.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))

    def get_lr(step: int) -> float:
        if step < args.warmup:
            return args.lr * float(step + 1) / float(max(1, args.warmup))
        prog = min(max(float(step - args.warmup) / float(max(1, args.steps - args.warmup)), 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    t_win = time.monotonic()
    acc = {"loss": 0.0, "band": 0.0, "Q": 0.0, "phasor": 0.0, "snap": 0.0, "dice": 0.0}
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

        ct = batch["ct"].to(device, non_blocking=True)
        ctx = batch["context_ct"].to(device, non_blocking=True)
        origin = batch.get("fine_origin_cells")
        if origin is not None:
            origin = origin.to(device, non_blocking=True)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_out = teacher(ct, context_ct=ctx, fine_origin_cells=origin)
            t_band = t_out["band"].float()
            t_bp = t_band.sigmoid()
            t_Q = t_out["Q"].float()
            t_base_192 = t_out["base_192"].float()
            t_base_96 = t_out["base_96"].float()
            t_phasor = t_out["phasor_delta_96"].float()
            t_pre_snap = t_out["phi_192_pre_snap"].float()
            t_snap = t_out["snap_192"].float()

            x_dec, skips, (_, _, y_96, _) = student.decode(ct)

        fg = (ct[:, None] if ct.ndim == 4 else ct) != 0
        fg_f = fg.float()
        sheet_w = fg_f * (0.15 + 0.85 * (t_bp > 0.25).float())

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Feed teacher bp early for clean targets, switch snap bp to student bp after step 200 to eliminate exposure bias.
            s_band_pre = None
            s_band, s_Q, s_phasor, s_snap = ddp_heads(
                y_96, skips[0], x_dec, ct, t_base_192, t_base_96, t_pre_snap, t_bp, t_bp
            )
            l_band_bce = _masked_mean(F.binary_cross_entropy_with_logits(s_band, t_bp, reduction="none"), fg_f)
            l_band_mse = _masked_mean((s_band.clamp(-10.0, 10.0) - t_band.clamp(-10.0, 10.0)).square(), fg_f)
            l_band = l_band_bce + 0.05 * l_band_mse

            l_Q = _masked_mean((s_Q - t_Q).square().mean(dim=1, keepdim=True), sheet_w)
            l_phasor = F.smooth_l1_loss(s_phasor.float(), t_phasor, beta=0.05)
            l_snap = _masked_mean(F.smooth_l1_loss(s_snap.float(), t_snap, beta=0.02, reduction="none"), sheet_w)
            loss = 1.0 * l_band + 25.0 * l_Q + 10.0 * l_phasor + 20.0 * l_snap

        loss.backward()
        torch.nn.utils.clip_grad_norm_(ddp_heads.parameters(), 5.0)
        opt.step()

        with torch.no_grad():
            decay = min(args.ema, (1.0 + step) / (10.0 + step))
            for ep, sp in zip(ema_heads.parameters(), heads_mod.parameters()):
                ep.mul_(decay).add_(sp, alpha=1.0 - decay)
            pm = (s_band.detach() > 0.0) & fg
            tm = (t_band > 0.0) & fg
            dice = float((2.0 * (pm & tm).sum() / (pm.sum() + tm.sum()).clamp_min(1)).item())

        acc["loss"] += float(loss.detach().item())
        acc["band"] += float(l_band.detach().item())
        acc["Q"] += float(l_Q.detach().item())
        acc["phasor"] += float(l_phasor.detach().item())
        acc["snap"] += float(l_snap.detach().item())
        acc["dice"] += dice
        n_acc += 1

        if step % args.log_every == 0 or step == args.steps:
            stats = torch.tensor(
                [acc[k] / n_acc for k in ("loss", "band", "Q", "phasor", "snap", "dice")],
                device=device,
            )
            if is_ddp:
                dist.all_reduce(stats, op=dist.ReduceOp.AVG)
            if is_main:
                dt = max(time.monotonic() - t_win, 1e-6)
                cps = (n_acc * args.batch * world) / dt
                vram = torch.cuda.max_memory_allocated(device) / 1024**3
                v = stats.tolist()
                print(
                    f"[DIST-DEC96 {step:4d}/{args.steps}] lr={lr:.2e} loss={v[0]:.4f} | "
                    f"band={v[1]:.4f} (dice={v[5]:.4f}) Q={v[2]:.5f} phasor={v[3]:.5f} snap={v[4]:.5f} | "
                    f"{cps:.2f} crops/s vram={vram:.1f}G",
                    flush=True,
                )
            for k in acc:
                acc[k] = 0.0
            n_acc = 0
            t_win = time.monotonic()

    if is_ddp:
        dist.barrier()

    if is_main:
        out_init = args.out_dir / "distilled_dec96_init.pt"
        print(f"[DIST-DEC96] Saving verified strict checkpoint to {out_init} ...", flush=True)
        save_distilled_dec96_checkpoint(
            student,
            ema_heads,
            info["cfg"],
            out_init,
            teacher_ckpt=str(args.teacher_ckpt),
            trunk_ckpt=str(args.trunk_ckpt),
        )
        print(f"[DIST-DEC96] Done! Saved {out_init}", flush=True)

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
