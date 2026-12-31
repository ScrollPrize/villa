"""End-to-end DDP distillation of a patch=12 (16³ token) slim_v2+dec96+snap student from a 24³+dec192 teacher.

Warm-starts all shape-matching weights (14 ViT blocks, decoder, dec96 heads, SlimPatchEmbed3d stages 0-2)
from `trunk_ckpt` (leaving only stage3 stride-3 fresh), and distills the full student end-to-end against
a frozen 24³+dec192 teacher's physical outputs (`phi_global`, `phi_96`, `phi_192`, `band`, `Q`) on real
augmented training cubes, then saves a verified strict `distilled_p12_init.pt` for 15k full-decay training.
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
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .ct_augmentation import NativeCTAugment
from .dataset import collate_v9_batch
from .model import build_v9_model
from .train import build_train_dataset, load_v9_config


def _masked_mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x * w).sum() / w.sum().clamp_min(1.0)


def _signed_phase_match_loss(
    s_phi: torch.Tensor,
    t_phi: torch.Tensor,
    w: torch.Tensor,
    *,
    beta: float = 0.10,
    fixed_signs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample signed `(s in {+1, -1}, c)` SmoothL1 phase match, returning `(loss, best_sign)`."""
    b = int(s_phi.shape[0])
    sf = s_phi.float().reshape(b, -1)
    tf = t_phi.float().reshape(b, -1)
    wf = w.float().reshape(b, -1)
    wsum = wf.sum(dim=1, keepdim=True).clamp_min(1.0)

    losses = []
    signs = []
    for i in range(b):
        wi = wf[i]
        ws = wsum[i]
        cand_signs = (float(fixed_signs[i].item()),) if fixed_signs is not None else (1.0, -1.0)
        best_l = None
        best_s = cand_signs[0]
        for sgn in cand_signs:
            diff = sf[i] - sgn * tf[i]
            # Weighted mean offset (detached so gradients match slope & wrap count cleanly)
            c = ((diff.detach() * wi).sum() / ws).detach()
            l = (F.smooth_l1_loss(diff - c, torch.zeros_like(diff), beta=beta, reduction="none") * wi).sum() / ws
            if best_l is None or float(l.detach().item()) < float(best_l.detach().item()):
                best_l = l
                best_s = sgn
        losses.append(best_l)
        signs.append(best_s)
    return torch.stack(losses).mean(), torch.tensor(signs, device=s_phi.device, dtype=torch.float32)


def build_p12_student_from_trunk(trunk_ckpt_path: Path, target_cfg: dict) -> tuple[torch.nn.Module, dict]:
    """Build a `token_patch_size=12`, `slim_v2`, `decoder_96_only=True` student and copy all shape-matching weights."""
    ck = torch.load(trunk_ckpt_path, map_location="cpu", weights_only=False)
    src_sd = ck.get("ema_model") or ck["model"]
    student_cfg = copy.deepcopy(target_cfg)
    student_cfg["down_projection_arch"] = "slim_v2"
    student_cfg["token_patch_size"] = 12
    student_cfg["decoder_96_only"] = True
    student = build_v9_model(
        dict(student_cfg, triton_encoder_grad=False),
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


def save_distilled_p12_checkpoint(
    ema_model: torch.nn.Module,
    student_cfg: dict,
    out_path: Path,
    *,
    teacher_ckpt: str,
    trunk_ckpt: str,
) -> None:
    """Save verified strict student EMA checkpoint ready for `train.py` warm-start."""
    sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill patch=12 (16³ tokens) slim_v2+dec96+snap from 24³+dec192 teacher")
    ap.add_argument("--teacher-ckpt", type=Path, required=True)
    ap.add_argument("--trunk-ckpt", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--tok-warmup-steps", type=int, default=600,
                    help="Stage 1a: align stage3+final_proj to downsampled 24³->16³ teacher tokens before unfreezing ViT")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--dp-lr", type=float, default=1.5e-4)
    ap.add_argument("--bb-lr", type=float, default=2.0e-5)
    ap.add_argument("--dec-lr", type=float, default=5.0e-5)
    ap.add_argument("--min-scale", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=202660)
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
    cfg["steps"] = args.steps + args.tok_warmup_steps + 64
    cfg["coarse_random_origin"] = False  # centered 384³ box so 24³ teacher and 16³ student cover identical voxels!
    cfg["siamese_overlap_weight"] = 0.0
    cfg["coarse_siamese_weight"] = 0.0
    cfg["neighbor_batch_prob"] = 0.0
    cfg["points_per_sheet"] = 16
    cfg["quad_backend"] = "cpu"
    cfg["seed"] = args.seed

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[DIST-P12] teacher={args.teacher_ckpt} trunk={args.trunk_ckpt} "
            f"steps={args.steps} world={world} batch={args.batch}/gpu "
            f"lrs=(dp={args.dp_lr}, bb={args.bb_lr}, dec={args.dec_lr})",
            flush=True,
        )

    # 1) Frozen 24³+dec192 teacher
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

    # 2) Full patch=12 (16³ tokens) student
    student, info = build_p12_student_from_trunk(args.trunk_ckpt, cfg)
    student = student.to(device=device)
    student.enable_channels_last_3d()
    student.train()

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

    # Phase 1a: Warm-align ONLY stage3 + final_proj to teacher's 24³->16³ tokens (keeps ViT & decoder intact!).
    if args.tok_warmup_steps > 0:
        from .model import normalize_ct
        ct_norm = str(cfg["ct_norm"])
        stage3_mod = torch.nn.Sequential(student.backbone.down_projection.stage3, student.backbone.down_projection.final_proj)
        ddp_s3 = DDP(stage3_mod, device_ids=[local_rank], output_device=local_rank) if is_ddp else stage3_mod
        opt_s3 = torch.optim.AdamW(ddp_s3.parameters(), lr=2.0e-3, weight_decay=1e-4, betas=(0.9, 0.98))
        t_dp = teacher.backbone.down_projection
        s_dp = student.backbone.down_projection
        t_w = time.monotonic()
        acc_s3 = [0.0, 0.0, 0.0]
        n_s3 = 0
        for step in range(1, args.tok_warmup_steps + 1):
            w_lr = 2.0e-3 * min(1.0, step / 50.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / args.tok_warmup_steps)))
            for pg in opt_s3.param_groups:
                pg["lr"] = w_lr
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            if augment_ct is not None:
                augment_ct(batch, device)
            xf = normalize_ct(batch["ct"].to(device, non_blocking=True), mode=ct_norm)
            xc = normalize_ct(batch["context_ct"].to(device, non_blocking=True), mode=ct_norm)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_tf = F.interpolate(t_dp(xf, return_skips=False).float(), size=(16, 16, 16), mode="trilinear", align_corners=False)
                t_tc = F.interpolate(t_dp(xc, return_skips=False).float(), size=(16, 16, 16), mode="trilinear", align_corners=False)
                # Frozen slim stages 0..2 -> s2 (48³)
                def _to_s2(x_in):
                    x_c = x_in.contiguous(memory_format=torch.channels_last_3d)
                    h0 = s_dp.stem(x_c)
                    s1 = s_dp.stage1_act(s_dp.stage1_n2(s_dp.stage1_c2(s_dp.stage1_c1(h0))) + s_dp.stage1_skip(h0))
                    return s_dp.stage2(s1)
                s2_f = _to_s2(xf)
                s2_c = _to_s2(xc)
            opt_s3.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_f = ddp_s3(s2_f).float()
                p_c = ddp_s3(s2_c).float()
                lf = (p_f - t_tf).square().mean() / t_tf.square().mean().clamp_min(1e-6) + 0.5 * (1.0 - F.cosine_similarity(p_f, t_tf, dim=1).mean())
                lc = (p_c - t_tc).square().mean() / t_tc.square().mean().clamp_min(1e-6) + 0.5 * (1.0 - F.cosine_similarity(p_c, t_tc, dim=1).mean())
                loss_s3 = lf + lc
            loss_s3.backward()
            torch.nn.utils.clip_grad_norm_(ddp_s3.parameters(), 5.0)
            opt_s3.step()
            with torch.no_grad():
                cf = float(F.cosine_similarity(p_f, t_tf, dim=1).mean().item())
                cc = float(F.cosine_similarity(p_c, t_tc, dim=1).mean().item())
            acc_s3[0] += float(loss_s3.detach().item()); acc_s3[1] += cf; acc_s3[2] += cc; n_s3 += 1
            if step % args.log_every == 0 or step == args.tok_warmup_steps:
                st = torch.tensor([v / n_s3 for v in acc_s3], device=device)
                if is_ddp:
                    dist.all_reduce(st, op=dist.ReduceOp.AVG)
                if is_main:
                    cps = (n_s3 * args.batch * world) / max(time.monotonic() - t_w, 1e-6)
                    print(f"[DIST-P12-TOK {step:4d}/{args.tok_warmup_steps}] lr={w_lr:.2e} loss={st[0]:.4f} cos_f={st[1]:.4f} cos_c={st[2]:.4f} | {cps:.1f} crops/s", flush=True)
                acc_s3 = [0.0, 0.0, 0.0]; n_s3 = 0; t_w = time.monotonic()
        del ddp_s3, opt_s3, stage3_mod
        if is_ddp:
            dist.barrier()

    ema_student = copy.deepcopy(student).eval()
    ema_student.requires_grad_(False)

    param_groups = student.parameter_groups(
        down_projection_lr=args.dp_lr,
        backbone_lr=args.bb_lr,
        extra_backbone_lr=args.bb_lr * 1.5,
        decoder_lr=args.dec_lr,
        head_lr=args.dec_lr,
        localizer_lr=args.dec_lr,
        snap_lr=args.dec_lr,
        coarse_lr=args.dec_lr,
    )
    base_lrs = [g["lr"] for g in param_groups]
    if is_main:
        pcounts = {g["name"]: round(sum(p.numel() for p in g["params"]) / 1e6, 2) for g in param_groups}
        print(
            f"[DIST-P12] trunk copied={info['copied_tensors']} reinit={info['reinit_tensors']} | params(M)={pcounts}",
            flush=True,
        )

    ddp_student = DDP(student, device_ids=[local_rank], output_device=local_rank) if is_ddp else student

    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4, betas=(0.9, 0.98))

    def get_scale(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / float(max(1, args.warmup))
        prog = min(max(float(step - args.warmup) / float(max(1, args.steps - args.warmup)), 0.0), 1.0)
        return args.min_scale + 0.5 * (1.0 - args.min_scale) * (1.0 + math.cos(math.pi * prog))

    t_win = time.monotonic()
    acc = {"loss": 0.0, "pg": 0.0, "p96": 0.0, "p192": 0.0, "band": 0.0, "Q": 0.0, "dice": 0.0}
    n_acc = 0

    for step in range(1, args.steps + 1):
        sc = get_scale(step - 1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * sc

        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        if augment_ct is not None:
            augment_ct(batch, device)

        ct = batch["ct"].to(device, non_blocking=True)
        ctx = batch["context_ct"].to(device, non_blocking=True)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_out = teacher(ct, context_ct=ctx)
            t_pg_16 = F.interpolate(t_out["phi_global"].float(), size=(16, 16, 16), mode="trilinear", align_corners=False)
            t_p96 = t_out["phi_96"].float()
            t_p192 = t_out["phi_192"].float()
            t_band = t_out["band"].float()
            t_bp = t_band.sigmoid()
            t_Q = t_out["Q"].float()

        fg_192 = ((ct[:, None] if ct.ndim == 4 else ct) != 0).float()
        fg_ctx_16 = (F.avg_pool3d(((ctx[:, None] if ctx.ndim == 4 else ctx) != 0).float(), 12, 12) > 0.25).float()
        w_192 = fg_192 * (0.05 + 0.95 * t_bp.square())
        w_96 = F.avg_pool3d(w_192, 2, 2)
        sheet_w = fg_192 * (0.15 + 0.85 * (t_bp > 0.25).float())

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_out = ddp_student(ct, context_ct=ctx)
            # Use a single consistent sign per sample across the whole phase pyramid (pg -> p96 -> p192).
            l_pg, sgn = _signed_phase_match_loss(s_out["phi_global"], t_pg_16, fg_ctx_16, beta=0.15)
            l_p96, _ = _signed_phase_match_loss(s_out["phi_96"], t_p96, w_96, beta=0.10, fixed_signs=sgn)
            l_p192, _ = _signed_phase_match_loss(s_out["phi_192"], t_p192, w_192, beta=0.05, fixed_signs=sgn)

            s_band = s_out["band"].float()
            l_band = _masked_mean(F.binary_cross_entropy_with_logits(s_band, t_bp, reduction="none"), fg_192)
            l_band = l_band + 0.05 * _masked_mean((s_band.clamp(-10.0, 10.0) - t_band.clamp(-10.0, 10.0)).square(), fg_192)
            l_Q = _masked_mean((s_out["Q"].float() - t_Q).square().mean(dim=1, keepdim=True), sheet_w)
            loss = 1.0 * l_pg + 1.0 * l_p96 + 2.0 * l_p192 + 4.0 * l_band + 20.0 * l_Q

        loss.backward()
        torch.nn.utils.clip_grad_norm_(ddp_student.parameters(), 10.0)
        opt.step()

        with torch.no_grad():
            decay = min(args.ema, (1.0 + step) / (10.0 + step))
            for ep, sp in zip(ema_student.parameters(), student.parameters()):
                ep.mul_(decay).add_(sp, alpha=1.0 - decay)
            pm = (s_band.detach() > 0.0) & (fg_192 > 0.5)
            tm = (t_band > 0.0) & (fg_192 > 0.5)
            dice = float((2.0 * (pm & tm).sum() / (pm.sum() + tm.sum()).clamp_min(1)).item())

        acc["loss"] += float(loss.detach().item())
        acc["pg"] += float(l_pg.detach().item())
        acc["p96"] += float(l_p96.detach().item())
        acc["p192"] += float(l_p192.detach().item())
        acc["band"] += float(l_band.detach().item())
        acc["Q"] += float(l_Q.detach().item())
        acc["dice"] += dice
        n_acc += 1

        if step % args.log_every == 0 or step == args.steps:
            stats = torch.tensor(
                [acc[k] / n_acc for k in ("loss", "pg", "p96", "p192", "band", "Q", "dice")],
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
                    f"[DIST-P12 {step:4d}/{args.steps}] sc={sc:.3f} loss={v[0]:.4f} | "
                    f"pg={v[1]:.4f} p96={v[2]:.4f} p192={v[3]:.4f} | "
                    f"band={v[4]:.4f}(dice={v[6]:.4f}) Q={v[5]:.5f} | "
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
        out_init = args.out_dir / "distilled_p12_init.pt"
        print(f"[DIST-P12] Saving verified strict checkpoint to {out_init} ...", flush=True)
        save_distilled_p12_checkpoint(
            ema_student,
            info["cfg"],
            out_init,
            teacher_ckpt=str(args.teacher_ckpt),
            trunk_ckpt=str(args.trunk_ckpt),
        )
        print(f"[DIST-P12] Done! Saved {out_init}", flush=True)

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
