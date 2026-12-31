"""Training & validation loop for AtlasMask3DSurfaceDecoder on a single RTX 5090 (32 GB).

Features:
  - `bf16` mixed precision + `channels_last_3d` + optional gradient checkpointing
  - AdamW (fused) + warmup + cosine decay + EMA (`0.995` with step warmup)
  - Periodic full validation on held-out `atlas30k` `384³` cubes (`mIoU`, `F1@0.5`, `SDF MAE vx`)
  - Saves multi-sheet colored XY CT audit figures (`val_viz_XXXXXX.png`) showing all decoded
    sheet instances side-by-side against ground-truth sheets on the `384³` cube!
  - Writes `train.jsonl` / `val.jsonl`, `last.pt`, `best.pt`, and periodic `ckpt_XXXXXX.pt`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from vesuvius.neural_tracing.winding_models.surface_decoder.dataset import (
    CachedMultiSheetDataset,
    collate_cubes,
)
from vesuvius.neural_tracing.winding_models.surface_decoder.losses import compute_mask3d_loss
from vesuvius.neural_tracing.winding_models.surface_decoder.model import AtlasMask3DSurfaceDecoder


def _lr_scale(step: int, total_steps: int, warmup: int, min_scale: float = 0.05) -> float:
    s = max(1, step)
    if s <= warmup:
        return float(s) / float(max(1, warmup))
    prog = min(1.0, float(s - warmup) / float(max(1, total_steps - warmup)))
    return min_scale + (1.0 - min_scale) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def _update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float, step: int) -> None:
    d = min(decay, (1.0 + step) / (10.0 + step))
    for p_ema, p in zip(ema.parameters(), model.parameters()):
        p_ema.lerp_(p.data, 1.0 - d)
    for b_ema, b in zip(ema.buffers(), model.buffers()):
        b_ema.copy_(b)


@torch.inference_mode()
def save_val_multisheet_figure(
    model: AtlasMask3DSurfaceDecoder,
    sample: dict,
    out_png: Path,
    device: torch.device,
    *,
    cls_thresh: float = 0.45,
) -> None:
    """Render 3 orthogonal XY slices of a 384³ val cube showing GT sheets vs all decoded instances."""
    preds_96 = sample["preds_96"][None].to(device, dtype=torch.bfloat16)
    y24_48 = sample["y24_48"][None].to(device, dtype=torch.bfloat16)
    y96_48 = sample["y96_48"][None].to(device, dtype=torch.bfloat16)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model(preds_96, y24_48, y96_48)
    dec = model.decode_dense_96(out, cls_thresh=cls_thresh)[0]
    m_logits = dec["mask_logits"].float().numpy()  # [K_sel, 96, 96, 96]
    sdfs = dec["sdf_pred"].float().numpy()         # [K_sel, 96, 96, 96]
    probs = dec["cls_prob"].numpy()

    ct_96 = sample["preds_96"][12].float().numpy()
    band_96 = sample["preds_96"][6].float().numpy()
    cos_96 = sample["preds_96"][0].float().numpy()

    # Build GT instance map on 96³ (`|sdf_vx| <= 3.5`)
    gt_inst = np.zeros((96, 96, 96), dtype=np.int32)
    for gi, sh in enumerate(sample["sheets"], start=1):
        idx = sh["idx"].numpy()
        sv = sh["sdf_vx"].numpy()
        on = np.abs(sv) <= 3.5
        if not on.any():
            continue
        fi = idx[on]
        z = fi // (96 * 96)
        rem = fi - z * (96 * 96)
        y = rem // 96
        x = rem - y * 96
        gt_inst[z, y, x] = gi

    # Build predicted instance map (argmax probability where prob > 0.5)
    pred_inst = np.zeros((96, 96, 96), dtype=np.int32)
    if len(m_logits) > 0:
        mp = 1.0 / (1.0 + np.exp(-np.clip(m_logits, -12, 12)))
        best_p = mp.max(axis=0)
        best_k = mp.argmax(axis=0) + 1
        pred_inst = np.where(best_p > 0.5, best_k, 0)

    cmap = plt.get_cmap("tab20")
    zs = (24, 48, 72)
    fig, axes = plt.subplots(3, 4, figsize=(16, 12), facecolor="#111")
    meta = sample.get("meta", {})
    fig.suptitle(
        f"{meta.get('scroll', '?')} 384³ Val Cube | GT sheets={len(sample['sheets'])} | "
        f"Decoded sheets={len(probs)} (p>={cls_thresh:.2f})",
        color="white", fontsize=12, y=0.99,
    )

    for r, iz in enumerate(zs):
        ct_s = ct_96[iz]
        lo, hi = np.percentile(ct_s, [2, 98])
        axes[r, 0].imshow(ct_s, cmap="gray", vmin=lo, vmax=hi)
        axes[r, 0].set_title(f"Z={iz*4}vx: CT + cos(2πφ)" if r == 0 else f"Z={iz*4}vx", color="white", fontsize=9)
        axes[r, 0].contour(cos_96[iz], levels=[0.85], colors="#00e5ff", linewidths=0.5, alpha=0.6)

        axes[r, 1].imshow(band_96[iz], cmap="inferno", vmin=0, vmax=1)
        axes[r, 1].set_title("Phase model band" if r == 0 else "", color="white", fontsize=9)

        # GT instances overlay on CT
        axes[r, 2].imshow(ct_s, cmap="gray", vmin=lo, vmax=hi)
        gt_sl = gt_inst[iz]
        rgba_gt = np.zeros((96, 96, 4), dtype=np.float32)
        for gid in np.unique(gt_sl):
            if gid <= 0:
                continue
            col = cmap((gid - 1) % 20)
            rgba_gt[gt_sl == gid] = [col[0], col[1], col[2], 0.72]
        axes[r, 2].imshow(rgba_gt)
        axes[r, 2].set_title("GT Sheets (atlas30k)" if r == 0 else "", color="#80ff80", fontsize=9)

        # Decoded instances + SDF==0 contours overlay on CT
        axes[r, 3].imshow(ct_s, cmap="gray", vmin=lo, vmax=hi)
        pr_sl = pred_inst[iz]
        rgba_pr = np.zeros((96, 96, 4), dtype=np.float32)
        for pid in np.unique(pr_sl):
            if pid <= 0:
                continue
            col = cmap((pid - 1) % 20)
            rgba_pr[pr_sl == pid] = [col[0], col[1], col[2], 0.68]
        axes[r, 3].imshow(rgba_pr)
        # Overlay exact decoded SDF==0 contours inside each active mask!
        for k_i in range(min(len(sdfs), 32)):
            m_k = (m_logits[k_i, iz] > 0.0)
            if m_k.sum() < 8:
                continue
            s_k = np.where(m_k, sdfs[k_i, iz], np.nan)
            try:
                axes[r, 3].contour(s_k, levels=[0.0], colors=["white"], linewidths=0.7)
            except Exception:
                pass
        axes[r, 3].set_title("Decoded Sheets + SDF=0" if r == 0 else "", color="#00e5ff", fontsize=9)
        for c in range(4):
            axes[r, c].axis("off")

    plt.tight_layout()
    fig.savefig(out_png, dpi=130, facecolor="#111")
    plt.close(fig)


@torch.inference_mode()
def run_validation(
    model: AtlasMask3DSurfaceDecoder,
    val_loader: DataLoader,
    device: torch.device,
    *,
    num_points: int = 16384,
) -> dict[str, float]:
    model.eval()
    acc: dict[str, list[float]] = {}
    for batch in val_loader:
        preds_96 = batch["preds_96"].to(device, dtype=torch.bfloat16, non_blocking=True)
        y24_48 = batch["y24_48"].to(device, dtype=torch.bfloat16, non_blocking=True)
        y96_48 = batch["y96_48"].to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(preds_96, y24_48, y96_48)
        _, metrics = compute_mask3d_loss(out, preds_96, batch["sheets"], num_points=num_points)
        for k, v in metrics.items():
            acc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/mnt/raid_nvme/atlas_surface_decoder_cache"))
    ap.add_argument("--out", type=Path, default=Path("local/checkpoints/surface_decoder_mask3d_v1"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--num-queries", type=int, default=64)
    ap.add_argument("--num-phase-queries", type=int, default=48)
    ap.add_argument("--num-dec-layers", type=int, default=9)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--mask-dim", type=int, default=128)
    ap.add_argument("--num-points", type=int, default=16384)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=202661)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    train_ds = CachedMultiSheetDataset(args.cache_dir, split="train", augment=True)
    val_ds = CachedMultiSheetDataset(args.cache_dir, split="val", augment=False)
    print(f"[data] train cubes={len(train_ds)}, val cubes={len(val_ds)}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
        collate_fn=collate_cubes,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_cubes,
    )

    model_cfg = {
        "in_preds_ch": 13,
        "y24_ch": 256,
        "y96_ch": 128,
        "d_model": args.d_model,
        "mask_dim": args.mask_dim,
        "num_queries": args.num_queries,
        "num_phase_queries": args.num_phase_queries,
        "num_dec_layers": args.num_dec_layers,
        "num_bottleneck_layers": 4,
        "num_heads": 8,
        "topk_48": 6144,
        "grad_checkpointing": bool(args.grad_ckpt),
    }
    model = AtlasMask3DSurfaceDecoder(**model_cfg).to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last_3d)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] AtlasMask3DSurfaceDecoder params={n_params/1e6:.2f}M (grad_ckpt={args.grad_ckpt})", flush=True)

    # Separate weight decay: no decay on norms/biases/embeddings
    decay_p, no_decay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "norm" in name or "bias" in name or "embed" in name:
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": args.weight_decay},
            {"params": no_decay_p, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.98),
        fused=(device.type == "cuda"),
    )

    start_step = 0
    best_iou = -1.0
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        ema_model.load_state_dict(ck["ema_model"], strict=True)
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_iou = float(ck.get("best_iou", -1.0))
        print(f"[resume] Resumed from {args.resume} at step {start_step} (best_iou={best_iou:.4f})", flush=True)

    train_log = args.out / "train.jsonl"
    val_log = args.out / "val.jsonl"

    it = iter(train_loader)
    t_win = time.monotonic()
    cubes_win = 0
    log_acc: dict[str, list[float]] = {}

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        scale = _lr_scale(step, args.steps, args.warmup, min_scale=0.05)
        cur_lr = args.lr * scale
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_metrics: dict[str, list[float]] = {}

        for _ in range(args.accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)

            preds_96 = batch["preds_96"].to(device, dtype=torch.bfloat16, non_blocking=True)
            y24_48 = batch["y24_48"].to(device, dtype=torch.bfloat16, non_blocking=True)
            y96_48 = batch["y96_48"].to(device, dtype=torch.bfloat16, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(preds_96, y24_48, y96_48)
            loss, metrics = compute_mask3d_loss(out, preds_96, batch["sheets"], num_points=args.num_points)
            (loss / float(args.accum)).backward()
            cubes_win += preds_96.shape[0]
            for k, v in metrics.items():
                step_metrics.setdefault(k, []).append(v)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        opt.step()
        _update_ema(ema_model, model, args.ema, step)

        for k, vals in step_metrics.items():
            log_acc.setdefault(k, []).append(float(np.mean(vals)))

        if step % args.log_every == 0 or step == start_step + 1:
            dt = max(1e-3, time.monotonic() - t_win)
            cps = cubes_win / dt
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            row = {k: round(float(np.mean(v)), 4) for k, v in log_acc.items()}
            row.update({"step": step, "lr": cur_lr, "grad_norm": round(grad_norm, 3), "cubes_per_s": round(cps, 2), "vram_gb": round(vram_gb, 2)})
            with train_log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"[IT {step:05d}/{args.steps}] loss={row.get('loss_total', 0):.3f} "
                f"bce={row.get('bce', 0):.3f} dice={row.get('dice', 0):.3f} sdf={row.get('sdf', 0):.3f} "
                f"excl={row.get('excl', 0):.3f} | iou={row.get('iou', 0)*100:.1f}% f1@50={row.get('f1_50', 0)*100:.1f}% "
                f"sdf_mae={row.get('sdf_mae_vx', 0):.2f}vx | gn={grad_norm:.2f} lr={cur_lr:.2e} "
                f"| {cps:.2f} cubes/s vram={vram_gb:.1f}G",
                flush=True,
            )
            log_acc.clear()
            t_win = time.monotonic()
            cubes_win = 0

        if step % args.val_every == 0 or step == args.steps:
            t_v0 = time.monotonic()
            val_m = run_validation(ema_model, val_loader, device, num_points=args.num_points)
            dt_v = time.monotonic() - t_v0
            val_m["step"] = step
            with val_log.open("a") as f:
                f.write(json.dumps(val_m) + "\n")
            print(
                f"[VAL {step:05d}] loss={val_m.get('loss_total', 0):.3f} "
                f"iou={val_m.get('iou', 0)*100:.2f}% f1@50={val_m.get('f1_50', 0)*100:.2f}% "
                f"sdf_mae={val_m.get('sdf_mae_vx', 0):.2f}vx "
                f"bce={val_m.get('bce', 0):.3f} dice={val_m.get('dice', 0):.3f} excl={val_m.get('excl', 0):.3f} "
                f"({dt_v:.1f}s)",
                flush=True,
            )
            # Save multi-sheet XY audit visualization on first val cube
            try:
                save_val_multisheet_figure(
                    ema_model, val_ds[0], args.out / f"val_viz_{step:06d}.png", device
                )
            except Exception as e:
                print(f"  [warn] val viz failed: {e}", flush=True)

            payload = {
                "step": step,
                "cfg": model_cfg,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "opt": opt.state_dict(),
                "val_metrics": val_m,
                "best_iou": max(best_iou, val_m.get("iou", -1.0)),
            }
            tmp_last = args.out / "last.tmp.pt"
            torch.save(payload, tmp_last)
            tmp_last.replace(args.out / "last.pt")

            if val_m.get("iou", -1.0) > best_iou:
                best_iou = float(val_m["iou"])
                tmp_best = args.out / "best.tmp.pt"
                torch.save(payload, tmp_best)
                tmp_best.replace(args.out / "best.pt")
                print(f"  [BEST] New best val IoU = {best_iou*100:.2f}% -> best.pt", flush=True)

            if step % args.ckpt_every == 0:
                torch.save(payload, args.out / f"ckpt_{step:06d}.pt")
            model.train()


if __name__ == "__main__":
    main()
