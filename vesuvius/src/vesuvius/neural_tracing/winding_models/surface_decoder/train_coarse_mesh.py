"""Trainer, self-continuation scheduled sampling & Hub visual audits for PromptedMeshCoarseHead."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vesuvius.neural_tracing.winding_models.surface_decoder.coarse_mesh_dataset import (
    PromptedMeshCoarseDataset,
    collate_coarse_mesh_batch,
)
from vesuvius.neural_tracing.winding_models.surface_decoder.coarse_mesh_model import PromptedMeshCoarseHead
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_losses import compute_prompted_mesh_loss
from vesuvius.neural_tracing.winding_models.surface_decoder.train_mesh import _lr_scale, _update_ema


@torch.inference_mode()
def save_val_coarse_figure(
    model: PromptedMeshCoarseHead,
    samples: list[dict],
    out_png: Path,
    device: torch.device,
) -> None:
    """Render 3 orthogonal CT slices (XY, XZ, YZ) + 41x41 normal-error map for 3 held-out val sheets."""
    n_show = min(3, len(samples))
    fig, axes = plt.subplots(n_show, 4, figsize=(16, 4.2 * n_show), facecolor="#111")
    if n_show == 1:
        axes = axes[None, :]

    for r in range(n_show):
        s = samples[r]
        ct_192 = s["ct_192"][None].to(device, dtype=torch.bfloat16)
        phi_24 = s["phi_24"][None].to(device, dtype=torch.bfloat16)
        grad_24 = s["grad_24"][None].to(device, dtype=torch.bfloat16)
        cfeat_24 = s["cfeat_24"][None].to(device, dtype=torch.bfloat16)
        seed = s["seed_zyx"][None].to(device)
        frame = s["frame_uvn"][None].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(ct_192, phi_24, grad_24, cfeat_24, seed, frame)
        pred_pts = out["pts_list"][-1][0].float().cpu().numpy()
        ex_prob = out["exist_list"][-1][0].sigmoid().cpu().numpy()
        gt_pts = s["gt_pts"].numpy()
        gt_nrm = s["gt_nrm"].numpy()
        gt_val = s["gt_valid"].numpy()
        p0 = s["seed_zyx"].numpy()
        ct_192_np = s["ct_192"].float().numpy()  # [192, 192, 192] @ 2 vx

        diff = pred_pts - gt_pts
        err = np.linalg.norm(diff, axis=-1)
        n_err = np.abs((diff * gt_nrm).sum(axis=-1))
        m_err = float(err[gt_val].mean()) if gt_val.any() else 0.0
        nm_err = float(n_err[gt_val].mean()) if gt_val.any() else 0.0
        np50 = float(np.median(n_err[gt_val])) if gt_val.any() else 0.0
        nw1 = float((n_err[gt_val] <= 1.0).mean() * 100.0) if gt_val.any() else 0.0
        meta = s.get("meta", {})

        iz = int(np.clip(round(p0[0] / 2.0), 0, 191))
        iy = int(np.clip(round(p0[1] / 2.0), 0, 191))
        ix = int(np.clip(round(p0[2] / 2.0), 0, 191))

        def _plot_slice(ax, img, axis: int, slice_vx: float, title: str):
            lo, hi = np.percentile(img, [2, 98])
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="upper")
            ci_x, ci_y = (2, 1) if axis == 0 else ((2, 0) if axis == 1 else (1, 0))
            near_gt = gt_val & (np.abs(gt_pts[..., axis] - slice_vx) <= 6.0)
            if near_gt.any():
                ax.scatter(gt_pts[near_gt, ci_x] / 2.0, gt_pts[near_gt, ci_y] / 2.0, s=7, c="#2ecc71", alpha=0.85)
            near_pr = (ex_prob > 0.35) & (np.abs(pred_pts[..., axis] - slice_vx) <= 6.0)
            if near_pr.any():
                ax.scatter(pred_pts[near_pr, ci_x] / 2.0, pred_pts[near_pr, ci_y] / 2.0, s=5, c="#00e5ff", alpha=0.9)
            ax.scatter([p0[ci_x] / 2.0], [p0[ci_y] / 2.0], s=70, marker="*", c="#ffd600", edgecolors="black", linewidths=0.5, zorder=5)
            ax.set_xlim(0, 191); ax.set_ylim(191, 0)
            ax.set_title(title, color="white", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])

        _plot_slice(axes[r, 0], ct_192_np[iz], 0, iz * 2.0, f"{meta.get('scroll', '?')} XY (Z={iz*2}vx) | n_err={nm_err:.2f}vx (v2v={m_err:.2f})")
        _plot_slice(axes[r, 1], ct_192_np[:, iy, :], 1, iy * 2.0, f"XZ (Y={iy*2}vx) | n_p50={np50:.2f}vx")
        _plot_slice(axes[r, 2], ct_192_np[:, :, ix], 2, ix * 2.0, f"YZ (X={ix*2}vx) | n<=1vx: {nw1:.1f}%")

        err_img = np.where(gt_val, n_err, np.nan)
        im = axes[r, 3].imshow(err_img, cmap="turbo", vmin=0.0, vmax=4.0)
        axes[r, 3].scatter([20], [20], s=60, marker="*", c="white", edgecolors="black", linewidths=0.6)
        axes[r, 3].set_title("41×41 Normal Err (vx, 0..4)", color="white", fontsize=9)
        axes[r, 3].set_xticks([]); axes[r, 3].set_yticks([])
        cbar = fig.colorbar(im, ax=axes[r, 3], fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors="white", labelsize=7)

    fig.suptitle("PromptedMeshCoarseHead (Coarse-Only + 2-vx CT) Val Audit (Green=GT, Cyan=Pred, Star=Seed)", color="white", fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    tmp.replace(out_png)


@torch.inference_mode()
def run_validation(model: PromptedMeshCoarseHead, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Evaluate BOTH cold single-click AND true 2-pass self-prediction continuation on held-out val cubes."""
    model.eval()
    acc: dict[str, list[float]] = {}
    cont_n_err, cont_n_p50, cont_nw1, cont_nskip = [], [], [], []

    for batch in loader:
        ct_192 = batch["ct_192"].to(device, dtype=torch.bfloat16, non_blocking=True)
        fg_48 = batch["fg_48"].to(device, non_blocking=True)
        phi_24 = batch["phi_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
        grad_24 = batch["grad_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
        cfeat_24 = batch["cfeat_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
        seed = batch["seed_zyx"].to(device, non_blocking=True)
        frame = batch["frame_uvn"].to(device, non_blocking=True)
        gt_pts = batch["gt_pts"].to(device, non_blocking=True)
        gt_nrm = batch["gt_nrm"].to(device, non_blocking=True)
        gt_val = batch["gt_valid"].to(device, non_blocking=True)

        band_96 = F.interpolate(fg_48[:, None].float(), size=(96, 96, 96), mode="nearest")

        # Pass 1: Pure single-click prediction
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out1 = model(ct_192, phi_24, grad_24, cfeat_24, seed, frame)
        _, metrics = compute_prompted_mesh_loss(out1, None, gt_pts, gt_nrm, gt_val, band_96=band_96)
        for k, v in metrics.items():
            acc.setdefault(k, []).append(v)

        # Pass 2: True self-continuation (feed Pass 1's OWN predicted first 16 rows as prev_pts -> evaluate remaining rows!)
        self_pts1 = out1["pts_list"][-1].float()
        pm_cont = torch.zeros_like(gt_val)
        pm_cont[:, :16, :] = gt_val[:, :16, :]
        pm_cont[:, 20, 20] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out2 = model(ct_192, phi_24, grad_24, cfeat_24, seed, frame, prev_pts=self_pts1, prev_mask=pm_cont)
        pred2 = out2["pts_list"][-1].float()
        eval_new = gt_val & (~pm_cont)
        if eval_new.any():
            nd = ((pred2 - gt_pts) * gt_nrm).sum(dim=-1).abs()[eval_new]
            cont_n_err.append(float(nd.mean().item()))
            cont_n_p50.append(float(torch.quantile(nd, 0.50).item()))
            cont_nw1.append(float((nd <= 1.0).float().mean().item()))
            cont_nskip.append(float((nd > 6.0).float().mean().item()))

    res = {k: float(np.mean(v)) for k, v in acc.items()}
    if cont_n_err:
        res["cont_norm_err_vx"] = float(np.mean(cont_n_err))
        res["cont_norm_p50_vx"] = float(np.mean(cont_n_p50))
        res["cont_norm_within_1vx"] = float(np.mean(cont_nw1))
        res["cont_norm_skip_gt6vx"] = float(np.mean(cont_nskip))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/mnt/raid_nvme/atlas_surface_decoder_coarse_cache"))
    ap.add_argument("--out", type=Path, default=Path("local/checkpoints/prompted_mesh_coarse_v1"))
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--num-iters", type=int, default=6)
    ap.add_argument("--self-pred-prob", type=float, default=0.35, help="Prob of scheduled sampling with own EMA prediction")
    ap.add_argument("--self-pred-start", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=202691)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng_ss = np.random.default_rng(args.seed + 7)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    train_ds = PromptedMeshCoarseDataset(args.cache_dir, split="train", augment=True)
    val_ds = PromptedMeshCoarseDataset(args.cache_dir, split="val", augment=False, val_prompt_mode="single", samples_per_val_cube=2)
    print(f"[data] coarse train cubes={len(train_ds)}, val mesh prompts={len(val_ds)}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
        collate_fn=collate_coarse_mesh_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_coarse_mesh_batch,
    )

    model_cfg = {
        "cfeat_ch": 256,
        "f96_ch": 48,
        "f48_ch": 128,
        "f24_ch": 192,
        "hidden_dim": args.hidden_dim,
        "num_iters": args.num_iters,
        "num_heads": 8,
        "grid_size": 41,
        "step_vx": 8.0,
        "grad_checkpointing": bool(args.grad_ckpt),
    }
    model = PromptedMeshCoarseHead(**model_cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] PromptedMeshCoarseHead params={n_params:.2f}M (iters={args.num_iters}, grad_ckpt={args.grad_ckpt})", flush=True)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=(device.type == "cuda"),
    )

    start_step = 0
    best_err = 1e9
    if args.resume is not None and args.resume.is_file():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        ema_model.load_state_dict(ck["ema_model"], strict=True)
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_err = float(ck.get("best_err", 1e9))
        print(f"[resume] Resumed from {args.resume} at step {start_step} (best_err={best_err:.3f}vx)", flush=True)

    viz_indices = np.linspace(0, len(val_ds) - 1, min(3, len(val_ds)), dtype=int).tolist()
    viz_samples = [val_ds[i] for i in viz_indices]

    train_log = args.out / "train.jsonl"
    val_log = args.out / "val.jsonl"

    it = iter(train_loader)
    t_win = time.monotonic()
    cubes_win = 0
    log_acc: dict[str, list[float]] = {}

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        cur_lr = args.lr * _lr_scale(step, args.steps, args.warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_m: dict[str, list[float]] = {}
        for _ in range(args.accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)

            ct_192 = batch["ct_192"].to(device, dtype=torch.bfloat16, non_blocking=True)
            fg_48 = batch["fg_48"].to(device, non_blocking=True)
            phi_24 = batch["phi_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
            grad_24 = batch["grad_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
            cfeat_24 = batch["cfeat_24"].to(device, dtype=torch.bfloat16, non_blocking=True)
            seed = batch["seed_zyx"].to(device, non_blocking=True)
            frame = batch["frame_uvn"].to(device, non_blocking=True)
            gt_pts = batch["gt_pts"].to(device, non_blocking=True)
            gt_nrm = batch["gt_nrm"].to(device, non_blocking=True)
            gt_val = batch["gt_valid"].to(device, non_blocking=True)
            prev_pts = batch["prev_pts"].to(device, non_blocking=True)
            prev_mask = batch["prev_mask"].to(device, non_blocking=True)

            # Scheduled sampling: feed the model's OWN EMA prediction as `prev_pts` on continuation prompts!
            if step >= args.self_pred_start and rng_ss.random() < args.self_pred_prob:
                cont_b = prev_mask.sum(dim=(1, 2)) > 1.5
                if cont_b.any():
                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        out_self = ema_model(
                            ct_192[cont_b], phi_24[cont_b], grad_24[cont_b], cfeat_24[cont_b], seed[cont_b], frame[cont_b]
                        )
                    self_pts = out_self["pts_list"][-1].float()
                    b_idxs = torch.nonzero(cont_b, as_tuple=False).view(-1)
                    prev_pts = prev_pts.clone()
                    for k_i, bi in enumerate(b_idxs.tolist()):
                        pm_b = prev_mask[bi] & gt_val[bi]
                        if pm_b.any():
                            nd = ((self_pts[k_i] - gt_pts[bi]) * gt_nrm[bi]).sum(dim=-1).abs()[pm_b]
                            if float(torch.median(nd).item()) < 3.0:
                                prev_pts[bi] = self_pts[k_i]

            band_96 = F.interpolate(fg_48[:, None].float(), size=(96, 96, 96), mode="nearest")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(ct_192, phi_24, grad_24, cfeat_24, seed, frame, prev_pts=prev_pts, prev_mask=prev_mask)
            loss, metrics = compute_prompted_mesh_loss(out, None, gt_pts, gt_nrm, gt_val, band_96=band_96)
            (loss / float(args.accum)).backward()
            cubes_win += ct_192.shape[0]
            for k, v in metrics.items():
                step_m.setdefault(k, []).append(v)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        opt.step()
        _update_ema(ema_model, model, args.ema, step)

        for k, vals in step_m.items():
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
                f"[IT {step:05d}/{args.steps}] loss={row['loss_total']:.3f} "
                f"n_err={row['norm_err_vx']:.2f}vx (p50={row['norm_p50_vx']:.2f} <=1vx={row['norm_within_1vx']*100:.1f}% nskip>6={row['norm_skip_gt6vx']*100:.1f}%) "
                f"v2v={row['mean_err_vx']:.2f}vx deg={row['normal_deg']:.1f} edge={row['edge_err_vx']:.2f}vx | gn={grad_norm:.2f} lr={cur_lr:.2e} "
                f"| {cps:.2f} meshes/s vram={vram_gb:.1f}G",
                flush=True,
            )
            log_acc.clear()
            t_win = time.monotonic()
            cubes_win = 0

        if step % args.val_every == 0 or step == args.steps:
            t_v0 = time.monotonic()
            val_m = run_validation(ema_model, val_loader, device)
            dt_v = time.monotonic() - t_v0
            val_m["step"] = step
            with val_log.open("a") as f:
                f.write(json.dumps(val_m) + "\n")
            print(
                f"[VAL {step:05d}] loss={val_m['loss_total']:.3f} "
                f"n_err={val_m['norm_err_vx']:.2f}vx (p50={val_m['norm_p50_vx']:.2f} p90={val_m['norm_p90_vx']:.2f} <=1vx={val_m['norm_within_1vx']*100:.1f}% nskip>6={val_m['norm_skip_gt6vx']*100:.1f}%) "
                f"| self_cont: n_err={val_m.get('cont_norm_err_vx', 0):.2f}vx (p50={val_m.get('cont_norm_p50_vx', 0):.2f} <=1vx={val_m.get('cont_norm_within_1vx', 0)*100:.1f}%) "
                f"v2v={val_m['mean_err_vx']:.2f}vx ({dt_v:.1f}s)",
                flush=True,
            )
            try:
                save_val_coarse_figure(ema_model, viz_samples, args.out / f"val_viz_{step:06d}.png", device)
            except Exception as e:
                print(f"  [warn] val viz failed: {e}", flush=True)

            sel_metric = 0.5 * float(val_m["norm_err_vx"]) + 0.5 * float(val_m.get("cont_norm_err_vx", val_m["norm_err_vx"]))
            payload = {
                "step": step,
                "cfg": model_cfg,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "opt": opt.state_dict(),
                "val_metrics": val_m,
                "best_err": min(best_err, sel_metric),
            }
            tmp_last = args.out / "last.tmp.pt"
            torch.save(payload, tmp_last)
            tmp_last.replace(args.out / "last.pt")

            if sel_metric < best_err:
                best_err = sel_metric
                tmp_best = args.out / "best.tmp.pt"
                torch.save(payload, tmp_best)
                tmp_best.replace(args.out / "best.pt")
                print(f"  [BEST] New best val combined norm_err = {best_err:.3f} vx -> best.pt", flush=True)

            if step % args.ckpt_every == 0:
                torch.save(payload, args.out / f"ckpt_{step:06d}.pt")
            model.train()


if __name__ == "__main__":
    main()
