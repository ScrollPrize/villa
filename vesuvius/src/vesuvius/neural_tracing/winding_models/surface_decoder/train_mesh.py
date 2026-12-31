"""Training, validation, Hub visual audits & OBJ/tifxyz export for PromptedMeshHead on RTX 5090."""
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

from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_dataset import (
    CUBE_SIDE_VX,
    PromptedMeshDataset,
    collate_mesh_batch,
)
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_losses import compute_prompted_mesh_loss
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_model import PromptedMeshHead


def _lr_scale(step: int, total_steps: int, warmup: int, min_scale: float = 0.03) -> float:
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


def export_quad_mesh_obj(
    pts_zyx: np.ndarray,      # [G, G, 3] cube-local or world ZYX
    valid: np.ndarray | None, # [G, G] bool
    out_obj: Path,
    origin_zyx: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[int, int]:
    """Export `[G, G, 3]` quad grid directly as a clean single-manifold Wavefront `.obj` (XYZ coords)."""
    G1, G2, _ = pts_zyx.shape
    mask = np.ones((G1, G2), dtype=bool) if valid is None else valid.astype(bool)
    oz, oy, ox = origin_zyx

    vid = np.full((G1, G2), -1, dtype=np.int32)
    verts = []
    for i in range(G1):
        for j in range(G2):
            if mask[i, j]:
                vid[i, j] = len(verts) + 1  # OBJ is 1-indexed
                z, y, x = pts_zyx[i, j]
                verts.append((float(x + ox), float(y + oy), float(z + oz)))

    faces = []
    for i in range(G1 - 1):
        for j in range(G2 - 1):
            a, b, c, d = vid[i, j], vid[i, j + 1], vid[i + 1, j + 1], vid[i + 1, j]
            if a > 0 and b > 0 and c > 0 and d > 0:
                faces.append((a, b, c, d))

    out_obj.parent.mkdir(parents=True, exist_ok=True)
    with out_obj.open("w") as f:
        f.write(f"# PromptedMeshHead direct quad mesh ({len(verts)} verts, {len(faces)} quads)\n")
        for x, y, z in verts:
            f.write(f"v {x:.3f} {y:.3f} {z:.3f}\n")
        for a, b, c, d in faces:
            f.write(f"f {a} {b} {c} {d}\n")
    return len(verts), len(faces)


@torch.inference_mode()
def save_val_mesh_figure(
    model: PromptedMeshHead,
    samples: list[dict],
    out_png: Path,
    device: torch.device,
) -> None:
    """Render 3 orthogonal CT slices (XY, XZ, YZ) + 2D error map for 3 held-out val sheets."""
    n_show = min(3, len(samples))
    fig, axes = plt.subplots(n_show, 4, figsize=(16, 4.2 * n_show), facecolor="#111")
    if n_show == 1:
        axes = axes[None, :]

    for r in range(n_show):
        s = samples[r]
        preds_96 = s["preds_96"][None].to(device, dtype=torch.bfloat16)
        y24_48 = s["y24_48"][None].to(device, dtype=torch.bfloat16)
        y96_48 = s["y96_48"][None].to(device, dtype=torch.bfloat16)
        seed = s["seed_zyx"][None].to(device)
        frame = s["frame_uvn"][None].to(device)
        # Always visualize pure single-click prompting!
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(preds_96, y24_48, y96_48, seed, frame)
        pred_pts = out["pts_list"][-1][0].float().cpu().numpy()   # [41, 41, 3] ZYX
        ex_prob = out["exist_list"][-1][0].sigmoid().cpu().numpy() # [41, 41]
        gt_pts = s["gt_pts"].numpy()
        gt_nrm = s["gt_nrm"].numpy()
        gt_val = s["gt_valid"].numpy()
        p0 = s["seed_zyx"].numpy()
        ct_96 = s["preds_96"][12].float().numpy()  # [96, 96, 96]

        diff = pred_pts - gt_pts
        err = np.linalg.norm(diff, axis=-1)
        n_err = np.abs((diff * gt_nrm).sum(axis=-1))
        m_err = float(err[gt_val].mean()) if gt_val.any() else 0.0
        nm_err = float(n_err[gt_val].mean()) if gt_val.any() else 0.0
        np50 = float(np.median(n_err[gt_val])) if gt_val.any() else 0.0
        nw1 = float((n_err[gt_val] <= 1.0).mean() * 100.0) if gt_val.any() else 0.0
        meta = s.get("meta", {})

        iz = int(np.clip(round(p0[0] / 4.0), 0, 95))
        iy = int(np.clip(round(p0[1] / 4.0), 0, 95))
        ix = int(np.clip(round(p0[2] / 4.0), 0, 95))

        # Helper to scatter mesh points within ±6 vx of a slice plane
        def _plot_slice(ax, img, axis: int, slice_vx: float, title: str):
            lo, hi = np.percentile(img, [2, 98])
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="upper")
            # axes of img:
            #   axis=0 (Z slice): rows=Y, cols=X -> (x/4, y/4)
            #   axis=1 (Y slice): rows=Z, cols=X -> (x/4, z/4)
            #   axis=2 (X slice): rows=Z, cols=Y -> (y/4, z/4)
            if axis == 0:
                ci_x, ci_y = 2, 1
            elif axis == 1:
                ci_x, ci_y = 2, 0
            else:
                ci_x, ci_y = 1, 0

            near_gt = gt_val & (np.abs(gt_pts[..., axis] - slice_vx) <= 6.0)
            if near_gt.any():
                ax.scatter(gt_pts[near_gt, ci_x] / 4.0, gt_pts[near_gt, ci_y] / 4.0,
                           s=7, c="#2ecc71", alpha=0.85, label="GT")
            near_pr = (ex_prob > 0.35) & (np.abs(pred_pts[..., axis] - slice_vx) <= 6.0)
            if near_pr.any():
                ax.scatter(pred_pts[near_pr, ci_x] / 4.0, pred_pts[near_pr, ci_y] / 4.0,
                           s=5, c="#00e5ff", alpha=0.9, label="Pred")
            ax.scatter([p0[ci_x] / 4.0], [p0[ci_y] / 4.0], s=70, marker="*", c="#ffd600", edgecolors="black", linewidths=0.5, zorder=5)
            ax.set_xlim(0, 95)
            ax.set_ylim(95, 0)
            ax.set_title(title, color="white", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

        _plot_slice(axes[r, 0], ct_96[iz], 0, iz * 4.0, f"{meta.get('scroll', '?')} XY (Z={iz*4}vx) | n_err={nm_err:.2f}vx (v2v={m_err:.2f})")
        _plot_slice(axes[r, 1], ct_96[:, iy, :], 1, iy * 4.0, f"XZ (Y={iy*4}vx) | n_p50={np50:.2f}vx")
        _plot_slice(axes[r, 2], ct_96[:, :, ix], 2, ix * 4.0, f"YZ (X={ix*4}vx) | n<=1vx: {nw1:.1f}%")

        # Panel 4: 41x41 UV normal-to-sheet error map (masked to GT valid)
        err_img = np.where(gt_val, n_err, np.nan)
        im = axes[r, 3].imshow(err_img, cmap="turbo", vmin=0.0, vmax=4.0)
        axes[r, 3].scatter([20], [20], s=60, marker="*", c="white", edgecolors="black", linewidths=0.6)
        axes[r, 3].set_title("41×41 Normal Err (vx, 0..4)", color="white", fontsize=9)
        axes[r, 3].set_xticks([])
        axes[r, 3].set_yticks([])
        cbar = fig.colorbar(im, ax=axes[r, 3], fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors="white", labelsize=7)

    fig.suptitle("PromptedMeshHead Single-Click 384³ Val Audit (Green=GT, Cyan=Pred Mesh, Star=Seed p0)", color="white", fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    tmp.replace(out_png)


@torch.inference_mode()
def run_validation(model: PromptedMeshHead, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    acc: dict[str, list[float]] = {}
    for batch in loader:
        preds_96 = batch["preds_96"].to(device, dtype=torch.bfloat16, non_blocking=True)
        y24_48 = batch["y24_48"].to(device, dtype=torch.bfloat16, non_blocking=True)
        y96_48 = batch["y96_48"].to(device, dtype=torch.bfloat16, non_blocking=True)
        seed = batch["seed_zyx"].to(device, non_blocking=True)
        frame = batch["frame_uvn"].to(device, non_blocking=True)
        gt_pts = batch["gt_pts"].to(device, non_blocking=True)
        gt_nrm = batch["gt_nrm"].to(device, non_blocking=True)
        gt_val = batch["gt_valid"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(preds_96, y24_48, y96_48, seed, frame)
        _, metrics = compute_prompted_mesh_loss(out, preds_96, gt_pts, gt_nrm, gt_val)
        for k, v in metrics.items():
            acc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/mnt/raid_nvme/atlas_surface_decoder_cache"))
    ap.add_argument("--out", type=Path, default=Path("local/checkpoints/prompted_mesh_v1"))
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--num-iters", type=int, default=6)
    ap.add_argument("--frontier-prob", type=float, default=0.30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=202688)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    train_ds = PromptedMeshDataset(args.cache_dir, split="train", augment=True, frontier_prob=args.frontier_prob)
    val_ds = PromptedMeshDataset(args.cache_dir, split="val", augment=False, samples_per_val_cube=2)
    print(f"[data] train cubes={len(train_ds)}, val mesh prompts={len(val_ds)}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
        collate_fn=collate_mesh_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_mesh_batch,
    )

    model_cfg = {
        "in_preds_ch": 13,
        "y24_ch": 256,
        "y96_ch": 128,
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
    model = PromptedMeshHead(**model_cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] PromptedMeshHead params={n_params:.2f}M (iters={args.num_iters}, grad_ckpt={args.grad_ckpt})", flush=True)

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
        print(f"[resume] Resumed from {args.resume} at step {start_step} (best_err={best_err:.2f}vx)", flush=True)

    # Fixed 3 val samples for visual progression across steps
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

            preds_96 = batch["preds_96"].to(device, dtype=torch.bfloat16, non_blocking=True)
            y24_48 = batch["y24_48"].to(device, dtype=torch.bfloat16, non_blocking=True)
            y96_48 = batch["y96_48"].to(device, dtype=torch.bfloat16, non_blocking=True)
            seed = batch["seed_zyx"].to(device, non_blocking=True)
            frame = batch["frame_uvn"].to(device, non_blocking=True)
            gt_pts = batch["gt_pts"].to(device, non_blocking=True)
            gt_nrm = batch["gt_nrm"].to(device, non_blocking=True)
            gt_val = batch["gt_valid"].to(device, non_blocking=True)
            seed_mask = batch["seed_mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(preds_96, y24_48, y96_48, seed, frame, seed_mask=seed_mask, known_pts=gt_pts)
            loss, metrics = compute_prompted_mesh_loss(out, preds_96, gt_pts, gt_nrm, gt_val)
            (loss / float(args.accum)).backward()
            cubes_win += preds_96.shape[0]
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
                f"n_err={val_m['norm_err_vx']:.2f}vx (p50={val_m['norm_p50_vx']:.2f} p90={val_m['norm_p90_vx']:.2f} <=1vx={val_m['norm_within_1vx']*100:.1f}% <=2vx={val_m['norm_within_2vx']*100:.1f}% nskip>6={val_m['norm_skip_gt6vx']*100:.1f}%) "
                f"v2v={val_m['mean_err_vx']:.2f}vx deg={val_m['normal_deg']:.1f} ({dt_v:.1f}s)",
                flush=True,
            )
            try:
                save_val_mesh_figure(ema_model, viz_samples, args.out / f"val_viz_{step:06d}.png", device)
            except Exception as e:
                print(f"  [warn] val viz failed: {e}", flush=True)

            sel_metric = float(val_m["norm_err_vx"])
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
                print(f"  [BEST] New best val norm_err = {best_err:.2f} vx -> best.pt", flush=True)

            if step % args.ckpt_every == 0:
                torch.save(payload, args.out / f"ckpt_{step:06d}.pt")
            model.train()


if __name__ == "__main__":
    main()
