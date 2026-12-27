"""Training & held-out before/after validation for the lightweight 3x3x3 Tile Merger.

Runs comfortably on a single RTX 5090 (32 GB VRAM) with `224^3` half-res inputs (`448^3` native).
Logs both clean held-out validation (`baseline -> merged` on real unseen Pass-1 tiles) and a
synthetic slip stress-test (`corrupted_baseline -> merged`) so we verify real-world seam reconciliation.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import TileMergerDataset, collate_merger_batch
from .losses import evaluate_merger_field, merger_loss
from .model import TileMergerNet
from .ops import (
    BLOCK_NATIVE_SIDE,
    TILE_HALF_SIDE,
    TILE_HALF_STRIDE,
    compute_clean_reference,
    corrupt_block_tiles,
    pack_block_features,
)


def _save_ckpt(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def _update_ema(ema: TileMergerNet, model: TileMergerNet, step: int, max_decay: float = 0.99) -> None:
    decay = min(max_decay, float(step) / float(step + 20))
    for ep, mp in zip(ema.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)


def _lr_scale(step: int, total_steps: int, warmup: int = 100, min_scale: float = 0.05) -> float:
    if step <= warmup:
        return float(step) / float(max(warmup, 1))
    prog = float(step - warmup) / float(max(total_steps - warmup, 1))
    return min_scale + (1.0 - min_scale) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _save_val_slice_figure(
    path: Path,
    ct_224: np.ndarray,
    phi_ref: np.ndarray,
    phi_merged: np.ndarray,
    delta_phi: np.ndarray,
    max_diff: np.ndarray,
    title: str,
    *,
    gt_pts_zyx: np.ndarray | None = None,
    gt_valid: np.ndarray | None = None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = ct_224.shape[0] // 2
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.5), layout="constrained")
    ct_sl = ct_224[z]
    fg = ct_sl[ct_sl > -2.5]
    vmin, vmax = np.percentile(fg, [2, 98]) if fg.size > 16 else (-2.0, 2.0)

    def _draw_contours(ax, phi_sl, color):
        if np.isfinite(phi_sl).any():
            lvls = np.arange(np.ceil(np.nanmin(phi_sl)), np.floor(np.nanmax(phi_sl)) + 1)
            if len(lvls):
                ax.contour(phi_sl, levels=lvls, colors=color, linewidths=0.95)

    def _draw_seam_guides(ax):
        # Stride-64 tile overlap boundaries inside the 224^3 half-res block (64, 96, 128, 160)
        for pos in (64, 96, 128, 160):
            ax.axhline(pos - 0.5, color="#ffffff", lw=0.5, ls=":", alpha=0.35)
            ax.axvline(pos - 0.5, color="#ffffff", lw=0.5, ls=":", alpha=0.35)

    # Optional GT sheet points within +-2 native voxels of the drawn Z slice
    gt_y = gt_x = None
    if gt_pts_zyx is not None and gt_valid is not None and gt_pts_zyx.size > 0:
        pts_h = gt_pts_zyx[gt_valid] * 0.5  # native -> half-res coords
        near = np.abs(pts_h[:, 0] - z) <= 1.5
        if np.any(near):
            gt_y = pts_h[near, 1]
            gt_x = pts_h[near, 2]

    axes[0].imshow(ct_sl, cmap="gray", vmin=vmin, vmax=vmax)
    _draw_contours(axes[0], phi_ref[z], "#00d4ff")
    if gt_x is not None:
        axes[0].scatter(gt_x, gt_y, s=2.0, c="#4dff88", alpha=0.45, linewidths=0)
    _draw_seam_guides(axes[0])
    axes[0].set_title("Baseline Pass-1 (local align) + GT")

    axes[1].imshow(ct_sl, cmap="gray", vmin=vmin, vmax=vmax)
    _draw_contours(axes[1], phi_merged[z], "#ff8c1a")
    if gt_x is not None:
        axes[1].scatter(gt_x, gt_y, s=2.0, c="#4dff88", alpha=0.45, linewidths=0)
    _draw_seam_guides(axes[1])
    axes[1].set_title("After 3x3x3 Merger + GT")

    im2 = axes[2].imshow(max_diff[z], cmap="magma", vmin=0.0, vmax=1.0)
    _draw_seam_guides(axes[2])
    axes[2].set_title("Input tile conflict (max |Δφ|)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    im3 = axes[3].imshow(delta_phi[z], cmap="coolwarm", vmin=-1.0, vmax=1.0)
    _draw_seam_guides(axes[3])
    axes[3].set_title("Predicted correction Δφ (turns)")
    fig.colorbar(im3, ax=axes[3], fraction=0.046)

    for ax in axes:
        ax.set(xticks=[], yticks=[])
    fig.suptitle(title, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


@torch.no_grad()
def run_validation(
    model: TileMergerNet,
    val_ds: TileMergerDataset,
    device: torch.device,
    out_dir: Path,
    step: int,
    *,
    max_blocks: int = 32,
    n_vis: int = 3,
    stress_corrupt: bool = True,
) -> dict[str, float]:
    """Compare raw locally-aligned Pass-1 baseline vs `TileMergerNet` on held-out 448^3 val blocks."""
    model.eval()
    loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_merger_batch)
    accum: dict[str, list[float]] = {}
    vis_done = 0

    for bi, batch in enumerate(loader):
        if bi >= max_blocks:
            break
        pts = batch["sheet_pts_zyx"].to(device)
        nrm = batch["sheet_normals"].to(device)
        val = batch["sheet_valid"].to(device)
        wid = batch["sheet_wrap_id"].to(device)
        if pts.shape[0] < 2:
            continue

        # 1) Clean unseen Pass-1 tiles
        x_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        packed = pack_block_features(
            batch["phi_clean"].to(device),
            batch["band_in"].to(device),
            batch["q_in"].to(device),
            batch["ct_in"].to(device),
            batch["present_clean"].to(device),
            batch["conf_clean"].to(device),
            x_dtype=x_dt,
        )
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(packed["x"], packed["phi_ref"])

        m_base = evaluate_merger_field(packed["phi_ref"], packed["overlap_mask"], pts, nrm, val, wid)
        m_merg = evaluate_merger_field(out["phi_merged"], packed["overlap_mask"], pts, nrm, val, wid)
        for k, v in m_base.items():
            accum.setdefault(f"base_{k}", []).append(v)
        for k, v in m_merg.items():
            accum.setdefault(f"merged_{k}", []).append(v)
        accum.setdefault("delta_rms", []).append(
            float((out["delta_phi"].float().square() * packed["valid_mask"].float()).sum().div(packed["valid_mask"].float().sum().clamp_min(1.0)).sqrt().item())
        )

        save_vis = vis_done < n_vis
        gt_pts_np = batch["sheet_pts_zyx"].numpy() if save_vis else None
        gt_val_np = batch["sheet_valid"].numpy() if save_vis else None
        if save_vis:
            scr = batch["scroll"][0]
            cz, cy, cx = batch["center_zyx"][0].tolist()
            # Hub _VAL_IMG_RE: val_{step}_cube{i}_{scroll}_z{cz}_preds.png
            _save_val_slice_figure(
                out_dir / "vis_val" / f"val_{step:06d}_cube{vis_done}_{scr}_z{cz}_preds.png",
                packed["x"][0, 21].float().cpu().numpy(),
                packed["phi_ref"][0, 0].float().cpu().numpy(),
                out["phi_merged"][0, 0].float().cpu().numpy(),
                out["delta_phi"][0, 0].float().cpu().numpy(),
                packed["x"][0, 17].float().cpu().numpy(),
                f"VAL Step {step} Clean 448³ | {scr} ({cz},{cy},{cx}) | "
                f"anchor {m_base.get('cert_anchor_rec', 0):.1%}->{m_merg.get('cert_anchor_rec', 0):.1%} | "
                f"seam {m_base.get('seam_anchor_rec', 0):.1%}->{m_merg.get('seam_anchor_rec', 0):.1%}",
                gt_pts_zyx=gt_pts_np,
                gt_valid=gt_val_np,
            )

        # 2) Deterministic synthetic slip stress-test on the same unseen val block
        if stress_corrupt:
            rng = np.random.default_rng(10000 + bi)
            phi_c, band_c, pres_c, conf_c, corr_t = corrupt_block_tiles(
                batch["phi_clean"][0].numpy(),
                batch["band_in"][0].numpy(),
                batch["ct_in"][0].numpy(),
                batch["present_clean"][0].numpy(),
                batch["conf_clean"][0].numpy(),
                rng,
                p_corrupt=1.0,
                max_corrupt_tiles=3,
            )
            pk_c = pack_block_features(
                torch.from_numpy(phi_c).unsqueeze(0).to(device),
                torch.from_numpy(band_c).unsqueeze(0).to(device),
                batch["q_in"].to(device),
                batch["ct_in"].to(device),
                torch.from_numpy(pres_c).unsqueeze(0).to(device),
                torch.from_numpy(conf_c).unsqueeze(0).to(device),
                corrupted_tile=torch.from_numpy(corr_t).unsqueeze(0).to(device),
                x_dtype=x_dt,
            )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out_c = model(pk_c["x"], pk_c["phi_ref"])
            mc_base = evaluate_merger_field(pk_c["phi_ref"], pk_c["overlap_mask"], pts, nrm, val, wid)
            mc_merg = evaluate_merger_field(out_c["phi_merged"], pk_c["overlap_mask"], pts, nrm, val, wid)
            for k in ("cert_anchor_rec", "seam_anchor_rec", "cert_err_vx"):
                if k in mc_base and k in mc_merg:
                    accum.setdefault(f"stress_base_{k}", []).append(mc_base[k])
                    accum.setdefault(f"stress_merged_{k}", []).append(mc_merg[k])
            if save_vis:
                scr = batch["scroll"][0]
                cz, cy, cx = batch["center_zyx"][0].tolist()
                # Show corrupted stress-test repair alongside clean val in Hub Val Visuals (`_sheets.png` slot)
                _save_val_slice_figure(
                    out_dir / "vis_val" / f"val_{step:06d}_cube{vis_done}_{scr}_z{cz}_sheets.png",
                    pk_c["x"][0, 21].float().cpu().numpy(),
                    pk_c["phi_ref"][0, 0].float().cpu().numpy(),
                    out_c["phi_merged"][0, 0].float().cpu().numpy(),
                    out_c["delta_phi"][0, 0].float().cpu().numpy(),
                    pk_c["x"][0, 17].float().cpu().numpy(),
                    f"VAL Step {step} Stress-Corrupt 448³ | {scr} ({cz},{cy},{cx}) | "
                    f"anchor {mc_base.get('cert_anchor_rec', 0):.1%}->{mc_merg.get('cert_anchor_rec', 0):.1%} | "
                    f"seam {mc_base.get('seam_anchor_rec', 0):.1%}->{mc_merg.get('seam_anchor_rec', 0):.1%}",
                    gt_pts_zyx=gt_pts_np,
                    gt_valid=gt_val_np,
                )
            del pk_c, out_c
        if save_vis:
            vis_done += 1
        del packed, out

    res = {k: float(np.mean(vs)) for k, vs in accum.items() if vs}
    # Standard Atlas Hub KPI & chart aliases
    if "merged_cert_anchor_rec" in res:
        res["sel_score"] = 1.0 - res["merged_cert_anchor_rec"]
        res["extract_recall"] = res["merged_cert_anchor_rec"]
        res["cert_anchor_recall"] = res["merged_cert_anchor_rec"]
    if "merged_seam_anchor_rec" in res:
        res["masked_extract_recall"] = res["merged_seam_anchor_rec"]
    if "merged_cert_err_vx" in res:
        res["extract_err"] = res["merged_cert_err_vx"]
    if "merged_seam_err_vx" in res:
        res["cert_extract_err"] = res["merged_seam_err_vx"]
    if "merged_sheet_exact_acc" in res:
        res["wrap_count_exact_acc"] = res["merged_sheet_exact_acc"]
    if "merged_cert_within_025" in res:
        res["circ_R"] = res["merged_cert_within_025"]
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--block-index", type=Path, required=True)
    ap.add_argument("--tile-cache", type=Path, action="append", required=True, help="One or more Pass-1 tile cache dirs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--points-per-sheet", type=int, default=1024)
    ap.add_argument("--p-corrupt", type=float, default=0.80)
    ap.add_argument("--max-corrupt-tiles", type=int, default=3)
    ap.add_argument("--widths", type=int, nargs=5, default=[16, 48, 96, 192, 256])
    ap.add_argument("--attn-depth", type=int, default=4)
    ap.add_argument("--grad-ckpt-top", action="store_true", default=True)
    ap.add_argument("--no-grad-ckpt-top", dest="grad_ckpt_top", action="store_false")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--val-blocks", type=int, default=32)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=202633)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    block_index = json.loads(args.block_index.read_bytes())
    train_ds = TileMergerDataset(
        block_index,
        "train",
        args.tile_cache,
        points_per_sheet=args.points_per_sheet,
        p_corrupt=args.p_corrupt,
        max_corrupt_tiles=args.max_corrupt_tiles,
        epoch_length=max(args.steps * args.batch * args.accum + 64, 4096),
        base_seed=args.seed,
    )
    val_ds = TileMergerDataset(
        block_index,
        "val",
        [args.tile_cache[0]],
        points_per_sheet=args.points_per_sheet,
        p_corrupt=0.0,
        enable_oh=False,
        base_seed=args.seed,
    )
    print(f"TileMerger datasets ready: train_blocks={len(train_ds.blocks)}, val_blocks={len(val_ds.blocks)}", flush=True)

    cfg = {
        "architecture": "tile_merger_3x3x3_448",
        "vit_attention_mode": "merger_448_3x3x3",
        "widths": list(args.widths),
        "attn_depth": int(args.attn_depth),
        "max_delta_turns": 3.5,
        "grad_ckpt_top": bool(args.grad_ckpt_top),
        "lr": float(args.lr),
        "steps": int(args.steps),
        "batch": int(args.batch),
        "accum": int(args.accum),
        "p_corrupt": float(args.p_corrupt),
        "max_corrupt_tiles": int(args.max_corrupt_tiles),
        "tile_caches": [str(p) for p in args.tile_cache],
    }
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (args.out / "resolved_config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    model = TileMergerNet(
        widths=tuple(args.widths),
        attn_depth=args.attn_depth,
        grad_ckpt_top=args.grad_ckpt_top,
    ).to(device)
    if device.type == "cuda":
        model.enable_channels_last_3d()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"TileMergerNet params: {n_params:.2f}M | widths={args.widths} | attn_depth={args.attn_depth}", flush=True)

    ema = copy.deepcopy(model).eval()
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=device.type == "cuda")

    start_step = 0
    best_seam = -1.0
    if args.resume is not None:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"], strict=True)
        ema.load_state_dict(ck["ema_model"], strict=True)
        opt.load_state_dict(ck["opt"])
        start_step = int(ck.get("step", 0))
        best_seam = float(ck.get("best_seam", -1.0))
        print(f"Resumed from {args.resume} at step {start_step}", flush=True)

    train_mod = torch.compile(model) if (args.compile and device.type == "cuda") else model

    loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        collate_fn=collate_merger_batch,
        persistent_workers=(args.workers > 0),
    )

    log_path = args.out / "log.jsonl"
    if start_step == 0 and len(val_ds.blocks) > 0:
        vm = run_validation(ema, val_ds, device, args.out, 0, max_blocks=args.val_blocks)
        print(
            f"[VAL 000000] clean anchor={vm.get('base_cert_anchor_rec', 0):.2%}->{vm.get('merged_cert_anchor_rec', 0):.2%} "
            f"seam={vm.get('base_seam_anchor_rec', 0):.2%}->{vm.get('merged_seam_anchor_rec', 0):.2%} "
            f"err={vm.get('base_cert_err_vx', 0):.3f}->{vm.get('merged_cert_err_vx', 0):.3f}vx | "
            f"stress anchor={vm.get('stress_base_cert_anchor_rec', 0):.2%}->{vm.get('stress_merged_cert_anchor_rec', 0):.2%} "
            f"seam={vm.get('stress_base_seam_anchor_rec', 0):.2%}->{vm.get('stress_merged_seam_anchor_rec', 0):.2%}",
            flush=True,
        )
        with open(log_path, "a") as lf:
            lf.write(json.dumps({"kind": "val", "step": 0, **vm}) + "\n")

    stream = iter(loader)
    t_log = time.time()
    acc_m: dict[str, list[float]] = {}
    inv_accum = 1.0 / float(args.accum)
    model.train()

    for step in range(start_step + 1, args.steps + 1):
        sc = _lr_scale(step, args.steps, warmup=args.warmup)
        for pg in opt.param_groups:
            pg["lr"] = args.lr * sc

        opt.zero_grad(set_to_none=True)
        save_train_vis = (step == start_step + 1) or (step % args.val_every == 0)
        for micro_i in range(args.accum):
            try:
                batch = next(stream)
            except StopIteration:
                stream = iter(loader)
                batch = next(stream)

            # Pack input & clean reference on GPU (<2ms!)
            phi_in = batch["phi_in"].to(device, non_blocking=True)
            phi_clean = batch["phi_clean"].to(device, non_blocking=True)
            band_in = batch["band_in"].to(device, non_blocking=True)
            q_in = batch["q_in"].to(device, non_blocking=True)
            ct_in = batch["ct_in"].to(device, non_blocking=True)
            pres_in = batch["present_in"].to(device, non_blocking=True)
            pres_clean = batch["present_clean"].to(device, non_blocking=True)
            conf_in = batch["conf_in"].to(device, non_blocking=True)
            corr_t = batch["corrupted_tile"].to(device, non_blocking=True)

            x_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
            packed_in = pack_block_features(
                phi_in, band_in, q_in, ct_in, pres_in, conf_in, corrupted_tile=corr_t, x_dtype=x_dt
            )
            phi_ref_clean, clean_reliable = compute_clean_reference(phi_clean, band_in, ct_in, pres_clean)
            del phi_in, phi_clean, band_in, q_in, ct_in, pres_in, pres_clean, conf_in, corr_t

            pts = batch["sheet_pts_zyx"].to(device, non_blocking=True)
            nrm = batch["sheet_normals"].to(device, non_blocking=True)
            val = batch["sheet_valid"].to(device, non_blocking=True)
            wid = batch["sheet_wrap_id"].to(device, non_blocking=True)
            cidx = batch["sheet_cube_idx"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = train_mod(packed_in["x"], packed_in["phi_ref"])

            loss, m = merger_loss(
                out["phi_merged"],
                out["delta_phi"],
                phi_ref_clean,
                packed_in["valid_mask"],
                packed_in["overlap_mask"],
                packed_in["agree_mask"],
                packed_in["corrupted_mask"],
                pts, nrm, val, cidx, wid,
                phi_ref_in=packed_in["phi_ref"],
                clean_reliable=clean_reliable,
            )
            (loss * inv_accum).backward()
            for k, v in m.items():
                acc_m.setdefault(k, []).append(float(v.item()))

            if save_train_vis and micro_i == 0:
                scr = batch["scroll"][0]
                cz, cy, cx = batch["center_zyx"][0].tolist()
                sel0 = batch["sheet_cube_idx"] == 0
                _save_val_slice_figure(
                    args.out / "vis_train" / f"train_{step:06d}_{scr}_z{cz}_preds.png",
                    packed_in["x"][0, 21].detach().float().cpu().numpy(),
                    packed_in["phi_ref"][0, 0].detach().float().cpu().numpy(),
                    out["phi_merged"][0, 0].detach().float().cpu().numpy(),
                    out["delta_phi"][0, 0].detach().float().cpu().numpy(),
                    packed_in["x"][0, 17].detach().float().cpu().numpy(),
                    f"TRAIN Step {step} | {scr} ({cz},{cy},{cx}) | loss={float(loss.detach()):.4f} "
                    f"wind={float(m['wind_loss']):.4f} rest={float(m['restore_loss']):.4f} "
                    f"rseam={float(m['restore_seam_loss']):.4f} d_rms={float(m['delta_rms']):.3f}",
                    gt_pts_zyx=batch["sheet_pts_zyx"][sel0].numpy(),
                    gt_valid=batch["sheet_valid"][sel0].numpy(),
                )
            del packed_in, phi_ref_clean, clean_reliable, out, loss, m, pts, nrm, val, wid, cidx

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item())
        if math.isfinite(gn):
            opt.step()
            _update_ema(ema, model, step)

        if step % args.log_every == 0:
            dt = max(time.time() - t_log, 1e-3)
            blk_s = (args.log_every * args.batch * args.accum) / dt
            vram_g = (torch.cuda.max_memory_allocated(device) / (1 << 30)) if device.type == "cuda" else 0.0
            avg = {k: float(np.mean(vs)) for k, vs in acc_m.items()}
            # Use Hub _IT_KEYS (`loss`, `winding`, `crossing`, `smooth`, `gn`) so Train charts populate automatically
            print(
                f"[IT {step:5d}] loss={avg['loss']:.4f} winding={avg['wind_loss']:.4f} "
                f"rest={avg['restore_loss']:.4f} rseam={avg['restore_seam_loss']:.4f} "
                f"const={avg['const_loss']:.4f} crossing={avg['cross_loss']:.4f} "
                f"anch={avg['anchor_loss']:.4f} smooth={avg['lap_loss']:.4f} "
                f"d_rms={avg['delta_rms']:.3f} d_max={avg['delta_max']:.2f} "
                f"gn={gn:.2f} lr={args.lr*sc:.2e} | {blk_s:.2f} blks/s vram={vram_g:.1f}G",
                flush=True,
            )
            acc_m.clear()
            t_log = time.time()

        if step % args.val_every == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            vm = run_validation(ema, val_ds, device, args.out, step, max_blocks=args.val_blocks) if len(val_ds.blocks) else {}
            print(
                f"[VAL {step:06d}] clean anchor={vm.get('base_cert_anchor_rec', 0):.2%}->{vm.get('merged_cert_anchor_rec', 0):.2%} "
                f"seam={vm.get('base_seam_anchor_rec', 0):.2%}->{vm.get('merged_seam_anchor_rec', 0):.2%} "
                f"err={vm.get('base_cert_err_vx', 0):.3f}->{vm.get('merged_cert_err_vx', 0):.3f}vx | "
                f"stress anchor={vm.get('stress_base_cert_anchor_rec', 0):.2%}->{vm.get('stress_merged_cert_anchor_rec', 0):.2%} "
                f"seam={vm.get('stress_base_seam_anchor_rec', 0):.2%}->{vm.get('stress_merged_seam_anchor_rec', 0):.2%}",
                flush=True,
            )
            with open(log_path, "a") as lf:
                lf.write(json.dumps({"kind": "val", "step": step, **vm}) + "\n")
            score = vm.get("merged_seam_anchor_rec", vm.get("merged_cert_anchor_rec", -1.0))
            payload = {
                "step": step,
                "model": model.state_dict(),
                "ema_model": ema.state_dict(),
                "opt": opt.state_dict(),
                "cfg": cfg,
                "val": vm,
                "best_seam": max(best_seam, score),
            }
            _save_ckpt(args.out / "last.pt", payload)
            if score > best_seam:
                best_seam = score
                _save_ckpt(args.out / "best.pt", payload)
            model.train()
            t_log = time.time()


if __name__ == "__main__":
    main()
