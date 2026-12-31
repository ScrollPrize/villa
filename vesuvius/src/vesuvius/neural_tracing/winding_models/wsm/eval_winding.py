"""Standalone multi-GPU (DDP) benchmark for winding-surface models.

Evaluates one or more `AtlasV9Model` checkpoints (both single-scale `wsm_v2`/`wsm_v3` and
`coarse_pyramid_2x` models) apples-to-apples on the full held-out `val_windows` set and
50%-overlap stitching pairs across all available GPUs.

Example (4× A100):
    torchrun --standalone --nproc_per_node=4 \
      -m vesuvius.neural_tracing.winding_models.wsm.eval_winding \
      --index /scratch/sean/winding_atlas/atlas30k_context/window_index.json \
      --cache-dir /scratch/sean/winding_atlas/volume_cache \
      --out /scratch/sean/winding_atlas/eval_winding_compare \
      --ckpts \
        wsm_v3=/scratch/sean/winding_atlas/ckpts/winding_surface_model_v3.pt \
        coarse48_10k=/scratch/sean/winding_atlas/runs/atlas30k_coarse_pyramid_18k_coarse48_10k/ckpt_010000.pt
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from vesuvius.neural_tracing.winding_models.wsm.checkpoint_io import load_torch_checkpoint
from vesuvius.neural_tracing.winding_models.wsm.dataset import AtlasV9Dataset, collate_v9_batch
from vesuvius.neural_tracing.winding_models.wsm.model import AtlasV9Model, build_v9_model
from vesuvius.neural_tracing.winding_models.wsm.train import run_validation
from vesuvius.neural_tracing.winding_models.wsm.val_overlap import (
    overlap_line,
    read_overlap_pairs,
    run_overlap_validation,
    select_overlap_windows,
)


def _setup_dist() -> tuple[bool, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        rank = int(os.environ.get("RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        return True, rank, world_size, torch.device(f"cuda:{local_rank}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, device


def _load_winding_ckpt(path: Path, device: torch.device) -> tuple[AtlasV9Model, dict, int]:
    ck = load_torch_checkpoint(path, map_location="cpu")
    cfg = dict(ck.get("cfg") or {})
    step = int(ck.get("step", 0))
    model = build_v9_model(cfg, init_backbone="none", grad_checkpointing=False).to(device)
    sd_raw = ck.get("ema_model", ck["model"])
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd_raw.items()}
    model.load_state_dict(sd, strict=True)
    if device.type == "cuda":
        model.enable_channels_last_3d()
    model.eval()
    return model, cfg, step


def _parse_ckpt_specs(specs: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for raw in specs:
        if "=" in raw:
            label, p = raw.split("=", 1)
            out.append((label.strip(), Path(p.strip())))
        else:
            p = Path(raw.strip())
            out.append((p.parent.name + "_" + p.stem, p))
    return out


def _fmt_metric(m: dict, key: str, fmt: str = ".4f", scale: float = 1.0, suffix: str = "") -> str:
    v = m.get(key)
    if v is None or not isinstance(v, (int, float)):
        return "—"
    if v != v:  # NaN
        return "—"
    return format(float(v) * scale, fmt) + suffix


def format_comparison_markdown(results: list[dict]) -> str:
    lines = [
        "# Winding Model Benchmark Comparison",
        "",
        "## Core Full-Cube Validation Metrics",
        "",
        "| Model | Step | Cubes | `sel_score` ↓ | `cert_anchor` ↑ | `ext_rec` ↑ | `ext_err` ↓ | `sheet_p50` ↓ | `wc_acc` ↑ | `k_coll` ↓ | `band_dice` ↑ | `orient_deg` ↓ | `coarse_q_deg` ↓ | `coarse_int` ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        m = r["metrics"]
        lines.append(
            f"| `{r['label']}` | {r['step']} | {int(m.get('n_val_cubes', 0))} "
            f"| {_fmt_metric(m, 'sel_score', '.4f')} "
            f"| {_fmt_metric(m, 'cert_anchor_recall', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'extract_recall', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'extract_err', '.3f')} "
            f"| {_fmt_metric(m, 'sheet_median_p50', '.3f')} "
            f"| {_fmt_metric(m, 'wrap_count_exact_acc', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'gt_k_coll_rate', '.3f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'band_dice', '.3f')} "
            f"| {_fmt_metric(m, 'orient_deg_err', '.2f', 1.0, '°')} "
            f"| {_fmt_metric(m, 'coarse_q_deg', '.2f', 1.0, '°')} "
            f"| {_fmt_metric(m, 'coarse_int_err', '.4f')} |"
        )

    lines += [
        "",
        "## Difficulty Buckets (`cert_anchor_recall` ↑ / `unnumbered_extract_recall` ↑)",
        "",
        "| Model | `curved` ↑ | `dense` ↑ | `many_wraps` ↑ | `tight` ↑ | `unnumbered` ↑ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        m = r["metrics"]
        lines.append(
            f"| `{r['label']}` "
            f"| {_fmt_metric(m, 'curved_cert_anchor_recall', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'dense_cert_anchor_recall', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'many_wraps_cert_anchor_recall', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'tight_cert_anchor_recall', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'unnumbered_extract_recall', '.2f', 100.0, '%')} |"
        )

    lines += [
        "",
        "## 50%-Overlap Stitching Probe",
        "",
        "| Model | Pairs | `indep_inlier` ↑ | `indep_slip` ↓ | `indep_mae` ↓ | `ov_band_dice` ↑ | `shared_inlier` ↑ | `shared_slip` ↓ | `z0_inlier` ↑ | `ov_stitch` ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        m = r["metrics"]
        lines.append(
            f"| `{r['label']}` | {int(m.get('ov_pairs', 0))} "
            f"| {_fmt_metric(m, 'ov_indep_inlier', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'ov_indep_slip', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'ov_indep_mae', '.4f')} "
            f"| {_fmt_metric(m, 'ov_band_dice', '.3f')} "
            f"| {_fmt_metric(m, 'ov_shared_inlier', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'ov_shared_slip', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'ov_z0_inlier', '.2f', 100.0, '%')} "
            f"| {_fmt_metric(m, 'ov_stitch_score', '.4f')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-GPU apples-to-apples benchmark for winding-surface models.")
    ap.add_argument("--ckpts", nargs="+", required=True, help="List of label=/path/to/ckpt.pt entries.")
    ap.add_argument("--index", type=Path, required=True, help="Path to window_index.json.")
    ap.add_argument("--cache-dir", type=str, required=True, help="Zarr disk cache directory.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for JSON/Markdown results.")
    ap.add_argument("--batch", type=int, default=4, help="Per-GPU validation batch size.")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader workers per GPU.")
    ap.add_argument("--side", type=int, default=192)
    ap.add_argument("--points-per-sheet", type=int, default=128)
    ap.add_argument("--overlap-pairs", type=int, default=128, help="Total 50%-overlap stitching pairs across ranks.")
    ap.add_argument("--max-batches", type=int, default=100000)
    ap.add_argument("--exclude-groups", type=str, default="old_labels", help="Comma-separated val_groups to drop before eval.")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    is_ddp, rank, world_size, device = _setup_dist()
    is_main = rank == 0
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    specs = _parse_ckpt_specs(args.ckpts)
    if is_main:
        args.out.mkdir(parents=True, exist_ok=True)

    index_data = json.loads(args.index.read_text())
    drop_groups = frozenset(g.strip() for g in args.exclude_groups.split(",") if g.strip())
    if drop_groups:
        orig_n = len(index_data["val_windows"])
        index_data["val_windows"] = [
            w for w in index_data["val_windows"]
            if not any(g in drop_groups for g in (w.get("val_groups") or ()))
        ]
        if is_main:
            print(
                f"[eval-winding] Filtered val_windows: {orig_n} -> {len(index_data['val_windows'])} "
                f"(excluded {sorted(drop_groups)}) | world_size={world_size}",
                flush=True,
            )

    scroll_names = [s["scroll"] for s in index_data["scrolls"]]
    cube_groups = {
        (scroll_names[int(w["scroll_idx"])], tuple(int(v) for v in w["low_xyz"])): tuple(w.get("val_groups") or ())
        for w in index_data["val_windows"]
        if w.get("val_groups")
    }
    side_groups = frozenset(index_data.get("side_val_groups") or ()) - drop_groups

    # Reuse one dataset instance per context_2x setting to maximize Zarr memory-cache hits across checkpoints.
    ds_cache: dict[bool, AtlasV9Dataset] = {}
    ov_pairs_cache: dict[int, list[dict]] = {}

    def _get_val_ds(context_2x: bool) -> AtlasV9Dataset:
        if context_2x not in ds_cache:
            ds_cache[context_2x] = AtlasV9Dataset(
                index_data,
                "val",
                context_2x=context_2x,
                cache_dir=args.cache_dir,
                cache_writes=False,
                worker_cache_mb=512,
                surface_cache_mb=512,
                side=int(args.side),
                points_per_sheet=int(args.points_per_sheet),
                base_seed=int(args.seed),
            )
        return ds_cache[context_2x]

    results: list[dict] = []
    for label, ckpt_path in specs:
        t0 = time.monotonic()
        if is_main:
            print(f"\n=== [eval-winding] Loading {label}: {ckpt_path} ===", flush=True)
        model, cfg, step = _load_winding_ckpt(ckpt_path, device)
        is_coarse = bool(getattr(model, "coarse_pyramid_2x", False))
        val_ds = _get_val_ds(is_coarse)
        sampler = (
            DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
            if is_ddp
            else None
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch,
            shuffle=False,
            sampler=sampler,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_v9_batch,
        )

        sub_out = args.out / label
        if is_main:
            sub_out.mkdir(parents=True, exist_ok=True)
        if is_ddp:
            dist.barrier()

        t_val = time.monotonic()
        metrics = run_validation(
            model,
            val_loader,
            device,
            sub_out,
            step=step,
            max_batches=args.max_batches,
            n_vis_cubes=0,
            is_ddp=is_ddp,
            is_main=is_main,
            cube_groups=cube_groups,
            side_groups=side_groups,
        )
        dt_val = time.monotonic() - t_val
        if "cert_anchor_recall" in metrics and "sel_score" not in metrics:
            metrics["sel_score"] = 1.0 - float(metrics["cert_anchor_recall"])

        # 50%-overlap stitching benchmark
        if args.overlap_pairs > 0:
            tp = int(getattr(model, "token_patch_size", 8))
            if tp not in ov_pairs_cache:
                ov_ds = _get_val_ds(True)
                ov_wins = select_overlap_windows(
                    index_data["val_windows"], args.overlap_pairs, side_groups=side_groups
                )
                ov_shard = ov_wins[rank::world_size]
                ov_pairs_cache[tp] = read_overlap_pairs(ov_ds, ov_shard, token_patch_size=tp)
            ov_m, dt_ov = run_overlap_validation(model, ov_pairs_cache[tp], device, is_ddp=is_ddp)
            metrics.update(ov_m)
            if is_main and ov_m:
                print(overlap_line(label, ov_m, dt_ov), flush=True)

        dt_total = time.monotonic() - t0
        rec = {
            "label": label,
            "ckpt": str(ckpt_path),
            "step": step,
            "coarse_pyramid_2x": is_coarse,
            "coarse_48_heads": bool(getattr(model, "coarse_48_heads", False)),
            "val_s": round(dt_val, 1),
            "total_s": round(dt_total, 1),
            "metrics": metrics,
        }
        results.append(rec)
        if is_main:
            (args.out / f"eval_winding_{label}.json").write_text(json.dumps(rec, indent=2) + "\n")
            print(
                f"[DONE {label}] sel={metrics.get('sel_score', float('nan')):.4f} "
                f"anchor={metrics.get('cert_anchor_recall', 0):.2%} "
                f"ext_rec={metrics.get('extract_recall', 0):.2%} err={metrics.get('extract_err', 0):.3f}vx "
                f"deg={metrics.get('orient_deg_err', 0):.2f} "
                f"cq={metrics.get('coarse_q_deg', float('nan')):.2f} ({dt_total:.1f}s)",
                flush=True,
            )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if is_ddp:
            dist.barrier()

    if is_main:
        (args.out / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
        md = format_comparison_markdown(results)
        (args.out / "comparison.md").write_text(md)
        print("\n" + md, flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
