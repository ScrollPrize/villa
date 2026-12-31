"""Multi-GPU (DDP) end-to-end multi-tile growth evaluation for the 3-sheet surface decoder.

Runs actual `grow_coarse3_sheet_mesh` multi-tile rollouts on held-out GT `.tifxyz` surfaces
from `window_index.json` (in both `single_click` and `hfiber` prompt modes) and scores each
grown mesh directly against the held-out GT surface and its neighboring GT wraps:
  - GT coverage / recall (`gt_recall_2vx`, `gt_recall_4vx`, `gt_err_p50`, `gt_err_p90`)
  - Interior Pred -> GT accuracy (`norm_err_mean`, `norm_err_p50`, `norm_err_p90`, `within_1vx`, `within_2vx`)
  - Radial drift buckets from seed (`err_r0_120`, `err_r120_240`, `err_r240_plus`)
  - Wrap-jump / sheet-skip rate (`wrap_jump_rate`: grown vertices closer to a neighboring GT wrap)
  - Mesh health & speed (`normal_flip_rate`, tile accept rate, `area_cm2`, `cm2_per_s`)

Example (4× A100):
    torchrun --standalone --nproc_per_node=4 \
      -m vesuvius.neural_tracing.winding_models.wsm.surface_decoder.eval_grow \
      --index /scratch/sean/winding_atlas/atlas30k_context/window_index.json \
      --cache-dir /scratch/sean/winding_atlas/volume_cache \
      --out /scratch/sean/winding_atlas/eval_surface_decoder_grow \
      --n-surfaces 64 \
      --runs \
        q48_v2=/path/to/ckpt_002500.pt::/path/to/q48_v2_last.pt \
        q48_s10k=/path/to/ckpt_010000.pt::/path/to/q48_s10k_ft_best.pt
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree
import torch
import torch.distributed as dist

from vc_reader import Affine, tifxyz
from vc_reader.reader import MemoryCache, open_group

from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.build_coarse_cache import _load_winding_model
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.common import GRID_STEP_VX
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.grow import (
    _load_coarse3_head,
    grow_coarse3_sheet_mesh,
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


def _parse_run_specs(specs: list[str]) -> list[tuple[str, Path, Path]]:
    out: list[tuple[str, Path, Path]] = []
    for raw in specs:
        if "=" not in raw or "::" not in raw:
            raise ValueError(f"Expected label=winding_ckpt::mesh_ckpt, got {raw!r}")
        label, rhs = raw.split("=", 1)
        w_p, m_p = rhs.split("::", 1)
        out.append((label.strip(), Path(w_p.strip()), Path(m_p.strip())))
    return out


def _read_gt_surface_zyx(
    path: str,
    surface_downsample: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a tifxyz surface via `vc_reader.tifxyz` -> `(pts_zyx [H,W,3], valid [H,W])`."""
    surf = tifxyz.read(path)
    if surface_downsample != 1:
        surf = surf.retarget(surface_downsample)
    xyz = np.asarray(surf.xyz, dtype=np.float32)
    if surface_downsample != 1:
        shift = np.asarray(Affine.block_reduced(surface_downsample).inverse().translation, dtype=np.float32)
        xyz = xyz + shift
    valid = np.asarray(surf.valid, dtype=bool)
    return xyz[..., ::-1].copy(), valid


def _surface_normals_zyx(pts: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference unit normals and interior-valid mask for a 2D surface grid `[H, W, 3]`."""
    h, w, _ = pts.shape
    if h < 3 or w < 3:
        return np.zeros_like(pts), np.zeros((h, w), dtype=bool)
    du = pts[1:-1, 2:] - pts[1:-1, :-2]
    dv = pts[2:, 1:-1] - pts[:-2, 1:-1]
    n = np.cross(du, dv)
    n_len = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = (
        valid[1:-1, 1:-1]
        & valid[1:-1, :-2]
        & valid[1:-1, 2:]
        & valid[:-2, 1:-1]
        & valid[2:, 1:-1]
        & (n_len[..., 0] > 1e-4)
    )
    nrm = np.zeros_like(pts)
    nrm[1:-1, 1:-1] = np.where(ok[..., None], n / np.maximum(n_len, 1e-6), 0.0)
    ok_full = np.zeros((h, w), dtype=bool)
    ok_full[1:-1, 1:-1] = ok
    return nrm, ok_full


def _upsample_quad_grid(pts: np.ndarray, valid: np.ndarray, factor: int = 4) -> np.ndarray:
    """Bilinearly upsample valid quads of `[H, W, 3]` by `factor` -> `[M, 3]` dense surface samples."""
    h, w, _ = pts.shape
    if h < 2 or w < 2:
        return pts[valid].reshape(-1, 3)
    q_ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    if not np.any(q_ok):
        return pts[valid].reshape(-1, 3)
    p00 = pts[:-1, :-1][q_ok]
    p01 = pts[:-1, 1:][q_ok]
    p10 = pts[1:, :-1][q_ok]
    p11 = pts[1:, 1:][q_ok]
    t = (np.arange(factor, dtype=np.float32) + 0.5) / float(factor)
    tv, tu = np.meshgrid(t, t, indexing="ij")
    tv = tv.reshape(1, -1, 1)
    tu = tu.reshape(1, -1, 1)
    samp = (
        (1.0 - tv) * (1.0 - tu) * p00[:, None, :]
        + (1.0 - tv) * tu * p01[:, None, :]
        + tv * (1.0 - tu) * p10[:, None, :]
        + tv * tu * p11[:, None, :]
    )
    return samp.reshape(-1, 3)


def _quad_normal_flip_rate(pts: np.ndarray, valid: np.ndarray) -> float:
    """Fraction of adjacent valid quad pairs whose face normals flip (> 90 deg)."""
    h, w, _ = pts.shape
    if h < 3 or w < 3:
        return 0.0
    q_ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    e1 = pts[1:, 1:] - pts[:-1, :-1]
    e2 = pts[1:, :-1] - pts[:-1, 1:]
    n = np.cross(e1, e2)
    nl = np.linalg.norm(n, axis=-1, keepdims=True)
    q_ok = q_ok & (nl[..., 0] > 1e-4)
    n = np.where(q_ok[..., None], n / np.maximum(nl, 1e-6), 0.0)
    flips = 0
    total = 0
    for d_ok, dot in (
        (q_ok[:-1, :] & q_ok[1:, :], (n[:-1, :] * n[1:, :]).sum(axis=-1)),
        (q_ok[:, :-1] & q_ok[:, 1:], (n[:, :-1] * n[:, 1:]).sum(axis=-1)),
    ):
        cnt = int(d_ok.sum())
        if cnt > 0:
            flips += int((dot[d_ok] < 0.0).sum())
            total += cnt
    return float(flips / total) if total > 0 else 0.0


def _pick_seed_and_fiber(
    pts_zyx: np.ndarray,
    valid: np.ndarray,
    *,
    fiber_half_len_vx: float = 110.0,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Pick a deterministic interior centroid seed and an aligned ~220-vx GT fiber curve."""
    eroded = ndi.binary_erosion(valid, iterations=2)
    pool = eroded if int(eroded.sum()) >= 16 else valid
    ys, xs = np.nonzero(pool)
    if len(ys) < 8:
        return None
    p_all = pts_zyx[ys, xs]
    center = np.median(p_all, axis=0)
    best_i = int(np.argmin(np.linalg.norm(p_all - center[None, :], axis=-1)))
    sy, sx = int(ys[best_i]), int(xs[best_i])
    seed = pts_zyx[sy, sx].astype(np.float32).copy()

    # Extract a realistic horizontal-fiber-like curve through (sy, sx): choose row or col
    # whose tangent is closer to horizontal (smallest |dz|/ds), then keep contiguous valid run.
    best_curve = None
    best_score = -1.0
    for axis in (0, 1):
        if axis == 1:
            line_v = valid[sy, :]
            line_p = pts_zyx[sy, :]
            idx0 = sx
        else:
            line_v = valid[:, sx]
            line_p = pts_zyx[:, sx]
            idx0 = sy
        lo = idx0
        while lo > 0 and line_v[lo - 1]:
            lo -= 1
        hi = idx0
        while hi + 1 < len(line_v) and line_v[hi + 1]:
            hi += 1
        seg = line_p[lo : hi + 1].astype(np.float32)
        if len(seg) < 6:
            continue
        # Trim to within fiber_half_len_vx arc-length of the seed
        rel = idx0 - lo
        ds = np.linalg.norm(np.diff(seg, axis=0), axis=-1)
        arc = np.concatenate([[0.0], np.cumsum(ds)])
        arc = arc - arc[rel]
        keep = np.abs(arc) <= fiber_half_len_vx
        seg = seg[keep]
        if len(seg) < 4:
            continue
        span = float(arc[keep][-1] - arc[keep][0])
        dz_frac = abs(float(seg[-1, 0] - seg[0, 0])) / max(span, 1.0)
        score = span * (1.2 - min(1.0, dz_frac))
        if score > best_score:
            best_score = score
            best_curve = seg

    if best_curve is not None and len(best_curve) >= 4:
        # Resample to ~64 evenly spaced points for clean fiber prompt conditioning
        ds = np.linalg.norm(np.diff(best_curve, axis=0), axis=-1)
        arc = np.concatenate([[0.0], np.cumsum(ds)])
        if arc[-1] > 10.0:
            t_new = np.linspace(0.0, arc[-1], 64, dtype=np.float32)
            fiber = np.stack([np.interp(t_new, arc, best_curve[:, c]) for c in range(3)], axis=-1).astype(np.float32)
        else:
            fiber = best_curve
    else:
        fiber = None
    return seed, fiber


def select_eval_surfaces(
    index_data: dict,
    *,
    n_surfaces: int = 64,
    min_area: float = 150000.0,
) -> list[dict]:
    """Select `n_surfaces` diverse large held-out GT surfaces balanced across scrolls."""
    by_scroll: dict[str, list[dict]] = defaultdict(list)
    for si, sc in enumerate(index_data["scrolls"]):
        scr = sc["scroll"]
        for pi, p in enumerate(sc.get("patches", [])):
            if not p.get("held_out"):
                continue
            area = float(p.get("area", 0.0))
            if area < min_area:
                continue
            by_scroll[scr].append(
                {
                    "scroll": scr,
                    "scroll_idx": si,
                    "patch_idx": pi,
                    "path": p["path"],
                    "name": Path(p["path"]).name,
                    "area_vx2": area,
                    "source": p.get("source", "unknown"),
                    "bbox_min_xyz": [float(v) for v in p["bbox_min"]],
                    "bbox_max_xyz": [float(v) for v in p["bbox_max"]],
                }
            )
    # Sort each scroll's patches largest-first, then round-robin across scrolls for diversity
    scrolls = sorted(by_scroll.keys())
    for scr in scrolls:
        by_scroll[scr].sort(key=lambda x: (-x["area_vx2"], x["name"]))

    chosen: list[dict] = []
    round_idx = 0
    while len(chosen) < n_surfaces:
        added = False
        for scr in scrolls:
            lst = by_scroll[scr]
            if round_idx < len(lst):
                chosen.append(lst[round_idx])
                added = True
                if len(chosen) >= n_surfaces:
                    break
        if not added:
            break
        round_idx += 1
    return chosen


def score_grown_against_gt(
    grow_res: dict,
    gt_pts_zyx: np.ndarray,
    gt_valid: np.ndarray,
    neighbor_pts_list: list[np.ndarray],
    seed_zyx: np.ndarray,
    voxel_um: float,
) -> dict:
    """Compute geometric recall, interior accuracy, radial drift, wrap-jump rate, and mesh health."""
    pred_pts = grow_res["pts_zyx"]
    pred_val = grow_res["valid"]
    p_verts = pred_pts[pred_val].astype(np.float32)

    n_pred_verts = int(len(p_verts))
    cell_area_cm2 = (GRID_STEP_VX * voxel_um * 1e-4) ** 2
    area_cm2 = float(n_pred_verts * cell_area_cm2)
    flip_rate = _quad_normal_flip_rate(pred_pts, pred_val)

    gt_nrm, gt_nrm_ok = _surface_normals_zyx(gt_pts_zyx, gt_valid)
    gt_interior_2d = ndi.binary_erosion(gt_valid, iterations=2)
    gt_dense_v = gt_pts_zyx[gt_valid].astype(np.float32)
    gt_dense_n = gt_nrm[gt_valid].astype(np.float32)
    gt_dense_nok = gt_nrm_ok[gt_valid]
    gt_dense_int = gt_interior_2d[gt_valid]

    gt_tree = cKDTree(gt_dense_v)

    # 1) GT -> Pred coverage / recall (upsample grown quads to ~2-vx spacing to remove grid quantization bias)
    pred_dense = _upsample_quad_grid(pred_pts, pred_val, factor=4)
    if len(pred_dense) == 0:
        return {
            "n_pred_verts": 0,
            "area_cm2": 0.0,
            "gt_recall_2vx": 0.0,
            "gt_recall_4vx": 0.0,
            "gt_err_p50": float("nan"),
            "gt_err_p90": float("nan"),
            "norm_err_mean": float("nan"),
            "norm_err_p50": float("nan"),
            "norm_err_p90": float("nan"),
            "within_1vx": 0.0,
            "within_2vx": 0.0,
            "within_4vx": 0.0,
            "wrap_jump_rate": float("nan"),
            "normal_flip_rate": flip_rate,
        }
    pred_tree = cKDTree(pred_dense)
    d_gt2pred, _ = pred_tree.query(gt_dense_v, k=1)

    # 2) Pred -> GT accuracy on interior-matched grown vertices (prevents penalizing legitimate outgrowth past GT rim)
    d_pred2gt, idx_gt = gt_tree.query(p_verts, k=1)
    is_interior = gt_dense_int[idx_gt] & (d_pred2gt <= 40.0)
    if not np.any(is_interior):
        is_interior = d_pred2gt <= 24.0

    # Normal distance when GT normal is valid; Euclidean fallback otherwise
    diff = p_verts - gt_dense_v[idx_gt]
    n_at = gt_dense_n[idx_gt]
    nok_at = gt_dense_nok[idx_gt]
    nd = np.where(nok_at, np.abs((diff * n_at).sum(axis=-1)), d_pred2gt)

    res: dict[str, float | int] = {
        "n_pred_verts": n_pred_verts,
        "area_cm2": round(area_cm2, 4),
        "n_tiles": int(grow_res["n_tiles"]),
        "n_rejected": int(grow_res["n_rejected"]),
        "accept_rate": float(grow_res["n_tiles"] / max(1, grow_res["n_tiles"] + grow_res["n_rejected"])),
        "n_winding_tiles": int(grow_res["n_winding_tiles"]),
        "ov_norm_med_vx": float(grow_res["ov_norm_med_vx"]),
        "ov_inlier_25vx": float(grow_res["ov_inlier_25vx"]),
        "grow_s": float(grow_res["grow_s"]),
        "cm2_per_s": float(area_cm2 / max(1e-3, float(grow_res["grow_s"]))),
        "normal_flip_rate": float(flip_rate),
        "gt_recall_2vx": float((d_gt2pred <= 2.0).mean()),
        "gt_recall_4vx": float((d_gt2pred <= 4.0).mean()),
        "gt_recall_6vx": float((d_gt2pred <= 6.0).mean()),
        "gt_err_p50": float(np.median(d_gt2pred)),
        "gt_err_p90": float(np.percentile(d_gt2pred, 90)),
        "n_interior_matched": int(is_interior.sum()),
    }

    if np.any(is_interior):
        nd_in = nd[is_interior]
        d_in = d_pred2gt[is_interior]
        p_in = p_verts[is_interior]
        rad_in = np.linalg.norm(p_in - seed_zyx[None, :], axis=-1)

        res.update(
            {
                "norm_err_mean": float(nd_in.mean()),
                "norm_err_p50": float(np.median(nd_in)),
                "norm_err_p90": float(np.percentile(nd_in, 90)),
                "euclid_err_mean": float(d_in.mean()),
                "within_1vx": float((nd_in <= 1.0).mean()),
                "within_2vx": float((nd_in <= 2.0).mean()),
                "within_4vx": float((nd_in <= 4.0).mean()),
                "skip_gt6vx": float((nd_in > 6.0).mean()),
            }
        )
        for name, lo, hi in (("err_r0_120", 0.0, 120.0), ("err_r120_240", 120.0, 240.0), ("err_r240_plus", 240.0, 1e9)):
            m_r = (rad_in >= lo) & (rad_in < hi)
            if int(m_r.sum()) >= 5:
                res[name] = float(nd_in[m_r].mean())

        # 3) Wrap-jump / sheet-skip detection against nearby neighboring GT wraps
        if neighbor_pts_list:
            nb_all = np.concatenate(neighbor_pts_list, axis=0)
            if len(nb_all) > 0:
                nb_tree = cKDTree(nb_all)
                d_nb, _ = nb_tree.query(p_in, k=1)
                jumped = (nd_in > 3.0) & (d_nb < 2.5) & (d_nb < d_in)
                res["wrap_jump_rate"] = float(jumped.mean())
                res["has_neighbors"] = 1
        else:
            res["has_neighbors"] = 0
    return res


def _aggregate_records(records: list[dict]) -> dict[str, float]:
    keys = [
        "gt_recall_2vx",
        "gt_recall_4vx",
        "gt_err_p50",
        "gt_err_p90",
        "norm_err_mean",
        "norm_err_p50",
        "norm_err_p90",
        "within_1vx",
        "within_2vx",
        "within_4vx",
        "skip_gt6vx",
        "err_r0_120",
        "err_r120_240",
        "err_r240_plus",
        "wrap_jump_rate",
        "normal_flip_rate",
        "accept_rate",
        "ov_norm_med_vx",
        "area_cm2",
        "grow_s",
        "cm2_per_s",
    ]
    agg: dict[str, float] = {
        "n_surfaces": float(len(records)),
        "n_failed": float(sum(1 for r in records if r.get("error"))),
    }
    ok_recs = [r for r in records if not r.get("error")]
    for k in keys:
        vals = [float(r[k]) for r in ok_recs if k in r and isinstance(r[k], (int, float)) and math.isfinite(r[k])]
        if vals:
            agg[k] = float(np.mean(vals))
            if k in ("norm_err_mean", "gt_recall_2vx", "wrap_jump_rate"):
                agg[f"{k}_med"] = float(np.median(vals))
    return agg


def _fmt(d: dict, k: str, fmt: str = ".2f", scale: float = 1.0) -> str:
    v = d.get(k)
    if v is None or not math.isfinite(float(v)):
        return "—"
    return format(float(v) * scale, fmt)


def format_grow_markdown(summary_rows: list[dict]) -> str:
    lines = [
        "# Multi-Tile Surface Decoder Growth Evaluation",
        "",
        "| Run | Mode | N | `gt_rec≤2vx` ↑ | `gt_rec≤4vx` ↑ | `n_err` ↓ | `n_p50` ↓ | `n_p90` ↓ | `≤1vx` ↑ | `≤2vx` ↑ | `r<120` ↓ | `r120-240` ↓ | `r>240` ↓ | `wrap_jump` ↓ | `flip` ↓ | `accept` ↑ | `cm²/s` ↑ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        a = row["agg"]
        lines.append(
            f"| `{row['label']}` | `{row['mode']}` | {int(a['n_surfaces'])} "
            f"| {_fmt(a, 'gt_recall_2vx', '.1f', 100.0)}% "
            f"| {_fmt(a, 'gt_recall_4vx', '.1f', 100.0)}% "
            f"| {_fmt(a, 'norm_err_mean', '.2f')} "
            f"| {_fmt(a, 'norm_err_p50', '.2f')} "
            f"| {_fmt(a, 'norm_err_p90', '.2f')} "
            f"| {_fmt(a, 'within_1vx', '.1f', 100.0)}% "
            f"| {_fmt(a, 'within_2vx', '.1f', 100.0)}% "
            f"| {_fmt(a, 'err_r0_120', '.2f')} "
            f"| {_fmt(a, 'err_r120_240', '.2f')} "
            f"| {_fmt(a, 'err_r240_plus', '.2f')} "
            f"| {_fmt(a, 'wrap_jump_rate', '.2f', 100.0)}% "
            f"| {_fmt(a, 'normal_flip_rate', '.2f', 100.0)}% "
            f"| {_fmt(a, 'accept_rate', '.1f', 100.0)}% "
            f"| {_fmt(a, 'cm2_per_s', '.2f')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-GPU end-to-end multi-tile surface decoder growth evaluation.")
    ap.add_argument("--runs", nargs="+", required=True, help="List of label=winding_ckpt::mesh_ckpt entries.")
    ap.add_argument("--index", type=Path, required=True, help="Path to window_index.json.")
    ap.add_argument("--cache-dir", type=str, required=True, help="Zarr disk cache directory.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory.")
    ap.add_argument("--n-surfaces", type=int, default=64, help="Number of held-out GT surfaces to evaluate.")
    ap.add_argument("--min-area", type=float, default=150000.0, help="Minimum GT patch area in vx^2.")
    ap.add_argument("--modes", type=str, default="single_click,hfiber", help="Comma-separated prompt modes.")
    ap.add_argument("--max-tiles", type=int, default=48, help="Max tiles per rollout.")
    ap.add_argument("--stride-cells", type=int, default=20)
    ap.add_argument("--area-mult", type=float, default=1.6, help="Target grown area = area_mult * gt_area_cm2.")
    ap.add_argument("--min-target-cm2", type=float, default=0.45)
    ap.add_argument("--max-target-cm2", type=float, default=1.50)
    ap.add_argument("--voxel-um", type=float, default=8.64)
    ap.add_argument("--verbose-grow", action="store_true")
    args = ap.parse_args()

    is_ddp, rank, world_size, device = _setup_dist()
    is_main = rank == 0
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    run_specs = _parse_run_specs(args.runs)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    index_data = json.loads(args.index.read_text())
    surface_downsample = int(index_data.get("surface_downsample", 1))
    scrolls_meta = {s["scroll"]: s for s in index_data["scrolls"]}

    targets = select_eval_surfaces(index_data, n_surfaces=args.n_surfaces, min_area=args.min_area)
    if is_main:
        args.out.mkdir(parents=True, exist_ok=True)
        print(
            f"[eval-grow] Selected {len(targets)} held-out GT surfaces across "
            f"{len({t['scroll'] for t in targets})} scrolls | modes={modes} | world_size={world_size}",
            flush=True,
        )

    # Shard targets by scroll-grouped round-robin so each rank reuses open Zarr handles
    targets_sorted = sorted(targets, key=lambda t: (t["scroll"], t["name"]))
    my_targets = targets_sorted[rank::world_size]

    # Preload GT surfaces + nearby neighbor wraps once per rank
    mem_cache = MemoryCache(4 * 1024**3)
    vol_cache: dict[str, tuple[tuple[int, int, int], object]] = {}

    def _get_ctx_vol(scroll_name: str):
        if scroll_name not in vol_cache:
            sc = scrolls_meta[scroll_name]
            lvl = int(sc.get("volume_level", 0))
            grp = open_group(
                sc["volume"],
                cache_dir=args.cache_dir,
                memory_cache=mem_cache,
                cache_writes=True,
                threads=8,
                connections=8,
            )
            vol = grp[str(lvl)]
            ctx_vol = grp[str(lvl + 1)]
            vol_cache[scroll_name] = (tuple(int(x) for x in vol.shape), ctx_vol)
        return vol_cache[scroll_name]

    preloaded: list[dict] = []
    for t in my_targets:
        gt_pts, gt_val = _read_gt_surface_zyx(t["path"], surface_downsample)
        sf = _pick_seed_and_fiber(gt_pts, gt_val)
        if sf is None:
            continue
        seed_zyx, fiber_zyx = sf
        # Find nearby neighboring GT patches (for exact wrap-jump detection)
        sc = scrolls_meta[t["scroll"]]
        bmin = np.asarray(t["bbox_min_xyz"], dtype=np.float32) - 48.0
        bmax = np.asarray(t["bbox_max_xyz"], dtype=np.float32) + 48.0
        nb_pts_list: list[np.ndarray] = []
        for pi, op in enumerate(sc.get("patches", [])):
            if pi == t["patch_idx"]:
                continue
            omin = np.asarray(op["bbox_min"], dtype=np.float32)
            omax = np.asarray(op["bbox_max"], dtype=np.float32)
            if np.all(omin <= bmax) and np.all(omax >= bmin):
                try:
                    op_pts, op_val = _read_gt_surface_zyx(op["path"], surface_downsample)
                    v_nb = op_pts[op_val].astype(np.float32)
                    if len(v_nb) > 0:
                        # Subsample very dense neighbors slightly for fast KDTree build while keeping <=2vx spacing
                        nb_pts_list.append(v_nb[::2] if len(v_nb) > 50000 else v_nb)
                except Exception:
                    continue
        preloaded.append(
            {
                "meta": t,
                "gt_pts": gt_pts,
                "gt_val": gt_val,
                "seed_zyx": seed_zyx,
                "fiber_zyx": fiber_zyx,
                "nb_pts_list": nb_pts_list,
            }
        )

    summary_rows: list[dict] = []
    all_details: dict[str, list[dict]] = {}

    for label, winding_ckpt, mesh_ckpt in run_specs:
        if is_main:
            print(f"\n=== [eval-grow] Run {label} | winding={winding_ckpt.name} mesh={mesh_ckpt.name} ===", flush=True)
        winding_model = _load_winding_model(winding_ckpt, device)
        mesh_head = _load_coarse3_head(mesh_ckpt, device)

        for mode in modes:
            t_m0 = time.monotonic()
            local_recs: list[dict] = []
            for idx_i, item in enumerate(preloaded):
                t = item["meta"]
                vol_shape, ctx_vol = _get_ctx_vol(t["scroll"])
                gt_area_cm2 = float(t["area_vx2"]) * ((args.voxel_um * 1e-4) ** 2)
                target_cm2 = max(args.min_target_cm2, min(args.max_target_cm2, args.area_mult * gt_area_cm2))
                use_fiber = item["fiber_zyx"] if (mode == "hfiber" and item["fiber_zyx"] is not None) else None
                if mode == "hfiber" and use_fiber is None:
                    continue
                try:
                    ctx_mgr = contextlib.nullcontext() if args.verbose_grow else contextlib.redirect_stdout(io.StringIO())
                    with ctx_mgr:
                        grow_res = grow_coarse3_sheet_mesh(
                            winding_model,
                            mesh_head,
                            vol_shape,
                            ctx_vol,
                            tuple(float(v) for v in item["seed_zyx"]),
                            device=device,
                            fiber_world_zyx=use_fiber,
                            voxel_um=args.voxel_um,
                            target_area_cm2=target_cm2,
                            max_tiles=args.max_tiles,
                            tile_stride_cells=args.stride_cells,
                        )
                    rec = score_grown_against_gt(
                        grow_res,
                        item["gt_pts"],
                        item["gt_val"],
                        item["nb_pts_list"],
                        item["seed_zyx"],
                        args.voxel_um,
                    )
                    rec["scroll"] = t["scroll"]
                    rec["name"] = t["name"]
                    rec["gt_area_cm2"] = round(gt_area_cm2, 4)
                    rec["mode"] = mode
                except Exception as e:
                    rec = {
                        "scroll": t["scroll"],
                        "name": t["name"],
                        "mode": mode,
                        "error": f"{type(e).__name__}: {e}",
                    }
                local_recs.append(rec)
                if is_main and ((idx_i + 1) % 4 == 0 or (idx_i + 1) == len(preloaded)):
                    print(
                        f"  [eval-grow {label}/{mode}] rank0 {idx_i+1}/{len(preloaded)} "
                        f"({time.monotonic()-t_m0:.1f}s)",
                        flush=True,
                    )

            if is_ddp:
                gathered: list[list[dict]] = [None] * world_size  # type: ignore[list-item]
                dist.all_gather_object(gathered, local_recs)
                merged = [r for sub in gathered for r in sub]
            else:
                merged = local_recs

            if is_main:
                merged.sort(key=lambda r: (r.get("scroll", ""), r.get("name", "")))
                agg = _aggregate_records(merged)
                key = f"{label}__{mode}"
                all_details[key] = merged
                summary_rows.append(
                    {
                        "label": label,
                        "mode": mode,
                        "winding_ckpt": str(winding_ckpt),
                        "mesh_ckpt": str(mesh_ckpt),
                        "elapsed_s": round(time.monotonic() - t_m0, 1),
                        "agg": agg,
                    }
                )
                (args.out / f"details_{key}.json").write_text(json.dumps(merged, indent=2) + "\n")
                print(
                    f"[DONE {label}/{mode}] n={int(agg['n_surfaces'])} "
                    f"gt_rec<=2vx={_fmt(agg,'gt_recall_2vx','.1f',100)}% "
                    f"n_err={_fmt(agg,'norm_err_mean','.2f')}vx (p50={_fmt(agg,'norm_err_p50','.2f')}) "
                    f"jump={_fmt(agg,'wrap_jump_rate','.2f',100)}% ({time.monotonic()-t_m0:.1f}s)",
                    flush=True,
                )

        del winding_model, mesh_head
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if is_ddp:
            dist.barrier()

    if is_main:
        (args.out / "eval_grow_summary.json").write_text(json.dumps(summary_rows, indent=2) + "\n")
        md = format_grow_markdown(summary_rows)
        (args.out / "eval_grow_summary.md").write_text(md)
        print("\n" + md, flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
