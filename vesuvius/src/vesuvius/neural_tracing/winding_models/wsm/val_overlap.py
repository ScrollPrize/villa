"""Fast cached 50%-overlap stitching validation probe for coarse-pyramid models.

Evaluates a deterministic shard of held-out 50%-overlap (`stride = side // 2`) cube pairs during
validation in ~5-8 seconds on 4× A100 with zero extra disk I/O after the first validation:
  - `ov_shared_*`: both overlapping tiles share one pair-centered `phi_global` (gauge-fit `s in {±1}, k in Z`)
  - `ov_z0_*`:     same shared-coarse predictions with ZERO gauge fitting (`s = +1, k = 0`)
  - `ov_indep_*`:  each tile predicts its own centered `384³` `phi_global` independently (gauge-fit)
  - `ov_band_dice`: overlap slab band Dice agreement between the two independent predictions
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from vesuvius.neural_tracing.winding_models.wsm.model import AtlasV9Model

OVERLAP_METRIC_KEYS = (
    "ov_shared_inlier",
    "ov_shared_slip",
    "ov_shared_mae",
    "ov_shared_p90",
    "ov_z0_inlier",
    "ov_z0_slip",
    "ov_z0_mae",
    "ov_z0_p90",
    "ov_indep_inlier",
    "ov_indep_slip",
    "ov_indep_mae",
    "ov_indep_p90",
    "ov_band_dice",
)


def select_overlap_windows(
    windows: list[dict],
    count: int,
    *,
    side_groups: frozenset[str] = frozenset(),
) -> list[dict]:
    """Select up to `count` deterministic val windows evenly spread across the validation list.

    Prefers non-side-group certified multi-wrap windows (>= 2 certified wraps), falling back to
    all non-side-group windows if fewer eligible certified windows exist.
    """
    n = int(count)
    if n <= 0 or not windows:
        return []
    base = [w for w in windows if not (side_groups and any(g in side_groups for g in (w.get("val_groups") or ())))]
    if not base:
        base = list(windows)
    cert = [
        w for w in base
        if len({int(k) for k in (w.get("wrap_ids") or {}).values() if int(k) >= 0}) >= 2
    ]
    pool = cert if len(cert) >= min(n, max(1, len(base) // 2)) else base
    picks = np.linspace(0, len(pool) - 1, min(n, len(pool))).round().astype(int)
    seen: set[int] = set()
    out: list[dict] = []
    for i in picks:
        ii = int(i)
        if ii not in seen:
            seen.add(ii)
            out.append(pool[ii])
    return out


def shared_pair_origins(
    side: int,
    token_patch_size: int,
    axis: int,
    side_sign: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Exact `(ori_a, ori_b)` in coarse cells for two 50%-overlapping tiles inside a pair-centered 2× box."""
    cell = 2 * int(token_patch_size)
    if side % (4 * cell) != 0:
        raise ValueError(
            f"50%-overlap shared coarse probe requires side ({side}) divisible by 4 * 2 * token_patch_size ({4 * cell})"
        )
    c_lo = side // (4 * cell)      # 3 for p=8, 2 for p=12 at side=192
    c_mid = 2 * c_lo               # 6 for p=8, 4 for p=12
    c_hi = 3 * c_lo                # 9 for p=8, 6 for p=12
    ori_a = [c_mid, c_mid, c_mid]
    ori_b = [c_mid, c_mid, c_mid]
    if side_sign > 0:
        # tile A is on the low side, tile B is at +side//2 along `axis`
        ori_a[axis] = c_lo
        ori_b[axis] = c_hi
    else:
        # tile B is on the low side (-side//2), tile A is on the high side
        ori_b[axis] = c_lo
        ori_a[axis] = c_hi
    return tuple(ori_a), tuple(ori_b)


def read_overlap_pairs(
    dataset,
    windows: list[dict],
    *,
    token_patch_size: int = 8,
    min_fg_frac: float = 0.05,
) -> list[dict[str, Any]]:
    """Materialize cached CPU 50%-overlap pair tensors for a rank's window shard.

    Tries sideways `(±x, ±y)` and upward `(+z)` shifts first (staying above high-Z cutoffs),
    falling back to `(-z)` if needed. Returns a list of dicts holding raw `uint8`/native CT
    tensors `(ct_a, ctx_a, ct_b, ctx_b, pair_ctx)` plus `(axis, side_sign, ori_a, ori_b)`.
    """
    side = int(dataset.side)
    half = side // 2
    # Candidate shifts: (axis, side_sign) -> shift_zyx
    candidates = [(2, 1), (2, -1), (1, 1), (1, -1), (0, 1), (0, -1)]
    pairs: list[dict[str, Any]] = []

    for w in windows:
        si = int(w["scroll_idx"])
        low_a = np.asarray(w["low_xyz"][::-1], dtype=np.int64)
        low_a = low_a - (low_a % 2)
        vol = dataset._get_volume(si)
        ct_a = dataset._read_ct(vol, si, low_a)
        if ct_a is None:
            continue
        try:
            ctx_a = dataset._read_context(si, low_a)
        except Exception:
            continue

        rng = np.random.default_rng([si, int(low_a[0]), int(low_a[1]), int(low_a[2]), 96])
        # Prefer sideways/upward shifts (first 5), then -z as fallback
        order = list(rng.permutation(5)) + [5]
        for cand_i in order:
            axis, side_sign = candidates[int(cand_i)]
            shift = np.zeros(3, dtype=np.int64)
            shift[axis] = side_sign * half
            low_b = low_a + shift
            ct_b = dataset._read_ct(vol, si, low_b)
            if ct_b is None:
                continue
            # Check overlap slab has real foreground CT
            sl_a = [slice(None)] * 3
            sl_a[axis] = slice(half, side) if side_sign > 0 else slice(0, half)
            if float((ct_a[tuple(sl_a)] != 0).mean()) < min_fg_frac:
                continue
            ori_a, ori_b = shared_pair_origins(side, token_patch_size, axis, side_sign)
            try:
                ctx_b = dataset._read_context(si, low_b)
                pair_ctx = dataset._read_context(si, low_a, fine_origin_cells=ori_a)
            except Exception:
                continue
            pairs.append(
                {
                    "ct_a": torch.from_numpy(np.ascontiguousarray(ct_a)),
                    "ctx_a": torch.from_numpy(np.ascontiguousarray(ctx_a)),
                    "ct_b": torch.from_numpy(np.ascontiguousarray(ct_b)),
                    "ctx_b": torch.from_numpy(np.ascontiguousarray(ctx_b)),
                    "pair_ctx": torch.from_numpy(np.ascontiguousarray(pair_ctx)),
                    "axis": int(axis),
                    "side_sign": int(side_sign),
                    "ori_a": ori_a,
                    "ori_b": ori_b,
                }
            )
            break
    return pairs


def _overlap_slices(side: int, axis: int, side_sign: int) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    half = side // 2
    sa = [slice(None)] * 3
    sb = [slice(None)] * 3
    if side_sign > 0:
        sa[axis] = slice(half, side)
        sb[axis] = slice(0, half)
    else:
        sa[axis] = slice(0, half)
        sb[axis] = slice(half, side)
    return tuple(sa), tuple(sb)


def score_overlap_pair_tensors(
    phi_a: torch.Tensor,
    band_a: torch.Tensor,
    ct_a: torch.Tensor,
    phi_b: torch.Tensor,
    band_b: torch.Tensor,
    axis: int,
    side_sign: int,
    *,
    fit_gauge: bool = True,
    band_thresh: float = 0.15,
    min_voxels: int = 32,
) -> tuple[float, float, float, float] | None:
    """Compute `(inlier<0.35t, slip>=0.50t, mae, p90)` on the 2×-subsampled 50%-overlap slab on GPU."""
    side = int(phi_a.shape[0])
    sa, sb = _overlap_slices(side, axis, side_sign)
    pa = phi_a[sa][::2, ::2, ::2].float()
    pb = phi_b[sb][::2, ::2, ::2].float()
    ba = band_a[sa][::2, ::2, ::2].float()
    bb = band_b[sb][::2, ::2, ::2].float()
    fg = ct_a[sa][::2, ::2, ::2] != 0
    mask = fg & (torch.minimum(ba, bb) > band_thresh)
    if int(mask.sum().item()) < min_voxels:
        return None
    va = pa[mask]
    vb = pb[mask]
    if fit_gauge:
        best_res = None
        best_mae = float("inf")
        for sgn in (1.0, -1.0):
            diff = va - sgn * vb
            k = torch.round(torch.median(diff))
            res = (diff - k).abs()
            mae = float(res.mean().item())
            if mae < best_mae:
                best_mae = mae
                best_res = res
        res = best_res
        mae = best_mae
    else:
        res = (va - vb).abs()
        mae = float(res.mean().item())
    inlier = float((res < 0.35).float().mean().item())
    slip = float((res >= 0.50).float().mean().item())
    p90 = float(torch.quantile(res, 0.90).item())
    return inlier, slip, mae, p90


def score_overlap_band_dice(
    band_a: torch.Tensor,
    band_b: torch.Tensor,
    ct_a: torch.Tensor,
    axis: int,
    side_sign: int,
) -> float | None:
    """Overlap slab band Dice (prob > 0.5 on foreground voxels) between two independent tile predictions."""
    side = int(band_a.shape[0])
    sa, sb = _overlap_slices(side, axis, side_sign)
    fg = ct_a[sa][::2, ::2, ::2] != 0
    if int(fg.sum().item()) < 32:
        return None
    pa = (band_a[sa][::2, ::2, ::2] > 0.5) & fg
    pb = (band_b[sb][::2, ::2, ::2] > 0.5) & fg
    denom = float((pa.sum() + pb.sum()).item())
    if denom < 1.0:
        return None
    return float((2.0 * (pa & pb).sum()).item() / denom)


@torch.no_grad()
def run_overlap_validation(
    ema_model: AtlasV9Model,
    pairs: list[dict[str, Any]],
    device: torch.device,
    *,
    is_ddp: bool = False,
) -> tuple[dict[str, float], float]:
    """Run shared-coarse (gauge-fit + zero-gauge) and independent-coarse 50%-overlap validation."""
    t0 = time.monotonic()
    ema_model.eval()
    cuda = device.type == "cuda"

    # Accumulate (sum, count) for each metric so DDP all-reduce is exact across uneven shards
    sums = torch.zeros(len(OVERLAP_METRIC_KEYS), device=device, dtype=torch.float64)
    counts = torch.zeros(len(OVERLAP_METRIC_KEYS), device=device, dtype=torch.float64)
    idx_map = {k: i for i, k in enumerate(OVERLAP_METRIC_KEYS)}

    def _add(prefix: str, vals: tuple[float, float, float, float] | None) -> None:
        if vals is None:
            return
        for suffix, v in zip(("inlier", "slip", "mae", "p90"), vals):
            i = idx_map[f"{prefix}_{suffix}"]
            sums[i] += float(v)
            counts[i] += 1.0

    is_coarse = bool(getattr(ema_model, "coarse_pyramid_2x", False))
    for item in pairs:
        ct_a = item["ct_a"].to(device, non_blocking=True)
        ct_b = item["ct_b"].to(device, non_blocking=True)
        axis = item["axis"]
        side_sign = item["side_sign"]
        ct_pair = torch.stack((ct_a, ct_b), dim=0)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cuda):
            if is_coarse:
                ctx_a = item["ctx_a"].to(device, non_blocking=True)
                ctx_b = item["ctx_b"].to(device, non_blocking=True)
                pair_ctx = item["pair_ctx"].to(device, non_blocking=True)
                ori = torch.tensor([item["ori_a"], item["ori_b"]], device=device, dtype=torch.long)
                ctx_pair = torch.stack((ctx_a, ctx_b), dim=0)
                # 1) Shared-coarse arm: 1 coarse pass + 1 batched B=2 fine pass
                phi_g, _, Q_g = ema_model.predict_coarse_fields(pair_ctx[None])
                out_sh = ema_model(
                    ct_pair,
                    phi_global=phi_g,
                    Q_global=Q_g,
                    fine_origin_cells=ori,
                )
                # 2) Independent-coarse arm: 1 batched B=2 full pass
                out_in = ema_model(ct_pair, context_ct=ctx_pair)
            else:
                out_sh = None
                out_in = ema_model(ct_pair)

        if out_sh is not None:
            sh_pa, sh_pb = out_sh["phi_192"][0, 0], out_sh["phi_192"][1, 0]
            sh_ba, sh_bb = out_sh["band"][0, 0].sigmoid(), out_sh["band"][1, 0].sigmoid()
            _add("ov_shared", score_overlap_pair_tensors(sh_pa, sh_ba, ct_a, sh_pb, sh_bb, axis, side_sign, fit_gauge=True))
            _add("ov_z0", score_overlap_pair_tensors(sh_pa, sh_ba, ct_a, sh_pb, sh_bb, axis, side_sign, fit_gauge=False))

        in_pa, in_pb = out_in["phi_192"][0, 0], out_in["phi_192"][1, 0]
        in_ba, in_bb = out_in["band"][0, 0].sigmoid(), out_in["band"][1, 0].sigmoid()
        _add("ov_indep", score_overlap_pair_tensors(in_pa, in_ba, ct_a, in_pb, in_bb, axis, side_sign, fit_gauge=True))
        dice = score_overlap_band_dice(in_ba, in_bb, ct_a, axis, side_sign)
        if dice is not None:
            di = idx_map["ov_band_dice"]
            sums[di] += dice
            counts[di] += 1.0

    if is_ddp:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)

    elapsed = time.monotonic() - t0
    n_pairs = int(round(float(counts[idx_map["ov_shared_slip" if is_coarse else "ov_indep_slip"]].item())))
    if n_pairs <= 0:
        return {}, elapsed

    out: dict[str, float] = {"ov_pairs": float(n_pairs)}
    for i, k in enumerate(OVERLAP_METRIC_KEYS):
        c = float(counts[i].item())
        if c > 0.0:
            out[k] = float(sums[i].item() / c)
    if "ov_shared_slip" in out and "ov_indep_slip" in out:
        out["ov_stitch_score"] = out["ov_shared_slip"] + 0.5 * out["ov_indep_slip"]
    return out, elapsed


def overlap_line(step: int | str, vm: dict[str, float], elapsed_s: float | None = None) -> str:
    step_s = f"{step:06d}" if isinstance(step, int) else str(step)
    t_s = f" ({elapsed_s:.1f}s)" if elapsed_s is not None else ""
    return (
        f"[OVLP {step_s}] {int(vm.get('ov_pairs', 0))} pairs | "
        f"shared: inlier={vm.get('ov_shared_inlier', 0.0):.2%} slip={vm.get('ov_shared_slip', 0.0):.2%} mae={vm.get('ov_shared_mae', 0.0):.3f} | "
        f"z0: inlier={vm.get('ov_z0_inlier', 0.0):.2%} slip={vm.get('ov_z0_slip', 0.0):.2%} mae={vm.get('ov_z0_mae', 0.0):.3f} | "
        f"indep: inlier={vm.get('ov_indep_inlier', 0.0):.2%} slip={vm.get('ov_indep_slip', 0.0):.2%} mae={vm.get('ov_indep_mae', 0.0):.3f} | "
        f"dice={vm.get('ov_band_dice', 0.0):.3f} stitch={vm.get('ov_stitch_score', 0.0):.4f}{t_s}"
    )
