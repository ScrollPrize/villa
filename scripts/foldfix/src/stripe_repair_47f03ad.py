# Third-party code — attribution and license notice.
#
# This file is the Cubic Hermite stripe-repair implementation from
# ScrollPrize/villa PR #3120 (commit 47f03ad), authored by leroyality.
# It is included in FoldFix verbatim for reproduction of the #3120
# output on the June PHercParis4 mesh.
#
# The Vesuvius Challenge villa repository is MIT-licensed
# (Copyright 2024 Vesuvius Challenge). This file remains under that
# MIT license and copyright; it is NOT covered by the FoldFix package
# LICENSE (Nick Savage / Everything Savage LLC), which applies to
# FoldFix's own files only. See NOTICE.md.
"""Curvature-preserving C1 Cubic Hermite strip & seam-gap repair for tifxyz meshes.

Addresses ScrollPrize/villa Issue #2923:
    PHercParis4 20260623143441-w038-045: 2.4 um mesh has 43 eight-column stripes
    of invalid (-1) vertices on a continuous curved papyrus surface.

Provides both:
  - method="linear"  : C0 linear row-bridge baseline (the workaround noted in #2923)
  - method="hermite" : C1 Cubic Hermite bridge with local secant tangents and
                       conservative geometric continuity gates (default).

CPU-only, pure NumPy, O(N) vectorized over gap spans, zero external dependencies
beyond numpy and tifffile.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional, Sequence, Tuple

import numpy as np
import tifffile

RepairMethod = Literal["hermite", "linear"]


@dataclass
class RepairConfig:
    """Configuration and conservative geometric safety gates for strip repair."""
    method: RepairMethod = "hermite"
    max_gap_width: int = 12
    expected_step: Optional[float] = None  # voxels per grid step; auto-estimated if None
    min_chord_ratio: float = 0.65          # min ||P_R - P_L|| / ((w+1) * step)
    max_chord_ratio: float = 1.15          # max ||P_R - P_L|| / ((w+1) * step)
    max_tangent_chord_angle_deg: float = 60.0  # max angle between boundary tangent and chord
    max_tangent_turn_angle_deg: float = 90.0   # max angle between left and right tangents
    min_arc_ratio: float = 0.75            # min curve arc length / ((w+1) * step)
    max_arc_ratio: float = 1.30            # max curve arc length / ((w+1) * step)
    max_step_ratio: float = 1.50           # max single repaired step / step
    repair_columns: bool = False           # optionally also bridge vertical gaps along cols
    invalid_value: float = -1.0


@dataclass
class RepairStats:
    """Quantitative summary of a strip-repair pass."""
    method: str
    grid_shape: Tuple[int, int]
    expected_step_vx: float
    initial_invalid_vertices: int
    final_invalid_vertices: int
    repaired_vertices: int
    gaps_seen: int
    gaps_repaired: int
    gaps_hermite_used: int
    gaps_linear_fallback: int
    gaps_rejected_chord_ratio: int
    gaps_rejected_tangent_angle: int
    gaps_rejected_arc_or_step: int
    elapsed_seconds: float


def valid_mask_from_xyz(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    invalid_value: float = -1.0,
) -> np.ndarray:
    """Return boolean mask of valid tifxyz vertices."""
    return (
        (x != invalid_value)
        & np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
    )


def estimate_grid_step(
    xyz: np.ndarray,
    valid: np.ndarray,
    axis: int = 1,
    sample_stride: int = 4,
) -> float:
    """Robustly estimate median 3D grid step length along an axis (voxels)."""
    if axis == 1:
        v = valid[::sample_stride, 1:] & valid[::sample_stride, :-1]
        diffs = xyz[::sample_stride, 1:, :] - xyz[::sample_stride, :-1, :]
    else:
        v = valid[1:, ::sample_stride] & valid[:-1, ::sample_stride]
        diffs = xyz[1:, ::sample_stride, :] - xyz[:-1, ::sample_stride, :]
    if not np.any(v):
        raise ValueError("Cannot estimate grid step: no adjacent valid vertices found.")
    steps = np.linalg.norm(diffs[v], axis=-1)
    return float(np.median(steps))


def _find_interior_gaps_1d(valid_2d: np.ndarray, max_gap_width: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized detection of all interior invalid runs along axis=1.

    Returns (rows, starts, ends) where each gap is valid_2d[r, s:e] == False,
    with s > 0, e < W, valid_2d[r, s-1] == True, valid_2d[r, e] == True,
    and 1 <= (e - s) <= max_gap_width.
    """
    H, W = valid_2d.shape
    inv = ~valid_2d
    padded = np.zeros((H, W + 2), dtype=np.int8)
    padded[:, 1:-1] = inv.view(np.int8)
    diff = np.diff(padded, axis=1)
    s_rows, s_cols = np.nonzero(diff == 1)
    e_rows, e_cols = np.nonzero(diff == -1)
    widths = e_cols - s_cols
    keep = (s_cols > 0) & (e_cols < W) & (widths >= 1) & (widths <= max_gap_width)
    return s_rows[keep], s_cols[keep], e_cols[keep]


def _repair_along_rows(
    xyz: np.ndarray,
    valid: np.ndarray,
    cfg: RepairConfig,
    step: float,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Repair interior invalid runs along axis=1 (columns within each row)."""
    H, W, _ = xyz.shape
    out_xyz = xyz.copy()
    out_valid = valid.copy()

    rows, starts, ends = _find_interior_gaps_1d(valid, cfg.max_gap_width)
    n_gaps = int(rows.size)
    counters = {
        "gaps_seen": n_gaps,
        "gaps_repaired": 0,
        "gaps_hermite_used": 0,
        "gaps_linear_fallback": 0,
        "gaps_rejected_chord_ratio": 0,
        "gaps_rejected_tangent_angle": 0,
        "gaps_rejected_arc_or_step": 0,
        "repaired_vertices": 0,
    }
    if n_gaps == 0:
        return out_xyz, out_valid, counters

    widths = ends - starts
    pL = xyz[rows, starts - 1]
    pR = xyz[rows, ends]
    chord = pR - pL
    chord_len = np.linalg.norm(chord, axis=-1)
    expected_len = (widths + 1).astype(np.float64) * step
    chord_ratio = chord_len / np.maximum(expected_len, 1e-12)

    ok_chord = (chord_ratio >= cfg.min_chord_ratio) & (chord_ratio <= cfg.max_chord_ratio)
    counters["gaps_rejected_chord_ratio"] = int(np.sum(~ok_chord))

    idx_pass = np.nonzero(ok_chord)[0]
    if idx_pass.size == 0:
        return out_xyz, out_valid, counters

    rows = rows[idx_pass]
    starts = starts[idx_pass]
    ends = ends[idx_pass]
    widths = widths[idx_pass]
    pL = pL[idx_pass]
    pR = pR[idx_pass]
    chord = chord[idx_pass]
    chord_len = chord_len[idx_pass]
    expected_len = expected_len[idx_pass]
    chord_dir = chord / np.maximum(chord_len[:, None], 1e-12)

    has_L2 = (starts >= 2)
    has_L2_valid = np.zeros_like(has_L2)
    if np.any(has_L2):
        has_L2_valid[has_L2] = valid[rows[has_L2], starts[has_L2] - 2]

    has_R2 = (ends + 1 < W)
    has_R2_valid = np.zeros_like(has_R2)
    if np.any(has_R2):
        has_R2_valid[has_R2] = valid[rows[has_R2], ends[has_R2] + 1]

    can_hermite = (cfg.method == "hermite") & has_L2_valid & has_R2_valid

    mL = np.zeros_like(pL)
    mR = np.zeros_like(pR)
    ok_tangent = np.ones(rows.size, dtype=bool)

    if np.any(can_hermite):
        h_idx = np.nonzero(can_hermite)[0]
        tL = pL[h_idx] - xyz[rows[h_idx], starts[h_idx] - 2]
        tR = xyz[rows[h_idx], ends[h_idx] + 1] - pR[h_idx]
        nL = np.linalg.norm(tL, axis=-1, keepdims=True)
        nR = np.linalg.norm(tR, axis=-1, keepdims=True)
        uL = tL / np.maximum(nL, 1e-12)
        uR = tR / np.maximum(nR, 1e-12)

        cos_max_tc = np.cos(np.radians(cfg.max_tangent_chord_angle_deg))
        cos_max_tt = np.cos(np.radians(cfg.max_tangent_turn_angle_deg))

        c_Lc = np.sum(uL * chord_dir[h_idx], axis=-1)
        c_Rc = np.sum(uR * chord_dir[h_idx], axis=-1)
        c_LR = np.sum(uL * uR, axis=-1)

        good_t = (
            (nL[:, 0] > 1e-6)
            & (nR[:, 0] > 1e-6)
            & (c_Lc >= cos_max_tc)
            & (c_Rc >= cos_max_tc)
            & (c_LR >= cos_max_tt)
        )
        ok_tangent[h_idx] = good_t
        mL[h_idx] = tL
        mR[h_idx] = tR

    counters["gaps_rejected_tangent_angle"] = int(np.sum(~ok_tangent))

    for w in np.unique(widths):
        sel = np.nonzero((widths == w) & ok_tangent)[0]
        if sel.size == 0:
            continue
        N = float(w + 1)
        tau = np.arange(1, w + 1, dtype=np.float64)[None, :, None] / N
        w_pL = pL[sel][:, None, :]
        w_pR = pR[sel][:, None, :]
        w_herm = can_hermite[sel]

        pred = w_pL * (1.0 - tau) + w_pR * tau

        if np.any(w_herm):
            t2 = tau * tau
            t3 = t2 * tau
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + tau
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            w_mL = mL[sel[w_herm]][:, None, :]
            w_mR = mR[sel[w_herm]][:, None, :]
            pred[w_herm] = (
                h00 * w_pL[w_herm]
                + h10 * (N * w_mL)
                + h01 * w_pR[w_herm]
                + h11 * (N * w_mR)
            )

        chain = np.concatenate([w_pL, pred, w_pR], axis=1)
        seg_lens = np.linalg.norm(np.diff(chain, axis=1), axis=-1)
        arc_ratio = np.sum(seg_lens, axis=1) / np.maximum(expected_len[sel], 1e-12)
        max_seg_ratio = np.max(seg_lens, axis=1) / max(step, 1e-12)
        ok_curve = (
            (arc_ratio >= cfg.min_arc_ratio)
            & (arc_ratio <= cfg.max_arc_ratio)
            & (max_seg_ratio <= cfg.max_step_ratio)
        )
        counters["gaps_rejected_arc_or_step"] += int(np.sum(~ok_curve))

        good_local = np.nonzero(ok_curve)[0]
        if good_local.size == 0:
            continue

        good_sel = sel[good_local]
        g_rows = rows[good_sel]
        g_starts = starts[good_sel]
        g_pred = pred[good_local]

        col_idx = g_starts[:, None] + np.arange(w, dtype=np.intp)[None, :]
        out_xyz[g_rows[:, None], col_idx, :] = g_pred
        out_valid[g_rows[:, None], col_idx] = True

        n_h = int(np.sum(w_herm[good_local]))
        counters["gaps_repaired"] += int(good_local.size)
        counters["gaps_hermite_used"] += n_h
        counters["gaps_linear_fallback"] += int(good_local.size) - n_h
        counters["repaired_vertices"] += int(good_local.size * w)

    return out_xyz, out_valid, counters


def repair_tifxyz_arrays(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    config: Optional[RepairConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, RepairStats]:
    """Repair continuous invalid stripes/gaps in tifxyz coordinate arrays.

    Args:
        x, y, z: 2D float arrays of identical shape (H, W) with invalid vertices marked
                 by config.invalid_value (default -1.0).
        config: RepairConfig controlling method ("hermite" or "linear") and safety gates.

    Returns:
        (x_out, y_out, z_out, stats) preserving the input dtype.
    """
    t0 = time.perf_counter()
    cfg = config or RepairConfig()
    if x.shape != y.shape or x.shape != z.shape or x.ndim != 2:
        raise ValueError(f"Expected 2D arrays of matching shape, got {x.shape}, {y.shape}, {z.shape}")

    orig_dtype = x.dtype
    valid = valid_mask_from_xyz(x, y, z, cfg.invalid_value)
    init_invalid = int(np.sum(~valid))

    xyz = np.stack(
        [x.astype(np.float64), y.astype(np.float64), z.astype(np.float64)],
        axis=-1,
    )
    step = cfg.expected_step if cfg.expected_step is not None else estimate_grid_step(xyz, valid, axis=1)

    out_xyz, out_valid, c1 = _repair_along_rows(xyz, valid, cfg, step)

    if cfg.repair_columns:
        step_v = cfg.expected_step if cfg.expected_step is not None else estimate_grid_step(out_xyz, out_valid, axis=0)
        t_xyz, t_valid, c2 = _repair_along_rows(
            np.transpose(out_xyz, (1, 0, 2)),
            out_valid.T,
            cfg,
            step_v,
        )
        out_xyz = np.transpose(t_xyz, (1, 0, 2))
        out_valid = t_valid.T
        for k in c1:
            c1[k] += c2[k]

    x_out = out_xyz[..., 0].astype(orig_dtype, copy=False)
    y_out = out_xyz[..., 1].astype(orig_dtype, copy=False)
    z_out = out_xyz[..., 2].astype(orig_dtype, copy=False)
    still_inv = ~out_valid
    x_out[still_inv] = cfg.invalid_value
    y_out[still_inv] = cfg.invalid_value
    z_out[still_inv] = cfg.invalid_value

    elapsed = time.perf_counter() - t0
    stats = RepairStats(
        method=cfg.method,
        grid_shape=(int(x.shape[0]), int(x.shape[1])),
        expected_step_vx=float(step),
        initial_invalid_vertices=init_invalid,
        final_invalid_vertices=int(np.sum(still_inv)),
        repaired_vertices=int(c1["repaired_vertices"]),
        gaps_seen=int(c1["gaps_seen"]),
        gaps_repaired=int(c1["gaps_repaired"]),
        gaps_hermite_used=int(c1["gaps_hermite_used"]),
        gaps_linear_fallback=int(c1["gaps_linear_fallback"]),
        gaps_rejected_chord_ratio=int(c1["gaps_rejected_chord_ratio"]),
        gaps_rejected_tangent_angle=int(c1["gaps_rejected_tangent_angle"]),
        gaps_rejected_arc_or_step=int(c1["gaps_rejected_arc_or_step"]),
        elapsed_seconds=float(elapsed),
    )
    return x_out, y_out, z_out, stats


def repair_tifxyz_dir(
    in_dir: Path | str,
    out_dir: Path | str,
    config: Optional[RepairConfig] = None,
    compression: Optional[str] = "zlib",
) -> RepairStats:
    """Load a tifxyz directory, repair continuous invalid stripes/gaps, and save."""
    in_path = Path(in_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    x = tifffile.imread(in_path / "x.tif")
    y = tifffile.imread(in_path / "y.tif")
    z = tifffile.imread(in_path / "z.tif")

    cfg = config or RepairConfig()
    meta_path = in_path / "meta.json"
    meta = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if cfg.expected_step is None and "scale" in meta and len(meta["scale"]) >= 1 and meta["scale"][0] > 0:
            cfg = RepairConfig(**{**asdict(cfg), "expected_step": 1.0 / float(meta["scale"][0])})

    x_out, y_out, z_out, stats = repair_tifxyz_arrays(x, y, z, cfg)

    tifffile.imwrite(out_path / "x.tif", x_out, compression=compression)
    tifffile.imwrite(out_path / "y.tif", y_out, compression=compression)
    tifffile.imwrite(out_path / "z.tif", z_out, compression=compression)

    if meta is not None:
        meta_out = dict(meta)
        meta_out["stripe_repair"] = asdict(stats)
        (out_path / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    mask_path = in_path / "mask.tif"
    if mask_path.exists():
        valid_out = valid_mask_from_xyz(x_out, y_out, z_out, cfg.invalid_value)
        mask_out = np.where(valid_out, np.uint8(255), np.uint8(0))
        tifffile.imwrite(out_path / "mask.tif", mask_out, compression=compression)

    return stats


def compute_surface_normals(xyz: np.ndarray) -> np.ndarray:
    """Compute unit surface normals via central differences on interior grid nodes."""
    du = xyz[1:-1, 2:, :] - xyz[1:-1, :-2, :]
    dv = xyz[2:, 1:-1, :] - xyz[:-2, 1:-1, :]
    n = np.cross(du, dv)
    nrm = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(nrm, 1e-12)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Repair continuous invalid stripes/gaps in a tifxyz mesh.")
    parser.add_argument("--input", "-i", required=True, help="Input tifxyz directory")
    parser.add_argument("--output", "-o", required=True, help="Output tifxyz directory")
    parser.add_argument("--method", choices=["hermite", "linear"], default="hermite")
    parser.add_argument("--max-gap-width", type=int, default=12)
    parser.add_argument("--repair-columns", action="store_true")
    args = parser.parse_args(argv)

    cfg = RepairConfig(
        method=args.method,
        max_gap_width=args.max_gap_width,
        repair_columns=args.repair_columns,
    )
    stats = repair_tifxyz_dir(args.input, args.output, cfg)
    print(json.dumps(asdict(stats), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
