"""Repair narrow gaps in tifxyz meshes using cubic Hermite or linear interpolation."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional, Sequence, Tuple

import numpy as np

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
    gaps_rejected_fold: int
    elapsed_seconds: float


def valid_mask_from_xyz(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    invalid_value: float = -1.0,
) -> np.ndarray:
    """Return boolean mask of valid tifxyz vertices."""
    return (
        (x >= 0) & (y >= 0) & (z >= 0)
        & (x != invalid_value) & (y != invalid_value) & (z != invalid_value)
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


def _folded_vertices(xyz: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    def quads(valid):
        return valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]

    complete = quads(after)
    new = complete & ~quads(before)
    bad = np.zeros_like(after)
    # SurfaceMeshing's lower-right triangle shares edges with the upper-left
    # triangles in the same quad, the quad below and the quad to the right.
    for dr, dc in ((0, 0), (1, 0), (0, 1)):
        a = np.s_[:complete.shape[0] - dr, :complete.shape[1] - dc]
        b = np.s_[dr:, dc:]
        r, c = np.nonzero(complete[a] & complete[b] & (new[a] | new[b]))
        p = xyz[r + 1, c + 1]
        n1 = np.cross(xyz[r + 1, c] - p, xyz[r, c + 1] - p)
        rr, cc = r + dr, c + dc
        q = xyz[rr, cc]
        n2 = np.cross(xyz[rr, cc + 1] - q, xyz[rr + 1, cc] - q)
        folded = np.sum(n1 * n2, axis=1) <= 0
        for y, x in ((r[folded], c[folded]), (rr[folded], cc[folded])):
            bad[y, x] = bad[y, x + 1] = bad[y + 1, x] = bad[y + 1, x + 1] = True
    return bad


def _repair_along_rows(
    xyz: np.ndarray,
    valid: np.ndarray,
    cfg: RepairConfig,
    step: float,
    excluded: np.ndarray,
    output_dtype: np.dtype,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Repair interior invalid runs along axis=1 (columns within each row)."""
    W = xyz.shape[1]
    out_xyz = xyz.copy()
    out_valid = valid.copy()

    rows, starts, ends = _find_interior_gaps_1d(valid | excluded, cfg.max_gap_width)
    usable = valid[rows, starts - 1] & valid[rows, ends]
    rows, starts, ends = rows[usable], starts[usable], ends[usable]
    n_gaps = int(rows.size)
    counters = {
        "gaps_seen": n_gaps,
        "gaps_repaired": 0,
        "gaps_hermite_used": 0,
        "gaps_linear_fallback": 0,
        "gaps_rejected_chord_ratio": 0,
        "gaps_rejected_tangent_angle": 0,
        "gaps_rejected_arc_or_step": 0,
        "gaps_rejected_fold": 0,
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

    left = np.maximum(starts - 2, 0)
    right = np.minimum(ends + 1, W - 1)
    has_left = (starts >= 2) & valid[rows, left]
    has_right = (ends + 1 < W) & valid[rows, right]
    both = has_left & has_right
    can_hermite = (cfg.method == "hermite") & both

    mL = pL - xyz[rows, np.where(has_left, left, starts - 1)]
    mR = xyz[rows, np.where(has_right, right, ends)] - pR
    nL = np.linalg.norm(mL, axis=1)
    nR = np.linalg.norm(mR, axis=1)
    uL = mL / np.maximum(nL[:, None], 1e-12)
    uR = mR / np.maximum(nR[:, None], 1e-12)
    cos_chord = np.cos(np.radians(cfg.max_tangent_chord_angle_deg))
    cos_turn = np.cos(np.radians(cfg.max_tangent_turn_angle_deg))
    ok_tangent = (
        (~has_left | ((nL > 1e-6) & (np.sum(uL * chord_dir, axis=1) >= cos_chord)))
        & (~has_right | ((nR > 1e-6) & (np.sum(uR * chord_dir, axis=1) >= cos_chord)))
        & (~both | (np.sum(uL * uR, axis=1) >= cos_turn))
    )
    counters["gaps_rejected_tangent_angle"] = int(np.sum(~ok_tangent))

    candidates = []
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

        pred = pred.astype(output_dtype, copy=False)
        chain = np.concatenate([w_pL, pred, w_pR], axis=1)
        seg_lens = np.linalg.norm(np.diff(chain, axis=1), axis=-1)
        arc_ratio = np.sum(seg_lens, axis=1) / np.maximum(expected_len[sel], 1e-12)
        max_seg_ratio = np.max(seg_lens, axis=1) / max(step, 1e-12)
        ok_curve = (
            (arc_ratio >= cfg.min_arc_ratio)
            & (arc_ratio <= cfg.max_arc_ratio)
            & (max_seg_ratio <= cfg.max_step_ratio)
            & valid_mask_from_xyz(pred[..., 0], pred[..., 1], pred[..., 2], cfg.invalid_value).all(axis=1)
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

        candidates.append((good_sel, col_idx))

    if candidates:
        bad = _folded_vertices(out_xyz, valid, out_valid)
        for sel, cols in candidates:
            r = rows[sel, None]
            reject = bad[r, cols].any(axis=1)
            out_valid[r[reject], cols[reject]] = False
            counters["gaps_rejected_fold"] += int(reject.sum())
            kept = sel[~reject]
            counters["gaps_repaired"] += int(kept.size)
            counters["gaps_hermite_used"] += int(can_hermite[kept].sum())
            counters["repaired_vertices"] += int(kept.size * cols.shape[1])
        counters["gaps_linear_fallback"] = counters["gaps_repaired"] - counters["gaps_hermite_used"]

    return out_xyz, out_valid, counters


def repair_tifxyz_arrays(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    config: Optional[RepairConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, RepairStats]:
    """Repair matching 2D float grids and return (x, y, z, stats).

    Valid coordinates are finite, nonnegative and distinct from config.invalid_value.
    """
    x_out, y_out, z_out, _, stats = _repair(x, y, z, config or RepairConfig())
    return x_out, y_out, z_out, stats


def _repair(x, y, z, cfg, mask=None, scale=None):
    t0 = time.perf_counter()
    if x.shape != y.shape or x.shape != z.shape or x.ndim != 2:
        raise ValueError(f"Expected 2D arrays of matching shape, got {x.shape}, {y.shape}, {z.shape}")

    orig_dtype = x.dtype
    valid = valid_mask_from_xyz(x, y, z, cfg.invalid_value)
    # A mask-only exclusion is neither a gap nor a usable neighbor.
    excluded = np.zeros_like(valid) if mask is None else valid & ~mask
    valid &= ~excluded
    init_invalid = int(np.sum(~valid))

    xyz = np.stack((x, y, z), axis=-1, dtype=np.float64)
    step = step_v = cfg.expected_step
    if step is None and scale:
        if scale[0] > 0:
            step = 1.0 / scale[0]
        if len(scale) > 1 and scale[1] > 0:
            step_v = 1.0 / scale[1]
    if step is None:
        step = estimate_grid_step(xyz, valid, axis=1)

    out_xyz, out_valid, c1 = _repair_along_rows(xyz, valid, cfg, step, excluded, orig_dtype)

    if cfg.repair_columns:
        if step_v is None:
            step_v = estimate_grid_step(out_xyz, out_valid, axis=0)
        t_xyz, t_valid, c2 = _repair_along_rows(
            np.transpose(out_xyz, (1, 0, 2)),
            out_valid.T,
            cfg,
            step_v,
            excluded.T,
            orig_dtype,
        )
        out_xyz = np.transpose(t_xyz, (1, 0, 2))
        out_valid = t_valid.T
        for k in c1:
            c1[k] += c2[k]

    x_out = out_xyz[..., 0].astype(orig_dtype, copy=False)
    y_out = out_xyz[..., 1].astype(orig_dtype, copy=False)
    z_out = out_xyz[..., 2].astype(orig_dtype, copy=False)
    still_inv = ~out_valid & ~excluded
    x_out[still_inv] = cfg.invalid_value
    y_out[still_inv] = cfg.invalid_value
    z_out[still_inv] = cfg.invalid_value

    elapsed = time.perf_counter() - t0
    stats = RepairStats(
        method=cfg.method,
        grid_shape=(int(x.shape[0]), int(x.shape[1])),
        expected_step_vx=float(step),
        initial_invalid_vertices=init_invalid,
        final_invalid_vertices=int(np.sum(~out_valid)),
        repaired_vertices=int(c1["repaired_vertices"]),
        gaps_seen=int(c1["gaps_seen"]),
        gaps_repaired=int(c1["gaps_repaired"]),
        gaps_hermite_used=int(c1["gaps_hermite_used"]),
        gaps_linear_fallback=int(c1["gaps_linear_fallback"]),
        gaps_rejected_chord_ratio=int(c1["gaps_rejected_chord_ratio"]),
        gaps_rejected_tangent_angle=int(c1["gaps_rejected_tangent_angle"]),
        gaps_rejected_arc_or_step=int(c1["gaps_rejected_arc_or_step"]),
        gaps_rejected_fold=int(c1["gaps_rejected_fold"]),
        elapsed_seconds=float(elapsed),
    )
    return x_out, y_out, z_out, out_valid, stats


def repair_tifxyz_dir(
    in_dir: Path | str,
    out_dir: Path | str,
    config: Optional[RepairConfig] = None,
    compression: Optional[str] = "zlib",
) -> RepairStats:
    """Load a tifxyz directory, repair continuous invalid stripes/gaps, and save."""
    from vc_reader import images, tifxyz

    in_path = Path(in_dir)
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {out_path}")

    x, y, z = (images.read(in_path / f"{axis}.tif") for axis in "xyz")
    mask = tifxyz.read_mask(in_path, x.shape)
    meta_path = in_path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    cfg = config or RepairConfig()
    x_out, y_out, z_out, valid, stats = _repair(x, y, z, cfg, mask, meta and meta.get("scale"))
    coords = (x_out, y_out, z_out)

    out_path.mkdir(parents=True, exist_ok=True)
    codec = "deflate" if compression == "zlib" else compression
    for axis, values in zip("xyz", coords):
        images.write_tiff(out_path / f"{axis}.tif", values, compression=codec)
    if mask is not None or cfg.invalid_value >= 0:
        images.write_tiff(out_path / "mask.tif", valid.astype(np.uint8) * 255, compression=codec)

    if meta is not None:
        if stats.repaired_vertices:
            meta["bbox"] = [[float(a[valid].min()) for a in coords], [float(a[valid].max()) for a in coords]]
            for key in ("area", "area_vx2", "area_cm2"):
                meta.pop(key, None)
        meta["stripe_repair"] = asdict(stats)
        (out_path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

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
    parser.add_argument("--output", "-o", required=True, help="New or empty output tifxyz directory")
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
