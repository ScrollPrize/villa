# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""Native `[0.05, 0.05]` VC3D/villa-compliant `.tifxyz` exporter for arbitrary-W* HoloField surfaces.

Converts either:
  (A) A continuous unwrapped spiral `R(w, theta, z)` (with exact 1-turn monodromy `R(w, 2pi, z) = R(w+s, 0, z)`), or
  (B) General per-winding closed/open cylindrical sheets `R(w, theta, z)` (`W` arbitrary, NOT locked to 115!)
into native `[0.05, 0.05]` (`~20 vx` spacing) arc-length-parameterized `wNNN_hf` `.tifxyz` folders.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from recto_field_snap.holosnap.real_scroll_adapter import UmbilicusCurve
from recto_field_snap.tifxyz_io import TifxyzSurface, atomic_band_publish, save_tifxyz


def export_cylindrical_windings_tifxyz(
    r_grid: np.ndarray,
    umb: UmbilicusCurve,
    z_grid: np.ndarray,
    out_dir: str | os.PathLike[str],
    *,
    thetas: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    z_out_min: float = 3200.0,
    z_out_max: float = 4200.0,
    step_z_vx: float = 20.0,
    step_arc_vx: float = 20.0,
    theta_start_rad: float = math.pi,
    spiral_dir: int = -1,
    wid_offset: int = 10,
    tag: str = "hf",
    spliced: bool = False,
    voxel_size_um: float | None = None,
    overwrite: bool = False,
    scale_yx: tuple[float, float] = (0.05, 0.05),
) -> dict[str, Any]:
    """Export `(W, N_theta, N_z)` radii to native `[0.05, 0.05]` arc-length-uniform `.tifxyz` folders.

    Args:
        r_grid: `(W, N_theta, N_z)` radii in L2 voxels.
        umb: L2 `UmbilicusCurve`.
        z_grid: `(N_z,)` strictly increasing z coordinates corresponding to axis 2 of `r_grid`.
        out_dir: Destination directory where `wNNN_<tag>/` folders will be written atomically.
        thetas: Optional `(N_theta,)` angles in `[0, 2pi)`. If None, uniform `[0, 2pi)`.
        valid_mask: Optional `(W, N_theta, N_z)` bool mask; invalid vertices written as `(-1, -1, -1)`.
        step_z_vx: Native row spacing in z (default `20.0 vx` -> `scale_y = 0.05`).
        step_arc_vx: Native column spacing along 2D arc length (default `20.0 vx` -> `scale_x = 0.05`).
        theta_start_rad: Angle of `col=0` cut seam (default `pi`, matching `fitted_novA1`).
        spiral_dir: `-1` if winding `w` connects to `w-1` as `theta` increases (PHerc0139 convention), `+1` opposite,
                    `0` for periodic closed ring per winding `w`.
        wid_offset: Starting integer winding ID (e.g. 10 -> `w010_hf`).
        spliced: If True, emit `wNNN_spliced*` folder names matching `fit_spiral.py --splice`.
        voxel_size_um: Optional physical voxel size in micrometers for `area_cm2` computation.
        overwrite: Allow atomic replacement of an existing `out_dir` (default False).
    """
    W, N_theta, N_z = r_grid.shape
    two_pi = 2.0 * math.pi
    if thetas is None:
        thetas = np.linspace(0.0, two_pi, N_theta, endpoint=False, dtype=np.float64)

    # Row z-coordinates (native 20 vx spacing spanning [z_out_min, z_out_max])
    n_rows = max(4, int(round((z_out_max - z_out_min) / step_z_vx)) + 1)
    z_rows = np.linspace(z_out_min, z_out_max, n_rows, dtype=np.float64)
    cy_rows, cx_rows = umb.yx_at(z_rows)

    # Precompute z interpolation weights onto z_grid
    uz = np.clip((z_rows - float(z_grid[0])) / max(float(z_grid[-1] - z_grid[0]), 1e-9) * (N_z - 1), 0.0, N_z - 1.0 - 1e-9)
    iz0 = np.floor(uz).astype(np.int32)
    iz1 = np.minimum(iz0 + 1, N_z - 1)
    fz = (uz - iz0)[None, :]  # (1, n_rows)

    # Rotate theta axis so index 0 aligns with `theta_start_rad`
    shift_idx = int(round((theta_start_rad % two_pi) / two_pi * N_theta)) % N_theta
    t_order = (np.arange(N_theta, dtype=np.int32) + shift_idx) % N_theta
    th_rot = np.unwrap(thetas[t_order])  # monotonically increasing over [theta_start, theta_start + 2pi)
    # Append endpoint at +2pi for clean closed-turn interpolation
    th_ext = np.concatenate([th_rot, [th_rot[0] + two_pi]])  # (N_theta + 1,)
    cos_ext = np.cos(th_ext)
    sin_ext = np.sin(th_ext)

    total_valid = 0
    total_cells = 0
    written = 0

    with atomic_band_publish(out_dir, overwrite=overwrite) as staging_dir:
        for w_i in range(W):
            # Extract (N_theta, n_rows) radii for this winding
            rw_rot = r_grid[w_i, t_order, :]  # (N_theta, N_z)
            rw_z = (1.0 - fz) * rw_rot[:, iz0] + fz * rw_rot[:, iz1]  # (N_theta, n_rows)

            # Endpoint at theta_start + 2*pi: either next spiral winding or wrap to self
            if spiral_dir == -1 and w_i > 0:
                r_end_rot = r_grid[w_i - 1, t_order[0], :]
                r_end_z = (1.0 - fz[0]) * r_end_rot[iz0] + fz[0] * r_end_rot[iz1]
            elif spiral_dir == +1 and w_i + 1 < W:
                r_end_rot = r_grid[w_i + 1, t_order[0], :]
                r_end_z = (1.0 - fz[0]) * r_end_rot[iz0] + fz[0] * r_end_rot[iz1]
            else:
                r_end_z = rw_z[0]

            rw_ext = np.vstack([rw_z, r_end_z[None, :]])  # (N_theta + 1, n_rows)

            # Optional validity mask along (N_theta + 1, n_rows)
            if valid_mask is not None:
                vm_rot = valid_mask[w_i, t_order, :]
                vm_z = (vm_rot[:, iz0] & vm_rot[:, iz1])
                vm_ext = np.vstack([vm_z, vm_z[0:1, :]])
            else:
                vm_ext = np.ones_like(rw_ext, dtype=bool)

            # Compute median-z 2D arc-length parameterization s(theta) -> uniform step_arc_vx columns!
            r_med_th = np.median(rw_ext, axis=1)
            y_med = r_med_th * sin_ext
            x_med = r_med_th * cos_ext
            ds = np.hypot(np.diff(y_med), np.diff(x_med))
            s_cum = np.concatenate([[0.0], np.cumsum(ds)])
            tot_len = float(s_cum[-1])
            if tot_len < 2.0 * step_arc_vx:
                continue

            # Leave small 0.5-step inset from exact 2pi endpoint so col=0 and col=-1 don't overlap when closed
            n_cols = max(8, int(round(tot_len / step_arc_vx)))
            s_query = np.linspace(0.0, tot_len * (1.0 - 0.5 / n_cols), n_cols, dtype=np.float64)
            th_q = np.interp(s_query, s_cum, th_ext)
            u_th = np.clip((th_q - th_ext[0]) / two_pi * N_theta, 0.0, float(N_theta) - 1e-9)
            j0 = np.floor(u_th).astype(np.int32)
            j1 = np.minimum(j0 + 1, N_theta)
            ft = (u_th - j0)[:, None]  # (n_cols, 1)

            r_out = (1.0 - ft) * rw_ext[j0, :] + ft * rw_ext[j1, :]  # (n_cols, n_rows)
            v_out = vm_ext[j0, :] & vm_ext[j1, :]
            # Transpose to (n_rows, n_cols) matching Arm A (axis 0 = z, axis 1 = arc)
            r_rc = r_out.T
            v_rc = v_out.T & np.isfinite(r_rc) & (r_rc > 1.0)

            cos_q = np.cos(th_q)[None, :]
            sin_q = np.sin(th_q)[None, :]
            Z_g = np.broadcast_to(z_rows[:, None], (n_rows, n_cols)).copy()
            Y_g = cy_rows[:, None] + r_rc * sin_q
            X_g = cx_rows[:, None] + r_rc * cos_q

            zyxs = np.stack([Z_g, Y_g, X_g], axis=-1).astype(np.float32)
            if not np.all(v_rc):
                zyxs[~v_rc] = -1.0

            wid = wid_offset + w_i
            if spliced:
                name = f"w{wid:03d}_spliced_{tag}" if (tag and "spliced" not in tag) else f"w{wid:03d}_spliced"
            else:
                name = f"w{wid:03d}_{tag}" if tag else f"w{wid:03d}"
            surf = TifxyzSurface(
                zyxs=zyxs,
                scale_yx=scale_yx,
                source="holofield",
                voxel_size_um=voxel_size_um,
            )
            save_tifxyz(surf, staging_dir / name, compress=False, predictor3=False)
            total_valid += int(v_rc.sum())
            total_cells += int(v_rc.size)
            written += 1

    return {
        "windings_written": written,
        "total_grid_cells": total_cells,
        "valid_grid_cells": total_valid,
        "valid_vertex_fraction": round(total_valid / max(total_cells, 1), 5),
        "scale_yx": list(scale_yx),
    }
