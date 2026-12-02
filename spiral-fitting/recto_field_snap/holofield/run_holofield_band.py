# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""Standalone Band Runner & Frozen Configuration for `HoloField` (`HoloSnap v2`, 100% MIT, CPU-Only)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

from recto_field_snap.ct_normal_contrast import evaluate_ct_normal_contrast
from recto_field_snap.holosnap.real_scroll_adapter import (
    UmbilicusCurve,
    apply_cylindrical_snap_to_windings,
    compute_local_winding_pitch,
    load_band_windings,
    project_windings_to_cylindrical_grid,
)
from recto_field_snap.tifxyz_io import (
    TifxyzSurface,
    atomic_band_publish,
    read_raw_valid_mask,
    refuse_inplace_band_dir,
    save_tifxyz,
)

from .cyl_streamer import DEFAULT_P139_CT_S3, DEFAULT_P139_SURF_S3, stream_or_load_raw_cyl_cache
from .holofield_solver import HoloFieldSolverConfig, run_holofield_solver
from .mesh_export import export_cylindrical_windings_tifxyz
from .normal_clearance import project_exact_3d_normal_clearance


@dataclass(frozen=True)
class HoloFieldBandConfig:
    """Exact 14 frozen parameters used identically (zero retuning) across all 4 bands on 2 scrolls."""

    z0: float = 3200.0
    z1: float = 4200.0
    dz: float = 8.0
    n_theta: int = 512
    profile_dr: float = 0.5
    density_warp: bool = False
    w_star: int | None = None
    void_floor: float = 0.55
    d_perp: float = 3.55
    d_clear: float = 3.65
    clear_iters: int = 12
    pre_smooth: tuple[float, float] = (0.55, 0.75)
    pre_smooth_cap: float = 6.0
    lam_scale: float = 1.0
    max_vertex_move: float = 35.0
    export_mode: str = "native"
    umbilicus_scale: float = 1.0
    max_workers: int = 16

    def to_solver_config(self) -> HoloFieldSolverConfig:
        ls = float(self.lam_scale)
        return HoloFieldSolverConfig(
            use_density_warp=bool(self.density_warp),
            w_star_target=self.w_star,
            ct_void_activity_floor=float(self.void_floor),
            d_perp_min_vx=float(self.d_perp),
            coarse_1ab=False,
            lambda_theta_1a=0.24 * ls,
            lambda_z_1a=0.28 * ls,
            lambda_theta_1b=0.28 * ls,
            lambda_z_1b=0.32 * ls,
            lambda_theta_2=0.32 * ls,
            lambda_z_2=0.36 * ls,
            pava_lambda_theta=0.28 * ls,
            pava_lambda_z=0.32 * ls,
            max_vertex_move_vx=float(self.max_vertex_move),
            max_workers=int(self.max_workers),
        )


def make_holofield_v2_config(
    *,
    z0: float = 3200.0,
    z1: float = 4200.0,
    umbilicus_scale: float = 1.0,
    max_workers: int = 16,
) -> HoloFieldBandConfig:
    """Return the exact frozen `v2-holofield` configuration audited across PHerc. 0139 & PHerc. Paris 4."""
    return HoloFieldBandConfig(
        z0=float(z0),
        z1=float(z1),
        umbilicus_scale=float(umbilicus_scale),
        max_workers=int(max_workers),
    )


def compute_mesh_integrity_stats(
    windings_out: list[tuple[int, str, TifxyzSurface]],
    windings_ref: list[tuple[int, str, TifxyzSurface]] | None = None,
    raw_ref_masks: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute strict geometric integrity metrics (row/col edge lengths, NaN/Inf count, 1:1 valid-mask parity)."""
    row_edges: list[np.ndarray] = []
    col_edges: list[np.ndarray] = []
    nan_inf_count = 0
    total_valid = 0
    total_cells = 0
    exact_grid_parity = True
    exact_mask_parity = True
    max_vertex_shift_vx = 0.0
    vertex_shifts: list[np.ndarray] = []

    for idx, (_wid, _name, surf) in enumerate(windings_out):
        zyx = surf.zyxs.astype(np.float64)
        vm = surf.valid_vertex_mask
        total_valid += int(vm.sum())
        total_cells += int(vm.size)
        if np.any(vm):
            nan_inf_count += int(np.sum(~np.isfinite(zyx[vm])))

        vr = vm[:-1, :] & vm[1:, :]
        if np.any(vr):
            row_edges.append(np.linalg.norm(zyx[1:, :][vr] - zyx[:-1, :][vr], axis=-1))
        vc = vm[:, :-1] & vm[:, 1:]
        if np.any(vc):
            col_edges.append(np.linalg.norm(zyx[:, 1:][vc] - zyx[:, :-1][vc], axis=-1))

        if windings_ref is not None and len(windings_ref) == len(windings_out):
            ref_s = windings_ref[idx][2]
            if ref_s.zyxs.shape != surf.zyxs.shape:
                exact_grid_parity = False
                exact_mask_parity = False
            else:
                ref_vm = raw_ref_masks[idx] if (raw_ref_masks is not None and len(raw_ref_masks) == len(windings_out)) else ref_s.valid_vertex_mask
                if ref_vm.shape != vm.shape or not np.array_equal(vm, ref_vm):
                    exact_mask_parity = False
                if np.any(vm & ref_vm):
                    sh = np.linalg.norm(zyx[vm & ref_vm] - ref_s.zyxs.astype(np.float64)[vm & ref_vm], axis=-1)
                    max_vertex_shift_vx = max(max_vertex_shift_vx, float(np.max(sh)))
                    vertex_shifts.append(sh)

    re_all = np.concatenate(row_edges) if row_edges else np.zeros(1)
    ce_all = np.concatenate(col_edges) if col_edges else np.zeros(1)
    sh_all = np.concatenate(vertex_shifts) if vertex_shifts else np.zeros(1)
    return {
        "windings": len(windings_out),
        "total_cells": total_cells,
        "valid_cells": total_valid,
        "valid_vertex_fraction": round(total_valid / max(total_cells, 1), 5),
        "nan_or_inf_valid_coords": int(nan_inf_count),
        "row_edge_median_vx": round(float(np.median(re_all)), 3),
        "row_edge_p999_vx": round(float(np.percentile(re_all, 99.9)), 3),
        "row_edge_max_vx": round(float(np.max(re_all)), 3),
        "row_edges_gt_40vx": int(np.sum(re_all > 40.0)),
        "col_edge_median_vx": round(float(np.median(ce_all)), 3),
        "col_edge_p999_vx": round(float(np.percentile(ce_all, 99.9)), 3),
        "col_edge_max_vx": round(float(np.max(ce_all)), 3),
        "col_edges_gt_40vx": int(np.sum(ce_all > 40.0)),
        "exact_native_grid_parity": bool(exact_grid_parity) if windings_ref is not None else None,
        "exact_native_valid_mask_parity": bool(exact_mask_parity) if windings_ref is not None else None,
        "mesh_vertex_shift_p99_vx": round(float(np.percentile(sh_all, 99.0)), 3) if vertex_shifts else None,
        "mesh_vertex_shift_max_vx": round(float(max_vertex_shift_vx), 3) if vertex_shifts else None,
    }


def run_holofield_on_real_band(
    *,
    meshes_dir: str | Path,
    umbilicus_path: str | Path,
    surface_zarr_uri: str,
    ct_zarr_uri: str,
    out_dir: str | Path,
    zarr_level: str = "2",
    cfg: HoloFieldBandConfig | None = None,
    cache_tag: str = "band",
    spliced: bool = False,
    overwrite: bool = False,
    run_ct_contrast: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full 5-stage `HoloField` (`v2-holofield`) pipeline on a band of `.tifxyz` windings."""
    if cfg is None:
        cfg = make_holofield_v2_config()
    t0 = time.perf_counter()
    fit_a = Path(meshes_dir)
    out_meshes = Path(out_dir)
    refuse_inplace_band_dir(fit_a, out_meshes)
    if out_meshes.exists() and not overwrite:
        raise FileExistsError(
            f"Destination band directory {out_meshes.resolve()} already exists and overwrite=False "
            "(pass overwrite=True / --overwrite to replace atomically)."
        )
    umb = UmbilicusCurve.from_json(Path(umbilicus_path), scale=float(cfg.umbilicus_scale))
    ws_a = load_band_windings(fit_a, include_spliced=spliced, spliced_only=spliced)
    raw_input_masks = [read_raw_valid_mask(fit_a / name) for _, name, _ in ws_a]

    n_z = max(2, int(round((cfg.z1 - cfg.z0) / cfg.dz)) + 1)
    z_grid = np.linspace(float(cfg.z0), float(cfg.z1), n_z, dtype=np.float64)
    thetas = np.linspace(0.0, 2.0 * math.pi, int(cfg.n_theta), endpoint=False, dtype=np.float64)

    if verbose:
        print(f"[HoloField] Projecting {len(ws_a)} windings onto ({len(ws_a)}, {thetas.size}, {z_grid.size})...", flush=True)
    r_init_a, _, present_a = project_windings_to_cylindrical_grid(ws_a, umb, z_grid, n_theta=thetas.size, d_min_init=3.5)

    r_min = 4.0
    z_int_sl = slice(4, -4) if z_grid.size > 10 else slice(None)
    r_max_needed = float(np.ceil(np.max(r_init_a[:, :, z_int_sl]) + 80.0))
    r_max = max(320.0, r_max_needed)

    with tempfile.TemporaryDirectory(prefix=f"holofield_{cache_tag}_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        cache_path = tmp_p / "raw_surf_ct.npz"
        raw_d = stream_or_load_raw_cyl_cache(
            umb=umb,
            z_grid=z_grid,
            thetas=thetas,
            r_min=r_min,
            r_max=r_max,
            profile_dr=float(cfg.profile_dr),
            cache_path=cache_path,
            r_inner_ray=r_init_a[0],
            r_outer_ray=r_init_a[-1],
            sample_2d_zs=(),
            surf_uri=surface_zarr_uri,
            ct_uri=ct_zarr_uri,
            zarr_level=zarr_level,
        )
        surf_u8, ct_u8 = raw_d["surf_u8"], raw_d["ct_u8"]
        r_min = float(raw_d["r_min"][0]) if np.ndim(raw_d["r_min"]) > 0 else float(raw_d["r_min"])
        profile_dr = float(raw_d["profile_dr"][0]) if np.ndim(raw_d["profile_dr"]) > 0 else float(raw_d["profile_dr"])

        large_vol = int(surf_u8.size) > 300_000_000
        e_clean_mm_path = (tmp_p / "E_clean_f32.npy") if large_vol else None
        solver_cfg = cfg.to_solver_config()

        r_final, r_start_clean, E_clean, hf_report = run_holofield_solver(
            r_init_raw=r_init_a,
            surf_u8=surf_u8,
            ct_u8=ct_u8,
            umb=umb,
            z_grid=z_grid,
            r_min=r_min,
            profile_dr=profile_dr,
            present_init=present_a,
            cfg=solver_cfg,
            e_clean_cache_path=None,
            e_clean_memmap_path=e_clean_mm_path,
            verbose=verbose,
        )
        del surf_u8, ct_u8, raw_d
        gc.collect()

        raw_meshes = tmp_p / "raw_holofield"
        if cfg.export_mode == "native" and r_final.shape[0] == len(ws_a):
            raw_meshes.mkdir(parents=True, exist_ok=True)
            lp_clean = compute_local_winding_pitch(r_start_clean)
            exp_stats = apply_cylindrical_snap_to_windings(
                windings=ws_a,
                umb=umb,
                z_grid=z_grid,
                r_init_cyl=r_start_clean,
                r_final_cyl=r_final,
                out_dir=raw_meshes,
                local_pitch_cyl=lp_clean,
                max_pitch_frac=3.0,
                max_vertex_move_vx=float(cfg.max_vertex_move),
            )
            exp_stats["export_mode"] = "native_1to1_armA_grid"
        else:
            src = ws_a[0][2] if ws_a else None
            voxel_size_um = src.voxel_size_um if src else None
            if voxel_size_um is None and src is not None and src.inferred_cm2_per_vx2:
                voxel_size_um = math.sqrt(src.inferred_cm2_per_vx2 * 1.0e8)
            exp_stats = export_cylindrical_windings_tifxyz(
                r_grid=r_final,
                umb=umb,
                z_grid=z_grid,
                out_dir=raw_meshes,
                thetas=thetas,
                z_out_min=float(cfg.z0),
                z_out_max=float(cfg.z1),
                step_z_vx=20.0,
                step_arc_vx=20.0,
                theta_start_rad=math.pi,
                spiral_dir=-1,
                wid_offset=10,
                tag="holofield",
                spliced=spliced,
                voxel_size_um=voxel_size_um,
                overwrite=True,
                scale_yx=(0.05, 0.05),
            )
            exp_stats["export_mode"] = "remesh"

        ws_raw = load_band_windings(raw_meshes, include_spliced=spliced, spliced_only=spliced)
        ws_clear, clear_rep = project_exact_3d_normal_clearance(
            ws_raw,
            umb,
            E_clean=E_clean,
            z_grid=z_grid,
            r_min=r_min,
            profile_dr=profile_dr,
            d_clear_vx=float(cfg.d_clear),
            n_iters=int(cfg.clear_iters),
            step_gain=0.72,
            smooth_sigma=(0.8, 1.1),
            pre_smooth_radial_sigma=tuple(cfg.pre_smooth),
            pre_smooth_max_delta_vx=float(cfg.pre_smooth_cap),
            fix_end_caps=False,
            verbose=verbose,
        )
        del E_clean, ws_raw
        gc.collect()

        is_native_ref = cfg.export_mode == "native" and len(ws_clear) == len(ws_a)
        mesh_integrity = compute_mesh_integrity_stats(
            ws_clear,
            windings_ref=(ws_a if is_native_ref else None),
            raw_ref_masks=(raw_input_masks if is_native_ref else None),
        )
        ct_res = None
        with atomic_band_publish(out_meshes, meshes_dir=fit_a, overwrite=overwrite) as staging_dir:
            for _, name, surf in ws_clear:
                save_tifxyz(surf, staging_dir / name, compress=False, predictor3=False)
            if run_ct_contrast:
                ct_res = evaluate_ct_normal_contrast(
                    {"Arm_A": fit_a, "HoloField_v2": staging_dir},
                    ct_zarr_uri=ct_zarr_uri,
                    ct_level=int(zarr_level),
                    umbilicus_l2_path=Path(umbilicus_path),
                    z0=float(cfg.z0),
                    z1=float(cfg.z1),
                    edge=20.0,
                    spliced=spliced,
                )

    return {
        "preset": "v2-holofield",
        "license": "MIT",
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "band_config": {**asdict(cfg), "pre_smooth": list(cfg.pre_smooth)},
        "holofield_report": hf_report,
        "normal_clearance_report": clear_rep,
        "export_stats": exp_stats,
        "mesh_integrity": mesh_integrity,
        "ct_contrast_report": ct_res,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meshes", required=True, help="Input directory of per-winding wNNN* .tifxyz folders")
    ap.add_argument("--umbilicus", required=True, help="Path to umbilicus.json")
    ap.add_argument("--umbilicus-scale", type=float, default=1.0)
    ap.add_argument("--surface-zarr", default=DEFAULT_P139_SURF_S3)
    ap.add_argument("--ct-zarr", default=DEFAULT_P139_CT_S3)
    ap.add_argument("--zarr-level", default="2")
    ap.add_argument("--z0", type=float, default=3200.0)
    ap.add_argument("--z1", type=float, default=4200.0)
    ap.add_argument("--out", required=True, help="Output directory for snapped .tifxyz meshes (must differ from --meshes)")
    ap.add_argument("--spliced", action="store_true", help="Select fit_spiral.py wNNN_spliced winding folders")
    ap.add_argument("--overwrite", action="store_true", help="Atomically replace an existing --out directory")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--run-ct-contrast", action="store_true")
    args = ap.parse_args(argv)

    cfg = make_holofield_v2_config(
        z0=args.z0,
        z1=args.z1,
        umbilicus_scale=args.umbilicus_scale,
        max_workers=args.workers,
    )
    rep = run_holofield_on_real_band(
        meshes_dir=args.meshes,
        umbilicus_path=args.umbilicus,
        surface_zarr_uri=args.surface_zarr,
        ct_zarr_uri=args.ct_zarr,
        out_dir=args.out,
        zarr_level=args.zarr_level,
        cfg=cfg,
        spliced=args.spliced,
        overwrite=args.overwrite,
        run_ct_contrast=args.run_ct_contrast,
        verbose=True,
    )
    print(json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    main()
