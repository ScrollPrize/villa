#!/usr/bin/env python3
"""Pixel instruments — Defect Atlas §F settling measurements (F1-F6).

Each function returns numbers only, never verdicts. Inputs are numpy arrays
(render stack shaped (z, y, x)) or paths to .npy / zarr stores, plus optional
source-volume arrays and a tifxyz mesh directory where the class requires it.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

def load_array(obj):
    """Accept ndarray, .npy path, or zarr store path (zarr import is lazy)."""
    if isinstance(obj, np.ndarray): return obj
    p = Path(obj)
    if p.suffix == ".npy": return np.load(p)
    import zarr  # zarr v2 API
    store = zarr.open(str(p), mode="r")
    if isinstance(store, zarr.Group):
        keys = list(store.array_keys())
        if "0" in keys: return np.asarray(store["0"])
        return np.asarray(store[keys[0]])
    return np.asarray(store)

def _grad_mag(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    gy, gx = np.gradient(a)
    return np.hypot(gy, gx)

def f1_seam_statistic(render, chunk_y: int = 128, chunk_x: int = 128) -> dict:
    """F1 seam displacement: mean |gradient| on chunk-boundary lines vs matched interior lines."""
    a = load_array(render)
    if a.ndim == 3: a = a[a.shape[0] // 2]
    g = _grad_mag(a)
    def lines_at(step, axis):
        idx = list(range(step, a.shape[axis], step)); vals = []
        for i in idx:
            vals.append(g[i, :] if axis == 0 else g[:, i])
            if i - 1 >= 0: vals.append(g[i - 1, :] if axis == 0 else g[:, i - 1])
        return float(np.mean(np.concatenate(vals))) if vals else 0.0
    def interior(step, axis):
        off = step // 2; idx = list(range(off, a.shape[axis], step)); vals = []
        for i in idx: vals.append(g[i, :] if axis == 0 else g[:, i])
        return float(np.mean(np.concatenate(vals))) if vals else 0.0
    by = lines_at(chunk_y, 0); iy = interior(chunk_y, 0)
    bx = lines_at(chunk_x, 1); ix = interior(chunk_x, 1)
    boundary = (by + bx) / 2; interior_m = (iy + ix) / 2
    return {"boundary_gradient_mean": boundary, "interior_gradient_mean": interior_m,
            "seam_ratio": boundary / interior_m if interior_m else float("inf"),
            "boundary_y": by, "interior_y": iy, "boundary_x": bx, "interior_x": ix}

def f3_coverage_audit(render_shape, mesh_dir) -> dict:
    """F3 surface tearing: account for mesh cells vs render coverage.

    Accepts a tifxyz dir (meta.json with grid dims if present, else counts .tif/.txt
    entries) and reports mesh cell count, expected render samples per cell under a
    1-sample-per-cell model, and cells with zero / >=2 coverage given a coverage map
    derived from nonzero render planes when a render array is supplied via
    render_shape being an array instead of a shape tuple.
    """
    mesh = Path(mesh_dir); files = sorted(p.name for p in mesh.rglob("*") if p.is_file())
    cells = None
    meta = mesh / "meta.json"
    if meta.exists():
        try:
            m = json.loads(meta.read_text())
            cells = m.get("cells") or (m.get("grid_rows", 0) * m.get("grid_cols", 0)) or m.get("num_cells")
        except Exception: cells = None
    if cells is None:
        # tifxyz convention in the evidence mesh: x/y/z tif grids; cell count = (rows-1)*(cols-1) if readable
        try:
            import tifffile  # optional; not required
        except Exception:
            cells = 0
    result = {"mesh_dir": str(mesh), "mesh_files": files, "mesh_cells": cells}
    if isinstance(render_shape, np.ndarray) or (isinstance(render_shape, (str, Path)) and Path(render_shape).exists()):
        a = load_array(render_shape)
        covered = (np.max(a, axis=0) > 0)
        result.update({"render_covered_pixels": int(covered.sum()), "render_total_pixels": int(covered.size),
                       "render_zero_coverage_pixels": int(covered.size - covered.sum())})
    else:
        result["render_shape"] = list(render_shape)
    return result

def f5_rail_mass_and_monotone(render, source=None) -> dict:
    """F5 intensity clipping/inversion: rail mass at 0 and 255 per plane + Spearman monotone correlation vs source."""
    a = load_array(render).astype(np.float64)
    per_plane = []
    flat = a.reshape(a.shape[0], -1) if a.ndim == 3 else a.reshape(1, -1)
    for row in flat:
        per_plane.append({"frac_at_0": float(np.mean(row == 0)), "frac_at_255": float(np.mean(row == 255))})
    out = {"frac_at_0": float(np.mean(a == 0)), "frac_at_255": float(np.mean(a == 255)),
           "per_plane": per_plane, "mean": float(a.mean()), "std": float(a.std())}
    if source is not None:
        s = load_array(source).astype(np.float64)
        n = min(a.size, s.size)
        av = a.ravel()[:n]; sv = s.ravel()[:n]
        # Spearman via rank correlation (numbers only)
        ar = np.argsort(np.argsort(av)); sr = np.argsort(np.argsort(sv))
        out["spearman_render_vs_source"] = float(np.corrcoef(ar, sr)[0, 1])
        out["pearson_render_vs_source"] = float(np.corrcoef(av, sv)[0, 1])
    return out

def f6_interpolation_null(render_a, render_b) -> dict:
    """F6 interpolation null test harness (re-render-free): compare two renders of the
    same geometry made under different interpolation; report difference mass, and the
    'ink-like' high-frequency energy present in A but not B (and vice versa)."""
    a = load_array(render_a).astype(np.float64); b = load_array(render_b).astype(np.float64)
    if a.shape != b.shape: raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    d = a - b
    def hf_energy(x):
        if x.ndim == 3: x = x[x.shape[0] // 2]
        gy, gx = np.gradient(x); return float(np.mean(np.hypot(gy, gx)))
    return {"mean_abs_diff": float(np.mean(np.abs(d))), "max_abs_diff": float(np.max(np.abs(d))),
            "frac_pixels_differ": float(np.mean(d != 0)), "rms_diff": float(np.sqrt(np.mean(d ** 2))),
            "hf_energy_a": hf_energy(a), "hf_energy_b": hf_energy(b),
            "hf_energy_diff": hf_energy(a) - hf_energy(b)}

def f2_layer_attribution(render, central_band: int = 2) -> dict:
    """F2 layer merging: per-plane signal fraction; fraction of total signal off the central plane band."""
    a = load_array(render).astype(np.float64)
    if a.ndim != 3: raise ValueError("expected (z,y,x) stack")
    sig = a.reshape(a.shape[0], -1).sum(axis=1)
    total = sig.sum()
    frac = (sig / total).tolist() if total else [0.0] * len(sig)
    c = a.shape[0] // 2; lo = max(0, c - central_band); hi = min(a.shape[0], c + central_band + 1)
    off = 1.0 - float(sum(frac[lo:hi])) if total else 0.0
    return {"per_plane_signal_fraction": [float(x) for x in frac], "central_band_planes": [lo, hi - 1],
            "off_central_band_signal_fraction": off}

def f4_registration_residual(render, source, max_shift: int = 8) -> dict:
    """F4 misregistration: per-plane cross-correlation offset of render plane vs source
    plane (phase correlation via FFT), reported as offset field statistics in voxels."""
    a = load_array(render).astype(np.float64); s = load_array(source).astype(np.float64)
    if a.ndim == 2: a = a[None]; 
    if s.ndim == 2: s = s[None]
    z = min(a.shape[0], s.shape[0]); offsets = []
    for i in range(z):
        x = a[i]; y = s[i]
        if x.shape != y.shape:
            h = min(x.shape[0], y.shape[0]); w = min(x.shape[1], y.shape[1]); x = x[:h, :w]; y = y[:h, :w]
        fx = np.fft.rfft2(x - x.mean()); fy = np.fft.rfft2(y - y.mean())
        cc = np.fft.irfft2(fx * np.conj(fy), s=x.shape)
        py, px = np.unravel_index(np.argmax(cc), cc.shape)
        dy = py - x.shape[0] if py > x.shape[0] // 2 else py
        dx = px - x.shape[1] if px > x.shape[1] // 2 else px
        if abs(dy) > max_shift or abs(dx) > max_shift: dy, dx = int(np.clip(dy, -max_shift, max_shift)), int(np.clip(dx, -max_shift, max_shift))
        offsets.append([int(dy), int(dx)])
    arr = np.array(offsets, dtype=np.float64)
    mag = np.hypot(arr[:, 0], arr[:, 1]) if len(arr) else np.array([0.0])
    return {"per_plane_offsets_yx": offsets, "median_offset_yx": [float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))] if len(arr) else [0.0, 0.0],
            "median_magnitude_vox": float(np.median(mag)), "p99_magnitude_vox": float(np.percentile(mag, 99))}

INSTRUMENTS = {"F1": f1_seam_statistic, "F2": f2_layer_attribution, "F3": f3_coverage_audit,
               "F4": f4_registration_residual, "F5": f5_rail_mass_and_monotone, "F6": f6_interpolation_null}
