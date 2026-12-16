"""Regional CT surface continuation with periodic phase guidance.

Implements the two-stage continuation evaluated on PHerc0139:
1. Regional morphology transfer with reciprocal cross-section closure and
   deterministic seam reconciliation (`essai_06`).
2. Monotone-coverage surface continuation guided by one measured Lasagna cosine
   period (`continuite_ct`), certifying every moved or newly delivered vertex
   against the native trilinear CT and mesh orientation checks.

Pure-Python/NumPy implementations of all kernels are built in so the module
runs without a Rust toolchain (e.g., on Linux CI). Optional native shared
libraries (`libruban`, `libreprise`, `libcontinuite`) are loaded automatically
when present next to the module or configured via `LASAGNA_NATIVE_LIB_DIR`.
"""
from __future__ import annotations

from ctypes import CDLL, c_double, c_float, c_size_t
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


_EDGES = ((1, 0), (0, 1), (-1, 0), (0, -1))
_RING = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
MODES = ("phase_crete", "phase_face")


def _ct_array(dtype: str):
    return np.ctypeslib.ndpointer(dtype, flags=("C_CONTIGUOUS", "ALIGNED"))


def _load_optional_lib(stem: str):
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    candidates = []
    env_dir = os.environ.get("LASAGNA_NATIVE_LIB_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / f"lib{stem}{ext}")
    here = Path(__file__).resolve().parent
    candidates.append(here / "build" / f"lib{stem}{ext}")
    for path in candidates:
        if path.is_file():
            try:
                return CDLL(str(path))
            except OSError:
                continue
    return None


_RUBAN_LIB = _load_optional_lib("ruban")
if _RUBAN_LIB is not None:
    _RUBAN_LIB.profiles.argtypes = [
        _ct_array("uint8"), c_size_t, c_size_t, c_size_t,
        _ct_array("float64"), _ct_array("float64"), c_size_t,
        _ct_array("float64"), c_size_t, _ct_array("float32"),
    ]
    _RUBAN_LIB.regularize.argtypes = [
        _ct_array("float32"), c_size_t, c_size_t, c_size_t,
        _ct_array("uint8"), c_float, c_float, _ct_array("float32"),
    ]
    _RUBAN_LIB.profiles.restype = None
    _RUBAN_LIB.regularize.restype = None

_REPRISE_LIB = _load_optional_lib("reprise")
if _REPRISE_LIB is not None:
    _f64, _u8 = _ct_array("float64"), _ct_array("uint8")
    _REPRISE_LIB.grow.argtypes = [
        _u8, c_size_t, c_size_t, c_size_t, _f64, c_float,
        c_size_t, c_size_t, _f64, _u8, _f64, _u8, _f64, _f64, _f64, _f64,
        _u8, _u8, _ct_array("uintp"),
    ]
    _REPRISE_LIB.grow.restype = None

_CONTINUITE_LIB = _load_optional_lib("continuite")
if _CONTINUITE_LIB is not None:
    _f64, _u8 = _ct_array("float64"), _ct_array("uint8")
    _CONTINUITE_LIB.continue_surface.argtypes = [
        _u8, c_size_t, c_size_t, c_size_t, _f64, _f64, c_double,
        c_size_t, c_size_t, _f64, _f64, _f64, _u8, _f64, _u8, _u8, _f64,
        _ct_array("uintp"),
    ]
    _CONTINUITE_LIB.continue_surface.restype = None


# ---------------------------------------------------------------------------
# Trilinear CT sampling & 4-direction min-sum DP (matching ruban.rs)
# ---------------------------------------------------------------------------

def _sample_trilinear_py(vol: np.ndarray, origin: np.ndarray, points: np.ndarray,
                         direction: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Vectorized trilinear sampling treating uint8 == 0 as missing (NaN)."""
    nz, ny, nx = vol.shape
    base = np.asarray(points, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    axis = np.asarray(direction, dtype=np.float64)
    delta = np.asarray(offsets, dtype=np.float64)
    # Broadcast: (..., 1, 3) + (..., 1, 3) * (K, 1) -> (..., K, 3)
    coords = base[..., None, :] + axis[..., None, :] * delta[:, None]
    flat = coords.reshape(-1, 3)
    out = np.full(flat.shape[0], np.nan, dtype=np.float32)

    in_bounds = (
        np.isfinite(flat).all(axis=1)
        & (flat[:, 0] >= 0.0) & (flat[:, 0] < nx - 1)
        & (flat[:, 1] >= 0.0) & (flat[:, 1] < ny - 1)
        & (flat[:, 2] >= 0.0) & (flat[:, 2] < nz - 1)
    )
    if not np.any(in_bounds):
        return out.reshape(base.shape[:-1] + (len(delta),))

    p = flat[in_bounds]
    lo = np.floor(p).astype(np.intp)
    frac = p - lo
    fx, fy, fz = frac[:, 0], frac[:, 1], frac[:, 2]
    lx, ly, lz = lo[:, 0], lo[:, 1], lo[:, 2]

    acc = np.zeros(len(p), dtype=np.float64)
    missing = np.zeros(len(p), dtype=bool)
    for dz in (0, 1):
        wz = fz if dz else (1.0 - fz)
        zz = lz + dz
        for dy in (0, 1):
            wy = fy if dy else (1.0 - fy)
            yy = ly + dy
            wzy = wz * wy
            for dx in (0, 1):
                wx = fx if dx else (1.0 - fx)
                w = wzy * wx
                active = w != 0.0
                if not np.any(active):
                    continue
                vals = vol[zz[active], yy[active], lx[active] + dx]
                zero_hit = vals == 0
                if np.any(zero_hit):
                    idx_active = np.flatnonzero(active)
                    missing[idx_active[zero_hit]] = True
                acc[active] += w[active] * vals.astype(np.float64)

    acc[missing] = np.nan
    out[in_bounds] = acc.astype(np.float32)
    return out.reshape(base.shape[:-1] + (len(delta),))


def sample_ct_profiles(vol: np.ndarray, origin: np.ndarray, points: np.ndarray,
                       direction: np.ndarray, offsets: np.ndarray, *,
                       use_native: bool = True) -> np.ndarray:
    """Sample trilinear CT profiles along rays, returning NaN on missing (0) or OOB voxels."""
    if vol.dtype != np.uint8 or vol.ndim != 3 or not vol.flags.c_contiguous or min(vol.shape) < 2:
        raise ValueError("Expected contiguous uint8 ZYX volume")
    if points.shape != direction.shape or points.shape[-1:] != (3,):
        raise ValueError("Inconsistent rays")
    delta = np.ascontiguousarray(offsets, dtype=np.float64)
    if delta.ndim != 1 or not len(delta):
        raise ValueError("Expected nonempty offsets")
    if use_native and _RUBAN_LIB is not None:
        point = np.ascontiguousarray(points - origin, dtype=np.float64)
        axis = np.ascontiguousarray(direction, dtype=np.float64)
        out = np.empty(point.shape[:-1] + (len(delta),), dtype=np.float32)
        _RUBAN_LIB.profiles(vol, *vol.shape[::-1], point, axis, point.size // 3, delta, len(delta), out)
        return out
    return _sample_trilinear_py(vol, origin, points, direction, delta)


def _min_sum_consensus_py(cost: np.ndarray, valid: np.ndarray, penalty: float, cap: float) -> np.ndarray:
    """Four-direction min-sum dynamic programming on the (H, W, K) cost chart."""
    h, w, k = cost.shape
    out = cost.astype(np.float32, copy=True)
    active = np.asarray(valid, dtype=bool)
    pen = np.float32(penalty)
    cap_f = np.float32(cap)

    for vertical, reverse in ((False, False), (False, True), (True, False), (True, True)):
        if vertical:
            # Sweep along rows (length h) across all w columns simultaneously
            last = np.zeros((w, k), dtype=np.float32)
            steps = range(h - 1, -1, -1) if reverse else range(h)
            for pos in steps:
                row_active = active[pos]
                if not np.any(row_active):
                    last.fill(0.0)
                    continue
                last[~row_active] = 0.0
                mn = last.min(axis=1, keepdims=True)
                for j in range(1, k):
                    np.minimum(last[:, j], last[:, j - 1] + pen, out=last[:, j])
                for j in range(k - 2, -1, -1):
                    np.minimum(last[:, j], last[:, j + 1] + pen, out=last[:, j])
                msg = np.minimum(last - mn, cap_f)
                out[pos, row_active] += msg[row_active]
                last[row_active] = cost[pos, row_active] + msg[row_active]
        else:
            # Sweep along columns (length w) across all h rows simultaneously
            last = np.zeros((h, k), dtype=np.float32)
            steps = range(w - 1, -1, -1) if reverse else range(w)
            for pos in steps:
                col_active = active[:, pos]
                if not np.any(col_active):
                    last.fill(0.0)
                    continue
                last[~col_active] = 0.0
                mn = last.min(axis=1, keepdims=True)
                for j in range(1, k):
                    np.minimum(last[:, j], last[:, j - 1] + pen, out=last[:, j])
                for j in range(k - 2, -1, -1):
                    np.minimum(last[:, j], last[:, j + 1] + pen, out=last[:, j])
                msg = np.minimum(last - mn, cap_f)
                out[col_active, pos] += msg[col_active]
                last[col_active] = cost[col_active, pos] + msg[col_active]
    return out


def min_sum_consensus(cost: np.ndarray, valid: np.ndarray, slope: float, cap: float, *,
                      use_native: bool = True) -> np.ndarray:
    cost_f = np.ascontiguousarray(cost, dtype=np.float32)
    if cost_f.ndim != 3 or cost_f.shape[:2] != valid.shape or cost_f.shape[-1] < 2 or not np.isfinite(cost_f).all():
        raise ValueError("Invalid chart")
    if use_native and _RUBAN_LIB is not None:
        out = np.empty_like(cost_f)
        _RUBAN_LIB.regularize(cost_f, *cost_f.shape, np.ascontiguousarray(valid, np.uint8), slope, cap, out)
        return out
    return _min_sum_consensus_py(cost_f, valid, slope, cap)


# ---------------------------------------------------------------------------
# Periodic cosine field & first-period reconstruction (from periode.py)
# ---------------------------------------------------------------------------

class PeriodicField:
    """Registered cosine winding field sampled along 3D normal rays."""

    def __init__(self, values: np.ndarray, chunks_present: np.ndarray, chunk_shape,
                 origin_zyx, spacing: float):
        tiles = np.asarray(chunks_present, bool)
        size = np.asarray(chunk_shape, int)
        if (values.dtype != np.uint8 or values.ndim != 3 or tiles.ndim != 3
                or tuple(tiles.shape * size) != values.shape or spacing <= 0):
            raise ValueError("Unexpected registered volume layout")
        # Reserve 0 for missing chunks; map [0..255] -> [1..255].
        lut = (1 + np.rint(np.arange(256) * (254.0 / 255.0))).astype(np.uint8)
        self.values = np.ascontiguousarray(lut[values])
        for i in np.argwhere(~tiles):
            self.values[tuple(slice(a, a + b) for a, b in zip(i * size, size))] = 0
        self.org = np.asarray(origin_zyx, float)[::-1]
        self.spacing = float(spacing)

    def rays(self, xyz: np.ndarray, axis: np.ndarray, t: np.ndarray, *, use_native: bool = True) -> np.ndarray:
        result = sample_ct_profiles(
            self.values, self.org, xyz / self.spacing, axis / self.spacing, t, use_native=use_native
        )
        return (result - 1.0) / 254.0


def first_period(profile: np.ndarray, t: np.ndarray):
    """Return adjacent start and target crests. A second candidate cannot skip the first."""
    a = np.asarray(profile, np.float32)
    known = np.isfinite(a)
    w = ndi.gaussian_filter1d(known.astype("f"), 0.85, axis=-1, mode="nearest")
    a = ndi.gaussian_filter1d(np.where(known, a, 0.0), 0.85, axis=-1, mode="nearest") / np.maximum(w, 0.001)
    local = np.zeros(a.shape, bool)
    local[..., 1:-1] = (a[..., 1:-1] >= a[..., :-2]) & (a[..., 1:-1] > a[..., 2:])
    start_band = (t >= -0.32) & (t <= 0.32)
    score = np.where(local & start_band & (w > 0.99), a - 0.12 * abs(t), -10.0)
    start = score.argmax(-1)
    has_start = score.max(-1) > -1.0
    ids = np.arange(t.size)
    valid_range = ids >= start[..., None]
    trough = np.minimum.accumulate(np.where(valid_range, a, 1.0), axis=-1)
    source_value = np.take_along_axis(a, start[..., None], axis=-1)
    local_trough_ahead = ndi.minimum_filter1d(a, size=11, axis=-1, origin=-5, mode="nearest")
    prominence = np.minimum(np.minimum(source_value - trough, a - trough), a - local_trough_ahead)
    distance = t - t[start][..., None]
    peaks = local & (distance > 0.28) & (prominence >= 0.085)
    target = peaks.argmax(-1)
    indices = target[..., None]
    peak_level = np.take_along_axis(prominence, indices, axis=-1)[..., 0]
    good = has_start & peaks.any(-1) & (t[target] - t[start] <= 1.65)
    bracket = (ids >= start[..., None] - 1) & (ids <= indices + 3)
    good &= np.all(~bracket | (known & (w > 0.99)), axis=-1)

    def vertex(k):
        take = lambda x: np.take_along_axis(a, np.clip(x, 0, t.size - 1)[..., None], -1)[..., 0]
        left, mid, right = take(k - 1), take(k), take(k + 1)
        denom = left + right - 2.0 * mid
        shift = np.clip(0.5 * (left - right) / np.where(denom < -1e-7, denom, -1.0), -0.5, 0.5)
        return t[k] + shift * (t[1] - t[0])

    return vertex(start), vertex(target), good, peak_level


def reconstruct_periodic_target(f: dict, field: PeriodicField, domain: np.ndarray,
                                vol: np.ndarray, org: np.ndarray, paper: float,
                                mode: str = "phase_crete", *, use_native: bool = True):
    """Locate the next sheet crest along one cosine period, then refine on native CT."""
    if mode not in MODES:
        raise ValueError(f"Unknown reconstruction rule: {mode}")
    fit, n = f["fit"], f["normal"]
    src, dist = f["source"], f["guide"] - f["source"]
    axis_ok = (
        domain & np.isfinite(src) & np.isfinite(dist) & (dist > 8.0) & (dist < 180.0)
        & np.isfinite(fit).all(-1) & np.isfinite(n).all(-1)
    )
    ray = np.where(axis_ok[..., None], n, 0.0)
    origin = np.where(axis_ok[..., None], fit + ray * src[..., None], 0.0)
    length = np.where(axis_ok, dist, 0.0)
    t = np.linspace(-0.46, 1.96, 79)
    prof = field.rays(origin, ray * length[..., None], t, use_native=use_native)
    start, end, seen, _prominence = first_period(prof, t)
    seen &= axis_ok
    phase = end if mode == "phase_crete" else end - np.clip(start, -0.25, 0.25)
    target = np.where(seen, src + length * phase, 0.0)
    weight = ndi.gaussian_filter(seen.astype("f"), 1.65, mode="nearest")
    avg = ndi.gaussian_filter(np.where(seen, target, 0.0), 1.65, mode="nearest") / np.maximum(weight, 0.001)
    residual = abs(target - avg)
    coherent = seen & (weight >= 0.6) & (residual <= np.maximum(3.0, 0.12 * length))
    center = np.where(coherent, 0.5 * target + 0.5 * avg, 0.0)

    shifts = np.arange(-14.0, 14.01, 1.0)
    ct = sample_ct_profiles(vol, org, fit + ray * center[..., None], ray, shifts, use_native=use_native)
    finite = np.isfinite(ct)
    values = np.nan_to_num(ct, nan=0.0)
    above = finite & (ct > paper + 0.15)
    above &= abs(shifts) <= np.clip(0.30 * length, 3.0, 14.0)[..., None]
    supported = ndi.gaussian_filter(np.clip((values - paper) / 30.0, -1.0, 1.0), (1.4, 1.4, 0.65), mode="nearest")
    costs = 0.18 * abs(shifts) - 0.95 * supported - 0.4 * np.clip((values - paper) / 30.0, 0.0, 1.6)
    if mode == "phase_face":
        ds = np.array([-6.0, -3.0, 0.0, 3.0, 6.0])
        ref = sample_ct_profiles(vol, org, origin, ray, ds, use_native=use_native)
        expanded = sample_ct_profiles(vol, org, fit + ray * center[..., None], ray, np.arange(-20.0, 21.0), use_native=use_native)
        ref = ref - ref[..., 2, None]
        residuals = np.zeros_like(values)
        matches = np.zeros_like(values)
        for j, k in enumerate(ds.astype(int)):
            delta = expanded[..., 6 + k : 6 + k + shifts.size] - ct
            ok = np.isfinite(delta) & np.isfinite(ref[..., j, None])
            residuals += np.where(ok, np.minimum(abs(delta - ref[..., j, None]) / 32.0, 2.0), 0.0)
            matches += ok
        costs += 0.85 * residuals / np.maximum(matches, 1.0)
    choose = np.argmin(np.where(above, costs, 1e6), axis=-1)
    depth = center + shifts[choose]
    q = (fit + n * depth[..., None]).astype(np.float32)
    native = sample_ct_profiles(vol, org, q, np.zeros_like(q), [0.0], use_native=use_native)[..., 0]
    good = coherent & above.any(-1) & (native > paper) & (depth > src + 4.0)
    return q, good, depth, center, dict(
        profile_resolved=int(seen.sum()),
        spatially_supported=int(coherent.sum()),
        candidate_on_ct=int(good.sum()),
    )


# ---------------------------------------------------------------------------
# Regional morphology transfer & seam reconciliation (essai_06)
# ---------------------------------------------------------------------------

def _anchored(start: np.ndarray, normal: np.ndarray, ct: np.ndarray, org: np.ndarray,
              threshold: float, *, use_native: bool = True):
    delta = np.arange(-6.0, 7.0)
    profile = sample_ct_profiles(ct, org, start, normal, delta, use_native=use_native)
    paper = np.isfinite(profile) & (profile > threshold)
    local = ndi.gaussian_filter(paper.astype("f"), (1.5, 1.5, 0.0), mode="nearest")
    cost = np.where(paper & (local > 0.50), abs(delta) - 0.15 * local, 1e4)
    k = cost.argmin(-1)
    supported = cost.min(-1) < 100.0
    return start + np.where(supported, delta[k], 0.0)[..., None] * normal, supported


def _plane_depth(points: np.ndarray, axes: np.ndarray, anchors: np.ndarray, normals: np.ndarray):
    tree = cKDTree(anchors)
    d, idx = tree.query(points.reshape(-1, 3), k=min(4, len(anchors)))
    d = d.reshape(*points.shape[:2], -1)
    idx = idx.reshape(*points.shape[:2], -1)
    dot = np.sum(normals[idx] * axes[..., None, :], axis=-1)
    signed = np.sum((anchors[idx] - points[..., None, :]) * normals[idx], axis=-1) / np.where(abs(dot) > 0.3, dot, 1.0)
    weights = np.where(abs(dot) > 0.6, 1.0 / (4.0 + d), 0.0)
    depth = (signed * weights).sum(-1) / np.maximum(weights.sum(-1), 1e-8)
    nearest = anchors[idx[..., 0]]
    lateral = np.linalg.norm(nearest - points - depth[..., None] * axes, axis=-1)
    return depth, ((weights.sum(-1) > 0.0) & (lateral < 20.0)), lateral


def extract_regional_features(start_dense: np.ndarray, fit_dense: np.ndarray, pred: dict,
                              ct: np.ndarray, org: np.ndarray, offset: int, field_path,
                              step_normal_fn, *, use_native: bool = True):
    from lasagna.oriented_winding_flow import OrientedField

    start = np.asarray(start_dense, float)
    fit = np.asarray(fit_dense, float)
    sign = -offset if pred.get("auto_oriented") else offset
    u0 = step_normal_fn(start, sign)
    n = step_normal_fn(fit, sign)
    n = n * np.where(np.sum(n * u0, axis=-1) >= 0, 1.0, -1.0)[..., None]
    field = OrientedField(field_path, start, fit)
    native = float(pred["evidence"]["native_material"]["paper_threshold_uint8"])
    paper = max(float(pred["paper_threshold"]), native + 0.5)
    start_ct, support = _anchored(start, u0, ct, org, paper, use_native=use_native)
    mask = np.asarray(pred["domain"], bool)
    take = np.zeros_like(mask)
    take[::3, ::3] = True
    seed = take & support & mask
    if seed.sum() < 4:
        return None
    guide, axis, good = field.advance(start_ct[seed], u0[seed])
    if good.sum() < 4:
        return None
    prior, valid, lateral = _plane_depth(fit, n, guide[good], axis[good])
    origin_depth, overlaps, _ = _plane_depth(fit, n, start_ct[seed][good], u0[seed][good])
    dist = prior - origin_depth
    ok = valid & overlaps & mask & (dist > 8.0) & (dist < 180.0) & (abs(prior) <= 94.0)
    return dict(
        fit=fit, n=n, normal=n, guide=prior, source=origin_depth, valid=ok,
        distance=dist, paper=paper, lateral=lateral, domain=mask, start=start,
    )


def trace_material_profile(f: dict, ct: np.ndarray, org: np.ndarray, *, use_native: bool = True):
    h = np.arange(-56.0, 57.0, 2.0)
    shifts = np.arange(-12.0, 13.0, 4.0)
    hwide = np.arange(h[0] - 12.0, h[-1] + 13.0, 2.0)
    fit, n = f["fit"], f["n"]
    src = sample_ct_profiles(ct, org, fit + n * f["source"][..., None], n, shifts, use_native=use_native)
    full = sample_ct_profiles(ct, org, fit, n, hwide, use_native=use_native)
    valid_src = np.isfinite(src).all(-1)
    source = np.nan_to_num(src, nan=0.0)
    source -= source.mean(-1, keepdims=True)
    src_norm = np.sqrt(np.sum(source * source, axis=-1))
    source /= np.maximum(src_norm, 1.0)[..., None]
    wide = np.nan_to_num(full, nan=0.0)
    accum = np.zeros(wide.shape[:2] + (len(h),), "f")
    total = np.zeros_like(accum)
    squares = np.zeros_like(accum)
    good = np.ones_like(accum, bool)
    for j in range(len(shifts)):
        sl = slice(2 * j, 2 * j + len(h))
        gray = wide[..., sl]
        accum += source[..., j, None] * gray
        total += gray
        squares += gray * gray
        good &= np.isfinite(full[..., sl])
    variance = np.maximum(squares - total * total / len(shifts), 0.0)
    ncc = np.clip(accum / np.maximum(np.sqrt(variance), 1.0), -1.0, 1.0)
    ncc *= good * valid_src[..., None] * np.clip(src_norm[..., None] / 36.0, 0.0, 1.0) * np.clip(np.sqrt(variance) / 36.0, 0.0, 1.0)
    gray = full[..., 6 : 6 + len(h)]
    material = np.isfinite(gray) & (gray > f["paper"] + 0.25)
    native = ndi.gaussian_filter(material.astype("f"), (2.0, 2.0, 0.6), mode="nearest")
    similarity = ndi.gaussian_filter(ncc, (2.5, 2.5, 0.55), mode="nearest")
    scale = np.clip(f["distance"] * 0.16, 7.0, 18.0).astype("f")[..., None]
    delta = h.astype("f")
    anchor = f["guide"].astype("f")[..., None]
    cost = abs(delta) / 12.0 + 0.65 * abs(delta - anchor) / scale + 2.5 * (~material) + 1.6 * (1.0 - native) - 2.8 * similarity - 0.6 * ncc
    energy = min_sum_consensus(cost, f["valid"], 0.65, 9.0, use_native=use_native)
    height = h[energy.argmin(-1)]
    centre = np.clip(ndi.gaussian_filter(height.astype("f"), 1.0, mode="nearest"), height - 2.5, height + 2.5)
    offsets = np.arange(-4.0, 4.5, 0.5)
    fine = sample_ct_profiles(ct, org, fit + n * centre[..., None], n, offsets, use_native=use_native)
    ok = np.isfinite(fine) & (fine > f["paper"] + 0.20)
    depth = centre + offsets[np.argmin(np.where(ok, abs(offsets), 1e4), axis=-1)]
    p = (fit + n * depth[..., None]).astype("f")
    valid = f["valid"] & ok.any(-1) & (abs(depth - f["guide"]) < np.clip(0.55 * f["distance"], 12.0, 42.0)) & (depth > f["source"] + 4.0)
    return p, valid & (sample_ct_profiles(ct, org, p, np.zeros_like(p), [0.0], use_native=use_native)[..., 0] > f["paper"]), depth


def reciprocal_closure(f: dict, ct: np.ndarray, org: np.ndarray, old: np.ndarray,
                       proposal: np.ndarray, *, use_native: bool = True):
    fit, n = f["fit"], f["n"]
    scale = np.clip(f["distance"] * 0.30, 8.0, 32.0)
    src = fit + n * f["source"][..., None]
    offsets = np.arange(-12.0, 13.0, 4.0)
    search = np.linspace(-1.0, 1.0, 13)

    def norm(a):
        valid = np.isfinite(a).all(-1)
        a = np.nan_to_num(a, nan=0.0)
        a -= a.mean(-1, keepdims=True)
        amp = np.linalg.norm(a, axis=-1)
        return a / np.maximum(amp[..., None], 1.0), valid & (amp > 24.0)

    dest, ok = norm(sample_ct_profiles(ct, org, proposal, n, offsets, use_native=use_native))
    base, bok = norm(sample_ct_profiles(ct, org, old, n, offsets, use_native=use_native))
    sh = fit.shape[:2] + (len(search),)
    scores = np.full(sh, -2.0, np.float32)
    before = scores.copy()
    for j, s in enumerate(search):
        tpl, known = norm(sample_ct_profiles(ct, org, src + n * (s * scale)[..., None], n, offsets, use_native=use_native))
        for pose, supported, out in ((dest, ok, scores), (base, bok, before)):
            good = known & supported
            w = ndi.gaussian_filter(good.astype("f"), 2.0, mode="nearest")
            corr = np.sum(tpl * pose, axis=-1)
            val = ndi.gaussian_filter(np.where(good, corr, 0.0).astype("f"), 2.0, mode="nearest") / np.maximum(0.01, w)
            out[..., j] = np.where(w >= 0.65, val, -2.0)
    zero = len(search) // 2
    common = scores[..., zero]
    returns = (abs(scores.argmax(-1) - zero) <= 2) & (common > 0.20) & (scores.max(-1) - common < 0.12)
    improves = (common > before[..., zero] + 0.12) & (common > 0.28)
    return returns, improves


def _tri_normal(points: np.ndarray, ids: np.ndarray) -> np.ndarray:
    a = points[ids]
    return np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])


def _inverted(a: np.ndarray, ref: np.ndarray, convention: str) -> np.ndarray:
    dot = np.sum(a * ref, axis=-1)
    size = np.linalg.norm(ref, axis=-1)
    if convention == "start":
        return (size * np.linalg.norm(a, axis=-1) > 1e-12) & (dot < 0)
    return (size > 1e-8) & (dot <= 0)


def reconcile_seam(old: np.ndarray, state: np.ndarray, proposal: np.ndarray, adopt: np.ndarray,
                   start: np.ndarray, fit: np.ndarray, ct: np.ndarray, org: np.ndarray,
                   paper: float, *, use_native: bool = True):
    shape = state.shape
    old_f = np.asarray(old, np.float32).reshape(-1, 3).astype(float)
    q = old_f.copy()
    adopt_f = adopt.ravel().copy()
    q[adopt_f] = proposal.reshape(-1, 3)[adopt_f]
    original = state.ravel() > 0
    live = original | adopt_f
    idx = np.arange(live.size).reshape(shape)
    edges = np.concatenate([
        np.stack((a.ravel(), b.ravel()), axis=1)
        for a, b in ((idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :]))
    ])
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]
    triangles = np.concatenate([
        np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
        for x, y, z in ((a, b, c), (d, c, b))
    ])

    def conflicts():
        problems = []
        for prim in (edges, triangles):
            sel = prim[live[prim].all(1) & adopt_f[prim].any(1)]
            if not len(sel):
                continue
            existed = original[sel].all(1)
            if sel.shape[1] == 2:
                u, v = sel.T
                step = np.linalg.norm(q[u] - q[v], axis=1)
                baseline = np.linalg.norm(old_f[u] - old_f[v], axis=1)
                bad = (step > 8.0) & (~existed | (baseline <= 8.0) | (step > baseline))
            else:
                bad = np.zeros(len(sel), bool)
                for ref, name in ((start, "start"), (fit, "fit")):
                    anchor = _tri_normal(ref.reshape(-1, 3).astype(float, copy=False), sel)
                    bad |= _inverted(_tri_normal(q, sel), anchor, name) & ~(
                        existed & _inverted(_tri_normal(old_f, sel), anchor, name)
                    )
            mid = q[sel].mean(axis=1)
            val = sample_ct_profiles(ct, org, mid, np.zeros_like(mid), [0.0], use_native=use_native)[:, 0]
            bad |= ~np.isfinite(val) | (val <= paper)
            if bad.any():
                problems.append(sel[bad])
        return problems

    issues = conflicts()
    first = sum(map(len, issues))
    if issues:
        marked = np.unique(np.concatenate([p.ravel() for p in issues]))
        restore = marked[adopt_f[marked] & original[marked] & (np.linalg.norm(q[marked] - old_f[marked], axis=1) < 6.0)]
        q[restore] = old_f[restore]
        adopt_f[restore] = False
        issues = conflicts()
    else:
        restore = []
    removed = []
    while issues:
        degree = np.bincount(np.concatenate([p.ravel() for p in issues]), minlength=live.size)
        take = []
        for prim in issues:
            merit = degree[prim] * 8 + adopt_f[prim] * 2 + (~original[prim])
            winners = prim[np.arange(len(prim)), merit.argmax(1)]
            take.append(winners)
        candidates = np.unique(np.concatenate(take))
        priority = degree.astype(np.int64) * 8 * live.size + (adopt_f.astype(np.int64) * 2 + (~original)) * live.size + idx.ravel()
        keep = np.ones(live.size, bool)
        for prim in issues:
            top = priority[prim].max(1)
            losers = prim[priority[prim] < top[:, None]]
            keep[losers] = False
        selected = candidates[keep[candidates]]
        if not len(selected):
            selected = candidates[[np.argmax(priority[candidates])]]
        live[selected] = False
        removed.extend(selected)
        issues = [p[live[p].all(1)] for p in issues]
        issues = [p for p in issues if len(p)]
    states = state.ravel().copy()
    states[live & adopt_f] = 3
    states[~live] = 0
    return q.reshape(*shape, 3), states.reshape(shape), dict(conflicts=first, restored=len(restore), seam=len(removed))


# ---------------------------------------------------------------------------
# Pure-Python fallback for boundary regrowth (reprise.rs)
# ---------------------------------------------------------------------------

def _scalar_trilinear(vol: np.ndarray, nz: int, ny: int, nx: int,
                      ox: float, oy: float, oz: float, p) -> float:
    px = p[0] - ox
    py = p[1] - oy
    pz = p[2] - oz
    if not (0.0 <= px < nx - 1 and 0.0 <= py < ny - 1 and 0.0 <= pz < nz - 1):
        return math.nan
    lx = int(math.floor(px))
    ly = int(math.floor(py))
    lz = int(math.floor(pz))
    fx = px - lx
    fy = py - ly
    fz = pz - lz
    val = 0.0
    for dz in (0, 1):
        wz = fz if dz else (1.0 - fz)
        zz = lz + dz
        for dy in (0, 1):
            wy = fy if dy else (1.0 - fy)
            yy = ly + dy
            wzy = wz * wy
            for dx in (0, 1):
                w = wzy * (fx if dx else (1.0 - fx))
                if w == 0.0:
                    continue
                v = int(vol[zz, yy, lx + dx])
                if v == 0:
                    return math.nan
                val += w * v
    return val


def _cross3(a, b, c):
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    return (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)


def _dot3(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _l2(a, b) -> float:
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


def _regrow_py(vol: np.ndarray, org: np.ndarray, threshold: float,
               q: np.ndarray, live: np.ndarray, old: np.ndarray, prior: np.ndarray,
               start: np.ndarray, fit: np.ndarray, axis: np.ndarray,
               proposed: np.ndarray, valid: np.ndarray, domain: np.ndarray):
    h, w = live.shape
    counters = np.zeros(3, dtype=np.uintp)
    if h < 2 or w < 2:
        return counters
    nz, ny, nx = vol.shape
    ox, oy, oz = float(org[0]), float(org[1]), float(org[2])
    thr = float(np.float32(threshold))

    qf = q.reshape(-1, 3)
    oldf = old.reshape(-1, 3)
    startf = start.reshape(-1, 3)
    fitf = fit.reshape(-1, 3)
    axisf = axis.reshape(-1, 3)
    propf = proposed.reshape(-1, 3)
    livef = live.ravel()
    priorf = prior.ravel()
    validf = valid.ravel()
    domf = domain.ravel()

    def is_paper(pt) -> bool:
        v = _scalar_trilinear(vol, nz, ny, nx, ox, oy, oz, pt)
        return math.isfinite(v) and float(np.float32(v)) > thr

    def reversed_n(cur, ref, rel_start: bool) -> bool:
        rc = _dot3(cur, ref)
        if rel_start:
            return math.sqrt(_dot3(ref, ref)) * math.sqrt(_dot3(cur, cur)) > 1e-12 and rc < 0.0
        return math.sqrt(_dot3(ref, ref)) > 1e-8 and rc <= 0.0

    def valid_pose(i: int, p, neighbors) -> bool:
        if not is_paper(p):
            return False
        for j in neighbors:
            qj = qf[j]
            d = math.sqrt(_l2(p, qj))
            if d > 8.0 and (priorf[i] == 0 or priorf[j] == 0 or d > math.sqrt(_l2(oldf[i], oldf[j]))):
                return False
            if not (priorf[i] != 0 and priorf[j] != 0 and p[0] == oldf[i][0] and p[1] == oldf[i][1] and p[2] == oldf[i][2]
                    and qj[0] == oldf[j][0] and qj[1] == oldf[j][1] and qj[2] == oldf[j][2]):
                if not is_paper(((p[0] + qj[0]) * 0.5, (p[1] + qj[1]) * 0.5, (p[2] + qj[2]) * 0.5)):
                    return False
        row, col = divmod(i, w)
        for r in range(max(0, row - 1), min(row, h - 2) + 1):
            for c in range(max(0, col - 1), min(col, w - 2) + 1):
                b = r * w + c
                for tri in ((b, b + w, b + 1), (b + w + 1, b + 1, b + w)):
                    if i not in tri or any(j != i and livef[j] == 0 for j in tri):
                        continue
                    ia, ib, ic = tri
                    pa = p if ia == i else qf[ia]
                    pb = p if ib == i else qf[ib]
                    pc = p if ic == i else qf[ic]
                    unchanged = (
                        priorf[ia] != 0 and priorf[ib] != 0 and priorf[ic] != 0
                        and pa[0] == oldf[ia][0] and pa[1] == oldf[ia][1] and pa[2] == oldf[ia][2]
                        and pb[0] == oldf[ib][0] and pb[1] == oldf[ib][1] and pb[2] == oldf[ib][2]
                        and pc[0] == oldf[ic][0] and pc[1] == oldf[ic][1] and pc[2] == oldf[ic][2]
                    )
                    if unchanged:
                        continue
                    v = _cross3(pa, pb, pc)
                    all_prior = priorf[ia] != 0 and priorf[ib] != 0 and priorf[ic] != 0
                    for surf, is_src in ((startf, True), (fitf, False)):
                        refn = _cross3(surf[ia], surf[ib], surf[ic])
                        if reversed_n(v, refn, is_src) and not (
                            all_prior and reversed_n(_cross3(oldf[ia], oldf[ib], oldf[ic]), refn, is_src)
                        ):
                            return False
                    if not is_paper(((pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0, (pa[2] + pb[2] + pc[2]) / 3.0)):
                        return False
        return True

    for p_idx in range(12):
        count = 0
        for k in range(4):
            colour = k if p_idx % 2 == 0 else 3 - k
            for r in range(colour // 2, h, 2):
                for c in range(colour % 2, w, 2):
                    i = r * w + c
                    if livef[i] != 0 or domf[i] == 0:
                        continue
                    nb = []
                    if c > 0 and livef[i - 1] != 0:
                        nb.append(i - 1)
                    if c + 1 < w and livef[i + 1] != 0:
                        nb.append(i + 1)
                    if r > 0 and livef[i - w] != 0:
                        nb.append(i - w)
                    if r + 1 < h and livef[i + w] != 0:
                        nb.append(i + w)
                    n_nb = len(nb)
                    if n_nb < 2 or (validf[i] == 0 and priorf[i] == 0 and n_nb < 3):
                        continue
                    ds = sorted(_dot3((qf[j][0] - fitf[j][0], qf[j][1] - fitf[j][1], qf[j][2] - fitf[j][2]), axisf[j]) for j in nb)
                    med = (ds[(n_nb - 1) // 2] + ds[n_nb // 2]) * 0.5
                    if n_nb == 2 and ds[1] - ds[0] > 8.0:
                        continue
                    options = []
                    fi = fitf[i]
                    ai = axisf[i]

                    def add_opt(pt, bias):
                        rp = (float(np.float32(pt[0])), float(np.float32(pt[1])), float(np.float32(pt[2])))
                        dep = _dot3((rp[0] - fi[0], rp[1] - fi[1], rp[2] - fi[2]), ai)
                        options.append((abs(dep - med) + bias, rp))

                    if priorf[i] != 0:
                        add_opt(oldf[i], -0.5)
                    if validf[i] != 0:
                        add_opt(propf[i], 0.0)
                    for s in (0.0, -1.0, 1.0, -2.0, 2.0, -3.0, 3.0, -4.0, 4.0, -6.0, 6.0):
                        m = med + s
                        add_opt((fi[0] + m * ai[0], fi[1] + m * ai[1], fi[2] + m * ai[2]), 0.3)
                    options.sort(key=lambda item: item[0])
                    for _, cand in options:
                        if valid_pose(i, cand, nb):
                            qf[i] = cand
                            livef[i] = 1
                            count += 1
                            counters[0 if priorf[i] != 0 else 1] += 1
                            break
        counters[2] += 1
        if count == 0:
            break
    return counters


def regrow_boundary(q: np.ndarray, state: np.ndarray, old: np.ndarray, prior: np.ndarray,
                    f: dict, proposal: np.ndarray, good: np.ndarray, ct: np.ndarray,
                    org: np.ndarray, *, use_native: bool = True):
    if ct.dtype != np.uint8 or not ct.flags.c_contiguous:
        raise ValueError("Expected native contiguous CT")
    shape = state.shape
    arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in (q, old, f["start"], f["fit"], f["n"], proposal)]
    if any(a.shape != (*shape, 3) for a in arrays) or any(m.shape != shape for m in (prior, good, f["domain"])):
        raise ValueError("Incompatible surface shapes")
    q_arr, old_arr, start_arr, fit_arr, n_arr, prop_arr = arrays
    mask = np.ascontiguousarray(state > 0, np.uint8)
    prior8 = np.ascontiguousarray(prior, np.uint8)
    good8 = np.ascontiguousarray(good, np.uint8)
    dom8 = np.ascontiguousarray(f["domain"], np.uint8)
    if use_native and _REPRISE_LIB is not None:
        counters = np.zeros(3, np.uintp)
        _REPRISE_LIB.grow(
            ct, *ct.shape[::-1], np.ascontiguousarray(org, dtype=np.float64), f["paper"],
            *shape, q_arr, mask, old_arr, prior8, start_arr, fit_arr, n_arr, prop_arr,
            good8, dom8, counters,
        )
    else:
        counters = _regrow_py(
            ct, np.asarray(org, dtype=np.float64), f["paper"], q_arr, mask, old_arr, prior8,
            start_arr, fit_arr, n_arr, prop_arr, good8, dom8,
        )
    st = state.copy()
    st[(mask != 0) & (state == 0)] = 3
    return q_arr, st, counters


# ---------------------------------------------------------------------------
# Pure-Python fallback for monotone CT-certified continuation (continuite.rs)
# ---------------------------------------------------------------------------

class _NativeCTCertifier:
    """Exact port of Ct in continuite.rs for conservative trilinear triangle certification."""

    def __init__(self, vol: np.ndarray, org: np.ndarray, roi: np.ndarray, paper: float):
        self.vol = vol
        self.nz, self.ny, self.nx = vol.shape
        self.ox, self.oy, self.oz = float(org[0]), float(org[1]), float(org[2])
        self.r0x, self.r0y, self.r0z = float(roi[0, 0]), float(roi[0, 1]), float(roi[0, 2])
        self.r1x, self.r1y, self.r1z = float(roi[1, 0]), float(roi[1, 1]), float(roi[1, 2])
        self.paper_eps = float(paper) + 1e-7

    def valid(self, p) -> bool:
        px, py, pz = p[0], p[1], p[2]
        return (
            math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)
            and self.r0x <= px < self.r1x and self.r0y <= py < self.r1y and self.r0z <= pz < self.r1z
            and self.ox <= px < self.ox + (self.nx - 1)
            and self.oy <= py < self.oy + (self.ny - 1)
            and self.oz <= pz < self.oz + (self.nz - 1)
        )

    def at(self, p) -> bool:
        if not self.valid(p):
            return False
        v = _scalar_trilinear(self.vol, self.nz, self.ny, self.nx, self.ox, self.oy, self.oz, p)
        return math.isfinite(v) and v > self.paper_eps

    def bound(self, a, b, c) -> bool:
        lo0 = min(a[0], b[0], c[0]) - self.ox
        lo1 = min(a[1], b[1], c[1]) - self.oy
        lo2 = min(a[2], b[2], c[2]) - self.oz
        hi0 = max(a[0], b[0], c[0]) - self.ox
        hi1 = max(a[1], b[1], c[1]) - self.oy
        hi2 = max(a[2], b[2], c[2]) - self.oz
        ix0, iy0, iz0 = int(math.floor(lo0)), int(math.floor(lo1)), int(math.floor(lo2))
        ix1, iy1, iz1 = int(math.ceil(hi0)), int(math.ceil(hi1)), int(math.ceil(hi2))
        sub = self.vol[iz0 : iz1 + 1, iy0 : iy1 + 1, ix0 : ix1 + 1]
        if sub.size and float(sub.min()) > self.paper_eps:
            return True
        if (hi0 - lo0 > 2.0) or (hi1 - lo1 > 2.0) or (hi2 - lo2 > 2.0):
            return False
        axes = []
        for lo, hi, o in ((lo0, hi0, self.ox), (lo1, hi1, self.oy), (lo2, hi2, self.oz)):
            pts = [lo + o]
            v = math.floor(lo) + 1.0
            while v < hi:
                pts.append(v + o)
                v += 1.0
            if hi > lo:
                pts.append(hi + o)
            axes.append(pts)
        for z in axes[2]:
            for y in axes[1]:
                for x in axes[0]:
                    if not self.at((x, y, z)):
                        return False
        return True

    def solid(self, a, b, c, level: int) -> bool:
        if self.bound(a, b, c):
            return True
        if level == 0:
            return False
        tri = (a, b, c)
        d0 = _l2(a, b)
        d1 = _l2(b, c)
        d2 = _l2(c, a)
        side = 0 if (d0 >= d1 and d0 >= d2) else (1 if d1 >= d2 else 2)
        p0, p1, p2 = tri[side], tri[(side + 1) % 3], tri[(side + 2) % 3]
        mid = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5)
        if not self.at(mid):
            return False
        return self.solid(p0, mid, p2, level - 1) and self.solid(mid, p1, p2, level - 1)


def _continue_surface_py(vol: np.ndarray, org: np.ndarray, roi: np.ndarray, paper: float,
                         start: np.ndarray, fit: np.ndarray, xyz: np.ndarray, state: np.ndarray,
                         goals: np.ndarray, active: np.ndarray, domain: np.ndarray, axis: np.ndarray):
    rows, cols = state.shape
    ct = _NativeCTCertifier(vol, org, roi, paper)
    sf = start.reshape(-1, 3)
    ff = fit.reshape(-1, 3)
    xf = xyz.reshape(-1, 3)
    gf = goals.reshape(-1, 3)
    af = axis.reshape(-1, 3)
    st = state.ravel()
    on = active.ravel()
    dom = domain.ravel()
    original = st.copy()
    counters = np.zeros(3, dtype=np.uintp)

    def nbr(i: int, dr: int, dc: int) -> int:
        r = i // cols + dr
        c = i % cols + dc
        if 0 <= r < rows and 0 <= c < cols:
            return r * cols + c
        return -1

    def fits(i: int, p) -> bool:
        if not ct.at(p):
            return False
        neighbours = 0
        for dr, dc in _EDGES:
            j = nbr(i, dr, dc)
            if j >= 0 and st[j] > 0:
                if _l2(p, xf[j]) > 64.0:
                    return False
                neighbours += 1
        if neighbours < 2:
            return False
        for k in range(6):
            j = nbr(i, *_RING[k])
            l = nbr(i, *_RING[(k + 1) % 6])
            if j < 0 or l < 0 or st[j] == 0 or st[l] == 0:
                continue
            cur = _cross3(p, xf[j], xf[l])
            na = _cross3(sf[i], sf[j], sf[l])
            nb = _cross3(ff[i], ff[j], ff[l])
            if (_dot3(na, na) * _dot3(cur, cur) > 1e-24 and _dot3(cur, na) < 0.0) or (
                _dot3(nb, nb) > 1e-16 and _dot3(cur, nb) <= 0.0
            ):
                return False
            if not ct.valid(xf[j]) or not ct.valid(xf[l]) or not ct.solid(p, xf[j], xf[l], 5):
                return False
        for dr, dc in _EDGES:
            j = nbr(i, dr, dc)
            if j >= 0 and st[j] > 0:
                xj = xf[j]
                mid = ((p[0] + xj[0]) * 0.5, (p[1] + xj[1]) * 0.5, (p[2] + xj[2]) * 0.5)
                if not ct.valid(xj) or not ct.solid(p, xj, mid, 4):
                    return False
        return True

    def rounded(p):
        return (float(np.float32(p[0])), float(np.float32(p[1])), float(np.float32(p[2])))

    for sweep in range(3):
        progress = 0
        for order in (0, 3, 1, 2):
            for r in range(order // 2, rows, 2):
                for c in range(order % 2, cols, 2):
                    i = r * cols + c
                    if dom[i] == 0:
                        continue
                    if st[i] > 0:
                        if original[i] == 0 or on[i] == 0:
                            continue
                        xi = xf[i]
                        target = gf[i]
                        dist = math.sqrt(_l2(xi, target))
                        if not (1.5 <= dist < 45.0):
                            continue
                        for step in (dist, 3.0, 1.5):
                            if step > dist:
                                continue
                            t = step / dist
                            p = rounded((xi[0] + t * (target[0] - xi[0]), xi[1] + t * (target[1] - xi[1]), xi[2] + t * (target[2] - xi[2])))
                            if fits(i, p):
                                xf[i] = p
                                st[i] = 3
                                counters[0] += 1
                                progress += 1
                                break
                    else:
                        cx = cy = cz = 0.0
                        pairs = 0
                        for dr, dc in ((0, 1), (1, 0)):
                            a = nbr(i, dr, dc)
                            b = nbr(i, -dr, -dc)
                            if a >= 0 and b >= 0 and st[a] > 0 and st[b] > 0 and _l2(xf[a], xf[b]) <= 256.0:
                                cx += (xf[a][0] + xf[b][0]) * 0.5
                                cy += (xf[a][1] + xf[b][1]) * 0.5
                                cz += (xf[a][2] + xf[b][2]) * 0.5
                                pairs += 1
                        if pairs == 0:
                            continue
                        center = (cx / pairs, cy / pairs, cz / pairs)
                        candidates = [(gf[i], on[i] > 0 and _l2(center, gf[i]) <= 64.0)]
                        ai = af[i]
                        for off in (0.0, -0.75, 0.75, -1.5, 1.5):
                            candidates.append(((center[0] + off * ai[0], center[1] + off * ai[1], center[2] + off * ai[2]), True))
                        for k, (cand, allowed) in enumerate(candidates):
                            if not allowed:
                                continue
                            p = rounded(cand)
                            if fits(i, p):
                                xf[i] = p
                                st[i] = 3
                                counters[min(k, 1) + 1] += 1
                                progress += 1
                                break
        if progress == 0 or sweep == 2:
            break
    return counters


def continue_surface(start: np.ndarray, fit: np.ndarray, xyz: np.ndarray, state: np.ndarray,
                     goals: np.ndarray, active: np.ndarray, domain: np.ndarray, axis: np.ndarray,
                     vol: np.ndarray, org: np.ndarray, box: np.ndarray, paper: float, *,
                     use_native: bool = True):
    """Apply monotone-coverage CT-certified continuation to a surface."""
    shape = state.shape
    if vol.dtype != np.uint8 or vol.ndim != 3 or min(vol.shape) < 2 or not vol.flags.c_contiguous:
        raise ValueError("Invalid native scan")
    if not all(a.shape == shape + (3,) for a in (start, fit, xyz, goals, axis)):
        raise ValueError("Incompatible source geometry")
    if any(a.shape != shape for a in (active, domain)) or np.shape(org) != (3,) or np.shape(box) != (2, 3):
        raise ValueError("Incompatible source region")

    def f64(a):
        return np.ascontiguousarray(a, dtype=np.float64)

    g = np.ascontiguousarray(np.asarray(xyz, np.float32), dtype=np.float64)
    st = np.array(state, dtype=np.uint8, order="C", copy=True)
    if use_native and _CONTINUITE_LIB is not None:
        count = np.zeros(3, np.uintp)
        _CONTINUITE_LIB.continue_surface(
            vol, *vol.shape[::-1], f64(org), f64(box), float(paper),
            *shape, f64(start), f64(np.asarray(fit, np.float32)),
            g, st, f64(goals), np.ascontiguousarray(active, np.uint8),
            np.ascontiguousarray(domain, np.uint8), f64(axis), count,
        )
    else:
        count = _continue_surface_py(
            vol, f64(org), f64(box), float(paper),
            f64(start), f64(np.asarray(fit, np.float32)),
            g, st, f64(goals), np.ascontiguousarray(active, np.uint8),
            np.ascontiguousarray(domain, np.uint8), f64(axis),
        )
    if np.any((state > 0) & (st == 0)):
        raise RuntimeError("Previously delivered vertex was lost")
    return g, st, count


def _certified(q, st, ref_q, ref_st, start, fit, vol, org, roi, threshold, native):
    """Whether every primitive touching an edit passes the absolute export checks at float32."""
    if __package__:
        from . import mesh_integrity, regional_placement
    else:
        import mesh_integrity
        import regional_placement
    xyz = np.asarray(q, np.float32).reshape(-1, 3).astype(float)
    live = np.asarray(st).ravel() > 0
    ref = np.asarray(ref_q, np.float32).reshape(-1, 3)
    changed = live & ((np.asarray(ref_st).ravel() == 0) | np.any(xyz != ref, axis=1))
    if not changed.any():
        return True
    if not mesh_integrity._material_valid(xyz[changed], vol, org, threshold, native, roi).all():
        return False
    topology = mesh_integrity._Mesh(live.reshape(np.shape(st)), np.asarray(start, float).reshape(-1, 3),
                                    np.asarray(fit, np.float32).reshape(-1, 3).astype(float), xyz, live, False)
    joined = np.flatnonzero(changed & (topology.incident < len(topology.vertices)).any(1))
    return not len(joined) or regional_placement._certify(
        topology, xyz, joined, vol, org, threshold, native, roi) is None


# ---------------------------------------------------------------------------
# Integrated two-stage pipeline entry point for offset_ct_snap
# ---------------------------------------------------------------------------

def apply_regional_and_periodic_continuation(
    out: dict,
    start_dense: np.ndarray,
    fit_dense: np.ndarray,
    vol: np.ndarray,
    org: np.ndarray,
    offset_sign: int,
    params: dict,
    step_normal_fn,
    *,
    winding_field=None,
    periodic_field: PeriodicField | None = None,
    periodic_mode: str = "phase_crete",
    roi_bounds_xyz=None,
    stages=None,
    mark_fn=None,
    use_native: bool = True,
) -> dict:
    """Run regional morphology transfer (`essai_06`) followed by monotone periodic
    continuation (`continuite_ct`) when both winding and periodic fields are provided.

    Preserves all PR 1.1 safety contracts: exact ROI bounds, minimum coverage,
    zero dark vertices, and non-regression of existing public-mode behavior.
    """
    if (
        winding_field is None
        or vol.dtype != np.uint8
        or not vol.flags.c_contiguous
        or not (out.get("accepted") or out.get("fallback_marched"))
        or not np.any(out["domain"])
        or out.get("evidence", {}).get("native_material", {}).get("paper_threshold_uint8") is None
    ):
        return out

    if roi_bounds_xyz is not None:
        box = np.asarray(roi_bounds_xyz, float).reshape(2, 3) - np.asarray(org, float)
        lo = np.clip(np.floor(box[0]).astype(int), 0, None)
        hi = np.minimum(np.ceil(box[1]).astype(int) + 1, vol.shape[::-1])
        vol = np.ascontiguousarray(vol[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]])
        org = np.asarray(org, float) + lo

    f = extract_regional_features(
        start_dense, fit_dense, out, vol, org, offset_sign, winding_field, step_normal_fn, use_native=use_native
    )
    if f is None:
        return out

    # Stage 1: Regional CT morphology transfer + reciprocal closure + boundary regrowth
    proposal, good, depth = trace_material_profile(f, vol, org, use_native=use_native)
    old = out["xyz"]
    prior = out["state"] > 0
    returns, improves = reciprocal_closure(f, vol, org, old, proposal, use_native=use_native)
    od = np.sum((old - f["fit"]) * f["n"], axis=-1)
    shift = abs(od - depth)
    large = good & prior & (shift > np.clip(0.14 * f["distance"], 4.0, 14.0))
    trust = np.maximum(ndi.gaussian_filter((good & prior).astype("f"), 4.0, mode="nearest"), 1e-5)
    region = ndi.gaussian_filter(large.astype("f"), 4.0, mode="nearest") / trust > 0.42
    switch = prior & ((region & (abs(od) - abs(depth) >= -2.0)) | (returns & improves))
    use = good & ((~prior & (returns | region)) | (switch & (shift > 1.0)))

    q, st, stats = reconcile_seam(old, out["state"], proposal, use, start_dense, fit_dense, vol, org, f["paper"], use_native=use_native)
    q, st, counts = regrow_boundary(q, st, old, prior, f, proposal, good & (returns | region), vol, org, use_native=use_native)
    stats.update(
        roundtrip=int((returns & good).sum()),
        regional_switches=int((use & prior).sum()),
        restored_after_cut=int(counts[0]),
        regrown=int(counts[1]),
        sweeps=int(counts[2]),
    )
    count = int((st > 0).sum())
    eligible = int(out["domain"].sum())
    if count < eligible * params["min_delivered_fraction"]:
        return out
    if roi_bounds_xyz is not None:
        lo, hi = np.asarray(roi_bounds_xyz, float).reshape(2, 3)
        exported = q.astype(np.float32)
        if np.any((st > 0) & ~((exported >= lo) & (exported < hi)).all(-1)):
            return dict(out, evidence=dict(out["evidence"], regional_roi_fallback=True))
    threshold = out["paper_threshold"]
    native = out["evidence"]["native_material"]["paper_threshold_uint8"]
    if not _certified(q, st, old, out["state"], start_dense, fit_dense, vol, org, roi_bounds_xyz, threshold, native):
        return dict(out, evidence=dict(out["evidence"], regional_certificate_fallback=True))

    result = dict(
        out,
        xyz=q,
        state=st,
        recovered=int((st == 3).sum()),
        evidence=dict(
            out["evidence"],
            final_candidate_vertices=count,
            final_candidate_fraction=count / eligible,
            regional_ct_surface=stats,
        ),
    )
    if mark_fn is not None:
        mark_fn(stages, "regional_surface_finalized", xyz_final=q, state_final=st,
                domain_final=out["domain"], accepted=out["accepted"], winding_verified=False)

    # Stage 2: Monotone periodic continuation (`continuite_ct`)
    if periodic_field is None:
        return result

    org_f = np.asarray(org, float)
    roi = np.asarray(roi_bounds_xyz, float).reshape(2, 3) if roi_bounds_xyz is not None else np.array([org_f, org_f + vol.shape[::-1]])
    paper = f["paper"]
    goal, p_good, p_depth, center, p_stats = reconstruct_periodic_target(
        f, periodic_field, out["domain"], vol, org_f, paper, periodic_mode, use_native=use_native
    )
    live = st > 0
    current = np.sum((q - f["fit"]) * f["normal"], -1)
    improved = (abs(current - center) - abs(p_depth - center)) > 1.75
    changes = p_good & live & improved
    regional = ndi.gaussian_filter(changes.astype("f"), 1.5, mode="nearest")
    active = p_good & (~live | (changes & (regional >= 0.4)))
    q2, st2, c_counts = continue_surface(
        start_dense, fit_dense, q, st, goal, active, out["domain"], f["normal"],
        vol, org_f, roi, paper, use_native=use_native,
    )
    if not _certified(q2, st2, q, st, start_dense, fit_dense, vol, org_f, roi, threshold, native):
        return dict(result, evidence=dict(result["evidence"], periodic_certificate_fallback=True))
    n2 = int((st2 > 0).sum())
    p_stats.update(
        mode=periodic_mode,
        certified_updates=int(c_counts[0]),
        via_cos=int(c_counts[1]),
        via_neighbours=int(c_counts[2]),
        retained_previous=int(live.sum()),
        newly_delivered=int(((st2 > 0) & ~live).sum()),
    )
    final_result = dict(
        result,
        xyz=q2,
        state=st2.astype(np.int8),
        recovered=int((st2 == 3).sum()),
        evidence=dict(
            result["evidence"],
            periodic_continuation=p_stats,
            final_candidate_vertices=n2,
            final_candidate_fraction=n2 / eligible,
        ),
    )
    if mark_fn is not None:
        mark_fn(stages, "certified_continuation", xyz_final=q2, state_final=st2,
                domain_final=out["domain"], accepted=out["accepted"], winding_verified=False)
    return final_result
