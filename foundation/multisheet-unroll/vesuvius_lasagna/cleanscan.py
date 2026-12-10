"""CleanScan: 3D CT preprocessing, local air/papyrus thresholds, and dual-face segment extraction."""
from __future__ import annotations

import ctypes as C
import time

import numpy as np
from scipy import ndimage as ndi

from .geometry_utils import load_native

_LIB = None


u8p = C.POINTER(C.c_uint8)
f32p = C.POINTER(C.c_float)
i32p = C.POINTER(C.c_int32)


class _CsExtractIn(C.Structure):
    _fields_ = [
        ("brut", u8p), ("S", f32p), ("milieu_map", f32p), ("n_air_map", f32p), ("n_pap_map", f32p),
        ("nz", C.c_int32), ("ny", C.c_int32), ("nx", C.c_int32), ("nthreads", C.c_int32),
        ("incl_thr", C.c_float), ("weak_pap_frac", C.c_float), ("creux_min_drop", C.c_float),
        ("ridge_min_val", C.c_float), ("ridge_min_prom", C.c_float),
    ]


class _CsExtractOut(C.Structure):
    _fields_ = [
        ("lo_ptr", i32p), ("lo_y", f32p), ("lo_cls", u8p), ("lo_inc", u8p),
        ("hi_ptr", i32p), ("hi_y", f32p), ("hi_cls", u8p), ("hi_inc", u8p),
        ("seg_ptr", i32p), ("seg_lo", f32p), ("seg_hi", f32p), ("seg_peak", f32p),
        ("seg_clo", u8p), ("seg_chi", u8p), ("seg_inc", u8p),
        ("tro_ptr", i32p), ("tro_y", f32p), ("tro_prom", f32p), ("tro_seg", i32p),
        ("ridge_ptr", i32p), ("ridge_y", f32p),
    ]


def _load_native() -> C.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native("cleanscan_native")

    lib.cs_gaussian_3d_u8.argtypes = [u8p, f32p, C.c_int, C.c_int, C.c_int, C.c_float, C.c_int]
    lib.cs_gaussian_3d_u8.restype = None

    lib.cs_extract_all.argtypes = [C.POINTER(_CsExtractIn)]
    lib.cs_extract_all.restype = C.c_void_p

    lib.cs_extract_counts.argtypes = [C.c_void_p, i32p]
    lib.cs_extract_counts.restype = None

    lib.cs_extract_copy.argtypes = [C.c_void_p, C.POINTER(_CsExtractOut)]
    lib.cs_extract_copy.restype = None

    lib.cs_extract_free.argtypes = [C.c_void_p]
    lib.cs_extract_free.restype = None

    lib.cs_fill_redressement_pts.argtypes = [f32p, f32p, f32p, C.c_int, C.c_int, C.c_int]
    lib.cs_fill_redressement_pts.restype = None

    lib.cs_pack_redressement_u8.argtypes = [
        f32p, f32p, u8p, C.c_int64,
        C.c_float, C.c_float, C.c_float,
        C.c_float, C.c_float, C.c_float,
        C.c_int,
    ]
    lib.cs_pack_redressement_u8.restype = C.c_int64

    _LIB = lib
    return lib


def global_thresholds(brut: np.ndarray) -> dict[str, float]:
    """Seuils globaux identiques à la référence (`deroulage.preparer`)."""
    pos = brut[brut > 0][::7]
    if len(pos) == 0:
        return dict(AIR=50.0, PAP=120.0, MILIEU=85.0, N_AIR=67.5, N_PAP=102.5)
    hist = ndi.gaussian_filter1d(np.bincount(pos, minlength=256).astype(float), 2.0)
    air = float(np.argmax(hist[:70]))
    pap = float(70 + np.argmax(hist[70:235]))
    mil = 0.5 * (air + pap)
    return dict(
        AIR=air,
        PAP=pap,
        MILIEU=mil,
        N_AIR=air + 0.25 * (pap - air),
        N_PAP=air + 0.75 * (pap - air),
    )


def local_threshold_maps(
    brut: np.ndarray,
    glob: dict[str, float],
    tile_size: int = 64,
    max_drift: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcule les cartes lissées (MILIEU, N_AIR, N_PAP) de forme (nz, nx) en FP32.

    Dans chaque tuile locale, estime AIR et PAP si la tuile est bimodale fiable,
    avec dérive bornée (`max_drift`) et lissage spatial gaussien afin d'assurer
    l'invariance par translation entre pavés chevauchants (< 0,15 voxel d'écart).
    """
    nz, ny, nx = brut.shape
    air_g, pap_g = glob["AIR"], glob["PAP"]
    span_g = max(pap_g - air_g, 10.0)

    gz = max(2, int(np.ceil(nz / tile_size)))
    gx = max(2, int(np.ceil(nx / tile_size)))
    air_grid = np.full((gz, gx), air_g, dtype=np.float32)
    pap_grid = np.full((gz, gx), pap_g, dtype=np.float32)

    zs = np.linspace(0, nz, gz + 1, dtype=int)
    xs = np.linspace(0, nx, gx + 1, dtype=int)

    for iz in range(gz):
        z0, z1 = int(zs[iz]), int(zs[iz + 1])
        for ix in range(gx):
            x0, x1 = int(xs[ix]), int(xs[ix + 1])
            sub = brut[z0:z1, :, x0:x1]
            vals = sub[sub > 0][::5]
            if len(vals) < 1000:
                continue
            h = ndi.gaussian_filter1d(np.bincount(vals, minlength=256).astype(float), 2.5)
            tot = h[:235].sum()
            if tot <= 0:
                continue
            air_mass = h[:70].sum() / tot
            pap_mass = h[70:235].sum() / tot
            a_loc = float(np.argmax(h[:70]))
            p_loc = float(70 + np.argmax(h[70:235]))

            wa = float(np.clip((air_mass - 0.05) / 0.15, 0.0, 1.0))
            wp = float(np.clip((pap_mass - 0.05) / 0.15, 0.0, 1.0))
            da = float(np.clip(a_loc - air_g, -max_drift, max_drift))
            dp = float(np.clip(p_loc - pap_g, -max_drift, max_drift))
            a_eff = air_g + wa * da
            p_eff = pap_g + wp * dp
            if (p_eff - a_eff) >= 0.55 * span_g:
                air_grid[iz, ix] = a_eff
                pap_grid[iz, ix] = p_eff

    # Lissage gaussien doux de la grille locale pour supprimer tout effet de bord de tuile
    air_grid = ndi.gaussian_filter(air_grid, sigma=0.8, mode="nearest")
    pap_grid = ndi.gaussian_filter(pap_grid, sigma=0.8, mode="nearest")

    # Interpolation bilinéaire vers (nz, nx)
    kz = np.linspace(0.0, gz - 1.0, nz, dtype=np.float32)
    kx = np.linspace(0.0, gx - 1.0, nx, dtype=np.float32)
    zz, xx = np.meshgrid(kz, kx, indexing="ij")
    air_map = ndi.map_coordinates(air_grid, [zz, xx], order=1, mode="nearest").astype(np.float32)
    pap_map = ndi.map_coordinates(pap_grid, [zz, xx], order=1, mode="nearest").astype(np.float32)
    mil_map = 0.5 * (air_map + pap_map)
    n_air_map = air_map + 0.25 * (pap_map - air_map)
    n_pap_map = air_map + 0.75 * (pap_map - air_map)
    return (
        np.ascontiguousarray(mil_map, dtype=np.float32),
        np.ascontiguousarray(n_air_map, dtype=np.float32),
        np.ascontiguousarray(n_pap_map, dtype=np.float32),
    )


def cleanscan(
    brut: np.ndarray,
    sigma: float = 0.7,
    use_local_threshold: bool = True,
    local_tile: int = 64,
    inclusion_sigma: float = 3.5,
    inclusion_floor: float = 235.0,
    weak_pap_frac: float = 0.45,
    creux_min_drop: float = 0.12,
    nthreads: int = 8,
    use_scipy_gauss: bool = False,
) -> dict:
    """Exécute CleanScan complet sur une plaque redressée `brut` uint8 [nz, ny, nx]."""
    assert brut.dtype == np.uint8 and brut.ndim == 3
    brut_c = np.ascontiguousarray(brut)
    nz, ny, nx = brut_c.shape
    ncol = nz * nx
    lib = _load_native()
    timings = {}

    # 1. Filtrage gaussien 3D
    t0 = time.perf_counter()
    if use_scipy_gauss:
        S = np.ascontiguousarray(ndi.gaussian_filter(brut_c, sigma, output=np.float32))
    else:
        S = np.empty((nz, ny, nx), dtype=np.float32)
        lib.cs_gaussian_3d_u8(
            brut_c.ctypes.data_as(C.POINTER(C.c_uint8)),
            S.ctypes.data_as(C.POINTER(C.c_float)),
            nz, ny, nx, C.c_float(sigma), int(nthreads),
        )
    timings["gauss_3d_s"] = round(time.perf_counter() - t0, 4)

    # 2. Seuils globaux + carte locale
    t0 = time.perf_counter()
    glob = global_thresholds(brut_c)
    if use_local_threshold:
        mil_map, n_air_map, n_pap_map = local_threshold_maps(brut_c, glob, tile_size=local_tile)
    else:
        mil_map = np.full((nz, nx), glob["MILIEU"], dtype=np.float32)
        n_air_map = np.full((nz, nx), glob["N_AIR"], dtype=np.float32)
        n_pap_map = np.full((nz, nx), glob["N_PAP"], dtype=np.float32)
    timings["thresholds_s"] = round(time.perf_counter() - t0, 4)

    # 3. Extraction native : faces indépendantes LO/HI, segments, inclusions, creux, recensement direct
    t0 = time.perf_counter()
    span_g = max(glob["PAP"] - glob["AIR"], 10.0)
    incl_thr = float(min(252.0, max(glob["PAP"] + inclusion_sigma * span_g, inclusion_floor)))
    ridge_min_val = float(glob["MILIEU"] + 0.15 * span_g)
    ridge_min_prom = float(0.20 * span_g)

    inp = _CsExtractIn(
        brut=brut_c.ctypes.data_as(u8p),
        S=S.ctypes.data_as(f32p),
        milieu_map=mil_map.ctypes.data_as(f32p),
        n_air_map=n_air_map.ctypes.data_as(f32p),
        n_pap_map=n_pap_map.ctypes.data_as(f32p),
        nz=nz, ny=ny, nx=nx, nthreads=int(nthreads),
        incl_thr=incl_thr, weak_pap_frac=weak_pap_frac, creux_min_drop=creux_min_drop,
        ridge_min_val=ridge_min_val, ridge_min_prom=ridge_min_prom,
    )
    handle = lib.cs_extract_all(C.byref(inp))

    counts = np.zeros(5, dtype=np.int32)
    lib.cs_extract_counts(handle, counts.ctypes.data_as(C.POINTER(C.c_int32)))
    nlo, nhi, nseg, ntro, nrid = (int(x) for x in counts)

    lo_ptr = np.empty(ncol + 1, dtype=np.int32)
    lo_y = np.empty(nlo, dtype=np.float32)
    lo_cls = np.empty(nlo, dtype=np.uint8)
    lo_inc = np.empty(nlo, dtype=np.uint8)

    hi_ptr = np.empty(ncol + 1, dtype=np.int32)
    hi_y = np.empty(nhi, dtype=np.float32)
    hi_cls = np.empty(nhi, dtype=np.uint8)
    hi_inc = np.empty(nhi, dtype=np.uint8)

    seg_ptr = np.empty(ncol + 1, dtype=np.int32)
    seg_lo = np.empty(nseg, dtype=np.float32)
    seg_hi = np.empty(nseg, dtype=np.float32)
    seg_peak = np.empty(nseg, dtype=np.float32)
    seg_clo = np.empty(nseg, dtype=np.uint8)
    seg_chi = np.empty(nseg, dtype=np.uint8)
    seg_inc = np.empty(nseg, dtype=np.uint8)

    tro_ptr = np.empty(ncol + 1, dtype=np.int32)
    tro_y = np.empty(ntro, dtype=np.float32)
    tro_prom = np.empty(ntro, dtype=np.float32)
    tro_seg = np.empty(ntro, dtype=np.int32)

    ridge_ptr = np.empty(ncol + 1, dtype=np.int32)
    ridge_y = np.empty(nrid, dtype=np.float32)

    def _p(a, ct):
        return a.ctypes.data_as(C.POINTER(ct)) if a.size else C.POINTER(ct)()

    out_s = _CsExtractOut(
        lo_ptr=_p(lo_ptr, C.c_int32), lo_y=_p(lo_y, C.c_float), lo_cls=_p(lo_cls, C.c_uint8), lo_inc=_p(lo_inc, C.c_uint8),
        hi_ptr=_p(hi_ptr, C.c_int32), hi_y=_p(hi_y, C.c_float), hi_cls=_p(hi_cls, C.c_uint8), hi_inc=_p(hi_inc, C.c_uint8),
        seg_ptr=_p(seg_ptr, C.c_int32), seg_lo=_p(seg_lo, C.c_float), seg_hi=_p(seg_hi, C.c_float), seg_peak=_p(seg_peak, C.c_float),
        seg_clo=_p(seg_clo, C.c_uint8), seg_chi=_p(seg_chi, C.c_uint8), seg_inc=_p(seg_inc, C.c_uint8),
        tro_ptr=_p(tro_ptr, C.c_int32), tro_y=_p(tro_y, C.c_float), tro_prom=_p(tro_prom, C.c_float), tro_seg=_p(tro_seg, C.c_int32),
        ridge_ptr=_p(ridge_ptr, C.c_int32), ridge_y=_p(ridge_y, C.c_float),
    )
    lib.cs_extract_copy(handle, C.byref(out_s))
    lib.cs_extract_free(handle)
    timings["extract_s"] = round(time.perf_counter() - t0, 4)
    timings["total_s"] = round(sum(timings.values()), 4)

    return dict(
        S=S,
        AIR=glob["AIR"],
        PAP=glob["PAP"],
        MILIEU=glob["MILIEU"],
        N_AIR=glob["N_AIR"],
        N_PAP=glob["N_PAP"],
        MILIEU_MAP=mil_map,
        N_AIR_MAP=n_air_map,
        N_PAP_MAP=n_pap_map,
        INCL_THR=incl_thr,
        lo_ptr=lo_ptr, lo_y=lo_y, lo_cls=lo_cls, lo_inc=lo_inc,
        hi_ptr=hi_ptr, hi_y=hi_y, hi_cls=hi_cls, hi_inc=hi_inc,
        seg_ptr=seg_ptr, seg_lo=seg_lo, seg_hi=seg_hi, seg_peak=seg_peak,
        seg_clo=seg_clo, seg_chi=seg_chi, seg_inc=seg_inc,
        tro_ptr=tro_ptr, tro_y=tro_y, tro_prom=tro_prom, tro_seg=tro_seg,
        ridge_ptr=ridge_ptr, ridge_y=ridge_y,
        stats={
            "n_lo": nlo,
            "n_hi": nhi,
            "n_seg": nseg,
            "n_inclusions": int(seg_inc.sum()),
            "n_troughs": ntro,
            "n_ridges_direct": nrid,
            "milieu_local_min_max": [round(float(mil_map.min()), 2), round(float(mil_map.max()), 2)],
        },
        temps=timings,
    )
