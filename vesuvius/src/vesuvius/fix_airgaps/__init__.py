"""Vesuvius .tifxyz Verification & Non-Destructive Same-Sheet Repair (MIT License)."""
from .corridor_refine import (
    CorridorConfig,
    compute_masked_normals,
    compute_non_valley_corridor,
    compute_valley_crossing_pct,
    detect_fiber_tilt_deg,
    g3_hv_corridor_refine,
    smooth_dz_slope_limited,
    upsample_tifxyz_to_native,
)
from .repair import collect_sparse_tiles, export_repaired_tifxyz, verify_and_repair_tifxyz
from .scale_guard import check_pr2686_scale_guard, ensure_uint8_ct_scale, valid_tifxyz_mask
from .zarr_io import FastScrollZarr

__all__ = [
    "CorridorConfig",
    "FastScrollZarr",
    "check_pr2686_scale_guard",
    "collect_sparse_tiles",
    "compute_masked_normals",
    "compute_non_valley_corridor",
    "compute_valley_crossing_pct",
    "detect_fiber_tilt_deg",
    "ensure_uint8_ct_scale",
    "export_repaired_tifxyz",
    "g3_hv_corridor_refine",
    "smooth_dz_slope_limited",
    "upsample_tifxyz_to_native",
    "valid_tifxyz_mask",
    "verify_and_repair_tifxyz",
]
