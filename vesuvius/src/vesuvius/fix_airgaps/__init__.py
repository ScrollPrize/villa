"""Vesuvius .tifxyz Verification & Non-Destructive Same-Sheet Repair (MIT License)."""
from __future__ import annotations

import importlib
from typing import Any

from .scale_guard import check_pr2686_scale_guard, ensure_uint8_ct_scale, valid_tifxyz_mask

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CorridorConfig": (".corridor_refine", "CorridorConfig"),
    "compute_masked_normals": (".corridor_refine", "compute_masked_normals"),
    "compute_non_valley_corridor": (".corridor_refine", "compute_non_valley_corridor"),
    "compute_valley_crossing_pct": (".corridor_refine", "compute_valley_crossing_pct"),
    "detect_fiber_tilt_deg": (".corridor_refine", "detect_fiber_tilt_deg"),
    "g3_hv_corridor_refine": (".corridor_refine", "g3_hv_corridor_refine"),
    "smooth_dz_slope_limited": (".corridor_refine", "smooth_dz_slope_limited"),
    "upsample_tifxyz_to_native": (".corridor_refine", "upsample_tifxyz_to_native"),
    "collect_sparse_tiles": (".repair", "collect_sparse_tiles"),
    "export_repaired_tifxyz": (".repair", "export_repaired_tifxyz"),
    "verify_and_repair_tifxyz": (".repair", "verify_and_repair_tifxyz"),
}

__all__ = [
    "CorridorConfig",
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


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
