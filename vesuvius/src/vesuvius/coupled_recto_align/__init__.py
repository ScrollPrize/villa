"""Coupled three-sheet CT surface alignment and signed-normal verification for tifxyz grids."""
from __future__ import annotations

from ._cartography import map_sheets_pure_ct
from .solver import (
    align_slab,
    enforce_monotone_separation,
    normal_axis,
    track_papyrus_v5_coupled,
)
from .tifxyz_io import (
    Surface,
    open_volume,
    read_tifxyz,
    safe_location,
    sample_slab,
    surface_normals,
    verify_aligned_surface,
    write_tifxyz,
)

__all__ = [
    "Surface",
    "align_slab",
    "enforce_monotone_separation",
    "map_sheets_pure_ct",
    "normal_axis",
    "open_volume",
    "read_tifxyz",
    "safe_location",
    "sample_slab",
    "surface_normals",
    "track_papyrus_v5_coupled",
    "verify_aligned_surface",
    "write_tifxyz",
]
