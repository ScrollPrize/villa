# SPDX-License-Identifier: MIT
# Copyright (c) 2026 stephen-side
"""recto-field-snap (HoloField v2): CPU-only MIT post-refiner for multi-winding .tifxyz spiral fits."""

from recto_field_snap.fit_spiral_hook import refine_fit_spiral_band_with_holofield
from recto_field_snap.holofield import (
    HoloFieldBandConfig,
    HoloFieldSolverConfig,
    build_seam_free_macro_chart,
    build_zero_sidelobe_multimodal_evidence,
    compute_mesh_integrity_stats,
    make_holofield_v2_config,
    project_exact_3d_normal_clearance,
    run_holofield_solver,
)

__all__ = [
    "HoloFieldBandConfig",
    "HoloFieldSolverConfig",
    "build_seam_free_macro_chart",
    "build_zero_sidelobe_multimodal_evidence",
    "compute_mesh_integrity_stats",
    "make_holofield_v2_config",
    "project_exact_3d_normal_clearance",
    "refine_fit_spiral_band_with_holofield",
    "run_holofield_solver",
]
