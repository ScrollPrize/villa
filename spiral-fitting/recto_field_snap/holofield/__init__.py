# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""HoloField (HoloSnap v2): Zero-Sidelobe Multi-Modal Surf+CT Elastic Sheet Transport & 3D Normal Clearance."""

from __future__ import annotations

from .cyl_streamer import DEFAULT_P139_CT_S3, DEFAULT_P139_SURF_S3, stream_or_load_raw_cyl_cache
from .e_clean_builder import (
    build_seam_free_macro_chart,
    build_zero_sidelobe_multimodal_evidence,
    calibrate_ct_recto_template_truth_free,
)
from .holofield_solver import (
    HoloFieldSolverConfig,
    allocate_density_warped_windings,
    compute_curvature_aware_obliquity_gaps,
    evaluate_truth_free_slab_metrics,
    repair_cylindrical_end_caps,
    run_holofield_solver,
    seam_safe_smooth_cylindrical,
)
from .mesh_export import export_cylindrical_windings_tifxyz
from .normal_clearance import project_exact_3d_normal_clearance
from .run_holofield_band import (
    HoloFieldBandConfig,
    compute_mesh_integrity_stats,
    make_holofield_v2_config,
    run_holofield_on_real_band,
)

__all__ = [
    "DEFAULT_P139_CT_S3",
    "DEFAULT_P139_SURF_S3",
    "HoloFieldBandConfig",
    "HoloFieldSolverConfig",
    "allocate_density_warped_windings",
    "build_seam_free_macro_chart",
    "build_zero_sidelobe_multimodal_evidence",
    "calibrate_ct_recto_template_truth_free",
    "compute_curvature_aware_obliquity_gaps",
    "compute_mesh_integrity_stats",
    "evaluate_truth_free_slab_metrics",
    "export_cylindrical_windings_tifxyz",
    "make_holofield_v2_config",
    "project_exact_3d_normal_clearance",
    "repair_cylindrical_end_caps",
    "run_holofield_on_real_band",
    "run_holofield_solver",
    "seam_safe_smooth_cylindrical",
    "stream_or_load_raw_cyl_cache",
]
