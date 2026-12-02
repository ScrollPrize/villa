# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""HoloSnap v1: Clean-Room MIT Multi-Winding .tifxyz Surface Snapper (C++20 Dinic Ishikawa + Huber-PAVA)."""

from .coupled_sheet_snap import (
    CoupledSheetSnap,
    CoupledSnapConfig,
    SnapResult,
    audit_sheet_topology,
    richardson_lucy_radial_1d,
    sample_volume_cylindrical_rays,
)
from .maxflow_bridge import (
    compile_mit_extension,
    solve_cylindrical_ishikawa,
    solve_mincut_graph,
)
from .phase4a_geo import (
    Phase4AGeoConfig,
    evaluate_phase4a_geo_gate,
    fuse_medial_surface_and_ct_slab,
    run_holosnap_phase4a_geo,
)
from .real_scroll_adapter import (
    RealScrollSnapConfig,
    UmbilicusCurve,
    apply_cylindrical_snap_to_windings,
    compute_dynamic_obliquity_gaps,
    load_band_windings,
    make_holosnap_v1_config,
    make_mode1_snap_config,
    project_windings_to_cylindrical_grid,
    run_holosnap_on_real_band,
)
from .subvoxel_refiner import (
    SubVoxelRefineConfig,
    pava_noncrossing,
    pava_noncrossing_numpy,
    refine_subvoxel_huber_pava,
)

__all__ = [
    "CoupledSheetSnap",
    "CoupledSnapConfig",
    "Phase4AGeoConfig",
    "RealScrollSnapConfig",
    "SnapResult",
    "SubVoxelRefineConfig",
    "UmbilicusCurve",
    "apply_cylindrical_snap_to_windings",
    "audit_sheet_topology",
    "compile_mit_extension",
    "compute_dynamic_obliquity_gaps",
    "evaluate_phase4a_geo_gate",
    "fuse_medial_surface_and_ct_slab",
    "load_band_windings",
    "make_holosnap_v1_config",
    "make_mode1_snap_config",
    "pava_noncrossing",
    "pava_noncrossing_numpy",
    "project_windings_to_cylindrical_grid",
    "refine_subvoxel_huber_pava",
    "richardson_lucy_radial_1d",
    "run_holosnap_on_real_band",
    "run_holosnap_phase4a_geo",
    "sample_volume_cylindrical_rays",
    "solve_cylindrical_ishikawa",
    "solve_mincut_graph",
]
