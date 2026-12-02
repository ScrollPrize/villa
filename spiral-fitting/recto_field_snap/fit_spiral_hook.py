# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""One-call drop-in post-refinement hook for `ScrollPrize/villa/spiral-fitting/fit_spiral.py`.

Accepts per-winding `.tifxyz` output folders produced by `fit_spiral.py`, runs frozen `HoloField v2`
(`--preset v2-holofield`) when `ct_zarr_uri` is provided (or falls back to surface-only `v1-512x8`
when `ct_zarr_uri` is None), and writes 100% hole-free, native `[0.05, 0.05]` `.tifxyz` meshes
directly loadable in `VC3D` and `render_ink.py` / `get_ink_metrics.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from recto_field_snap.holofield.run_holofield_band import make_holofield_v2_config, run_holofield_on_real_band
from recto_field_snap.holosnap.real_scroll_adapter import make_holosnap_v1_config, run_holosnap_on_real_band
from recto_field_snap.tifxyz_io import refuse_inplace_band_dir


def refine_fit_spiral_band_with_holofield(
    *,
    fitted_windings_dir: str | Path,
    umbilicus_json_path: str | Path,
    surface_zarr_uri: str,
    out_windings_dir: str | Path,
    z0: float,
    z1: float,
    ct_zarr_uri: str | None = None,
    zarr_level: str = "2",
    umbilicus_scale: float = 1.0,
    spliced: bool = False,
    overwrite: bool = False,
    max_workers: int = 16,
    verbose: bool = True,
) -> dict[str, Any]:
    """Refine `fit_spiral.py` winding meshes and atomically publish them into `out_windings_dir`.

    Refuses in-place overwrites where `out_windings_dir` resolves to `fitted_windings_dir`.
    When `ct_zarr_uri` is supplied (recommended), runs `v2-holofield` (Zero-Sidelobe Multi-Modal
    Surf+CT `E_clean` + `+-27 vx` Global Elastic Transport + Exact 3D Normal Clearance).
    When `ct_zarr_uri` is None, automatically runs surface-only `v1-512x8`.
    """
    refuse_inplace_band_dir(fitted_windings_dir, out_windings_dir)
    if ct_zarr_uri is not None:
        cfg_v2 = make_holofield_v2_config(
            z0=float(z0),
            z1=float(z1),
            umbilicus_scale=float(umbilicus_scale),
            max_workers=int(max_workers),
        )
        return run_holofield_on_real_band(
            meshes_dir=Path(fitted_windings_dir),
            umbilicus_path=Path(umbilicus_json_path),
            surface_zarr_uri=str(surface_zarr_uri),
            ct_zarr_uri=str(ct_zarr_uri),
            out_dir=Path(out_windings_dir),
            zarr_level=str(zarr_level),
            cfg=cfg_v2,
            spliced=bool(spliced),
            overwrite=bool(overwrite),
            verbose=verbose,
        )

    cfg_v1 = make_holosnap_v1_config(
        z0=int(round(z0)),
        z1=int(round(z1)),
        max_workers=int(max_workers),
    )
    return run_holosnap_on_real_band(
        meshes_dir=Path(fitted_windings_dir),
        umbilicus_path=Path(umbilicus_json_path),
        surface_zarr_uri=str(surface_zarr_uri),
        surface_zarr_level=str(zarr_level),
        out_dir=Path(out_windings_dir),
        umbilicus_scale=float(umbilicus_scale),
        cfg=cfg_v1,
        spliced=bool(spliced),
        overwrite=bool(overwrite),
        verbose=verbose,
    )
