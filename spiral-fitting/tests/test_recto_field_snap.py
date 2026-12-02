# SPDX-License-Identifier: MIT
# Copyright (c) 2026 stephen-side
"""Unit tests for the self-contained spiral-fitting recto_field_snap post-refiner."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

SPIRAL_ROOT = Path(__file__).resolve().parent.parent
if str(SPIRAL_ROOT) not in sys.path:
    sys.path.insert(0, str(SPIRAL_ROOT))

from recto_field_snap import (  # noqa: E402
    HoloFieldSolverConfig,
    build_seam_free_macro_chart,
    build_zero_sidelobe_multimodal_evidence,
    project_exact_3d_normal_clearance,
    refine_fit_spiral_band_with_holofield,
    run_holofield_solver,
)
from recto_field_snap.holosnap import UmbilicusCurve  # noqa: E402
from recto_field_snap.tifxyz_io import TifxyzSurface  # noqa: E402


class TestRectoFieldSnap(unittest.TestCase):
    def test_cli_dry_run_frozen_v2_holofield_preset(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SPIRAL_ROOT)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cp = subprocess.run(
            [sys.executable, "-m", "recto_field_snap", "--preset", "v2-holofield", "--dry-run-config"],
            cwd=tempfile.gettempdir(),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        payload = json.loads(cp.stdout)
        self.assertEqual(payload["preset"], "v2-holofield")
        self.assertEqual(payload["version"], "2.0.0")
        cfg = payload["config"]
        self.assertAlmostEqual(float(cfg["dz"]), 8.0)
        self.assertEqual(int(cfg["n_theta"]), 512)
        self.assertAlmostEqual(float(cfg["d_perp"]), 3.55)
        self.assertAlmostEqual(float(cfg["d_clear"]), 3.65)
        self.assertEqual(int(cfg["clear_iters"]), 12)
        self.assertAlmostEqual(float(cfg["max_vertex_move"]), 35.0)
        self.assertEqual(cfg["export_mode"], "native")
        self.assertTrue(callable(refine_fit_spiral_band_with_holofield))

    def test_e_clean_memmap_solver_and_mask_preserving_3d_clearance(self) -> None:
        rng = np.random.default_rng(42)
        W, Nt, Nz, S = 3, 32, 6, 120
        r_min, dr = 10.0, 0.5
        r_init = np.zeros((W, Nt, Nz), dtype=np.float64)
        surf_u8 = np.zeros((Nt, Nz, S), dtype=np.uint8)
        ct_u8 = rng.integers(25, 45, size=(Nt, Nz, S), dtype=np.uint8)
        for w in range(W):
            r_true = 20.0 + 10.0 * w + 1.5 * np.sin(np.linspace(0, 2 * math.pi, Nt, endpoint=False))[:, None]
            r_init[w] = 20.0 + 10.0 * w
            bins = np.clip(np.rint((np.broadcast_to(r_true, (Nt, Nz)) - r_min) / dr).astype(int), 2, S - 3)
            for ti in range(Nt):
                for zi in range(Nz):
                    b = bins[ti, zi]
                    ct_u8[ti, zi, b - 1 : b + 2] = 190
                    if w != 1:
                        surf_u8[ti, zi, b - 1 : b + 2] = 240

        r_chart = build_seam_free_macro_chart(r_init, n_harmonics=6, min_gap_vx=3.5)
        e_ram, _ = build_zero_sidelobe_multimodal_evidence(surf_u8, ct_u8, r_chart, r_min, dr)
        with tempfile.TemporaryDirectory() as tmp:
            mm_p = Path(tmp) / "eclean.npy"
            e_mm, _ = build_zero_sidelobe_multimodal_evidence(
                surf_u8, ct_u8, r_chart, r_min, dr, out_memmap_path=mm_p
            )
            self.assertLessEqual(float(np.max(np.abs(np.asarray(e_mm) - e_ram))), 1e-6)
            del e_mm

        umb = UmbilicusCurve(np.array([0.0, 50.0]), np.array([100.0, 100.0]), np.array([100.0, 100.0]))
        z_grid = np.linspace(0.0, 40.0, Nz)
        r_fin, _, e_clean, rep = run_holofield_solver(
            r_init_raw=r_init,
            surf_u8=surf_u8,
            ct_u8=ct_u8,
            umb=umb,
            z_grid=z_grid,
            r_min=r_min,
            profile_dr=dr,
            cfg=HoloFieldSolverConfig(pava_iters=6, tile_theta=16, tile_z=6, max_workers=2),
            verbose=False,
        )
        self.assertGreaterEqual(float(np.min(np.diff(r_fin, axis=0))), 3.55 - 1e-4)
        self.assertEqual(rep["end_cap_repair"]["post_repair_inversions"], 0)

        windings = []
        th = np.linspace(0.0, 1.5 * math.pi, 14)
        zz = np.linspace(0.0, 40.0, 8)
        for w in range(2):
            rr = 25.0 + 2.2 * w
            zg, tg = np.meshgrid(zz, th, indexing="ij")
            zyx = np.stack([zg, 100.0 + rr * np.sin(tg), 100.0 + rr * np.cos(tg)], axis=-1).astype(np.float32)
            zyx[0, :, :] = -1.0
            windings.append((10 + w, f"w{10 + w:03d}", TifxyzSurface(zyxs=zyx, scale_yx=(0.05, 0.05))))

        cleared, c_rep = project_exact_3d_normal_clearance(
            windings,
            umb,
            E_clean=e_clean,
            z_grid=z_grid,
            r_min=r_min,
            profile_dr=dr,
            d_clear_vx=3.65,
            n_iters=6,
            pre_smooth_radial_sigma=(0.55, 0.75),
            fix_end_caps=False,
            verbose=False,
        )
        self.assertGreaterEqual(c_rep["iters_run"], 1)
        for (_, _, orig_s), (_, _, clr_s) in zip(windings, cleared):
            np.testing.assert_array_equal(orig_s.valid_vertex_mask, clr_s.valid_vertex_mask)
            np.testing.assert_array_equal(clr_s.zyxs[0], -1.0)

        pkg_root = SPIRAL_ROOT / "recto_field_snap"
        leaked_bins = [
            p for p in pkg_root.rglob("*") if p.is_file() and p.suffix.lower() in (".dll", ".so", ".dylib", ".pyd")
        ]
        self.assertEqual(leaked_bins, [])


if __name__ == "__main__":
    unittest.main()
