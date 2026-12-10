"""Regression tests for the multi-sheet solver and its villa integrations."""
from __future__ import annotations

import os
import re
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from vesuvius_lasagna import (
    __version__,
    bijective_flattener as BF,
    cleanscan as CS,
    curvature_tiling as CT,
    geometry_utils as GU,
    multisheet_stitcher as MS,
    sheet_numbering as SN,
    tifxyz_export as TE,
    unroll_zarr_to_tifxyz as CLI,
    volume_sampler as VS,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_stack(nz: int = 80, ny: int = 120, nx: int = 80) -> np.ndarray:
    """Create a synthetic uint8 CT slab with 3 smooth parallel papyrus sheets separated by air."""
    vol = np.full((nz, ny, nx), 28, dtype=np.uint8)
    Z, Y, X = np.indices((nz, ny, nx), dtype=np.float32)
    wave = 3.5 * np.sin(2.0 * np.pi * X / nx) + 2.0 * np.cos(2.0 * np.pi * Z / nz)
    for y0 in (32.0, 60.0, 88.0):
        dist = np.abs(Y - (y0 + wave))
        sheet = np.exp(-0.5 * (dist / 2.2) ** 2) * 165.0
        vol = np.clip(vol.astype(np.float32) + sheet, 0, 255).astype(np.uint8)
    return vol


class TestReleaseSuite(unittest.TestCase):
    def test_01_solver_libraries_load(self) -> None:
        for name in (
            "cleanscan_native",
            "numerotation_native",
            "aplatir_native",
            "multifeuilles_native",
        ):
            self.assertIsNotNone(GU.load_native(name))

    def test_02_trilinear_cpp_cpu_parity_vs_scipy(self) -> None:
        rng = np.random.default_rng(42)
        vol = rng.integers(0, 256, size=(48, 52, 56), dtype=np.uint8)
        pts = np.column_stack([
            rng.uniform(-2.0, 58.0, size=20_000),
            rng.uniform(-2.0, 54.0, size=20_000),
            rng.uniform(-2.0, 50.0, size=20_000),
        ]).astype(np.float32)
        # The solver passes XYZ points to the shared reader, which indexes a ZYX volume.
        ref = map_coordinates(vol, pts[:, ::-1].T, order=1, mode="nearest", output=np.float32)
        got = VS.VolumeSampler(backend="cpp_cpu", nthreads=4).interp(vol, pts)
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-4)

    def test_03_cleanscan_native_extracts_sheets(self) -> None:
        vol = _make_synthetic_stack(nz=48, ny=96, nx=48)
        cs_out = CS.cleanscan(vol, nthreads=4)
        self.assertIn("S", cs_out)
        self.assertGreater(int(cs_out["seg_ptr"][-1]), 1000)

    def test_04_bijective_arap_zero_flips_zero_overlap(self) -> None:
        H_dim, W_dim = 64, 64
        Z, X = np.indices((H_dim, W_dim), dtype=np.float64)
        H = 12.0 + 4.0 * np.sin(X / 12.0) + 2.5 * np.cos(Z / 16.0)
        V = np.ones((H_dim, W_dim), dtype=bool)
        mesh = GU.build_quad_mesh(H, V)
        self.assertIsNotNone(mesh)
        uv, info = BF.flatten_bijective(mesh["world"], mesh["faces"], max_iters=30, nthreads=4)
        self.assertEqual(info["flipped_triangles"], 0)
        _, _, _, tr_stats = GU.rasterize_triangles(mesh["world"], uv, mesh["faces"])
        self.assertEqual(tr_stats["overlap_pixels"], 0)
        self.assertLess(info["distortion_p95_pct"], 5.0)

    def test_05_vc3d_tifxyz_export_and_thickness_guard(self) -> None:
        H_dim, W_dim = 64, 64
        Z, X = np.indices((H_dim, W_dim), dtype=np.float32)
        H_lo = 28.0 + 3.0 * np.sin(X / 14.0) + 1.5 * np.cos(Z / 18.0)
        H_hi = H_lo + 5.5
        H_hi[20:24, 20:24] += 18.0
        H_lo[30, 30] += 9.0
        lisible = np.ones((H_dim, W_dim), dtype=bool)
        phys_cls = np.ones((H_dim, W_dim), dtype=np.uint8)
        marge = np.full((H_dim, W_dim), 0.5, dtype=np.float32)

        vol = np.full((96, 96, 96), 40, dtype=np.uint8)
        vol[:, 25:38, :] = 190

        with TemporaryDirectory() as output:
            out_dir = Path(output)
            centre = np.array([48.0, 48.0, 48.0], dtype=np.float64)
            base_uvn = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            sampler = VS.VolumeSampler(backend="cpp_cpu", nthreads=4)
            res = TE.export_sheet_to_vc3d_tifxyz(
                H_lo=H_lo, H_hi=H_hi, lisible=lisible, phys_cls=phys_cls, marge_vox=marge,
                centre_xyz=centre, base_UVN=base_uvn, origine_v_u=(-32, -32),
                vol_natif=vol, origine_vol_xyz=np.zeros(3, dtype=np.float64),
                base_shape_zyx=(96, 96, 96), voxel_um=9.362,
                out_dir=out_dir, sheet_name="synth_test", sampler=sampler,
            )
            audit = TE.verify_tifxyz_dir(Path(res["tifxyz_dir"]))
            self.assertTrue(audit["ok"], f"tifxyz audit failed: {audit}")
            ga = res["meta"]["geometry_audit"]
            self.assertEqual(ga["flipped_triangles"], 0)
            self.assertEqual(ga["overlap_pixels"], 0)
            self.assertGreater(res["meta"]["sanitize_audit"]["ep_clamped"], 0)
            self.assertEqual(res["meta"]["generator"], "vesuvius-lasagna")
            self.assertEqual(res["meta"]["generator_version"], __version__)

    def test_06_sparse_multiband_stitching(self) -> None:
        H, W = 40, 40
        h_lo = np.full((H, W), 10.0, dtype=np.float32)
        h_hi = np.full((H, W), 15.0, dtype=np.float32)
        cls = np.full((H, W), MS.CLS_AIR_CLEAN, dtype=np.uint8)
        marge = np.full((H, W), 0.5, dtype=np.float32)

        p1 = MS.SmoothSheetPiece(0, 0, 0, 0, 0, h_lo, h_hi, cls, marge, H * W, 10.0, 15.0, 10.0)
        p2 = MS.SmoothSheetPiece(1, 1, 0, 20, 0, h_lo + 0.2, h_hi + 0.2, cls, marge, H * W, 10.2, 15.2, 10.2)
        t1 = MS.TileMultiSheet(0, 0, 0, 0, 0, 0.0, np.array([0], np.int32), h_lo[None], h_hi[None], cls[None], marge[None], 5.0, pieces=[p1])
        t2 = MS.TileMultiSheet(1, 0, 1, 20, 0, 0.0, np.array([0], np.int32), h_lo[None], h_hi[None], cls[None], marge[None], 5.0, pieces=[p2])

        st = CT.stitch_multibands_sparse([t1, t2])
        self.assertEqual(st["summary"]["crossings_after_resolve"], 0)
        self.assertEqual(st["summary"]["edges_merged"], 1)
        self.assertEqual(st["best_entry"]["readable_cols"], 60 * 40)

    def test_07_cli_parser_and_tangent_frame(self) -> None:
        parser = CLI.build_parser()
        args = parser.parse_args(["--scroll", "PHerc0139", "--top-k", "2"])
        self.assertEqual(args.scroll, "PHerc0139")
        self.assertEqual(args.top_k, 2)

        vol = _make_synthetic_stack(nz=64, ny=96, nx=64)
        centre, base = CLI.estimate_tangent_frame_from_vol(vol, np.zeros(3, dtype=np.float64))
        self.assertEqual(centre.shape, (3,))
        self.assertLess(float(np.max(np.abs(base @ base.T - np.eye(3)))), 1e-6)

    def test_08_zero_local_paths_private_leaks_or_internal_jargon(self) -> None:
        # Describe the patterns without embedding anyone's private strings.
        sensitive = re.compile(
            r"/(?:Users|Volumes|home)/[\w.-]+"
            r"|[A-Za-z]:[\\/]Users[\\/][\w.-]+"
            r"|\b[a-zA-Z][\w-]*_20\d{6}\b"
            r"|\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"
        )
        self.assertRegex("/" + "Users" + "/example", sensitive)
        self.assertRegex("experiment_" + "20260101", sensitive)
        text_suffixes = {"", ".py", ".cpp", ".hpp", ".h", ".sh", ".md", ".toml", ".txt", ".sha256"}
        generated = {"__pycache__", "build", "dist", "cache_zarr", "out_tifxyz"}
        for root, dirs, names in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs if d not in generated and not d.startswith((".", "_smoke_"))
                       and not d.endswith(".egg-info")]
            for name in names:
                path = Path(root) / name
                if path.suffix not in text_suffixes or name == ".DS_Store":
                    continue
                relative = path.relative_to(REPO_ROOT)
                self.assertIsNone(sensitive.search(str(relative)), f"Private path in {relative}")
                self.assertIsNone(sensitive.search(path.read_text(encoding="utf-8")),
                                  f"Private material in {relative}")


if __name__ == "__main__":
    unittest.main()
