# SPDX-License-Identifier: MIT
# Copyright (c) 2026 stephen-side
"""Unit and regression tests for spiral-fitting recto_field_snap post-refiner."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

SPIRAL_ROOT = Path(__file__).resolve().parent.parent
if str(SPIRAL_ROOT) not in sys.path:
    sys.path.insert(0, str(SPIRAL_ROOT))

from recto_field_snap import (  # noqa: E402
    HoloFieldSolverConfig,
    build_seam_free_macro_chart,
    build_zero_sidelobe_multimodal_evidence,
    compute_mesh_integrity_stats,
    project_exact_3d_normal_clearance,
    refine_fit_spiral_band_with_holofield,
    run_holofield_solver,
)
from recto_field_snap.holosnap import (  # noqa: E402
    UmbilicusCurve,
    apply_cylindrical_snap_to_windings,
    load_band_windings,
    maxflow_bridge,
)
from recto_field_snap.s3_zarr_streamer import (  # noqa: E402
    OMEZarrStreamer,
    ZarrLevelSpec,
    plan_coarse_occupancy_mapping,
)
from recto_field_snap.tifxyz_io import (  # noqa: E402
    TifxyzSurface,
    atomic_band_publish,
    read_float32_tiff,
    read_raw_valid_mask,
    refuse_inplace_band_dir,
    save_tifxyz,
    write_float32_tiff,
)


class TestRectoFieldSnap(unittest.TestCase):
    def test_cli_dry_run_frozen_v2_holofield_preset(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SPIRAL_ROOT)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cp = subprocess.run(
            [sys.executable, "-m", "recto_field_snap", "--preset", "v2-holofield", "--spliced", "--dry-run-config"],
            cwd=tempfile.gettempdir(),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        payload = json.loads(cp.stdout)
        self.assertEqual(payload["preset"], "v2-holofield")
        self.assertEqual(payload["version"], "2.0.1")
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

    def test_fix1_uncompressed_tiff_default_and_imagecodecs_free_fallback(self) -> None:
        """Default TIFF export is uncompressed Baseline float32 (PIL/tifffile-safe) with pure-NumPy fallback."""
        rng = np.random.default_rng(7)
        zyx = np.stack(
            [
                np.linspace(10.0, 20.0, 6)[:, None] * np.ones((1, 8)),
                100.0 + rng.normal(0.0, 2.0, size=(6, 8)),
                200.0 + rng.normal(0.0, 2.0, size=(6, 8)),
            ],
            axis=-1,
        ).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            surf = TifxyzSurface(zyxs=zyx, scale_yx=(0.05, 0.05), voxel_size_um=9.6)
            save_tifxyz(surf, root / "w010")

            # Verify classic Baseline TIFF IFD tags directly (Compression=1, no Predictor=3, IEEE float32)
            raw = (root / "w010" / "x.tif").read_bytes()
            bom, magic, ifd_off = struct.unpack_from("<2sHI", raw, 0)
            self.assertEqual(bom, b"II")
            self.assertEqual(magic, 42)
            (ntags,) = struct.unpack_from("<H", raw, ifd_off)
            ifd_tags: dict[int, int] = {}
            for i in range(ntags):
                tag_id, ttype, count, raw_val = struct.unpack_from("<HHI4s", raw, ifd_off + 2 + i * 12)
                if count == 1 and ttype == 3:
                    (val,) = struct.unpack("<H", raw_val[:2])
                else:
                    (val,) = struct.unpack("<I", raw_val)
                ifd_tags[tag_id] = val
            self.assertEqual(ifd_tags[259], 1)   # Compression=None
            self.assertNotIn(317, ifd_tags)      # No Predictor=3 tag
            self.assertEqual(ifd_tags[258], 32)  # BitsPerSample=32
            self.assertEqual(ifd_tags[339], 3)   # SampleFormat=IEEE float32

            # Opportunistically check PIL.Image reopen if Pillow is installed in this environment
            try:
                from PIL import Image  # type: ignore[import-not-found]

                with Image.open(root / "w010" / "x.tif") as im:
                    np.testing.assert_allclose(np.asarray(im, dtype=np.float32), zyx[..., 2], atol=0.0)
            except ImportError:
                pass

            # Write a Deflate+Predictor=3 TIFF and mock tifffile raising ValueError (missing imagecodecs)
            p3_path = root / "pred3.tif"
            write_float32_tiff(p3_path, zyx[..., 2], compress=True, predictor3=True)
            fake_tifffile = types.ModuleType("tifffile")

            def _failing_imread(_bio):
                raise ValueError("Deflate/Predictor=3 requires the 'imagecodecs' package")

            fake_tifffile.imread = _failing_imread  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"tifffile": fake_tifffile}):
                dec_uncomp = read_float32_tiff(root / "w010" / "x.tif")
                dec_pred3 = read_float32_tiff(p3_path)
            np.testing.assert_array_equal(dec_uncomp, zyx[..., 2])
            np.testing.assert_array_equal(dec_pred3, zyx[..., 2])

    def test_fix2_spliced_selection_and_area_cm2_without_voxel_size_um(self) -> None:
        """Select wNNN_spliced cleanly, preserve folder names/sidecars, and retain area_cm2 without voxel_size_um."""
        th = np.linspace(0.0, 1.5 * math.pi, 10)
        zz = np.linspace(100.0, 140.0, 6)
        zg, tg = np.meshgrid(zz, th, indexing="ij")
        umb = UmbilicusCurve(np.array([0.0, 200.0]), np.array([150.0, 150.0]), np.array([150.0, 150.0]))

        with tempfile.TemporaryDirectory() as tmp:
            band_in = Path(tmp) / "band_in"
            band_out = Path(tmp) / "band_out"
            band_in.mkdir()
            for wid, r0 in ((10, 30.0), (11, 45.0)):
                zyx = np.stack([zg, 150.0 + r0 * np.sin(tg), 150.0 + r0 * np.cos(tg)], axis=-1).astype(np.float32)
                for suffix, cm2 in (("", 2.50), ("_spliced", 4.75)):
                    name = f"w{wid:03d}{suffix}"
                    surf = TifxyzSurface(
                        zyxs=zyx,
                        scale_yx=(0.05, 0.05),
                        uuid=name,
                        voxel_size_um=None,
                        snap_conf=np.full(zyx.shape[:2], 0.9, dtype=np.float32),
                        winding=np.full(zyx.shape[:2], float(wid), dtype=np.float32),
                        extra_meta={"grid_rows": 6, "grid_cols": 10, "custom_tag": "villa_splice"},
                    )
                    save_tifxyz(surf, band_in / name)
                    # Strip voxel_size_um & area_vx2 and inject area_cm2 only (matching fit_spiral.py meta.json)
                    meta_p = band_in / name / "meta.json"
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    meta.pop("voxel_size_um", None)
                    meta.pop("area_vx2", None)
                    meta["area_cm2"] = cm2
                    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

            unspliced = load_band_windings(band_in, include_spliced=False)
            self.assertEqual([n for _, n, _ in unspliced], ["w010", "w011"])

            spliced_only = load_band_windings(band_in, spliced_only=True)
            self.assertEqual([n for _, n, _ in spliced_only], ["w010_spliced", "w011_spliced"])

            dedup_inc = load_band_windings(band_in, include_spliced=True, spliced_only=False)
            self.assertEqual([n for _, n, _ in dedup_inc], ["w010_spliced", "w011_spliced"])

            # Round-trip through snap + 3D normal clearance + save_tifxyz preserving names, sidecars, and area_cm2
            r_cyl = np.stack(
                [np.full((16, 4), 30.0, dtype=np.float64), np.full((16, 4), 45.0, dtype=np.float64)],
                axis=0,
            )
            apply_cylindrical_snap_to_windings(
                windings=spliced_only,
                umb=umb,
                z_grid=np.linspace(100.0, 140.0, 4),
                r_init_cyl=r_cyl,
                r_final_cyl=r_cyl + 1.0,
                out_dir=band_out,
            )
            snapped = load_band_windings(band_out, spliced_only=True)
            cleared, _ = project_exact_3d_normal_clearance(snapped, umb, n_iters=2, verbose=False)
            band_final = Path(tmp) / "band_final"
            for _, name, s_out in cleared:
                save_tifxyz(s_out, band_final / name)

            self.assertEqual(sorted(p.name for p in band_final.iterdir()), ["w010_spliced", "w011_spliced"])
            for name in ("w010_spliced", "w011_spliced"):
                meta_out = json.loads((band_final / name / "meta.json").read_text(encoding="utf-8"))
                self.assertAlmostEqual(float(meta_out["area_cm2"]), 4.75, places=4)
                self.assertNotIn("voxel_size_um", meta_out)
                self.assertEqual(meta_out["custom_tag"], "villa_splice")
                self.assertEqual(meta_out["grid_rows"], 6)
                self.assertTrue((band_final / name / "snap_conf.tif").is_file())
                self.assertTrue((band_final / name / "winding.tif").is_file())

    def test_fix3_preserve_valid_z0_first_slice_vertices(self) -> None:
        """Valid z=0.0 first-slice vertices survive load/snap/3D-clearance/save and pass raw mask parity."""
        th = np.linspace(0.0, 1.5 * math.pi, 12)
        zz = np.linspace(0.0, 30.0, 6)  # Row 0 has exact z == 0.0!
        zg, tg = np.meshgrid(zz, th, indexing="ij")
        umb = UmbilicusCurve(np.array([0.0, 50.0]), np.array([100.0, 100.0]), np.array([100.0, 100.0]))

        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in_z0"
            mid_dir = Path(tmp) / "mid_z0"
            out_dir = Path(tmp) / "out_z0"
            in_dir.mkdir()
            for wid, r0 in ((10, 28.0), (11, 30.5)):
                zyx = np.stack([zg, 100.0 + r0 * np.sin(tg), 100.0 + r0 * np.cos(tg)], axis=-1).astype(np.float32)
                zyx[0, 0] = np.array([0.0, 0.0, 0.0], dtype=np.float32)    # Valid origin vertex (not -1,-1,-1)
                zyx[2, 3] = np.array([-1.0, -1.0, -1.0], dtype=np.float32) # Genuine invalid sentinel
                save_tifxyz(TifxyzSurface(zyxs=zyx, scale_yx=(0.05, 0.05)), in_dir / f"w{wid:03d}")

            ws_in = load_band_windings(in_dir)
            raw_masks = [read_raw_valid_mask(in_dir / name) for _, name, _ in ws_in]
            for (_, _, s), rm in zip(ws_in, raw_masks, strict=True):
                self.assertTrue(bool(np.all(rm[0, :])))  # Entire z==0 row is valid!
                self.assertFalse(bool(rm[2, 3]))
                np.testing.assert_array_equal(s.valid_vertex_mask, rm)
                self.assertAlmostEqual(s.bbox_xyz()[0][2], 0.0, places=5)

            r_cyl = np.stack(
                [np.full((16, 4), 28.0, dtype=np.float64), np.full((16, 4), 30.5, dtype=np.float64)],
                axis=0,
            )
            apply_cylindrical_snap_to_windings(
                windings=ws_in,
                umb=umb,
                z_grid=np.linspace(0.0, 30.0, 4),
                r_init_cyl=r_cyl,
                r_final_cyl=r_cyl + np.array([[[0.0]], [[1.5]]]),
                out_dir=mid_dir,
            )
            ws_mid = load_band_windings(mid_dir)
            ws_clr, _ = project_exact_3d_normal_clearance(ws_mid, umb, d_clear_vx=3.65, n_iters=4, verbose=False)
            for _, name, s_out in ws_clr:
                save_tifxyz(s_out, out_dir / name)

            ws_out = load_band_windings(out_dir)
            integrity = compute_mesh_integrity_stats(ws_out, windings_ref=ws_in, raw_ref_masks=raw_masks)
            self.assertTrue(integrity["exact_native_grid_parity"])
            self.assertTrue(integrity["exact_native_valid_mask_parity"])
            for (_, name, s_out), rm in zip(ws_out, raw_masks, strict=True):
                np.testing.assert_array_equal(read_raw_valid_mask(out_dir / name), rm)
                self.assertAlmostEqual(float(np.min(s_out.z[rm])), 0.0, places=5)

    def test_fix4_level_aware_translated_and_padded_coarse_occupancy(self) -> None:
        """Level-aware coarse occupancy handles odd ceil/floor padding, translated origins, and missing metadata."""
        # Case A: Odd ceil-padded pyramid (65 L0 slices -> 3 L5 slices, ratio 32x)
        t_spec = ZarrLevelSpec(
            level="0", zarr_format=2, shape=(65, 64, 64), chunks=(64, 64, 64),
            dtype=np.dtype("uint8"), fill_value=0, order="C", dimension_separator="/",
            compressor=None, voxel_scale_zyx=(1.0, 1.0, 1.0), voxel_translation_zyx=(0.0, 0.0, 0.0),
        )
        c_ceil = ZarrLevelSpec(
            level="5", zarr_format=2, shape=(3, 2, 2), chunks=(3, 2, 2),
            dtype=np.dtype("uint8"), fill_value=0, order="C", dimension_separator="/",
            compressor=None, voxel_scale_zyx=(32.0, 32.0, 32.0), voxel_translation_zyx=(0.0, 0.0, 0.0),
        )
        omap_ceil = plan_coarse_occupancy_mapping(t_spec, c_ceil)
        self.assertIsNotNone(omap_ceil)
        assert omap_ceil is not None
        occ_ceil = np.zeros((3, 2, 2), dtype=np.uint8)
        occ_ceil[2, 0, 0] = 255  # Matter ONLY in slice 64 -> coarse index 2!
        self.assertTrue(omap_ceil.chunk_overlaps_occupied(occ_ceil, 0, 64, 65, 0, 64, 0, 64))
        self.assertFalse(omap_ceil.chunk_overlaps_occupied(occ_ceil, 0, 0, 32, 0, 64, 0, 64))

        # Case B: Odd floor-truncated pyramid (65 L0 slices -> 2 L5 slices): unrepresented slice 64 MUST be kept!
        c_floor = ZarrLevelSpec(
            level="5", zarr_format=2, shape=(2, 2, 2), chunks=(2, 2, 2),
            dtype=np.dtype("uint8"), fill_value=0, order="C", dimension_separator="/",
            compressor=None, voxel_scale_zyx=(32.0, 32.0, 32.0), voxel_translation_zyx=(0.0, 0.0, 0.0),
        )
        omap_floor = plan_coarse_occupancy_mapping(t_spec, c_floor)
        self.assertIsNotNone(omap_floor)
        assert omap_floor is not None
        occ_empty = np.zeros((2, 2, 2), dtype=np.uint8)
        self.assertTrue(omap_floor.chunk_overlaps_occupied(occ_empty, 0, 64, 65, 0, 64, 0, 64))

        # Case C: Translated coarse origin (coarse z starts at physical coordinate 128.0)
        t_big = ZarrLevelSpec(
            level="0", zarr_format=2, shape=(256, 64, 64), chunks=(64, 64, 64),
            dtype=np.dtype("uint8"), fill_value=0, order="C", dimension_separator="/",
            compressor=None, voxel_scale_zyx=(1.0, 1.0, 1.0), voxel_translation_zyx=(0.0, 0.0, 0.0),
        )
        c_trans = ZarrLevelSpec(
            level="5", zarr_format=2, shape=(4, 2, 2), chunks=(4, 2, 2),
            dtype=np.dtype("uint8"), fill_value=0, order="C", dimension_separator="/",
            compressor=None, voxel_scale_zyx=(32.0, 32.0, 32.0), voxel_translation_zyx=(128.0, 0.0, 0.0),
        )
        omap_tr = plan_coarse_occupancy_mapping(t_big, c_trans)
        self.assertIsNotNone(omap_tr)
        assert omap_tr is not None
        occ_tr = np.zeros((4, 2, 2), dtype=np.uint8)
        occ_tr[2, 0, 0] = 128  # Physical z=[192, 224)
        self.assertTrue(omap_tr.chunk_overlaps_occupied(occ_tr, 0, 0, 64, 0, 64, 0, 64))     # Outside -> keep!
        self.assertTrue(omap_tr.chunk_overlaps_occupied(occ_tr, 0, 192, 256, 0, 64, 0, 64))  # Occupied -> keep!
        self.assertFalse(omap_tr.chunk_overlaps_occupied(occ_tr, 0, 128, 160, 0, 64, 0, 64)) # Empty -> prune!

        # Case D: Missing scale metadata disables pruning safely
        c_nometa = ZarrLevelSpec(
            level="5", zarr_format=2, shape=(2, 2, 2), chunks=(2, 2, 2),
            dtype=np.dtype("uint8"), fill_value=0, order="C", dimension_separator="/",
            compressor=None, voxel_scale_zyx=None, voxel_translation_zyx=None,
        )
        self.assertIsNone(plan_coarse_occupancy_mapping(t_spec, c_nometa))

        # Case E: OMEZarrStreamer.inspect_root() parses both scale and translation from OME-Zarr metadata
        fake_zattrs = json.dumps(
            {
                "multiscales": [
                    {
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [1.0, 1.0, 1.0]},
                                    {"type": "translation", "translation": [0.0, 0.0, 0.0]},
                                ],
                            },
                            {
                                "path": "5",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [32.0, 32.0, 32.0]},
                                    {"type": "translation", "translation": [128.0, 0.0, 0.0]},
                                ],
                            },
                        ]
                    }
                ]
            }
        ).encode("utf-8")
        fake_zarray_0 = json.dumps(
            {"zarr_format": 2, "shape": [256, 64, 64], "chunks": [64, 64, 64], "dtype": "|u1", "fill_value": 0, "order": "C", "compressor": None}
        ).encode("utf-8")
        fake_zarray_5 = json.dumps(
            {"zarr_format": 2, "shape": [4, 2, 2], "chunks": [4, 2, 2], "dtype": "|u1", "fill_value": 0, "order": "C", "compressor": None}
        ).encode("utf-8")
        fake_http = {
            ".zgroup": b'{"zarr_format": 2}',
            ".zattrs": fake_zattrs,
            "0/.zarray": fake_zarray_0,
            "5/.zarray": fake_zarray_5,
        }
        st = OMEZarrStreamer("https://example.invalid/mock.zarr")
        try:
            with mock.patch.object(
                st,
                "_http_get_bytes",
                side_effect=lambda rel, allow_404=False: (fake_http.get(rel), rel in fake_http),
            ):
                sp0 = st.get_level_spec("0")
                sp5 = st.get_level_spec("5")
        finally:
            st.close()
        self.assertEqual(sp0.voxel_scale_zyx, (1.0, 1.0, 1.0))
        self.assertEqual(sp0.voxel_translation_zyx, (0.0, 0.0, 0.0))
        self.assertEqual(sp5.voxel_scale_zyx, (32.0, 32.0, 32.0))
        self.assertEqual(sp5.voxel_translation_zyx, (128.0, 0.0, 0.0))
        omap_parsed = plan_coarse_occupancy_mapping(sp0, sp5)
        self.assertIsNotNone(omap_parsed)
        assert omap_parsed is not None
        self.assertEqual(omap_parsed.coarse_translation_zyx, (128.0, 0.0, 0.0))

    def test_fix5_atomic_band_publish_refuses_inplace_and_rolls_back_on_error(self) -> None:
        """Band publishing refuses in-place overwrite, guards overwrite=False, and rolls back cleanly on failure."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "fitted_band"
            dest = root / "refined_band"
            src.mkdir()
            (src / "sentinel.txt").write_text("input-original", encoding="utf-8")

            # Refuse in-place overwrite immediately (both helper & villa hook)
            with self.assertRaises(ValueError):
                refuse_inplace_band_dir(src, src)
            with self.assertRaises(ValueError):
                refine_fit_spiral_band_with_holofield(
                    fitted_windings_dir=src,
                    umbilicus_json_path=root / "umb.json",
                    surface_zarr_uri="s3://unused/surf.zarr",
                    ct_zarr_uri="s3://unused/ct.zarr",
                    out_windings_dir=src,
                    z0=100.0,
                    z1=200.0,
                )

            # Initial clean atomic publish
            with atomic_band_publish(dest, meshes_dir=src, overwrite=False) as st:
                (st / "w010_old.txt").write_text("v1", encoding="utf-8")
            self.assertTrue((dest / "w010_old.txt").is_file())

            # Refuse overwrite when overwrite=False
            with self.assertRaises(FileExistsError):
                with atomic_band_publish(dest, meshes_dir=src, overwrite=False):
                    pass

            # Simulate crash on 2nd os.replace (staging -> dest) during overwrite=True and verify full rollback!
            real_replace = os.replace
            calls = {"n": 0}

            def _flaky_replace(s_p, d_p):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("simulated mid-swap crash")
                return real_replace(s_p, d_p)

            with mock.patch("recto_field_snap.tifxyz_io.os.replace", side_effect=_flaky_replace):
                with self.assertRaises(OSError):
                    with atomic_band_publish(dest, meshes_dir=src, overwrite=True) as st:
                        (st / "w010_new.txt").write_text("v2", encoding="utf-8")

            self.assertEqual((dest / "w010_old.txt").read_text(encoding="utf-8"), "v1")
            self.assertFalse((dest / "w010_new.txt").exists())
            leftovers = [p.name for p in root.iterdir() if ".staging." in p.name or ".backup." in p.name]
            self.assertEqual(leftovers, [])

            # Clean overwrite=True replaces atomically without mixing old+new
            with atomic_band_publish(dest, meshes_dir=src, overwrite=True) as st:
                (st / "w010_new.txt").write_text("v2", encoding="utf-8")
            self.assertFalse((dest / "w010_old.txt").exists())
            self.assertEqual((dest / "w010_new.txt").read_text(encoding="utf-8"), "v2")

    def test_fix6_private_0700_sha256_native_lib_cache_security(self) -> None:
        """Native C++ cache uses user-private 0700 SHA-256 paths and rejects unsafe ownership/mode on POSIX."""
        with tempfile.TemporaryDirectory() as tmp:
            priv_dir = Path(tmp) / "priv_cache"
            with mock.patch.dict(os.environ, {"RECTO_FIELD_SNAP_CACHE_DIR": str(priv_dir)}):
                chosen = maxflow_bridge._build_cache_dir()
                self.assertEqual(chosen.resolve(), priv_dir.resolve())
                lib_p = maxflow_bridge._shared_lib_path(cache_dir=chosen)
                self.assertEqual(lib_p.parent.resolve(), priv_dir.resolve())
                self.assertRegex(lib_p.name, r"^maxflow_mit_[a-z0-9_]+_[0-9a-f]{16}\.(dll|so|dylib)$")
                self.assertNotIn("holosnap_mit_ext_", str(lib_p))

            # Verify POSIX safety checks reject world-writable dirs, wrong UIDs, and symlinks
            fake_dir_ok = types.SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=1000)
            fake_dir_777 = types.SimpleNamespace(st_mode=stat.S_IFDIR | 0o777, st_uid=1000)
            fake_dir_uid = types.SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=9999)
            fake_lnk = types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_uid=1000)
            fake_file_ok = types.SimpleNamespace(st_mode=stat.S_IFREG | 0o700, st_uid=1000)
            fake_file_gw = types.SimpleNamespace(st_mode=stat.S_IFREG | 0o720, st_uid=1000)

            dummy_dir = Path(tmp) / "d"
            dummy_lib = dummy_dir / "lib.so"
            with mock.patch.object(maxflow_bridge.os, "name", "posix"):
                with mock.patch.object(maxflow_bridge.os, "getuid", return_value=1000, create=True):
                    with mock.patch.object(maxflow_bridge.os, "lstat", return_value=fake_dir_ok):
                        self.assertTrue(maxflow_bridge._is_safe_private_dir(dummy_dir))
                    with mock.patch.object(maxflow_bridge.os, "lstat", return_value=fake_dir_777):
                        self.assertFalse(maxflow_bridge._is_safe_private_dir(dummy_dir))
                    with mock.patch.object(maxflow_bridge.os, "lstat", return_value=fake_dir_uid):
                        self.assertFalse(maxflow_bridge._is_safe_private_dir(dummy_dir))
                    with mock.patch.object(maxflow_bridge.os, "lstat", return_value=fake_lnk):
                        self.assertFalse(maxflow_bridge._is_safe_private_dir(dummy_dir))
                    with mock.patch.object(maxflow_bridge.os, "lstat", side_effect=[fake_dir_ok, fake_file_ok]):
                        self.assertTrue(maxflow_bridge._is_safe_shared_lib(dummy_lib))
                    with mock.patch.object(maxflow_bridge.os, "lstat", side_effect=[fake_dir_ok, fake_file_gw]):
                        self.assertFalse(maxflow_bridge._is_safe_shared_lib(dummy_lib))




if __name__ == "__main__":
    unittest.main()
