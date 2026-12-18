"""Exercise the native tifxyz writer and reader with planar synthetic sheets."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from vc_reader import images, tifxyz

from vesuvius_lasagna import tifxyz_export


def planar_sheet(out: Path, size: int) -> dict:
    readable = np.zeros((size, size), dtype=bool)
    readable[4:69, 6:71] = True
    # The lower face is inside the crop. Five voxels above it, the upper face is outside.
    return dict(
        H_lo=np.zeros_like(readable, dtype=np.float32),
        H_hi=np.full(readable.shape, 5, dtype=np.float32),
        lisible=readable,
        phys_cls=readable.astype(np.uint8),
        marge_vox=np.zeros_like(readable, dtype=np.float32),
        centre_xyz=np.array([4.0, 38.0, 5.0]),
        base_UVN=np.eye(3)[[0, 2, 1]],
        origine_v_u=(0, 0),
        vol_natif=np.broadcast_to(np.arange(96, dtype=np.uint8), (96, 40, 96)).copy(),
        origine_vol_xyz=np.zeros(3),
        base_shape_zyx=None,
        voxel_um=10.0,
        out_dir=out,
        sheet_name="plane",
        render_layers=1,
        tifxyz_subsample=2,
    )


class TestSurfaceExport(unittest.TestCase):
    def test_strided_mesh_area_coordinates_and_independent_face_masks(self) -> None:
        # A sparse input above the automatic mesh-stride threshold keeps the actual solve small.
        with TemporaryDirectory() as work:
            args = planar_sheet(Path(work), 1100)
            result = tifxyz_export.export_sheet_to_vc3d_tifxyz(**args)
            path = Path(result["tifxyz_dir"])
            surface = tifxyz.read(path)
            meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(result["meta"], meta)
            self.assertNotIn("base_shape_zyx", meta)
            self.assertEqual(meta["area_vx2"], 64 * 64)
            self.assertEqual(surface.scale, (0.25, 0.25))
            self.assertEqual(surface.uuid, meta["uuid"])
            self.assertTrue(result["vc3d_verify"]["ok"])
            np.testing.assert_allclose(surface.xyz[surface.valid, 1], 38, atol=1e-5)
            np.testing.assert_array_equal(surface.xyz[~surface.valid], -1)

            lower = images.read(path / "surface_recto.tif")
            upper = images.read(path / "surface_verso.tif")
            lower_valid = images.read(path / "surface_recto_valid.tif") != 0
            upper_valid = images.read(path / "surface_verso_valid.tif") != 0
            self.assertEqual(lower.shape, tuple(meta["render_grid"]["shape_yx"]))
            self.assertTrue(lower[lower_valid].max() > 0)
            self.assertTrue(np.any(lower_valid & (lower == 0)))
            self.assertFalse(upper_valid.any())
            self.assertFalse(upper.any())
            np.testing.assert_array_equal(lower_valid[::2, ::2], surface.valid)
            np.testing.assert_array_equal(tifxyz.read_mask(path, surface.shape), surface.valid)
            self.assertTrue(Path(result["board_png"]).is_file())

            with self.assertRaises(FileExistsError):
                tifxyz_export.export_sheet_to_vc3d_tifxyz(**args)
            self.assertTrue(tifxyz_export.verify_tifxyz_dir(path)["ok"])
            images.write_tiff(path / "surface_recto.tif", np.zeros_like(lower))
            self.assertIn("SHA-256 mismatch for surface_recto.tif", tifxyz_export.verify_tifxyz_dir(path)["error"])

    def test_board_failure_leaves_the_output_available_for_retry(self) -> None:
        with TemporaryDirectory() as work:
            out = Path(work)
            args = planar_sheet(out, 42)
            with patch.object(tifxyz_export, "plot_diagnostic_board", side_effect=OSError("board write failed")):
                with self.assertRaisesRegex(OSError, "board write failed"):
                    tifxyz_export.export_sheet_to_vc3d_tifxyz(**args)
            self.assertEqual(list(out.iterdir()), [])
            result = tifxyz_export.export_sheet_to_vc3d_tifxyz(**args)
            self.assertTrue(result["vc3d_verify"]["ok"])

    def test_odd_render_is_padded_to_a_multiple_of_the_stored_grid(self) -> None:
        with TemporaryDirectory() as work:
            # The 41 x 39 render is padded to twice the 21 x 20 stored grid.
            result = tifxyz_export.export_sheet_to_vc3d_tifxyz(**planar_sheet(Path(work), 42))
            self.assertTrue(result["vc3d_verify"]["ok"])
            stored = tifxyz.read(Path(result["tifxyz_dir"])).shape
            self.assertEqual(tuple(result["meta"]["render_grid"]["shape_yx"]), (2 * stored[0], 2 * stored[1]))

    def test_pinhole_fill_keeps_ambiguous_columns_masked(self) -> None:
        readable = np.ones((20, 20), dtype=bool)
        cls = np.ones((20, 20), dtype=np.uint8)
        readable[[5, 10], [5, 10]] = False
        cls[10, 10] = tifxyz_export.MF.CLS_CRUSHED_AMBIGUOUS_MASKED
        H_lo = np.zeros((20, 20), dtype=np.float32)
        _, _, kept, _, _, _ = tifxyz_export.sanitize_sheet_before_export(H_lo, H_lo + 5, readable, cls, H_lo)
        self.assertTrue(kept[5, 5])
        self.assertFalse(kept[10, 10])

    def test_failed_mesh_audit_is_not_published(self) -> None:
        with TemporaryDirectory() as work:
            out = Path(work)
            args = planar_sheet(out, 42)
            args.update(tifxyz_subsample=10, nthreads=2)
            flatten = tifxyz_export.aplatir_bijectif_low_distortion
            with patch.object(tifxyz_export, "aplatir_bijectif_low_distortion", wraps=flatten) as call:
                with self.assertRaisesRegex(ValueError, "failed the export audit"):
                    tifxyz_export.export_sheet_to_vc3d_tifxyz(**args)
            self.assertEqual(call.call_args.kwargs["nthreads"], 2)
            self.assertEqual(list(out.iterdir()), [])

    def test_nonfinite_stored_vertex_is_reported_after_the_reader_masks_it(self) -> None:
        with TemporaryDirectory() as work:
            path = Path(work) / "plane.tifxyz"
            row, col = np.mgrid[:12, :12].astype(np.float32)
            xyz = np.stack((col, row, np.ones_like(row)), axis=-1)
            audit = {"flipped_3d": 0, "flipped_triangles": 0, "overlap_pixels": 0}
            tifxyz.write(path, tifxyz.Surface(xyz, extra={"geometry_audit": audit}), mask=False)
            col[0, 0] = np.nan
            images.write_tiff(path / "x.tif", col)
            meta_path = path / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["sha256"] = {
                name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in ("x.tif", "y.tif", "z.tif")
            }
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            self.assertFalse(tifxyz.read(path).valid[0, 0])
            result = tifxyz_export.verify_tifxyz_dir(path)
            self.assertFalse(result["ok"])
            self.assertTrue(result["has_nan"])


if __name__ == "__main__":
    unittest.main()
