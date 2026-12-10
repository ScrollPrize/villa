"""Native voxel layout, resident interpolation and CLI output transactions."""
import functools
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import map_coordinates
from vc_reader.reader import create_group

from vesuvius_lasagna import unroll_zarr_to_tifxyz as cli
from vesuvius_lasagna import volume_sampler
from vesuvius_lasagna.ome_zarr_http import read_native_crop


class QuietFileHandler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass


def make_pyramid(path, data, axes=("z", "y", "x"), scale=None, unit=None):
    # The first declared level is intentionally not named "0". Distinct axes
    # and values make a swapped crop or an accidentally coarser level visible.
    axes = [{"name": a, "type": "space"} for a in axes]
    if unit is not None:
        for axis in axes:
            axis["unit"] = unit
    finest = {"path": "native"}
    if scale is not None:
        finest["coordinateTransformations"] = [{"type": "scale", "scale": scale}]
    attrs = {"multiscales": [{"version": "0.4", "axes": axes,
                              "datasets": [finest, {"path": "reduced"}]}]}
    group = create_group(path, attrs=attrs)
    for name, array in (("native", data), ("reduced", data[::2, ::2, ::2])):
        writer = group.create_array(name, shape=array.shape, chunks=(3, 4, 5), dtype=array.dtype)
        writer[:] = array


def crop(location, box, **kwargs):
    return read_native_crop(str(location), box, threads=2, connections=2,
                            cache_dir=kwargs.pop("cache_dir", None), **kwargs)


class VolumeInputTests(unittest.TestCase):

    def test_signed_store_location_stays_out_of_reports_and_read_errors(self):
        location = "https://viewer:example@example.invalid/private-store?signature=value"
        with TemporaryDirectory() as work:
            args = cli.build_parser().parse_args(["--zarr-url", location, "--box", "0,4,0,4,0,4",
                                                  "--normal", "0,1,0", "--out-dir", str(Path(work) / "run")])
            with patch.object(cli, "read_native_crop", side_effect=ValueError(location)):
                with self.assertRaisesRegex(ValueError, "example.invalid") as caught:
                    cli.run_unroll(args)
            self.assertNotIn("signature", str(caught.exception))
            self.assertNotIn("viewer", str(caught.exception))
            empty = np.empty((0, 4, 4))
            stitching = dict.fromkeys(("G_lo", "G_hi", "G_cls", "G_marge", "G_lisible"), empty)
            stitching.update(global_sheet_ids=[], v_min=0, u_min=0)
            crop = (np.zeros((4, 4, 4), dtype=np.uint8), np.zeros(3), (4, 4, 4), 9.362)
            with patch.object(cli, "read_native_crop", return_value=crop) as read, \
                    patch.object(cli.CT, "adaptive_curvature_tiling", return_value=([], stitching, {})):
                summary = cli.run_unroll(args)
            self.assertEqual(read.call_args.args[0], location)
            self.assertEqual(summary["source"], "https://example.invalid/[redacted] box=[0:4,0:4,0:4]")

    def test_native_pyramid_crop_layout_spacing_and_bounds(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "ramp.zarr"
            data = np.arange(6 * 9 * 13, dtype=np.uint8).reshape(6, 9, 13)
            make_pyramid(path, data)
            (path / "meta.json").write_text(json.dumps({"voxelsize": 4.5}))
            box = (1, 5, 2, 8, 3, 11)
            vol, origin, shape, spacing = crop(path, box, voxel_um=None)
            np.testing.assert_array_equal(vol, data[1:5, 2:8, 3:11])
            np.testing.assert_array_equal(origin, [3, 2, 1])
            self.assertEqual(shape, data.shape)
            self.assertEqual(spacing, 4.5)
            for invalid in [(0, 7, 0, 3, 0, 5), (1, 1, 0, 3, 0, 5), (1, 2, 3, 4)]:
                with self.subTest(box=invalid), self.assertRaises(ValueError):
                    crop(path, invalid, voxel_um=None)

            missing = Path(work) / "unsized.zarr"
            make_pyramid(missing, data)
            with self.assertRaisesRegex(ValueError, "voxel size"):
                crop(missing, box, voxel_um=None)
            wrong = Path(work) / "transposed.zarr"
            make_pyramid(wrong, data, axes=("x", "y", "z"))
            with self.assertRaisesRegex(ValueError, "ZYX spatial axes"):
                crop(wrong, box, voxel_um=4.5)

    def test_native_ngff_voxel_size_and_anisotropy(self):
        with TemporaryDirectory() as work:
            data = np.zeros((5, 6, 7), np.uint8)
            box = (1, 4, 2, 5, 3, 6)
            isotropic = Path(work) / "physical.zarr"
            make_pyramid(isotropic, data, scale=[7500, 7500, 7500], unit="nanometer")
            self.assertEqual(crop(isotropic, box, voxel_um=None)[3], 7.5)
            anisotropic = Path(work) / "anisotropic.zarr"
            make_pyramid(anisotropic, data, scale=[2, 1, 1], unit="micrometer")
            with self.assertRaisesRegex(ValueError, "isotropic native"):
                crop(anisotropic, box, voxel_um=1)

    def test_two_http_stores_with_the_same_basename_share_a_cache_safely(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            arrays = {"first": 17, "second": 83}
            for name, value in arrays.items():
                make_pyramid(root / name / "scan.zarr", np.full((6, 9, 13), value, np.uint8))
            handler = functools.partial(QuietFileHandler, directory=root)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
                worker.start()
                try:
                    for name in ("first", "second", "first"):
                        location = f"http://127.0.0.1:{server.server_port}/{name}/scan.zarr"
                        vol, *_ = crop(location, (1, 5, 2, 8, 3, 11), voxel_um=4.5,
                                       cache_dir=root / "cache")
                        np.testing.assert_array_equal(vol, np.full((4, 6, 8), arrays[name], np.uint8))
                finally:
                    server.shutdown()
                    worker.join()

    def test_npz_requires_voxel_size_and_keeps_unknown_base_shape(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "crop.npz"
            data = np.zeros((3, 5, 7), np.uint8)
            origin = [14, 8, 6]
            np.savez(path, V=data, origine_xyz=origin)
            with self.assertRaisesRegex(ValueError, "voxel_um"):
                cli._read_npz(path, None)
            vol, xyz, shape, spacing = cli._read_npz(path, 3.75)
            np.testing.assert_array_equal(vol, data)
            np.testing.assert_array_equal(xyz, origin)
            self.assertIsNone(shape)
            self.assertEqual(spacing, 3.75)
            np.savez(path, V=data, origine_xyz=origin, base_shape_zyx=[9, 13, 21], voxel_um=7.25)
            self.assertEqual(cli._read_npz(path, None)[2:], ((9, 13, 21), 7.25))
            np.savez(path, V=data, origine_xyz=origin, base_shape_zyx=[9, 13, 20], voxel_um=7.25)
            with self.assertRaisesRegex(ValueError, "extend beyond"):
                cli._read_npz(path, None)
            np.savez(path, V=data.astype(np.uint16), origine_xyz=origin)
            with self.assertRaisesRegex(ValueError, "uint8"):
                cli._read_npz(path, 7.25)

    def test_resident_windows_match_border_sampling_and_zero_slab_exterior(self):
        shape = (21, 17, 26)
        rng = np.random.default_rng(42)
        vol = rng.integers(0, 256, shape, dtype=np.uint8)
        points = rng.uniform(-5, np.asarray(shape[::-1]) + 4, size=(5000, 3)).astype(np.float32)
        points[:4] = [[0, 0, 0], np.asarray(shape[::-1]) - 1, [7.25, 8.5, 9.75], [-2, 12, 9]]
        sampler = volume_sampler.VolumeSampler("cpp_cpu", chunk_points=3000)
        with patch.object(volume_sampler, "_MAX_WINDOW_VOXELS", 512):
            actual = sampler.interp(vol, points)
        ref = map_coordinates(vol, points[:, ::-1].T, order=1, mode="nearest", output=np.float32)
        np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-4)
        slab, stats = sampler.extract_slab(np.zeros(3), np.eye(3), vol, np.zeros(3), half_width=2, half_depth=1)
        expected = np.zeros((5, 3, 5), np.uint8)
        expected[2:, 1:, 2:] = vol[:2, :3, :3].transpose(1, 0, 2)
        np.testing.assert_array_equal(slab, expected)
        self.assertEqual(stats["oob_fraction"], round(1 - 18 / 75, 4))

    def test_partial_export_rolls_back_retry_publishes_all_and_collision_preserves_run(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            npz = root / "input.npz"
            np.savez(npz, V=np.zeros((4, 5, 6), np.uint8), origine_xyz=[0, 0, 0], voxel_um=3)
            target = root / "result"
            target.mkdir()
            args = cli.build_parser().parse_args(["--vol-npz", str(npz), "--out-dir", str(target),
                                                  "--normal", "0,1,0", "--min-pixels", "1"])
            field = np.ones((2, 4, 4), dtype=np.uint8)
            result = dict.fromkeys(("G_lo", "G_hi", "G_cls", "G_marge", "G_lisible"), field)
            result.update(global_sheet_ids=[1, 2], v_min=0, u_min=0)

            def export_fixture(*, out_dir, sheet_name, **kwargs):
                sheet = out_dir / f"{sheet_name}.tifxyz"
                sheet.mkdir()
                board = out_dir / f"{sheet_name}_diagnostic_board.png"
                board.write_bytes(b"fixture")
                return {"tifxyz_dir": str(sheet), "board_png": str(board), "vc3d_verify": {"ok": True}}

            def interrupt_second_sheet(**kwargs):
                exported = export_fixture(**kwargs)
                if kwargs["sheet_name"].endswith("N+2"):
                    raise RuntimeError("interrupted export")
                return exported

            with patch.object(cli.CT, "adaptive_curvature_tiling", return_value=([1], result, {})):
                with patch.object(cli.TE, "export_sheet_to_vc3d_tifxyz", side_effect=interrupt_second_sheet), \
                        self.assertRaisesRegex(RuntimeError, "interrupted export"):
                    cli.run_unroll(args)
                self.assertEqual(list(target.iterdir()), [])
                self.assertEqual(list(root.glob("result.partial-*")), [])
                with patch.object(cli.TE, "export_sheet_to_vc3d_tifxyz", side_effect=export_fixture):
                    summary = cli.run_unroll(args)
            self.assertEqual(summary["sheets_exported"], 2)
            summary_file = target / "scroll_unroll_summary.json"
            original = summary_file.read_bytes()
            self.assertEqual(summary, json.loads(original))
            for item in summary["exports"]:
                self.assertTrue(Path(item["tifxyz_dir"]).is_dir())
                self.assertTrue(Path(item["board_png"]).is_file())
            args.vol_npz = str(root / "absent.npz")
            with self.assertRaises(FileExistsError):
                cli.run_unroll(args)
            self.assertEqual(summary_file.read_bytes(), original)

    def test_bad_output_name_is_rejected_before_io(self):
        for name in ("", ".", "..", "a/b", r"a\b", "a\x00b"):
            with self.subTest(name=name):
                args = cli.build_parser().parse_args(["--vol-npz", "missing.npz", "--name", name])
                with self.assertRaisesRegex(ValueError, "--name"):
                    cli.run_unroll(args)
