import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from click.testing import CliRunner
from PIL import Image


SPIRAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SPIRAL_DIR))

import render_ink


class RenderInkPathTests(unittest.TestCase):
    def _invoke_render(self, array, extra_args=(), *, stale_outputs=False, render_failure=False,
                       windings=(1,)):
        meshes_dir = Path("meshes")
        for winding in windings:
            mesh = meshes_dir / f"w{winding:03d}_spliced"
            mesh.mkdir(parents=True, exist_ok=True)
            (mesh / "meta.json").write_text(json.dumps({"format": "tifxyz"}))
        commands = []

        def fake_build_full_concat(*_args):
            concat_path = Path("meshes/concat/w001-001")
            if stale_outputs:
                old_ink = concat_path / "ink"
                old_ink.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((4, 10), 200, dtype=np.uint8)).save(
                    old_ink / "stale.tif"
                )
            return "w001-001", str(concat_path), 10

        if stale_outputs:
            old_collect = meshes_dir / "ink"
            old_collect.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((4, 10), 200, dtype=np.uint8)).save(
                old_collect / "w001-001_flat.jpg"
            )
            Image.fromarray(np.full((4, 10), 200, dtype=np.uint8)).save(
                old_collect / "w001-001_flat.000.jpg"
            )

        def fake_run(cmd, **_kwargs):
            commands.append(cmd)
            if render_failure:
                raise subprocess.CalledProcessError(1, cmd)
            output_dir = Path(cmd[cmd.index("--tif-output") + 1])
            output_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array.astype(np.uint8)).save(output_dir / "slice.tif")

        with patch.object(render_ink, "read_step_and_voxel", return_value=(1, 1.0)), \
             patch.object(render_ink, "concat_meshes", return_value=(np.ones((4, 10, 3)), None)), \
             patch.object(render_ink, "save_tifxyz"), \
             patch.object(
                 render_ink,
                 "build_full_concat",
                 side_effect=fake_build_full_concat,
             ), \
             patch.object(
                 render_ink,
                 "lasagna_flatten",
                 side_effect=lambda *_args: (
                     Path("meshes/concat/w001-001").mkdir(parents=True, exist_ok=True)
                     or "meshes/concat/w001-001"
                 ),
             ), \
             patch.object(render_ink.subprocess, "run", side_effect=fake_run):
            result = CliRunner().invoke(
                render_ink.main,
                [
                    str(meshes_dir),
                    "--volume",
                    "ink.zarr",
                    "--no-full-scroll-trim",
                    *extra_args,
                ],
            )
        return result, commands, meshes_dir

    def test_cache_gb_rejects_non_positive_and_non_integer_values(self):
        for value in ("0", "-1", "1.5", "invalid"):
            with self.subTest(value=value), CliRunner().isolated_filesystem():
                result, commands, _ = self._invoke_render(
                    np.ones((4, 10), dtype=np.uint8), ("--cache-gb", value),
                )
                self.assertEqual(result.exit_code, 2)
                self.assertIn("Invalid value for '--cache-gb'", result.output)
                self.assertFalse(commands)

    def test_explicit_cache_gb_is_passed_to_every_strip(self):
        with CliRunner().isolated_filesystem(), \
             patch.object(render_ink, "usable_memory_bytes", side_effect=AssertionError):
            result, commands, _ = self._invoke_render(
                np.ones((4, 10), dtype=np.uint8),
                ("--strips", "--no-full-scroll", "--no-flatten", "-j", "2", "--cache-gb", "3"),
                windings=(1, 19),
            )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual([cmd[cmd.index("--cache-gb") + 1] for cmd in commands], ["3", "3"])

    def test_auto_cache_divides_default_by_actual_concurrency(self):
        args = ("--strips", "--no-full-scroll", "--no-flatten", "-j", "7")
        for memory, expected in ((14, "3"), (64, "8"), (0, "8")):
            with self.subTest(memory=memory), CliRunner().isolated_filesystem(), \
                 patch.object(render_ink, "usable_memory_bytes", return_value=memory * (1 << 30)):
                result, commands, _ = self._invoke_render(
                    np.ones((4, 10), dtype=np.uint8), args, windings=(1, 19),
                )
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIn(f"{expected} GiB per worker across 2 concurrent", result.output)
                self.assertEqual([cmd[cmd.index("--cache-gb") + 1] for cmd in commands],
                                 [expected, expected])

    def test_single_render_keeps_the_native_cache_default(self):
        flags = ("--strips", "--no-full-scroll", "--no-flatten")
        for workers, windings in (("1", (1, 19)), ("7", (1,))):
            with self.subTest(workers=workers), CliRunner().isolated_filesystem(), \
                 patch.object(render_ink, "usable_memory_bytes", side_effect=AssertionError):
                result, commands, _ = self._invoke_render(
                    np.ones((4, 10), dtype=np.uint8), (*flags, "-j", workers), windings=windings,
                )
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(len(commands), len(windings))
                self.assertTrue(all("--cache-gb" not in cmd for cmd in commands))

    def test_low_memory_falls_back_to_one_renderer(self):
        with CliRunner().isolated_filesystem(), \
             patch.object(render_ink, "usable_memory_bytes", return_value=3 << 30), \
             patch.object(render_ink, "ThreadPoolExecutor", wraps=render_ink.ThreadPoolExecutor) as pool:
            result, commands, _ = self._invoke_render(
                np.ones((4, 10), dtype=np.uint8),
                ("--strips", "--no-full-scroll", "--no-flatten", "-j", "2"), windings=(1, 19),
            )
        self.assertEqual(result.exit_code, 0, result.output)
        pool.assert_called_once_with(max_workers=1)
        self.assertEqual(len(commands), 2)
        self.assertTrue(all("--cache-gb" not in cmd for cmd in commands))

    def test_auto_cache_reduces_concurrency_to_keep_the_minimum_within_budget(self):
        with CliRunner().isolated_filesystem(), \
             patch.object(render_ink, "usable_memory_bytes", return_value=6 << 30), \
             patch.object(render_ink, "ThreadPoolExecutor", wraps=render_ink.ThreadPoolExecutor) as pool:
            result, commands, _ = self._invoke_render(
                np.ones((4, 10), dtype=np.uint8),
                ("--strips", "--no-full-scroll", "--no-flatten", "-j", "7"),
                windings=(1, 19, 29, 37, 44),
            )
        self.assertEqual(result.exit_code, 0, result.output)
        pool.assert_called_once_with(max_workers=3)
        self.assertEqual([cmd[cmd.index("--cache-gb") + 1] for cmd in commands], ["1"] * 5)

    def test_cgroup_limits_include_v1_v2_mount_ancestors(self):
        with CliRunner().isolated_filesystem():
            path = Path.cwd()
            v1, v2 = path / "controller", path / "mounted subtree"
            (v1 / "job").mkdir(parents=True)
            (v2 / "job").mkdir(parents=True)
            (v1 / "job/memory.limit_in_bytes").write_text(str(9223372036854771712))
            (v1 / "memory.limit_in_bytes").write_text(str(6 << 30))
            (v2 / "job/memory.max").write_text("max")
            (v2 / "memory.max").write_text(str(4 << 30))
            (path / "cgroup").write_text("0::/container/job\n5:memory:/job\n")
            escaped_v1, escaped_v2 = (str(p).replace(" ", r"\040") for p in (v1, v2))
            (path / "mountinfo").write_text(
                f"1 0 0:1 / {escaped_v1} rw - cgroup cgroup rw,memory\n"
                f"2 0 0:2 /container {escaped_v2} rw - cgroup2 cgroup rw\n"
            )
            limits = set(render_ink.linux_cgroup_memory_limits(path))
            self.assertTrue({4 << 30, 6 << 30}.issubset(limits))
            self.assertNotIn(9223372036854771712, limits)

    def test_default_lasagna_dir_is_sibling_of_spiral_fitting(self):
        script = Path("/checkout/spiral-fitting/render_ink.py")

        actual = Path(render_ink.default_lasagna_dir(script))

        self.assertEqual(actual, Path("/checkout/lasagna"))

    def test_failed_full_scroll_flatten_fails_when_no_strips_are_rendered(self):
        with CliRunner().isolated_filesystem():
            meshes_dir = Path("meshes")
            mesh = meshes_dir / "w001_spliced"
            mesh.mkdir(parents=True)
            (mesh / "meta.json").write_text(json.dumps({"format": "tifxyz"}))

            original_read = render_ink.read_step_and_voxel
            original_build = render_ink.build_full_concat
            original_flatten = render_ink.lasagna_flatten
            try:
                render_ink.read_step_and_voxel = lambda _path: (1, 1.0)
                render_ink.build_full_concat = lambda *_args: (
                    "w001-001", "meshes/concat/w001-001", 10)

                def fail_flatten(*_args):
                    raise subprocess.CalledProcessError(1, ["lasagna"])

                render_ink.lasagna_flatten = fail_flatten
                result = CliRunner().invoke(render_ink.main, [
                    str(meshes_dir), "--volume", "ink.zarr",
                ])
            finally:
                render_ink.read_step_and_voxel = original_read
                render_ink.build_full_concat = original_build
                render_ink.lasagna_flatten = original_flatten

        self.assertEqual(result.exit_code, 1)
        self.assertIn("render produced no ink strip images", result.output)

    def test_all_zero_strip_fails_without_writing_jpg(self):
        with CliRunner().isolated_filesystem():
            result, commands, meshes_dir = self._invoke_render(
                np.zeros((4, 10), dtype=np.uint8),
                ("--scale-segmentation", "4"),
            )
            self.assertEqual(result.exit_code, 1)
            self.assertIn("rendered entirely zero", result.output)
            self.assertIn("w001-001_flat", result.output)
            self.assertIn("--scale-segmentation", result.output)
            self.assertIn(["--scale-segmentation", "4.0"], [
                commands[0][i:i + 2] for i in range(len(commands[0]) - 1)
            ])
            self.assertFalse((meshes_dir / "ink" / "w001-001_flat.jpg").exists())

    def test_empty_rerender_cannot_pass_from_stale_tifs_or_leave_old_jpg(self):
        with CliRunner().isolated_filesystem():
            result, _commands, meshes_dir = self._invoke_render(
                np.zeros((4, 10), dtype=np.uint8),
                stale_outputs=True,
            )
            self.assertEqual(result.exit_code, 1)
            self.assertIn("rendered entirely zero", result.output)
            self.assertFalse(
                (meshes_dir / "concat" / "w001-001" / "ink" / "stale.tif").exists()
            )
            self.assertFalse((meshes_dir / "ink" / "w001-001_flat.jpg").exists())
            self.assertFalse((meshes_dir / "ink" / "w001-001_flat.000.jpg").exists())

    def test_successful_render_replaces_stale_tiles_with_current_width(self):
        with CliRunner().isolated_filesystem():
            result, _commands, meshes_dir = self._invoke_render(
                np.full((4, 10), 200, dtype=np.uint8),
                ("--max-strip-width", "4"),
                stale_outputs=True,
            )
            self.assertEqual(result.exit_code, 0)
            output_dir = meshes_dir / "ink"
            self.assertFalse((output_dir / "w001-001_flat.jpg").exists())
            self.assertTrue((output_dir / "w001-001_flat.000.jpg").exists())
            self.assertTrue((output_dir / "w001-001_flat.001.jpg").exists())
            self.assertTrue((output_dir / "w001-001_flat.002.jpg").exists())
            self.assertFalse((output_dir / "w001-001_flat.003.jpg").exists())

    def test_failed_renderer_preserves_previous_tifs_and_jpgs(self):
        with CliRunner().isolated_filesystem():
            result, _commands, meshes_dir = self._invoke_render(
                np.zeros((4, 10), dtype=np.uint8),
                stale_outputs=True,
                render_failure=True,
            )
            self.assertNotEqual(result.exit_code, 0)
            self.assertTrue(
                (meshes_dir / "concat" / "w001-001" / "ink" / "stale.tif").exists()
            )
            self.assertTrue((meshes_dir / "ink" / "w001-001_flat.jpg").exists())
            self.assertTrue((meshes_dir / "ink" / "w001-001_flat.000.jpg").exists())

    def test_no_fail_on_empty_writes_black_jpg_with_warning(self):
        with CliRunner().isolated_filesystem():
            result, _commands, meshes_dir = self._invoke_render(
                np.zeros((4, 10), dtype=np.uint8),
                ("--no-fail-on-empty",),
            )
            self.assertEqual(result.exit_code, 0)
            self.assertIn("WARNING rendered strip is entirely zero", result.output)
            self.assertTrue((meshes_dir / "ink" / "w001-001_flat.jpg").exists())

    def test_sparse_nonzero_strip_still_writes_jpg(self):
        array = np.zeros((4, 10), dtype=np.uint8)
        array[0, 0] = 200
        with CliRunner().isolated_filesystem():
            result, _commands, meshes_dir = self._invoke_render(array)
            self.assertEqual(result.exit_code, 0)
            self.assertIn("p95=0.0", result.output)
            self.assertTrue((meshes_dir / "ink" / "w001-001_flat.jpg").exists())

    def test_scale_segmentation_passthrough_and_default_omission(self):
        with CliRunner().isolated_filesystem():
            result, commands, _meshes_dir = self._invoke_render(
                np.full((4, 10), 200, dtype=np.uint8),
                ("--scale-segmentation", "4"),
            )
            self.assertEqual(result.exit_code, 0)
            self.assertIn(["--scale-segmentation", "4.0"], [
                commands[0][i:i + 2] for i in range(len(commands[0]) - 1)
            ])
            result, commands, _meshes_dir = self._invoke_render(
                np.full((4, 10), 200, dtype=np.uint8),
            )
            self.assertEqual(result.exit_code, 0)
            self.assertNotIn("--scale-segmentation", commands[0])

    def test_max_composite_by_bands_matches_whole_slices(self):
        rng = np.random.default_rng(0)
        for dtype in (np.uint8, np.uint16):
            slices = [rng.integers(0, 60000, size=(9, 3)).astype(dtype) for _ in range(3)]
            with CliRunner().isolated_filesystem():
                paths = []
                for i, array in enumerate(slices):
                    Image.fromarray(array).save(f"{i:02d}.tif")
                    paths.append(f"{i:02d}.tif")
                with patch.object(render_ink, "BLOCK_PIXELS", 7):
                    composite = render_ink.max_composite(paths)
            self.assertEqual(composite.dtype, dtype)
            np.testing.assert_array_equal(composite, np.maximum.reduce(slices))

    def test_scale_to_uint8_matches_float_normalisation(self):
        rng = np.random.default_rng(0)
        strips = [
            rng.integers(0, 256, size=(37, 41)).astype(np.uint8),
            rng.integers(0, 65536, size=(37, 41)).astype(np.uint16),
            np.where(rng.random((37, 41)) < 0.03, 200, 0).astype(np.uint16),  # p95 == 0
            np.arange(20, dtype=np.uint8).reshape(4, 5),  # p95 between two values
        ]
        with patch.object(render_ink, "BLOCK_PIXELS", 7):
            for comp in strips:
                strip = comp.astype(np.float32)
                p95 = np.percentile(strip, 95)
                strip = np.clip(strip / p95, 0, 1) * 255 if p95 > 0 else strip
                strip8, actual_p95 = render_ink.scale_to_uint8(comp)
                np.testing.assert_array_equal(strip8, strip.astype(np.uint8))
                self.assertEqual(actual_p95.tobytes(), p95.tobytes())


    def test_histogram_p95_regression(self):
        rng = np.random.default_rng(123)
        arrays = [
            np.arange(20, dtype=np.uint8).reshape(4, 5),
            np.zeros((37, 41), dtype=np.uint8),
            rng.integers(0, 256, (101, 107), dtype=np.uint8),
            rng.integers(0, 65536, (101, 107), dtype=np.uint16),
            np.full((37, 41), 200, dtype=np.uint16),
        ]

        for comp in arrays:
            reference = np.percentile(
                comp.astype(np.float32), 95
            )
            actual = render_ink.histogram_p95(comp)
            self.assertEqual(actual.tobytes(), reference.tobytes())

        n = 16777218
        boundary = int((n - 1) * 0.95)

        for delta in (-1, 0, 1):
            comp = np.full(n, 200, dtype=np.uint8)
            comp[:boundary + delta] = 0

            reference = np.percentile(
                comp.astype(np.float32), 95
            )
            actual = render_ink.histogram_p95(comp)
            self.assertEqual(actual.tobytes(), reference.tobytes())

        # A float32 rank would reach a 167 here and force a float copy.
        comp = np.full((6027, 6514), 168, dtype=np.uint8)
        comp.reshape(-1)[:37296883] = 167
        render_ink.percentile_scalar_type()
        with patch.object(np, "percentile", side_effect=AssertionError):
            self.assertEqual(render_ink.histogram_p95(comp), 168)



    def test_histogram_p95_compatibility_matrix(self):
        rng = np.random.default_rng(42)
        for dtype in (np.uint8, np.uint16):
            maximum = np.iinfo(dtype).max
            for n in (1, 2, 3, 19, 20, 21, 99, 100, 101, 1000,
                      65537, 262145, 1000000, 16777217):
                for kind in range(4):
                    with self.subTest(dtype=dtype, n=n, kind=kind):
                        if kind == 0:
                            comp = rng.integers(0, maximum + 1, n, dtype=dtype)
                        elif kind == 1:
                            comp = np.full(n, 17, dtype=dtype)
                        elif kind == 2:
                            comp = np.zeros(n, dtype=dtype)
                            comp[int(n * .95):] = maximum
                        else:
                            comp = rng.integers(0, 10, n, dtype=dtype)[::2]
                        reference = np.percentile(comp.astype(np.float32), 95)
                        actual = render_ink.histogram_p95(comp)
                        self.assertEqual(np.asarray(actual).dtype,
                                         np.asarray(reference).dtype)
                        self.assertEqual(actual.tobytes(), reference.tobytes())


if __name__ == "__main__":
    unittest.main()
