"""The layers of vc_render_tifxyz bend smoothly across grid cells, and --auto-flip-normals turns them toward the scroll centre. Run with: python test_render_tifxyz_normals.py /path/to/vc_render_tifxyz"""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
try:
    import numpy as np, tifffile, imagecodecs  # noqa: F401  imagecodecs: the renderer writes LZW
except ImportError as error:
    print(f"SKIP: {error}")
    sys.exit(77)
RENDERER = str(Path(sys.argv.pop(1)).resolve())
STEP, N, R = 8, 11, 150.0

class NormalsTest(unittest.TestCase):
    def test_layer_has_no_kink_at_cell_edges(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); mesh = t / "m.tifxyz"; mesh.mkdir()
            y, z = [(a - (N - 1) / 2) * STEP for a in np.meshgrid(np.arange(N), np.arange(N), indexing="ij")]
            for name, v in (("x", np.sqrt(R * R - y * y - z * z)), ("y", y + 60), ("z", z + 60)):
                tifffile.imwrite(mesh / f"{name}.tif", v.astype(np.float32))
            (mesh / "meta.json").write_text(json.dumps({"format": "tifxyz", "type": "seg", "uuid": "s", "scale": [1 / STEP, 1 / STEP]}))
            vol = t / "v.zarr"; (vol / "0").mkdir(parents=True); (vol / ".zgroup").write_text('{"zarr_format": 2}')
            shape = (130, 130, 260)  # the value is 2 * (z + 60): it reads the z coordinate of the layer
            (vol / "0" / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": list(shape), "chunks": list(shape), "dtype": "|u1", "compressor": None, "filters": None, "fill_value": 0, "order": "C", "dimension_separator": "."}))
            (vol / "0" / "0.0.0").write_bytes(np.broadcast_to((2 * np.arange(130))[:, None, None], shape).astype(np.uint8).tobytes())
            subprocess.run([RENDERER, "-v", str(vol), "-s", str(mesh), "-g", "0", "--scale", "1", "--num-slices", "3", "--slice-step", "60", "--surface-interpolation", "linear", "--pyramid", "0", "--tif-output", str(t / "o")], check=True, capture_output=True)
            layer = tifffile.imread(t / "o" / "00.tif").astype(float)[20:-20, 20:-20]
            kink = np.abs(np.diff(layer, 2, axis=1).mean(axis=0)).max()  # mean over rows of the second difference along the columns
        self.assertLess(kink, 3.0, "kink of the offset layer at a cell edge, grey levels")

    def test_auto_flip_rejects_tilted_plane_and_shallow_bend(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); mesh = t / "plane.tifxyz"; mesh.mkdir()
            r, c = np.mgrid[:21, :21]
            (mesh / "meta.json").write_text(json.dumps({"format": "tifxyz", "type": "seg", "uuid": "plane", "scale": [1 / STEP, 1 / STEP]}))
            vol = t / "v.zarr"; (vol / "0").mkdir(parents=True); (vol / ".zgroup").write_text('{"zarr_format": 2}')
            (vol / "0" / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": [192]*3, "chunks": [64]*3, "dtype": "|u1", "compressor": None, "filters": None, "fill_value": 0, "order": "C", "dimension_separator": "."}))
            for bend in (0, -0.1):
                x = 100 + 2*r + bend*(c - 10)**2
                for name, v in (("x", x), ("y", 8 + STEP*c), ("z", 8 + STEP*r)):
                    masked = np.where(abs(c - 10) <= r / 2, v, -1)
                    tifffile.imwrite(mesh / f"{name}.tif", masked.astype(np.float32))
                for mode in ("linear", "bicubic"):
                    out = t / f"{mode}-{bend}"
                    result = subprocess.run([RENDERER, "-v", vol, "-s", mesh, "-g", "0", "--scale", "1", "--num-slices", "3",
                                             "--surface-interpolation", mode, "--auto-flip-normals", "--tif-output", out],
                                            text=True, capture_output=True)
                    self.assertEqual(result.returncode, 1)
                    self.assertIn("--auto-flip-normals cannot tell", result.stderr)
                    self.assertFalse(any(out.glob("*.tif")))

    def test_auto_flip_normals_turns_layers_toward_the_centre(self):
        # A sheet bent around the z axis (centre x = y = 150, radius 100) stored in both grid orientations. Each voxel
        # holds its distance from that axis, so a layer's mean grey level is its radius.
        radius, angles, heights = 100.0, np.arange(-13, 14) * STEP / 100.0, np.arange(1, 8) * STEP
        means = {}
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); vol = t / "v.zarr"; (vol / "0").mkdir(parents=True); (vol / ".zgroup").write_text('{"zarr_format": 2}')
            shape = (64, 300, 300)
            (vol / "0" / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": list(shape), "chunks": list(shape), "dtype": "|u1", "compressor": None, "filters": None, "fill_value": 0, "order": "C", "dimension_separator": "."}))
            distance = np.hypot(*np.meshgrid(np.arange(300) - 150.0, np.arange(300) - 150.0, indexing="ij"))
            (vol / "0" / "0.0.0").write_bytes(np.broadcast_to(np.minimum(distance, 255).astype(np.uint8), shape).tobytes())
            a, z = np.meshgrid(angles, heights)  # rows run along z, columns around the axis
            for grid, columns in (("counter-clockwise", slice(None)), ("clockwise", slice(None, None, -1))):
                mesh = t / f"{grid}.tifxyz"; mesh.mkdir()
                for name, v in (("x", 150 + radius * np.cos(a)), ("y", 150 + radius * np.sin(a)), ("z", z)):
                    tifffile.imwrite(mesh / f"{name}.tif", v[:, columns].astype(np.float32))
                (mesh / "meta.json").write_text(json.dumps({"format": "tifxyz", "type": "seg", "uuid": grid, "scale": [1 / STEP, 1 / STEP]}))
                for mode, flags in (("as stored", []), ("auto", ["--auto-flip-normals"])):
                    out = t / f"{grid} {mode}"
                    subprocess.run([RENDERER, "-v", str(vol), "-s", str(mesh), "-g", "0", "--scale", "1", "--num-slices", "3", "--slice-step", "20", "--surface-interpolation", "linear", "--pyramid", "0", "--tif-output", str(out)] + flags, check=True, capture_output=True)
                    means[grid, mode] = [tifffile.imread(out / f"{i:02d}.tif").astype(float)[STEP:-STEP, STEP:-STEP].mean() for i in (0, 2)]
        # As stored, the two grids' layer stacks run in opposite directions ...
        self.assertNotEqual(np.argmin(means["counter-clockwise", "as stored"]), np.argmin(means["clockwise", "as stored"]))
        # ... and --auto-flip-normals turns both toward the centre: layer 0 at radius 120, layer 2 at radius 80.
        for grid in ("counter-clockwise", "clockwise"):
            outer, inner = means[grid, "auto"]
            self.assertGreater(outer - inner, 30, f"{grid}: layer 0 reads radius {outer:.0f}, layer 2 radius {inner:.0f}")

    def test_auto_flip_needs_enough_geometry_and_one_orientation(self):
        # Arcs of one cylinder (centre x = y = 150, radius 100) in a 4-voxel grid, read against a volume whose voxels
        # hold their distance from that axis, so a layer's mean grey level is its radius.
        step, radius = 4, 100.0
        arc, heights = np.arange(-20, 21) * step / radius, np.arange(1, 15) * step
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); vol = t / "v.zarr"; (vol / "0").mkdir(parents=True); (vol / ".zgroup").write_text('{"zarr_format": 2}')
            shape = (64, 300, 300)
            (vol / "0" / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": list(shape), "chunks": list(shape), "dtype": "|u1", "compressor": None, "filters": None, "fill_value": 0, "order": "C", "dimension_separator": "."}))
            distance = np.hypot(*np.meshgrid(np.arange(300) - 150.0, np.arange(300) - 150.0, indexing="ij"))
            (vol / "0" / "0.0.0").write_bytes(np.broadcast_to(np.minimum(distance, 255).astype(np.uint8), shape).tobytes())

            def mesh(name, angles, rows=heights):
                a, z = np.meshgrid(angles, rows)
                m = t / f"{name}.tifxyz"; m.mkdir()
                for axis, v in (("x", 150 + radius * np.cos(a)), ("y", 150 + radius * np.sin(a)), ("z", z)):
                    tifffile.imwrite(m / f"{axis}.tif", np.where(np.isfinite(a), v, -1).astype(np.float32))
                (m / "meta.json").write_text(json.dumps({"format": "tifxyz", "type": "seg", "uuid": name, "scale": [1 / step, 1 / step]}))
                return m

            def render(m, out, *args):
                return subprocess.run([RENDERER, "-v", str(vol), "-s", str(m), "-g", "0", "--num-slices", "3", "--slice-step", "20", "--surface-interpolation", "linear", "--pyramid", "0", "--tif-output", str(out), "--auto-flip-normals", *args], text=True, capture_output=True)

            def refused(result, out):
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("--auto-flip-normals cannot tell", result.stderr)
                self.assertFalse(any(out.glob("*.tif")))

            # A crop that ends at the grid's last row and column votes with its own cells and turns its layers inward.
            out = t / "crop"
            result = render(mesh("arc", arc), out, "--scale", "1", "--crop-x", "80", "--crop-y", "0", "--crop-width", "84", "--crop-height", "56")
            self.assertEqual(result.returncode, 0, result.stderr)
            outer, inner = [tifffile.imread(out / f"{i:02d}.tif").astype(float) for i in (0, 2)]
            inside = (outer > 0) & (inner > 0)
            self.assertGreater(outer[inside].mean() - inner[inside].mean(), 30)
            # 81 cells are too little geometry, however finely they are rendered.
            refused(render(mesh("piece", arc[:10], heights[:10]), t / "piece", "--scale", "4"), t / "piece")
            # Halves facing opposite ways: neither the whole mesh nor a crop of one half can be trusted.
            halves = mesh("halves", np.concatenate([arc, np.full(3, np.nan), np.pi + arc[::-1]]))
            refused(render(halves, t / "whole", "--scale", "1"), t / "whole")
            refused(render(halves, t / "half", "--scale", "1", "--crop-x", "0", "--crop-y", "0", "--crop-width", "160", "--crop-height", "56"), t / "half")

if __name__ == "__main__":
    unittest.main()
