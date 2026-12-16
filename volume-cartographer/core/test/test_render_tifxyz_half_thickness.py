"""vc_render_tifxyz --half-thickness-clamp drops the samples beyond each pixel's half thickness.

Run with: python test_render_tifxyz_half_thickness.py /path/to/vc_render_tifxyz

A flat mesh at x = 60 whose normal points to +x, in a volume whose value is 2 * x, so a
sample's value says how far along the normal it lies: the max over a slab reads its
front edge.
"""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
try:
    import numpy as np, tifffile, imagecodecs  # noqa: F401  imagecodecs: the renderer writes LZW
except ImportError as error:
    print(f"SKIP: {error}")
    sys.exit(77)
RENDERER = str(Path(sys.argv.pop(1)).resolve())
STEP, N, X = 8, 11, 60


class HalfThicknessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.vol = t / "v.zarr"
        (cls.vol / "0").mkdir(parents=True)
        (cls.vol / ".zgroup").write_text('{"zarr_format": 2}')
        shape = (130, 130, 130)
        (cls.vol / "0" / ".zarray").write_text(json.dumps({
            "zarr_format": 2, "shape": list(shape), "chunks": list(shape), "dtype": "|u1", "compressor": None,
            "filters": None, "fill_value": 0, "order": "C", "dimension_separator": "."}))
        (cls.vol / "0" / "0.0.0").write_bytes(
            np.broadcast_to((2 * np.arange(130))[None, None, :], shape).astype(np.uint8).tobytes())
        cls.root = t

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def mesh(self, name, half_in, half_out):
        mesh = self.root / name
        mesh.mkdir()
        row, col = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
        # column direction +y, row direction +z: the normal (column x row) points to +x.
        for axis, v in (("x", np.full((N, N), X)), ("y", 20 + STEP * col), ("z", 20 + STEP * row)):
            tifffile.imwrite(mesh / f"{axis}.tif", v.astype(np.float32))
        tifffile.imwrite(mesh / "half_in.tif", np.full((N, N), half_in, np.float32))
        tifffile.imwrite(mesh / "half_out.tif", np.full((N, N), half_out, np.float32))
        (mesh / "meta.json").write_text(json.dumps(
            {"format": "tifxyz", "type": "seg", "uuid": name, "scale": [1 / STEP, 1 / STEP]}))
        return mesh

    def render(self, mesh, *args):
        out = self.root / f"out-{len(list(self.root.iterdir()))}"
        subprocess.run([RENDERER, "-v", str(self.vol), "-s", str(mesh), "-g", "0", "--scale", "1",
                        "--surface-interpolation", "linear", "--pyramid", "0", "--tif-output", str(out), *args],
                       check=True, capture_output=True)
        return [tifffile.imread(p).astype(int)[10:-10, 10:-10] for p in sorted(out.glob("*.tif"))]

    def assertUniform(self, image, value):
        self.assertEqual(int(image.min()), value)
        self.assertEqual(int(image.max()), value)

    def test_composite_max_reads_the_front_half_thickness(self):
        mesh = self.mesh("m1", 7.0, 4.0)
        composite = ["--composite-collapse", "--accum-type", "max", "--composite-start", "-20", "--composite-end", "20"]
        self.assertUniform(self.render(mesh, *composite)[0], 2 * (X + 20))
        # half_in (7) on the normal's side, half_out (4) on the other.
        self.assertUniform(self.render(mesh, *composite, "--half-thickness-clamp", "--half-in-direction", "normal")[0],
                           2 * (X + 7))
        self.assertUniform(self.render(mesh, *composite, "--half-thickness-clamp", "--half-in-direction", "opposite")[0],
                           2 * (X + 4))
        # Flipping the normals reverses the offsets, not the sides the half thicknesses measure.
        self.assertUniform(self.render(mesh, *composite, "--flip-normals", "--half-thickness-clamp",
                                       "--half-in-direction", "normal")[0], 2 * (X + 7))
        self.assertUniform(self.render(mesh, *composite, "--half-thickness-clamp", "--half-in-direction", "normal",
                                       "--half-thickness-scale", "0.5")[0], 2 * (X + 3))

    def test_unknown_half_thickness_keeps_the_fixed_slab(self):
        mesh = self.mesh("m2", -1.0, -1.0)
        composite = ["--composite-collapse", "--accum-type", "max", "--composite-start", "-20", "--composite-end", "20"]
        self.assertUniform(self.render(mesh, *composite, "--half-thickness-clamp", "--half-in-direction", "normal")[0],
                           2 * (X + 20))

    def test_accumulated_layers_drop_their_samples_beyond_the_slab(self):
        mesh = self.mesh("m3", 7.0, 4.0)
        # 41 layers at offsets -20..20, each the max of samples at +0, +0.25, +0.5, +0.75.
        layers = ["--num-slices", "41", "--slice-step", "1", "--accum", "0.25", "--accum-type", "max"]
        plain = self.render(mesh, *layers)
        clamped = self.render(mesh, *layers, "--half-thickness-clamp", "--half-in-direction", "normal")
        self.assertEqual(len(plain), 41)
        self.assertEqual(len(clamped), 41)
        for zi in range(41):
            offset = zi - 20
            if offset < -4 or offset > 7:
                self.assertUniform(clamped[zi], 0)
            elif offset == 7:  # only its first sample, at +7, is inside
                self.assertUniform(clamped[zi], 2 * (X + 7))
            else:
                np.testing.assert_array_equal(clamped[zi], plain[zi])


if __name__ == "__main__":
    unittest.main()
