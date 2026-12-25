import unittest
from pathlib import Path
import json
import gzip
import tempfile
import numpy as np
from growpatch_retrace.volume import volume, nrrd
from growpatch_retrace import mesh
from growpatch_retrace.cli import execute, parser
from examples.contact import sample, ORIGIN

try:
    import numcodecs
except ImportError:
    numcodecs = None


class IO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)


class SourceTest(IO):
    def setUp(self):
        super().setUp()
        self.a = (np.arange(40 * 44 * 48, dtype="u2") * 257).reshape(40, 44, 48)
        self.crop = (1, 2, 3, 37, 40, 36)
        self.expect = self.a[1:37, 2:40, 3:36]

    def test_npy_box(self):
        f = self.path / "v.npy"
        np.save(f, self.a.astype(">u2"))
        a, p = volume(f, self.crop, [10, 20, 30])
        np.testing.assert_array_equal(a, self.expect)
        self.assertTrue(a.dtype.isnative)
        self.assertEqual(p, (13, 22, 31))
        for box in (
            (1, 2, 3, 37, 40, 50),
            (1, 2, 3, 35, 12, 34),
            (-1, 0, 0, 39, 39, 39),
            (2, 3),
        ):
            with self.assertRaises(ValueError):
                volume(f, box)

    def header(self, order="xyz", encoded=False, extra=""):
        xyz = order == "xyz"
        sizes = "48 44 40" if xyz else "40 44 48"
        origin = "10,20,30" if xyz else "30,20,10"
        method = "gzip" if encoded else "raw"
        s = f"NRRD0005\ntype: ushort\ndimension: 3\nsizes: {sizes}\nspace origin: ({origin})\nendian: big\nencoding: {method}\n{extra}\n"
        data = self.a.astype(">u2").tobytes(order="C" if xyz else "F")
        return s.encode() + (gzip.compress(data) if encoded else data)

    def test_header_axes(self):
        f = self.path / "v.nrrd"
        for order in ["xyz", "zyx"]:
            for packed in [False, True]:
                f.write_bytes(self.header(order, packed))
                a, p = volume(f, self.crop, nrrd_axes=order)
                np.testing.assert_array_equal(a, self.expect)
                self.assertEqual(p, (13, 22, 31))
                with self.assertRaises(ValueError):
                    volume(f, origin=[1, 0, 1], nrrd_axes=order)
                with self.assertRaises(ValueError):
                    volume(f)

    def test_header_malformed(self):
        for extra in (
            "sizes: 44 40 48\n",
            "data file: a\n",
            "spacings: 1 2 1\n",
            "space directions: (1,0,0) (0,0,1) (0,1,0)\n",
        ):
            with self.assertRaises(ValueError):
                nrrd(self.header(extra=extra), "xyz")
        with self.assertRaises(ValueError):
            nrrd(self.header()[:-2], "xyz")
        with self.assertRaises(ValueError):
            nrrd(self.header() + b"a", "xyz")

    def zarr(self, sep=".", codec=None):
        p = self.path / "0"
        p.mkdir()
        conf = dict(
            shape=self.a.shape,
            chunks=[24, 24, 24],
            zarr_format=2,
            dtype="<u2",
            order="C",
            compressor=codec.get_config() if codec else None,
            filters=None,
            dimension_separator=sep,
        )
        (p / ".zarray").write_text(json.dumps(conf))
        b = np.pad(self.a, ((0, 8), (0, 4), (0, 0)))
        for corner in np.ndindex(2, 2, 2):
            part = (
                b[tuple(slice(24 * k, 24 * (k + 1)) for k in corner)]
                .astype("<u2")
                .tobytes()
            )
            path = p / sep.join(map(str, corner))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(codec.encode(part) if codec else part)
        got, start = volume(p, self.crop)
        self.assertEqual(start, (3, 2, 1))
        np.testing.assert_array_equal(got, self.expect)
        return p

    def test_zarr(self):
        p = self.zarr()
        (p / "1.1.1").unlink()
        with self.assertRaises(FileNotFoundError):
            volume(p, self.crop)
        (p / "1.1.1").write_bytes(b"123")
        with self.assertRaises(ValueError):
            volume(p, self.crop)

    @unittest.skipUnless(numcodecs, "requires the zarr extra")
    def test_compressed_zarr(self):
        self.zarr("/", numcodecs.Blosc(cname="zstd", clevel=2, shuffle=2))

    def test_zarr_invalid(self):
        p = self.zarr()
        f = p / ".zarray"
        orig = json.loads(f.read_bytes())
        for key, value in [
            ("zarr_format", 3),
            ("order", "F"),
            ("dimension_separator", "_"),
            ("compressor", {"id": "unknown"}),
            ("filters", ["fake"]),
        ]:
            f.write_text(json.dumps({**orig, key: value}))
            with self.assertRaises(ValueError):
                volume(p, self.crop)


class ProposalTest(IO):
    def setUp(self):
        super().setUp()
        self.src = self.path / "demo.npy"
        self.out = self.path / "trace"
        self.a, pt, *_ = sample(size=64)
        np.save(self.src, self.a)
        self.base = [
            "--volume-id",
            "demo",
            "--origin",
            *map(str, ORIGIN),
            "--extent",
            "24",
            "--voxel-um",
            "7.91",
        ]
        self.start = [
            "--seed",
            *map(str, pt),
            "--normal",
            "0",
            "1",
            "0",
            "--tangent",
            "1",
            "0",
            "0",
            "--guide",
            "0",
            "0",
            "1",
        ]

    def grow(self, name="trace", start=None):
        args = [
            "grow",
            str(self.src),
            str(self.path / name),
            *self.base,
            *(self.start if start is None else start),
        ]
        return execute(parser().parse_args(args))

    def test_roundtrip(self):
        rep = self.grow()
        r = mesh.verify(self.out, rep["trace_sha256"])
        self.assertEqual(r["input_sha256"], mesh.fingerprint(self.a))
        self.assertEqual(len(r["files"]), 9)
        self.assertEqual(rep["geometry"], r["geometry"])
        self.assertEqual(r["profiles"], 3)
        self.assertTrue((self.out / "surface/meta.json").is_file())
        self.assertEqual(list(self.path.glob(".retrace-*")), [])
        with self.assertRaises(FileExistsError):
            self.grow()
        with self.assertRaises(ValueError):
            mesh.verify(self.out, "0" * 64)

    def test_reproducible(self):
        self.assertEqual(
            self.grow()["trace_sha256"], self.grow("second")["trace_sha256"]
        )

    def test_corrupt_each_part(self):
        rep = self.grow()
        checksum = rep["trace_sha256"]
        files = mesh.verify(self.out, checksum)["files"]
        for name in [*files, "trace.json"]:
            f = self.out / name
            saved = f.read_bytes()
            f.write_bytes(saved + b" extra")
            with self.assertRaises(ValueError):
                mesh.verify(self.out, checksum)
            f.write_bytes(saved)
        mesh.verify(self.out, checksum)

    def test_reject_updated_false_diagnostic(self):
        self.grow()
        f = self.out / "trace.json"
        r = json.loads(f.read_bytes())
        item = "diagnostics/agreement.tif"
        mesh.save_plane(self.out / item, np.full((25, 25), 22, "u1"))
        r["files"][item] = mesh.file_hash(self.out / item)
        f.write_bytes(mesh.canonical(r))
        with self.assertRaisesRegex(ValueError, "vote counts"):
            mesh.verify(self.out)

    def test_reject_modified_receipt(self):
        self.grow()
        f = self.out / "trace.json"
        r = json.loads(f.read_bytes())
        r["geometry"]["quads"] += 2
        f.write_bytes(mesh.canonical(r))
        with self.assertRaisesRegex(ValueError, "reported geometry"):
            mesh.verify(self.out)

    def test_quad_import(self):
        first = self.grow()["trace_sha256"]
        patch = self.out / "surface"
        start = ["--mesh", str(patch), "--quad", "12", "12"]
        self.grow("second", start)
        q = mesh.verify(self.path / "second")
        self.assertEqual(
            q["anchor"]["xyz_sha256"], mesh.verify(self.out, first)["xyz_sha256"]
        )
        self.assertEqual(q["anchor"]["column"], 12)
        with self.assertRaises(ValueError):
            mesh.from_quad(patch, 12, 12, "other")
        with self.assertRaises(ValueError):
            self.grow("trace/surface/result", start)
        with self.assertRaises(ValueError):
            self.grow("copy", start + ["--normal", "0", "0", "1"])
        mesh.save_plane(patch / "generations.tif", np.zeros((25, 25), "u2"))
        m = np.full((50, 75), 255, "u1")
        m[0, 0] = 0
        mesh.save_plane(patch / "mask.tif", m)
        mesh.from_quad(patch, 12, 12, "demo")
        m[25, 41] = 0
        mesh.save_plane(patch / "mask.tif", m)
        with self.assertRaises(ValueError):
            self.grow("third", start)

    def test_missing_or_invalid(self):
        for args in [
            self.start[:-12],
            self.start + ["--quad", "0", "0"],
            ["--mesh", str(self.src)],
        ]:
            with self.assertRaises(ValueError):
                self.grow(start=args)
            self.assertFalse(self.out.exists())
        self.base[-1] = "nan"
        with self.assertRaises(ValueError):
            self.grow()
        self.assertFalse(self.out.exists())
