"""resume_freeze_old of vc_grow_seg_from_seed on a synthetic sheet; no downloads.

Run with: python test_grow_seg_freeze_old.py /path/to/vc_grow_seg_from_seed
Only Python's standard library is required.

The test writes a 128^3 uint8 zarr holding one flat bright sheet, grows a small
seed surface on it (4 generations), then resumes it for 2 more generations.
On this sheet a plain resume moves every resumed point, and some new points
land past the volume edge at negative x or y. Checks:
  - with resume_freeze_old the resumed points come out bit for bit as imported;
  - resume_freeze_old: false gives the same surface as leaving the key out;
  - the option is refused, with a non-zero exit, without --resume, with inpaint
    and with resume_opt local, and a value that is not a boolean is refused.
"""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


GROW = str(Path(sys.argv.pop(1)).resolve())
SIZE = 128
SHEET_Z = 64
SEED_GENERATIONS = 4
RESUME_GENERATIONS = SEED_GENERATIONS + 2
BASE = {"thread_limit": 1, "min_area_cm": 0}


def write_volume(root):
    # One uncompressed chunk: zarr v2 with "compressor": null is the raw C-order array.
    level = root / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": [SIZE] * 3, "chunks": [SIZE] * 3, "dtype": "|u1",
        "compressor": None, "fill_value": 0, "order": "C", "filters": None,
    }))
    (root / "meta.json").write_text(json.dumps({
        "type": "vol", "uuid": "test-volume", "name": "test-volume", "format": "zarr",
        "width": SIZE, "height": SIZE, "slices": SIZE, "voxelsize": 1.0,
    }))
    plane = SIZE * SIZE
    data = bytearray(SIZE * plane)
    for z in range(SHEET_Z - 4, SHEET_Z + 5):  # a bright 9-voxel-thick sheet
        data[z * plane:(z + 1) * plane] = bytes([255 - 20 * abs(z - SHEET_Z)]) * plane
    (level / "0.0.0").write_bytes(bytes(data))


def read_tiff(path):
    """(cols, rows, raw little-endian float32 bytes) of an uncompressed one-band float32 TIFF."""
    data = path.read_bytes()
    assert data[:4] == b"II*\x00", f"{path}: not a little-endian classic TIFF"
    (ifd,) = struct.unpack_from("<I", data, 4)
    (count,) = struct.unpack_from("<H", data, ifd)
    tags = {}
    for i in range(count):
        entry = ifd + 2 + 12 * i
        tag, kind, n = struct.unpack_from("<HHI", data, entry)
        if kind in (3, 4):  # SHORT, LONG; inline when they fit in 4 bytes
            fmt = "<%d%s" % (n, "H" if kind == 3 else "I")
            where = entry + 8 if struct.calcsize(fmt) <= 4 else struct.unpack_from("<I", data, entry + 8)[0]
            tags[tag] = list(struct.unpack_from(fmt, data, where))

    def scalar(tag, default=None):
        return tags[tag][0] if tag in tags else default

    cols, rows = scalar(256), scalar(257)
    assert scalar(258) == 32 and scalar(339) == 3 and scalar(277, 1) == 1, f"{path}: not float32 x 1"
    assert scalar(259, 1) == 1 and 322 not in tags, f"{path}: only uncompressed strips are read here"
    pixels = b"".join(data[o:o + n] for o, n in zip(tags[273], tags[279]))
    assert len(pixels) == 4 * cols * rows, f"{path}: truncated"
    return cols, rows, pixels


class Surface:
    """x, y, z of a tifxyz directory, kept as raw bytes for bit-for-bit comparisons."""

    def __init__(self, path):
        planes = [read_tiff(path / f"{axis}.tif") for axis in "xyz"]
        self.cols, self.rows = planes[0][:2]
        assert all(p[:2] == (self.cols, self.rows) for p in planes), f"{path}: x/y/z sizes differ"
        self.planes = [p[2] for p in planes]
        self.meta = json.loads((path / "meta.json").read_text())

    def raw(self, row, col):
        i = 4 * (row * self.cols + col)
        return tuple(p[i:i + 4] for p in self.planes)

    def point(self, row, col):
        return tuple(struct.unpack("<f", b)[0] for b in self.raw(row, col))

    def valid(self, row, col):
        return self.point(row, col)[0] != -1

    def cells(self):
        return [(r, c) for r in range(self.rows) for c in range(self.cols) if self.valid(r, c)]


class FreezeOldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="vc-grow-freeze-old-")
        cls.root = Path(cls.temp.name)
        cls.volume = cls.root / "volume.zarr"
        write_volume(cls.volume)
        cls.seed = cls.root / "seed"
        result = cls.grow("seed", dict(BASE, generations=SEED_GENERATIONS),
                          ["--seed", str(SIZE // 2), str(SIZE // 2), str(SHEET_Z)])
        if result.returncode != 0:
            cls.temp.cleanup()
            raise AssertionError(f"seed growth failed:\n{result.stdout}{result.stderr}")
        cls.seed_surface = Surface(cls.seed)
        cls.plain = cls.resume("plain", {})

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def grow(cls, name, params, extra):
        params_path = cls.root / f"{name}.json"
        params_path.write_text(json.dumps(params))
        command = [GROW, "--volume", str(cls.volume), "--params", str(params_path), "--rng-seed", "1",
                   "--target-dir", str(cls.root / name), "--segment-name", name, *extra]
        return subprocess.run(command, capture_output=True, text=True, timeout=300,
                              env=dict(os.environ, OMP_NUM_THREADS="1"))

    @classmethod
    def resume(cls, name, params, resume_opt="skip"):
        return cls.grow(name, dict(BASE, generations=RESUME_GENERATIONS, **params),
                        ["--resume", str(cls.seed), "--resume-opt", resume_opt])

    def assert_ran(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def assert_refused(self, name, result, message):
        output = result.stdout + result.stderr
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn(message, output)
        self.assertFalse((self.root / name / "x.tif").exists(), "a refused run saved a surface")

    def old_cells(self, resumed):
        # grid_offset is [columns, rows]: where the resumed grid's (0, 0) lands in the output.
        dx, dy = resumed.meta["grid_offset"]
        return [((r, c), (r + dy, c + dx)) for r, c in self.seed_surface.cells()]

    def test_frozen_resume_keeps_old_points_bit_for_bit(self):
        self.assert_ran(self.plain)
        plain = Surface(self.root / "plain")
        old = self.old_cells(plain)
        self.assertGreater(len(old), 20)
        moved = sum(self.seed_surface.raw(*a) != plain.raw(*b) for a, b in old)
        # Without the option the solver moves resumed points here, so the check below can fail.
        self.assertGreater(moved, 0, "a plain resume moved no resumed point; the sheet tests nothing")

        result = self.resume("frozen", {"resume_freeze_old": True})
        self.assert_ran(result)
        self.assertIn("resume_freeze_old: re-read check OK", result.stdout)
        frozen = Surface(self.root / "frozen")
        self.assertGreater(len(frozen.cells()), len(self.seed_surface.cells()), "the frozen resume did not grow")
        for a, b in self.old_cells(frozen):
            self.assertEqual(self.seed_surface.raw(*a), frozen.raw(*b), f"resumed point {a} changed")

    def test_option_off_matches_no_option(self):
        self.assert_ran(self.plain)
        result = self.resume("off", {"resume_freeze_old": False})
        self.assert_ran(result)
        self.assertNotIn("resume_freeze_old", result.stdout + result.stderr)
        plain_dir, off_dir = self.root / "plain", self.root / "off"
        files = sorted(p.name for p in plain_dir.glob("*.tif"))
        self.assertEqual(files, sorted(p.name for p in off_dir.glob("*.tif")))
        for name in files:
            self.assertEqual((plain_dir / name).read_bytes(), (off_dir / name).read_bytes(), name)
        plain_meta, off_meta = Surface(plain_dir).meta, Surface(off_dir).meta
        for meta in (plain_meta, off_meta):  # differ by design between two runs
            for key in ("uuid", "elapsed_time_s", "vc_gsfs_params"):
                meta.pop(key, None)
        self.assertEqual(plain_meta, off_meta)

    def test_refused_where_unsupported(self):
        with self.subTest("without --resume"):
            params = dict(BASE, generations=1, resume_freeze_old=True)
            result = self.grow("no_resume", params, ["--seed", str(SIZE // 2), str(SIZE // 2), str(SHEET_Z)])
            self.assert_refused("no_resume", result, "resume_freeze_old: it needs a plain --resume run")
        with self.subTest("with inpaint"):
            result = self.resume("inpaint", {"resume_freeze_old": True, "inpaint": True})
            self.assert_refused("inpaint", result, "resume_freeze_old: inpaint is not supported")
        with self.subTest("with resume_opt local"):
            result = self.resume("local", {"resume_freeze_old": True}, resume_opt="local")
            self.assert_refused("local", result, "resume_freeze_old: resume_opt must be skip")

    def test_non_boolean_value_is_refused(self):
        for i, value in enumerate((1, "true", None)):
            with self.subTest(value=value):
                name = f"value_{i}"
                result = self.resume(name, {"resume_freeze_old": value})
                self.assert_refused(name, result, "resume_freeze_old must be true or false")


if __name__ == "__main__":
    unittest.main()
