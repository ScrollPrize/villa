from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from examples.contact import COLUMN, NORMAL, ORIGIN, ROW, sample
from growpatch_retrace import Unsupported, retrace
from growpatch_retrace.geometry import inspect
from growpatch_retrace.mesh import save_plane, write, verify
from growpatch_retrace.expand import change, apply, load, parser, preserve, verify_pair


class ExtensionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.point, _, _ = sample()

        def make(e):
            return retrace(
                cls.a,
                cls.point,
                NORMAL,
                origin=ORIGIN,
                tangent=COLUMN,
                guide=ROW,
                extent=e,
            )

        cls.small = make(20)
        cls.big = make(48)
        cls.options = (cls.point, cls.a.shape, ORIGIN)

    def test_exact_including_hole(self):
        grid = self.small.xyz.copy()
        grid[4, 5] = -1
        old = replace(self.small, xyz=grid, valid=(grid >= 0).all(-1))
        original = old.xyz.tobytes()
        child = preserve(old, self.big, *self.options)
        self.assertEqual(child.xyz[14:-14, 14:-14].tobytes(), original)
        self.assertEqual(old.xyz.tobytes(), original)
        self.assertFalse(child.valid[18, 19])
        self.assertGreater(child.geometry["quads"], old.geometry["quads"])
        self.assertEqual(change(old.xyz, child.xyz)["moved"], 0)

    def test_repeat(self):
        x = preserve(self.small, self.big, *self.options)
        y = preserve(self.small, self.big, *self.options)
        self.assertEqual(x.xyz.tobytes(), y.xyz.tobytes())
        self.assertEqual(x.geometry, y.geometry)

    def test_bad_extent_or_axes(self):
        for new in [self.small, replace(self.big, axes=-self.big.axes)]:
            with self.assertRaises(ValueError):
                preserve(self.small, new, *self.options)

    def test_wrong_depth_shear_rejected(self):
        h, w, _ = self.big.xyz.shape
        # A plausible connected tilted chart whose entire rim conflicts
        # with the parent. It must not replace that parent.
        j, i = np.indices((h, w))
        p = self.point
        xyz = self.big.xyz.copy()
        xyz[..., 1] = p[1] + np.minimum(
            16.0, 2.5 * np.maximum(abs(i - w // 2), abs(j - h // 2))
        )
        xyz[~self.big.valid] = -1
        inspect(xyz, p, self.big.axes, self.a.shape, ORIGIN)
        with self.assertRaises(Unsupported):
            preserve(self.small, replace(self.big, xyz=xyz), *self.options)

    def create(self, root):
        key = write(
            root / "parent", self.small, self.a, self.point, ORIGIN, "ct", "test", 7.91
        )
        np.save(root / "in.npy", self.a)
        args = parser().parse_args(
            [
                "grow",
                str(root / "parent"),
                str(root / "new"),
                "--parent-sha",
                key,
                "--volume",
                str(root / "in.npy"),
                "--origin",
                *map(str, ORIGIN),
                "--extent",
                "48",
            ]
        )
        return args

    def test_saved_and_verified(self):
        with tempfile.TemporaryDirectory() as t:
            args = self.create(Path(t))
            made = apply(args)
            self.assertTrue(made["verified"])
            self.assertEqual(made["fixed_positions"], 21 * 21)
            check = parser().parse_args(
                [
                    "verify",
                    str(args.parent),
                    str(args.output),
                    "--parent-sha",
                    args.parent_sha,
                    "--expected",
                    made["trace_sha256"],
                ]
            )
            self.assertTrue(apply(check)["verified"])
            child = verify(args.output, made["trace_sha256"])
            self.assertEqual(
                child["geometry"]["quads"],
                made["added_quads"] + self.small.geometry["quads"],
            )
            with self.assertRaises(FileExistsError):
                apply(args)
            with self.assertRaises(ValueError):
                verify_pair(args.parent, args.output, "0" * 64, made["trace_sha256"])

    def test_masked_parent(self):
        with tempfile.TemporaryDirectory() as t:
            args = self.create(Path(t))
            mask = self.small.valid.astype("u1")
            mask[10, 10] = 0
            save_plane(args.parent / "surface/mask.tif", mask)
            with self.assertRaisesRegex(ValueError, "surface inventory"):
                apply(args)
            self.assertFalse(args.output.exists())

    def test_mutated_input(self):
        with tempfile.TemporaryDirectory() as t:
            args = self.create(Path(t))
            a = self.a.copy()
            a[0, 0, 0] ^= 1
            np.save(args.volume, a)
            with self.assertRaisesRegex(ValueError, "same volume"):
                apply(args)
            self.assertFalse(args.output.exists())

    def test_changed_origin(self):
        with tempfile.TemporaryDirectory() as t:
            args = self.create(Path(t))
            args.origin[2] += 1
            with self.assertRaises(ValueError):
                apply(args)

    def test_ordinary_rerun_is_not_a_merge(self):
        with tempfile.TemporaryDirectory() as t:
            args = self.create(Path(t))
            key = write(
                args.output,
                self.big,
                self.a,
                self.point,
                ORIGIN,
                "ct",
                "test",
                7.91,
                anchor={"parent_sha256": args.parent_sha},
            )
            with self.assertRaisesRegex(ValueError, "reviewed region changed"):
                verify_pair(args.parent, args.output, args.parent_sha, key)

    def test_receipt_damage(self):
        with tempfile.TemporaryDirectory() as t:
            args = self.create(Path(t))
            with (args.parent / "diagnostics/heights.tif").open("ab") as bad:
                bad.write(b"modified")
            with self.assertRaises(ValueError):
                load(args.parent, args.parent_sha)
            self.assertFalse(args.output.exists())

    def test_cannot_output_inside_parent(self):
        with tempfile.TemporaryDirectory() as t:
            args = self.create(Path(t))
            args.output = args.parent / "child"
            with self.assertRaisesRegex(ValueError, "outside"):
                apply(args)
            self.assertFalse(args.output.exists())
