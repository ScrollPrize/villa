"""Exercise VC3D's publication protocol against the real renderer and object store."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import uuid

try:
    import numpy as np
    from vc_object_store import ObjectStore
except ImportError as error:
    print(f"SKIP: {error}")
    sys.exit(77)

if not sys.platform.startswith(("darwin", "linux")):
    sys.exit(77)

RENDERER = str(Path(sys.argv.pop(1)).resolve())


def manifest(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


class RenderPublicationTest(unittest.TestCase):
    def test_saved_edits_and_undo(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            volume = root / "ct.zarr"
            (volume / "0").mkdir(parents=True)
            (volume / ".zgroup").write_text('{"zarr_format":2}')
            shape = (16, 400, 448)
            (volume / "0/.zarray").write_text(json.dumps(dict(
                zarr_format=2, shape=shape, chunks=shape, dtype="|u1", compressor=None,
                filters=None, fill_value=0, order="C", dimension_separator=".")))
            values = np.arange(1, 17, dtype="u1")[:, None, None]
            (volume / "0/0.0.0").write_bytes(np.broadcast_to(values, shape).tobytes())

            store = str(root / "surface.vcobj")
            y, x = np.mgrid[:48, :53]
            points = np.stack((8*x, 8*y, 7+0*x), axis=-1).astype("<f4")
            with ObjectStore.create(store, author="render-test") as db:
                uid = db.upsert_object(dict(kind="surface", name="mesh", meta=dict(
                    coordinates=dict(volume_uuid="ct", scale_factor=1))))
                db.put_geometry(uid, dict(kind="surface", attributes=dict(scale=[.125, .125]), arrays=[
                    dict(name="points", dtype="<f4", shape=list(points.shape), data=points.tobytes())]))

            def edit(point):
                with ObjectStore.open(store, author="render-test") as db:
                    db.edit_geometry_rectangle(uid, "points", 16, 16, 1, 1,
                                               np.asarray(point, "<f4").tobytes(), db.current_version(uid))

            output = root / "export.zarr"
            receipt = root / "export.zarr.publication.json"
            marker = root / "export.zarr.accepted.sha256"
            args = [RENDERER, "--volume", str(volume), "--store", store, "--surface", uid,
                    "--volume-uuid", "ct", "--num-slices", "3", "--group-idx", "0",
                    "--scale", "1", "--rotate", "90", "--flip", "1", "--zarr-output"]

            def render(revision="v1"):
                attempt = str(uuid.uuid4())
                env = dict(os.environ, VC3D_PUBLICATION_ATTEMPT=attempt,
                           VC3D_RENDER_VOLUME_REVISION=revision)
                subprocess.run([*args, str(output)], env=env, check=True, stdout=subprocess.DEVNULL)
                reference = root / attempt
                plain = os.environ.copy()
                plain.pop("VC3D_PUBLICATION_ATTEMPT", None)
                plain.pop("VC3D_RENDER_VOLUME_REVISION", None)
                subprocess.run([*args, str(reference)], env=plain, check=True, stdout=subprocess.DEVNULL)
                data = receipt.read_bytes()
                result = json.loads(data)
                self.assertEqual(result["attempt"], attempt)
                self.assertEqual(result["native_sha256"], manifest(output))
                self.assertEqual(manifest(output), manifest(reference))
                marker.write_bytes(hashlib.sha256(data).hexdigest().encode() + b"\n")
                return result

            base = render()
            self.assertIsNone(base["parent"])
            edit([128, 128, 10])
            changed = render()
            self.assertEqual(changed["parent"], base["attempt"])
            self.assertNotEqual(changed["native_sha256"], base["native_sha256"])
            self.assertTrue(changed["inherited"])
            edit(points[16, 16])
            undo = render()
            self.assertEqual(undo["parent"], changed["attempt"])
            self.assertEqual(undo["native_sha256"], base["native_sha256"])
            self.assertEqual(undo["inherited"], changed["inherited"])
            marker.unlink()
            self.assertIsNone(render()["parent"])
            (output / changed["inherited"][0]).write_bytes(b"broken")
            self.assertIsNone(render()["parent"])
            (output / "0/.zarray").unlink()
            self.assertIsNone(render()["parent"])
            self.assertIsNone(render("v2")["parent"])

            # A new recipe cannot inherit even from the same surface revision.
            args[-1:-1] = ["--surface-interpolation", "linear", "--crop-width", "340", "--crop-height", "355"]
            cropped = render("v2")
            self.assertIsNone(cropped["parent"])
            edit([-1, -1, -1])
            hole = render("v2")
            self.assertEqual(hole["parent"], cropped["attempt"])
            self.assertTrue(hole["inherited"])
            self.assertNotEqual(hole["native_sha256"], cropped["native_sha256"])
            edit(points[16, 16])
            self.assertEqual(render("v2")["native_sha256"], cropped["native_sha256"])


if __name__ == "__main__":
    unittest.main()
