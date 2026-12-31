"""Exercise VC3D's publication protocol against the real renderer and object store."""

import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import tempfile
import time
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

import resource
import shutil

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

            def launch_options(attempt, revision):
                env = dict(os.environ, VC3D_PUBLICATION_ATTEMPT=attempt,
                           VC3D_RENDER_VOLUME_REVISION=revision)
                return [*args, str(output)], dict(env=env, stdout=subprocess.DEVNULL)

            def launch(attempt, revision="v1", **kwargs):
                command, options = launch_options(attempt, revision)
                return subprocess.run(command, **options, **kwargs)

            plain = os.environ.copy()
            plain.pop("VC3D_PUBLICATION_ATTEMPT", None)
            plain.pop("VC3D_RENDER_VOLUME_REVISION", None)

            def render(revision="v1"):
                attempt = str(uuid.uuid4())
                previous = manifest(output) if output.exists() else None
                launch(attempt, revision, check=True)
                # Until VC3D accepts the receipt, the previous export stays complete.
                workspace = root / f"export.zarr.render-stage-{attempt}"
                if previous is not None:
                    kept = [workspace / "zarr", *root.glob("export.zarr.previous-*")]
                    self.assertIn(previous, [manifest(path) for path in kept])
                reference = root / attempt
                subprocess.run([*args, str(reference)], env=plain, check=True, stdout=subprocess.DEVNULL)
                data = receipt.read_bytes()
                result = json.loads(data)
                self.assertEqual(result["attempt"], attempt)
                self.assertEqual(result["native_sha256"], manifest(output))
                self.assertEqual(manifest(output), manifest(reference))
                marker.write_bytes(hashlib.sha256(data).hexdigest().encode() + b"\n")
                shutil.rmtree(workspace)
                return result

            base = render()
            self.assertIsNone(base["parent"])
            def kill_on_write(limit, writing_receipt):
                attempt = str(uuid.uuid4())
                workspace = root / f"export.zarr.render-stage-{attempt}"
                old_receipt, old_marker, old_output = receipt.read_bytes(), marker.read_bytes(), manifest(output)

                command, options = launch_options(attempt, "v1")
                with subprocess.Popen(command, **options) as child:
                    try:
                        # Limit writes only after input setup and the owner
                        # record, so SIGXFSZ interrupts the intended stage.
                        deadline = time.monotonic() + 10
                        owner = workspace / "owner"
                        while not (owner.is_file() and owner.stat().st_size):
                            if child.poll() is not None or time.monotonic() >= deadline:
                                self.fail("Renderer did not create staging workspace")
                            time.sleep(.001)
                        child.send_signal(signal.SIGSTOP)
                        resource.prlimit(child.pid, resource.RLIMIT_FSIZE, (limit, limit))
                        if writing_receipt:
                            contender = launch(str(uuid.uuid4()), stderr=subprocess.PIPE, timeout=10)
                            self.assertNotEqual(contender.returncode, 0)
                            self.assertIn(b"Another render is using this Zarr destination", contender.stderr)
                            for parts in ([], ["--num-parts", "2", "--part-id", "0"]):
                                ordinary = subprocess.run([*args, str(output), *parts], env=plain,
                                                          stderr=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                                          timeout=10)
                                self.assertNotEqual(ordinary.returncode, 0)
                                self.assertIn(b"Another render is using this Zarr destination", ordinary.stderr)
                            self.assertTrue(owner.is_file())
                        child.send_signal(signal.SIGCONT)
                        self.assertEqual(child.wait(timeout=10), -signal.SIGXFSZ)
                    finally:
                        if child.poll() is None:
                            child.kill()
                self.assertTrue((workspace / "owner").is_file())
                temporary_receipt = workspace / "receipt.json"
                self.assertEqual(temporary_receipt.exists(), writing_receipt)
                if writing_receipt:
                    self.assertEqual(manifest(workspace / "zarr"), old_output)
                    self.assertEqual(temporary_receipt.stat().st_size, limit)
                self.assertEqual(manifest(output), old_output)
                self.assertEqual(receipt.read_bytes(), old_receipt)
                self.assertEqual(marker.read_bytes(), old_marker)
                return workspace

            recovered = base
            if hasattr(resource, "prlimit"):
                staged = kill_on_write(100, writing_receipt=False)
                retry = render()
                self.assertFalse(staged.exists())
                self.assertEqual(retry["parent"], base["attempt"])

                largest_zarr_file = max((output / path).stat().st_size for path in retry["native_sha256"])
                self.assertLess(largest_zarr_file, receipt.stat().st_size)
                staged = kill_on_write(largest_zarr_file, writing_receipt=True)
                after_receipt = render()
                self.assertFalse(staged.exists())
                self.assertEqual(after_receipt["parent"], retry["attempt"])

                staged = kill_on_write(largest_zarr_file, writing_receipt=True)
                # Recreate the interrupted exchange state. Another publication has
                # since installed its own receipt. Cleanup must use the staging
                # identity, and preserve the previous export now at that path.
                staged_zarr = staged / "zarr"
                original_zarr = staged / "old"
                output.rename(original_zarr)
                staged_zarr.rename(output)
                original_zarr.rename(staged_zarr)
                receipt.write_text(json.dumps({**after_receipt, "attempt": str(uuid.uuid4())}))
                recovered = render()
                self.assertIsNone(recovered["parent"])
                self.assertFalse(staged.exists())
                backups = list(root.glob("export.zarr.previous-*"))
                self.assertEqual(len(backups), 2)  # Interrupted swap and unaccepted replacement.
                self.assertTrue(all(manifest(backup) == base["native_sha256"] for backup in backups))

            edit([128, 128, 10])
            changed = render()
            self.assertEqual(changed["parent"], recovered["attempt"])
            self.assertNotEqual(changed["native_sha256"], base["native_sha256"])
            self.assertTrue(changed["inherited"])
            edit(points[16, 16])
            undo = render()
            self.assertEqual(undo["parent"], changed["attempt"])
            self.assertEqual(undo["native_sha256"], base["native_sha256"])
            self.assertEqual(undo["inherited"], changed["inherited"])
            marker.unlink()
            (output / "notes.txt").write_text("notes")
            self.assertIsNone(render()["parent"])
            self.assertTrue(any((path / "notes.txt").is_file() for path in root.glob("export.zarr.previous-*")))
            (output / changed["inherited"][0]).write_bytes(b"broken")
            self.assertIsNone(render()["parent"])
            (output / "0/.zarray").write_bytes(b"")
            for path in (".zattrs", ".zgroup"):
                (output / path).unlink()
            repaired = render()
            self.assertIsNone(repaired["parent"])
            self.assertEqual(repaired["inherited"], [])
            self.assertEqual(repaired["native_sha256"], base["native_sha256"])

            # Old sidecars (and a plausible filename) cannot authorize
            # replacing a directory containing unrelated bytes.
            original = root / "original.zarr"
            output.rename(original)
            foreign = output / changed["inherited"][0]
            foreign.parent.mkdir(parents=True)
            foreign.write_text("unrelated")
            rejected = launch(str(uuid.uuid4()), stderr=subprocess.PIPE)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn(b"Choose a fresh Zarr output directory", rejected.stderr)
            self.assertEqual(foreign.read_text(), "unrelated")
            foreign.unlink()
            for parent in foreign.parents:
                parent.rmdir()
                if parent == output:
                    break
            original.rename(output)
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
