#!/usr/bin/env python3
"""Phase A tests for the F-03 content-addressed manifest (partial by design).

Kill tests (from the split-half record, CLM-011 / instrumentation I-3):
- the manifest verifies at a NEW absolute path (content identity, not host
  binding);
- single-byte flips in covered files are detected (5/5 sampled here).
"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "build_content_addressed_manifest.py"


def run(mode: str, root: Path, manifest: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), mode, "--root", str(root),
                           "--manifest", str(manifest)],
                          capture_output=True, text=True, timeout=120)


def fixture_tree(base: Path) -> Path:
    root = base / "gate"
    (root / "runtime-bundle").mkdir(parents=True)
    (root / "executor.py").write_bytes(b"executor-bytes\n")
    (root / "validator.py").write_bytes(b"validator-bytes\n")
    (root / "runtime-bundle" / "manifest.json").write_bytes(b'{"host": "bound"}\n')
    (root / "runtime-bundle" / "data.bin").write_bytes(bytes(range(256)))
    (root / "notes.md").write_bytes(b"notes\n")
    return root


class ContentAddressedManifest(unittest.TestCase):
    def test_build_verify_and_relocation(self):
        with tempfile.TemporaryDirectory() as td:
            root = fixture_tree(Path(td))
            manifest = root / "runtime-bundle" / "CONTENT_ADDRESSED_MANIFEST_V1.json"
            r = run("build", root, manifest)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(run("verify", root, manifest).returncode, 0)
            moved = Path(td) / "elsewhere" / "gate-copy"
            moved.parent.mkdir()
            shutil.copytree(root, moved)
            r = run("verify", moved, moved / "runtime-bundle" / "CONTENT_ADDRESSED_MANIFEST_V1.json")
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)

    def test_single_byte_flips_detected_5_of_5(self):
        with tempfile.TemporaryDirectory() as td:
            root = fixture_tree(Path(td))
            manifest = root / "runtime-bundle" / "CONTENT_ADDRESSED_MANIFEST_V1.json"
            self.assertEqual(run("build", root, manifest).returncode, 0)
            stored = json.loads(manifest.read_text())
            covered = [row["path"] for row in stored["entries"] if row["type"] == "file"][:5]
            self.assertEqual(len(covered), 5)
            for rel in covered:
                target = root / rel
                original = target.read_bytes()
                target.write_bytes(bytes([original[0] ^ 0x01]) + original[1:])
                try:
                    r = run("verify", root, manifest)
                    self.assertEqual(r.returncode, 2, f"flip in {rel} not detected")
                    self.assertIn("CONTENT_MANIFEST_DRIFT", r.stderr)
                finally:
                    target.write_bytes(original)
            self.assertEqual(run("verify", root, manifest).returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
