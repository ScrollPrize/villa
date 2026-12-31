"""Verify the shipped FoldFix package locally. Nothing is uploaded or downloaded.

Checks every file listed in SHA256SUMS — the manifest covers the whole
package, evidence/*.json included. Each listed path must be present, a
regular file inside this tree, and hash-exact. Any mismatch fails loud,
naming the offending file, and exits nonzero.
"""

from pathlib import Path
import hashlib
import sys

ROOT = Path(__file__).resolve().parent


def fail(message):
    print("FAIL  " + message, file=sys.stderr, flush=True)
    sys.exit(1)


def main():
    manifest = ROOT / "SHA256SUMS"
    if not manifest.is_file():
        fail("missing SHA256SUMS")
    entries = manifest.read_text(encoding="ascii").splitlines()
    paths = set()
    for line in entries:
        if not line.strip():
            continue
        expected, key = line.split("  ", 1)
        p = ROOT / key
        if (
            key in paths
            or not p.resolve().is_relative_to(ROOT)
            or not p.is_file()
            or p.is_symlink()
        ):
            fail("missing or unsafe path " + key)
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            fail("changed file " + key)
        paths.add(key)
    required = {
        "README.md",
        "verify.py",
        "CHANGELOG.md",
        "evidence/gt_final.json",
        "evidence/witness_report.json",
    }
    if not required <= paths:
        fail("incomplete manifest")
    evidence = {
        str(p.relative_to(ROOT)) for p in (ROOT / "evidence").glob("*.json")
    }
    if not evidence <= paths:
        fail(
            "evidence file not covered by manifest: "
            + ", ".join(sorted(evidence - paths))
        )
    print(
        f"PASS   {len(paths)} file checksums   "
        "every shipped file hash-exact, evidence included",
        flush=True,
    )


if __name__ == "__main__":
    main()
