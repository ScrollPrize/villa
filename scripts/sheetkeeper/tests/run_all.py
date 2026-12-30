"""Run the full SheetKeeper test count: our suite + Knights' vendored suite.

The package must be importable as `sheetkeeper` (the repo layout rule:
the checkout folder is named `sheetkeeper`). This runner stages that
name with a symlink in a temp dir, then discovers:
  1. tests/            — SheetKeeper's own tests (this package)
  2. harness/tests/    — Knights' vendored harness tests (byte-identical;
                         2 of his 63 error if examples/synthetic_records.json
                         is absent — it was not included in PR #173)

Usage: python3 tests/run_all.py </dev/null
Exit code 0 iff our suite fully passes and Knights' suite shows no
failures beyond the known missing-example-file errors.
"""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent


def discover(start: Path, top: Path, path_add: Path) -> unittest.result.TestResult:
    sys.path.insert(0, str(path_add))
    loader = unittest.TestLoader()
    suite = loader.discover(str(start), top_level_dir=str(top))
    runner = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0)
    return runner.run(suite)


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        link = Path(td) / "sheetkeeper"
        link.symlink_to(PKG)
        ours = discover(link / "tests", Path(td), Path(td))
        print(f"sheetkeeper tests: ran {ours.testsRun}, "
              f"failures {len(ours.failures)}, errors {len(ours.errors)}")
        for t, tb in ours.failures + ours.errors:
            print("----", t)
            print(tb[-2500:])

        kh = discover(PKG / "harness" / "tests", PKG / "harness", PKG / "harness")
        known = [e for e in kh.errors if "synthetic_records.json" in e[1]]
        other = [e for e in kh.errors if "synthetic_records.json" not in e[1]]
        print(f"knights harness tests: ran {kh.testsRun}, "
              f"failures {len(kh.failures)}, errors {len(kh.errors)} "
              f"({len(known)} known missing-example-file, {len(other)} other)")
        for t, tb in kh.failures + other:
            print("----", t)
            print(tb[-2500:])

        ok = ours.wasSuccessful() and not kh.failures and not other
        print("ALL GREEN" if ok else "NOT GREEN")
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
