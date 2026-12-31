"""Install current wheels in one clean directory and check them together.

Run with the numerical dependencies already installed. This test uses no
network and requires no scans, labels, browser, torch, or credentials.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import hashlib
import json
import re
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
WHEELS = {
    "growpatch_retrace": "dist/growpatch_retrace-0.1.0-py3-none-any.whl",
    "growpatch_retrace_span": "dist/calibrated/growpatch_retrace_span-0.2.0-py3-none-any.whl",
    "growpatch_retrace_order": "order/dist/growpatch_retrace_order-0.1.0-py3-none-any.whl",
}
SUITES = {
    "core": ["discover", "-s", str(ROOT / "tests")],
    "span": ["discover", "-s", str(ROOT / "span_tests")],
    "order": ["discover", "-s", str(ROOT / "order/tests")],
    "focus": ["order.focus.tests"],
    "study": ["order.test_evidence", "order.test_review", "order.lines.tests"],
}


def main():
    receipts = {}
    for name, w in WHEELS.items():
        receipts[name] = hashlib.sha256((ROOT / w).read_bytes()).hexdigest()
    checks = {}
    with TemporaryDirectory() as work:
        site = Path(work) / "installed"
        data = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(
                [str(site), str(ROOT), os.environ.get("PYTHONPATH", "")]
            ),
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )

        def call(*args):
            r = subprocess.run(
                [sys.executable, "-B", *args],
                cwd=work,
                env=data,
                capture_output=True,
                text=True,
            )
            if r.returncode:
                raise RuntimeError(r.stdout + r.stderr)
            return r.stdout + r.stderr

        call(
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-index",
            "--no-cache-dir",
            "--no-deps",
            "--no-compile",
            "--target",
            str(site),
            *[str(ROOT / n) for n in WHEELS.values()],
        )
        for mod in WHEELS:
            path = Path(call("-c", f"import {mod} as m;print(m.__file__)").strip())
            if not path.resolve().is_relative_to(site.resolve()):
                raise ValueError("installation path " + mod)
            call("-m", mod, "--help")
        for name, suite in SUITES.items():
            out = call("-m", "unittest", *suite)
            match = re.search(r"Ran (\d+) tests? in", out)
            if not match or not out.rstrip().endswith("OK") or int(match[1]) <= 0:
                raise ValueError(out)
            checks[name] = int(match[1])
            print(name, checks[name], "passed", flush=True)
    print(
        json.dumps(
            {"wheels": receipts, "tests": checks, "total": sum(checks.values())},
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
