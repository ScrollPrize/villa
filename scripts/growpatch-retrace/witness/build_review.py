"""Build twice, test isolated installed imports and publish the resulting files locally."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))
from build import checked, compress, digest, run, wheel  # noqa: E402


def build(work):
    out = work / "result"
    out.mkdir(parents=True)
    package = work / "project"
    package.mkdir()
    shutil.copyfile(HERE / "pyproject.toml", package / "pyproject.toml")
    shutil.copyfile(HERE / "USAGE.md", package / "README.md")
    for folder in ("growpatch_witness", "tests"):
        (package / folder).mkdir()
        for f in sorted((HERE / folder).glob("*.py")):
            shutil.copyfile(f, package / folder / f.name)
    w = "growpatch_witness/weights.json"
    shutil.copyfile(HERE / w, package / w)
    (package / "MANIFEST.in").write_text("recursive-include tests *.py\n")
    sdist = compress(package, out)
    binary, unpacked = wheel(sdist, work / "binary")
    return sdist, binary, unpacked


def main(destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    core = ROOT / "dist/growpatch_retrace-0.1.0-py3-none-any.whl"
    order = ROOT / "order/dist/growpatch_retrace_order-0.1.0-py3-none-any.whl"
    with TemporaryDirectory() as td:
        t = Path(td)
        a, b, unpacked = build(t / "first")
        a2, b2, _ = build(t / "second")
        for left, right in ((a, a2), (b, b2)):
            if left.name != right.name or left.read_bytes() != right.read_bytes():
                raise ValueError("non-repeatable distribution")
            print("twice", digest(left), left.name)
        site = t / "site"
        checked(["-m", "pip", "install", "--disable-pip-version-check", "--no-index",
                 "--no-deps", "--no-cache-dir", "--no-compile", "--target", str(site),
                 str(core), str(order), str(b)], t)
        for module in ("growpatch_retrace", "growpatch_retrace_order", "growpatch_witness"):
            where = checked(["-c", f"import {module} as m;print(m.__file__)"], t, (site,))
            if not Path(where.strip()).resolve().is_relative_to(site):
                raise ValueError("source shadowing the installed wheel")
            print(module, "installed")
        print(checked(["-m", "growpatch_witness", "--version"], t, (site,)).strip())
        check = run(["-m", "unittest", "discover", "-s", str(unpacked / "tests"), "-v"],
                    t, (site,))
        if check.returncode:
            raise RuntimeError(check.stdout + check.stderr)
        report = check.stderr + check.stdout
        count = re.search(r"Ran (\d+) tests? in", report)
        if not count or int(count.group(1)) < 33 or not report.strip().endswith("OK"):
            raise ValueError(report)
        print(report.strip())
        destination.mkdir(parents=True)
        shutil.copyfile(a, destination / a.name)
        shutil.copyfile(b, destination / b.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    main(p.parse_args().destination.resolve())
