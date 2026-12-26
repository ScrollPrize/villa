"""Stage, build twice and test a standalone install of the sparse-survey module."""

from pathlib import Path
import argparse, tempfile, shutil, sys

from build import root, checked, compress, wheel, digest, run


def stage(where):
    src = where / "growpatch_retrace_span"
    src.mkdir(parents=True)
    shutil.copyfile(root / "tools/span-build.toml", where / "pyproject.toml")
    for filename in (
        "__init__",
        "__main__",
        "transport",
        "surface",
        "base",
        "proposal",
        "operator",
        "balance",
        "readout",
    ):
        name = filename + ".py"
        shutil.copyfile(root / "span" / name, src / name)
    shutil.copyfile(root / "span" / "USAGE.md", where / "README.md")
    tests = where / "tests"
    tests.mkdir()
    for path in sorted((root / "span_tests").glob("test_*.py")):
        shutil.copyfile(path, tests / path.name)
    (where / "MANIFEST.in").write_text("recursive-include tests *.py\n")


def make(where):
    package = where / "package"
    out = where / "out"
    out.mkdir(parents=True)
    stage(package)
    archive = compress(package, out)
    w, folder = wheel(archive, where / "wheel")
    return archive, w, folder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--core", type=Path)
    ns = p.parse_args()
    core = (
        ns.core.resolve()
        if ns.core
        else root / "dist/growpatch_retrace-0.1.0-py3-none-any.whl"
    )
    if not core.exists():
        raise ValueError("build core or pass --core path/to/core.whl")
    dst = ns.destination.resolve()
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        a, w, project = make(td / "first")
        a2, w2, _ = make(td / "second")
        for f, g in [(a, a2), (w, w2)]:
            if f.read_bytes() != g.read_bytes():
                raise ValueError("different bytes " + f.name)
            print("twice", digest(f), f.name)
        site = td / "site"
        checked(
            [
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
                str(core),
                str(w),
            ],
            td,
        )
        for package in ("growpatch_retrace", "growpatch_retrace_span"):
            loc = checked(
                ["-c", f"import {package} as p;print(p.__file__)"], td, (site,)
            ).strip()
            if not Path(loc).is_relative_to(site):
                raise ValueError("wrong installation")
        res = run(
            ["-m", "unittest", "discover", "-s", str(project / "tests"), "-v"],
            td,
            (site,),
        )
        if res.returncode:
            raise RuntimeError(res.stdout + res.stderr)
        print(res.stderr.strip())
        doc = checked(["-m", "growpatch_retrace_span", "--help"], td, (site,))
        if "fill,verify,replay" not in doc:
            raise ValueError("commands unavailable")
        print("Core", digest(core), core.name)
        dst.mkdir(parents=True)
        for f in (a, w):
            shutil.copyfile(f, dst / f.name)
        print("Verified both distributions and installed modules")


if __name__ == "__main__":
    main()
