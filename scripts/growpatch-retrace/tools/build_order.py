"""Stage, build twice and test a standalone install of the layer-order module."""

from pathlib import Path
import argparse
import tempfile
import shutil

from build import root, checked, compress, wheel, digest, run


def stage(where):
    source = root / "order"
    where.mkdir()
    for f in ("pyproject.toml", "README.md"):
        shutil.copyfile(source / f, where / f)
    for name in ("growpatch_retrace_order", "tests"):
        (where / name).mkdir()
        for f in sorted((source / name).glob("*.py")):
            shutil.copyfile(f, where / name / f.name)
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
        for package in ("growpatch_retrace", "growpatch_retrace_order"):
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
        doc = checked(["-m", "growpatch_retrace_order", "--help"], td, (site,))
        if "grow,verify,replay" not in doc:
            raise ValueError("commands unavailable")
        print("Core", digest(core), core.name)
        dst.mkdir(parents=True)
        for f in (a, w):
            shutil.copyfile(f, dst / f.name)
        print("Verified both distributions and installed modules")


if __name__ == "__main__":
    main()
