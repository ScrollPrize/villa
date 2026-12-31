"""Reproducible package build without incorporating scans or the study results.

Run inside an environment with the dependencies already installed.
No network or compilation is used. Rebuild the wheel twice from the
source distribution, compare, install into an empty site, and exercise the CLI.
"""

import hashlib, io, gzip, os, shutil, subprocess, sys, tarfile, tempfile
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
epoch = 1735689600


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(args, work, paths=()):
    env = dict(
        os.environ,
        SOURCE_DATE_EPOCH=str(epoch),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
        PYTHONPATH=os.pathsep.join(
            [*map(str, paths), str(work), os.environ.get("PYTHONPATH", "")]
        ),
    )
    return subprocess.run(
        [sys.executable, "-B", *args], cwd=work, env=env, capture_output=True, text=True
    )


def checked(args, work, paths=()):
    r = run(args, work, paths)
    if r.returncode:
        raise RuntimeError(r.stdout + "\n" + r.stderr)
    return r.stdout


def stage(dst):
    dst.mkdir()
    for f in ["pyproject.toml", "README.md", "LICENSE"]:
        if (root / f).is_file():
            shutil.copyfile(root / f, dst / f)
    for key in ["src", "tests", "examples"]:
        for f in sorted((root / key).rglob("*.py")):
            if key == "examples" and f.name not in ("contact.py", "__init__.py"):
                continue
            out = dst / f.relative_to(root)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out)
    (dst / "MANIFEST.in").write_text(
        "recursive-include examples *.py\nrecursive-include tests *.py\n"
    )


def compress(folder, output):
    cmd = "import setuptools.build_meta as b; b.build_sdist('dist')"
    checked(["-c", cmd], folder)
    (sdist,) = (folder / "dist").glob("*.tar.gz")
    target = output / sdist.name
    with (
        tarfile.open(sdist, "r:gz") as src,
        target.open("wb") as dest,
        gzip.GzipFile(fileobj=dest, mode="wb", filename="", mtime=epoch) as z,
        tarfile.open(fileobj=z, mode="w") as tar,
    ):
        for m in sorted(src, key=lambda u: u.name):
            if not (m.isfile() or m.isdir()):
                raise ValueError(m.name)
            f = src.extractfile(m) if m.isfile() else None
            m.mtime = epoch
            m.uid = m.gid = 0
            m.uname = m.gname = ""
            m.mode = 0o755 if m.isdir() else 0o644
            m.pax_headers = {}
            tar.addfile(m, f)
    return target


def wheel(sdist, work):
    work.mkdir()
    with tarfile.open(sdist, "r:gz") as f:
        f.extractall(work, filter="data")
    (proj,) = work.iterdir()
    checked(["-c", "import setuptools.build_meta as b; b.build_wheel('dist')"], proj)
    (whl,) = (proj / "dist").glob("*.whl")
    return whl, proj


def check(w, project, d):
    site = d / "site"
    checked(
        [
            "-m",
            "pip",
            "install",
            "--no-index",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "--no-deps",
            "--no-compile",
            "--target",
            str(site),
            str(w),
        ],
        d,
    )
    paths = (site, project)
    loaded = checked(
        ["-c", "import growpatch_retrace as g;print(g.__file__)"], d, paths
    )
    if not Path(loaded.strip()).is_relative_to(site):
        raise ValueError("wrong import")
    tests = project / "tests"
    res = run(["-m", "unittest", "discover", "-s", str(tests), "-v"], d, paths)
    if res.returncode:
        raise RuntimeError(res.stdout + res.stderr)
    print(res.stderr.strip())
    demo = d / "demo"
    h = checked(["-m", "examples.contact", "--demo", str(demo)], d, paths).strip()
    options = [
        "--origin",
        "100",
        "200",
        "300",
        "--extent",
        "48",
        "--volume-id",
        "demo",
        "--voxel-um",
        "7.91",
    ]
    cli = ["-m", "growpatch_retrace"]
    args = [
        "grow",
        "demo/contact.npy",
        "alt",
        "--seed",
        "156",
        "256",
        "356",
        "--normal",
        "0",
        "1",
        "0",
        "--tangent",
        "1",
        "0",
        "0",
        "--guide",
        "0",
        "0",
        "1",
    ]
    result = json.loads(checked(cli + args + options, d, paths))
    if result["trace_sha256"] != h:
        raise ValueError("library and cli disagree")
    checked(cli + ["verify", "alt", "--expected", h], d, paths)
    check_path = d / "alt" / "surface" / "z.tif"
    with check_path.open("ab") as f:
        f.write(b"x")
    bad = run(cli + ["verify", "alt", "--expected", h], d, paths)
    if bad.returncode != 2 or "modified surface/z.tif" not in bad.stderr:
        raise ValueError("mutation not detected")
    print("verified installed wheel, demo, CLI invocation, mutation rejection", h)


def main(output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("new build folder required")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        d = Path(td)
        stage(d / "source")
        dist = d / "artifacts"
        dist.mkdir()
        sd = compress(d / "source", dist)
        w, project = wheel(sd, d / "round1")
        other, _ = wheel(sd, d / "round2")
        if digest(other) != digest(w):
            raise ValueError("non-identical wheels")
        shutil.copyfile(w, dist / w.name)
        check(w, project, d)
        for f in sorted(dist.iterdir()):
            print(digest(f), f.name)
        dist.rename(output)


if __name__ == "__main__":
    main(sys.argv[1])
